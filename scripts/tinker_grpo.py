# /// script
# requires-python = ">=3.12"
# dependencies = ["tinker>=0.40.1", "tinker-cookbook>=0.7.1", "torch>=2.0"]
# ///
"""Group Relative Policy Optimization (GRPO) for Hinbox's citation checker on Tinker.

Runs on-policy RL on the free Inkling 2 Mini PEFT tier
(``thinkingmachines/Inkling-2-Mini:peft:65536:free``) using Tinker's native
``importance_sampling`` loss and an asymmetric verdict + strict-format reward.

Steps:
- ``prepare``: build balanced single-claim teacher prompts from ``export_v3``
  (all borderline/hard ``partial`` and ``supported`` teacher claims plus a
  seeded sample of 4/4-right ``supported`` claims as a live guardrail against
  over-doubting), refusing any test article.
- ``train``: online GRPO loop with Dr. GRPO reward centering, ephemeral
  sampling snapshots (zero extra checkpoint slots), held-out tune eval, and
  final checkpoint save.

All outputs hold article text: keep ``--out`` under ``data/``.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple, Union

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def _read(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _append(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _renderer(model: str, renderer_name: str = "") -> Tuple[Any, Any]:
    from scripts.tinker_citecheck import _renderer as _tc_renderer

    return _tc_renderer(model, renderer_name)


def _is_yes(level: Optional[str]) -> bool:
    return level == "supported"


def _gold_list(gold: Union[str, List[str]]) -> List[str]:
    return [gold] if isinstance(gold, str) else list(gold)


def score_rollout(
    text: str,
    gold: Union[str, List[str]],
    cut_off: bool = False,
    n_tokens: int = 0,
    false_pass_penalty: float = -1.5,
    false_doubt_penalty: float = -1.0,
    bad_format_penalty: float = -2.0,
    short_bonus: float = 0.0,
    short_tokens: int = 700,
) -> Tuple[float, Dict[str, int]]:
    """Score a 1-to-K claim reply using Hinbox's exact strict parser.

    If the reply is cut off or any claim lacks a parseable verdict, the whole
    rollout gets ``bad_format_penalty``. Otherwise each claim is scored
    independently and averaged, so multi-claim batches get partial credit and
    preserve within-group variance while strictly enforcing batch formatting.
    """
    from src.citecheck.score import read_reply

    golds = _gold_list(gold)
    k = len(golds)
    levels = read_reply(text or "", k)
    if (
        cut_off
        or len(levels) != k
        or any(lv not in ("supported", "partial", "not_supported") for lv in levels)
    ):
        return bad_format_penalty, {"bad_format": 1}

    counts: Dict[str, int] = {}
    rewards: List[float] = []
    all_right = True
    for got, g in zip(levels, golds, strict=True):
        if _is_yes(g):
            if _is_yes(got):
                rewards.append(1.0)
                counts["good_ok"] = counts.get("good_ok", 0) + 1
            else:
                rewards.append(false_doubt_penalty)
                counts["good_doubted"] = counts.get("good_doubted", 0) + 1
                all_right = False
        else:
            if not _is_yes(got):
                rewards.append(1.0)
                counts["wrong_caught"] = counts.get("wrong_caught", 0) + 1
            else:
                rewards.append(false_pass_penalty)
                counts["wrong_passed"] = counts.get("wrong_passed", 0) + 1
                all_right = False

    bonus = (
        short_bonus
        if (all_right and short_bonus > 0.0 and 0 < n_tokens <= short_tokens)
        else 0.0
    )
    return sum(rewards) / k + bonus, counts


def reward_rollout(
    text: str,
    gold: str,
    cut_off: bool = False,
    n_tokens: int = 0,
    false_pass_penalty: float = -1.5,
    false_doubt_penalty: float = -1.0,
    bad_format_penalty: float = -2.0,
    short_bonus: float = 0.0,
    short_tokens: int = 700,
) -> Tuple[float, str]:
    """Score one single-claim reply using Hinbox's exact strict parser."""
    rew, counts = score_rollout(
        text,
        gold,
        cut_off=cut_off,
        n_tokens=n_tokens,
        false_pass_penalty=false_pass_penalty,
        false_doubt_penalty=false_doubt_penalty,
        bad_format_penalty=bad_format_penalty,
        short_bonus=short_bonus,
        short_tokens=short_tokens,
    )
    return rew, next(iter(counts))


def _prepare_multi_claim(args: argparse.Namespace) -> None:
    from src.citecheck.hard import claim_prompt, label_kinds, parse_prompt, row_key
    from src.citecheck.items import article_split
    from src.utils.corrections import sentence_key

    kinds = label_kinds(_read(args.planted))
    ex_rows = _read(args.export)
    log_by_key = {r["key"]: r for r in _read(args.log)}
    max_k = max(1, int(getattr(args, "max_claims_per_prompt", 3)))

    by_article: Dict[str, Dict[str, Any]] = {}
    seen = set()
    for ex in ex_rows:
        prompt = ex["messages"][:-1]
        entry = log_by_key.get(row_key(prompt))
        if not entry:
            continue
        aid, head, claims = parse_prompt(prompt)
        if article_split(aid) == "test":
            sys.exit(f"refusing test-split article {aid}")
        system = [m for m in prompt if m["role"] == "system"]
        gold = {str(k): v for k, v in entry["gold"].items()}
        ans = entry.get("answers", [])
        art = by_article.setdefault(aid, {"system": system, "head": head, "claims": []})
        for n, (entity, claim) in enumerate(claims, 1):
            if kinds.get((aid, sentence_key(claim)), "teachers") != "teachers":
                continue
            g = gold.get(str(n))
            if g not in ("supported", "partial", "not_supported"):
                continue
            said = [a.get(str(n)) for a in ans if str(n) in a]
            if not said:
                continue
            dedup = (aid, sentence_key(claim))
            if dedup in seen:
                continue
            seen.add(dedup)
            right = sum(_is_yes(s) == _is_yes(g) for s in said)
            bucket = (
                "4_of_4" if right == len(said) else "0_of_4" if right == 0 else "mixed"
            )
            art["claims"].append((entity, claim, g, bucket))

    rng = random.Random(args.seed)
    hard_chunks: List[Dict[str, Any]] = []
    easy_sup_chunks: List[Dict[str, Any]] = []
    easy_other_chunks: List[Dict[str, Any]] = []

    for aid in sorted(by_article):
        art = by_article[aid]
        hard = [c for c in art["claims"] if c[3] != "4_of_4"]
        easy = [c for c in art["claims"] if c[3] == "4_of_4"]
        rng.shuffle(hard)
        rng.shuffle(easy)
        ordered = []
        while hard or easy:
            if hard:
                ordered.append(hard.pop(0))
            for _ in range(max_k - 1):
                if easy:
                    ordered.append(easy.pop(0))
        for i in range(0, len(ordered), max_k):
            chunk = ordered[i : i + max_k]
            rng.shuffle(chunk)
            msgs = claim_prompt(
                art["system"], art["head"], [(e, cl) for e, cl, _, _ in chunk]
            )
            row = {
                "key": row_key(msgs),
                "article_id": aid,
                "gold": [g for _, _, g, _ in chunk],
                "buckets": [b for _, _, _, b in chunk],
                "n_claims": len(chunk),
                "messages": msgs,
            }
            if any(b != "4_of_4" for _, _, _, b in chunk):
                hard_chunks.append(row)
            elif all(_is_yes(g) for _, _, g, _ in chunk):
                easy_sup_chunks.append(row)
            else:
                easy_other_chunks.append(row)

    if getattr(args, "all_chunks", False):
        out = hard_chunks + easy_sup_chunks + easy_other_chunks
    else:
        out = list(hard_chunks)
        rng.shuffle(easy_sup_chunks)
        if args.balance_supported:
            n_neg = sum(1 for r in out for g in r["gold"] if not _is_yes(g))
            n_pos = sum(1 for r in out for g in r["gold"] if _is_yes(g))
            for r in easy_sup_chunks:
                if n_pos >= n_neg:
                    break
                out.append(r)
                n_pos += len(r["gold"])

    rng.shuffle(out)
    _write(args.out, out)
    sizes = Counter(r["n_claims"] for r in out)
    n_pos = sum(1 for r in out for g in r["gold"] if _is_yes(g))
    n_neg = sum(1 for r in out for g in r["gold"] if not _is_yes(g))
    print(
        f"wrote {len(out)} multi-claim GRPO prompts to {args.out} "
        f"(claims={n_pos + n_neg}: pos={n_pos}, neg={n_neg}; sizes={dict(sorted(sizes.items()))})"
    )


def cmd_prepare(args: argparse.Namespace) -> None:
    if getattr(args, "multi_claim", False):
        _prepare_multi_claim(args)
        return
    from src.citecheck.hard import claim_prompt, label_kinds, parse_prompt, row_key
    from src.citecheck.items import article_split
    from src.utils.corrections import sentence_key

    kinds = label_kinds(_read(args.planted))
    ex_rows = _read(args.export)
    log_by_key = {r["key"]: r for r in _read(args.log)}

    hard_or_mixed: List[Dict[str, Any]] = []
    easy_supported: List[Dict[str, Any]] = []
    easy_partial: List[Dict[str, Any]] = []
    seen = set()

    for ex in ex_rows:
        prompt = ex["messages"][:-1]
        entry = log_by_key.get(row_key(prompt))
        if not entry:
            continue
        aid, head, claims = parse_prompt(prompt)
        if article_split(aid) == "test":
            sys.exit(f"refusing test-split article {aid}")
        system = [m for m in prompt if m["role"] == "system"]
        gold = {str(k): v for k, v in entry["gold"].items()}
        ans = entry.get("answers", [])
        for n, (entity, claim) in enumerate(claims, 1):
            if kinds.get((aid, sentence_key(claim)), "teachers") != "teachers":
                continue
            g = gold.get(str(n))
            if g not in ("supported", "partial", "not_supported"):
                continue
            said = [a.get(str(n)) for a in ans if str(n) in a]
            if not said:
                continue
            dedup = (aid, sentence_key(claim))
            if dedup in seen:
                continue
            seen.add(dedup)
            right = sum(_is_yes(s) == _is_yes(g) for s in said)
            bucket = (
                "4_of_4" if right == len(said) else "0_of_4" if right == 0 else "mixed"
            )
            single_prompt = claim_prompt(system, head, [(entity, claim)])
            row = {
                "key": row_key(single_prompt),
                "article_id": aid,
                "gold": g,
                "bucket": bucket,
                "messages": single_prompt,
            }
            if bucket != "4_of_4":
                hard_or_mixed.append(row)
            elif g == "supported":
                easy_supported.append(row)
            else:
                easy_partial.append(row)

    out = list(hard_or_mixed)
    rng = random.Random(args.seed)
    rng.shuffle(easy_supported)
    rng.shuffle(easy_partial)
    extra_each = int(getattr(args, "extra_easy_per_class", 0))
    if extra_each > 0:
        out.extend(easy_partial[:extra_each])
        out.extend(easy_supported[:extra_each])
        easy_supported = easy_supported[extra_each:]
    if args.balance_supported:
        n_neg = sum(1 for r in out if not _is_yes(r["gold"]))
        n_pos = sum(1 for r in out if _is_yes(r["gold"]))
        need = max(0, n_neg - n_pos)
        out.extend(easy_supported[:need])

    rng.shuffle(out)
    _write(args.out, out)
    counts = Counter((r["gold"], r["bucket"]) for r in out)
    print(f"wrote {len(out)} GRPO prompts to {args.out}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")


def _eval_tune(
    sampler: Any,
    renderer: Any,
    tune_rows: List[Dict[str, Any]],
    effort: float,
    max_tokens: int,
    workers: int,
    false_pass_penalty: float,
    false_doubt_penalty: float,
    bad_format_penalty: float,
    short_bonus: float = 0.0,
    short_tokens: int = 700,
) -> Dict[str, float]:
    from tinker import types

    from scripts.tinker_citecheck import _parts, build_generation_prompt

    params = types.SamplingParams(
        max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences()
    )
    rewards: List[float] = []
    toks: List[int] = []
    counts: Counter = Counter()

    def _run_one(row: Dict[str, Any]) -> Tuple[Dict[str, Any], Any]:
        mi = build_generation_prompt(renderer, row["messages"], effort)
        resp = sampler.sample(prompt=mi, num_samples=1, sampling_params=params).result()
        return row, resp.sequences[0]

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_run_one, row) for row in tune_rows]
        for fut in as_completed(futs):
            row, seq = fut.result()
            msg, _ = renderer.parse_response(seq.tokens)
            _, text = _parts(msg)
            rew, tag_counts = score_rollout(
                text,
                row["gold"],
                cut_off=len(seq.tokens) >= max_tokens,
                n_tokens=len(seq.tokens),
                false_pass_penalty=false_pass_penalty,
                false_doubt_penalty=false_doubt_penalty,
                bad_format_penalty=bad_format_penalty,
                short_bonus=short_bonus,
                short_tokens=short_tokens,
            )
            rewards.append(rew)
            toks.append(len(seq.tokens))
            counts.update(tag_counts)

    mean_rew = sum(rewards) / max(1, len(rewards))
    n_neg = counts["wrong_caught"] + counts["wrong_passed"]
    n_pos = counts["good_ok"] + counts["good_doubted"]
    return {
        "tune_reward": mean_rew,
        "tune_nll": 1.0 - mean_rew,
        "tune_wrong_passed": counts["wrong_passed"] / max(1, n_neg),
        "tune_good_doubted": counts["good_doubted"] / max(1, n_pos),
        "tune_format_fail": counts["bad_format"] / max(1, len(rewards)),
        "tune_mean_tokens": sum(toks) / max(1, len(toks)),
    }


def train_grpo_loop(
    args: argparse.Namespace,
    train_rows: List[Dict[str, Any]],
    tune_rows: List[Dict[str, Any]],
    steps: int = 0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run online GRPO over ``train_rows``; returns ``(checkpoint_row, log_rows)``."""
    import tinker
    import torch
    from tinker import types
    from tinker.types.tensor_data import TensorData

    from scripts.tinker_citecheck import _parts, build_generation_prompt

    renderer, _ = _renderer(args.model, getattr(args, "renderer", ""))
    if not train_rows:
        sys.exit("no training prompts")

    service = tinker.ServiceClient()
    lora_kw: Dict[str, Any] = {"base_model": args.model, "rank": args.rank}
    if not getattr(args, "train_unembed", True):
        lora_kw["train_unembed"] = False
    client = service.create_lora_training_client(**lora_kw).result()

    group_size = int(getattr(args, "group_size", 6))
    temp = float(getattr(args, "temperature", 0.7))
    max_tokens = int(getattr(args, "rollout_max_tokens", 4096))
    workers = int(getattr(args, "workers", 8))
    loss_fn = str(getattr(args, "loss_fn", "importance_sampling"))
    lr_base = float(args.lr or 5e-5)
    fp_pen = float(getattr(args, "false_pass_penalty", -1.5))
    fd_pen = float(getattr(args, "false_doubt_penalty", -1.0))
    bf_pen = float(getattr(args, "bad_format_penalty", -2.0))
    short_bonus = float(getattr(args, "short_bonus", 0.0))
    short_tokens = int(getattr(args, "short_tokens", 700))
    save_best = bool(getattr(args, "save_best_tune", False))
    save_external = bool(getattr(args, "save_external", False))
    max_train_minutes = float(getattr(args, "max_train_minutes", 0.0))
    train_t0 = time.monotonic()
    stopped_early = False
    best_tune_reward = -1e9
    best_sampler_path = ""
    best_external_path = ""
    best_step = -1

    n = len(train_rows)
    per_epoch = max(1, -(-n // args.batch_size))
    total_steps = steps or per_epoch * args.epochs
    rng = random.Random(getattr(args, "seed", 0))
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")
    log_rows: List[Dict[str, Any]] = []
    params = types.SamplingParams(
        max_tokens=max_tokens, temperature=temp, stop=renderer.get_stop_sequences()
    )

    print(
        f"GRPO train prompts={n}, tune={len(tune_rows)}, steps={total_steps}, "
        f"batch={args.batch_size}, group={group_size}, lr={lr_base}, loss={loss_fn}, "
        f"penalties=(fp={fp_pen}, fd={fd_pen}, bf={bf_pen}), short=({short_bonus}@{short_tokens})"
    )

    step = 0
    while step < total_steps and not stopped_early:
        epoch = step // per_epoch
        order = list(range(n))
        rng.shuffle(order)
        for start in range(0, n, args.batch_size):
            if step >= total_steps:
                break
            elapsed_min = (time.monotonic() - train_t0) / 60.0
            if (
                max_train_minutes > 0.0
                and step > 0
                and elapsed_min >= max_train_minutes
            ):
                print(
                    f"stopping training cleanly at step {step}/{total_steps} "
                    f"({elapsed_min:.1f} min >= {max_train_minutes:.1f} min budget)"
                )
                stopped_early = True
                break
            t0 = time.perf_counter()
            batch_rows = [train_rows[i] for i in order[start : start + args.batch_size]]
            sampler = client.save_weights_and_get_sampling_client().result()

            datums: List[types.Datum] = []
            all_rewards: List[float] = []
            all_toks: List[int] = []
            tags: Counter = Counter()
            active_prompts = 0

            def _sample_prompt(
                row: Dict[str, Any],
                _sampler: Any = sampler,
            ) -> Tuple[Dict[str, Any], Any, Any]:
                mi = build_generation_prompt(renderer, row["messages"], args.effort)
                resp = _sampler.sample(
                    prompt=mi, num_samples=group_size, sampling_params=params
                ).result()
                return row, mi, resp

            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_sample_prompt, row) for row in batch_rows]
                for fut in as_completed(futs):
                    row, mi, resp = fut.result()
                    rewards_g: List[float] = []
                    seqs_g = []
                    for seq in resp.sequences:
                        if (
                            not seq.tokens
                            or seq.logprobs is None
                            or len(seq.tokens) < 2
                        ):
                            continue
                        msg, _ = renderer.parse_response(seq.tokens)
                        _, text = _parts(msg)
                        rew, tag_counts = score_rollout(
                            text,
                            row["gold"],
                            cut_off=len(seq.tokens) >= max_tokens,
                            n_tokens=len(seq.tokens),
                            false_pass_penalty=fp_pen,
                            false_doubt_penalty=fd_pen,
                            bad_format_penalty=bf_pen,
                            short_bonus=short_bonus,
                            short_tokens=short_tokens,
                        )
                        rewards_g.append(rew)
                        seqs_g.append(seq)
                        all_rewards.append(rew)
                        all_toks.append(len(seq.tokens))
                        tags.update(tag_counts)

                    if not rewards_g:
                        continue
                    mean_r = sum(rewards_g) / len(rewards_g)
                    advs = [r - mean_r for r in rewards_g]
                    if all(abs(a) < 1e-8 for a in advs):
                        continue
                    active_prompts += 1
                    ob_len = mi.length - 1
                    for seq, adv in zip(seqs_g, advs, strict=True):
                        toks = list(seq.tokens)
                        lps = list(seq.logprobs)
                        inp = mi.append(types.EncodedTextChunk(tokens=toks[:-1]))
                        if inp.length > args.max_length:
                            continue
                        tt = [0] * ob_len + toks
                        plp = [0.0] * ob_len + lps
                        padv = [0.0] * ob_len + [adv] * (inp.length - ob_len)
                        datums.append(
                            types.Datum(
                                model_input=inp,
                                loss_fn_inputs={
                                    "target_tokens": TensorData.from_torch(
                                        torch.tensor(tt)
                                    ),
                                    "logprobs": TensorData.from_torch(
                                        torch.tensor(plp)
                                    ),
                                    "advantages": TensorData.from_torch(
                                        torch.tensor(padv)
                                    ),
                                },
                            )
                        )

            lr = lr_base * max(0.0, 1.0 - step / total_steps)
            if datums:
                fb = client.forward_backward(datums, loss_fn=loss_fn)
                opt = client.optim_step(
                    types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
                )
                fb.result()
                opt.result()

            mean_rew = sum(all_rewards) / max(1, len(all_rewards))
            n_neg = tags["wrong_caught"] + tags["wrong_passed"]
            n_pos = tags["good_ok"] + tags["good_doubted"]
            rec: Dict[str, Any] = {
                "step": step,
                "epoch": epoch,
                "lr": lr,
                "mean_reward": mean_rew,
                "train_nll": 1.0 - mean_rew,
                "active_prompts": active_prompts,
                "datums": len(datums),
                "wrong_passed_rate": tags["wrong_passed"] / max(1, n_neg),
                "good_doubted_rate": tags["good_doubted"] / max(1, n_pos),
                "format_fail_rate": tags["bad_format"] / max(1, len(all_rewards)),
                "mean_tokens": sum(all_toks) / max(1, len(all_toks)),
                "seconds": round(time.perf_counter() - t0, 1),
            }
            if tune_rows and (step % args.eval_every == 0 or step == total_steps - 1):
                eval_sc = client.save_weights_and_get_sampling_client().result()
                tune_m = _eval_tune(
                    eval_sc,
                    renderer,
                    tune_rows,
                    args.effort,
                    max_tokens,
                    workers,
                    fp_pen,
                    fd_pen,
                    bf_pen,
                    short_bonus,
                    short_tokens,
                )
                rec.update(tune_m)
                if (
                    save_best
                    and step > 0
                    and tune_m["tune_format_fail"] <= 0.05
                    and tune_m["tune_reward"] > best_tune_reward + 0.02
                ):
                    best_tune_reward = tune_m["tune_reward"]
                    best_step = step
                    saved_best = client.save_weights_for_sampler(
                        f"{args.name}-best-s{step}"
                    ).result()
                    best_sampler_path = saved_best.path
                    rec["saved_best"] = best_sampler_path
                    if save_external:
                        best_external_path = (
                            client.save_weights_external(
                                f"{args.name}-best-s{step}-ext"
                            )
                            .result()
                            .path
                        )
                        rec["saved_best_external"] = best_external_path
            print(json.dumps(rec))
            _append(log_path, rec)
            log_rows.append(rec)
            step += 1

    if stopped_early and tune_rows and log_rows and "tune_reward" not in log_rows[-1]:
        eval_sc = client.save_weights_and_get_sampling_client().result()
        tune_m = _eval_tune(
            eval_sc,
            renderer,
            tune_rows,
            args.effort,
            max_tokens,
            workers,
            fp_pen,
            fd_pen,
            bf_pen,
            short_bonus,
            short_tokens,
        )
        log_rows[-1].update(tune_m)
        if (
            save_best
            and tune_m["tune_format_fail"] <= 0.05
            and tune_m["tune_reward"] > best_tune_reward + 0.02
        ):
            best_tune_reward = tune_m["tune_reward"]
            best_step = int(log_rows[-1]["step"])
            saved_best = client.save_weights_for_sampler(
                f"{args.name}-best-s{best_step}"
            ).result()
            best_sampler_path = saved_best.path
            log_rows[-1]["saved_best"] = best_sampler_path
            if save_external:
                best_external_path = (
                    client.save_weights_external(f"{args.name}-best-s{best_step}-ext")
                    .result()
                    .path
                )
                log_rows[-1]["saved_best_external"] = best_external_path
        print(json.dumps({"step": log_rows[-1]["step"], "final_eval": True, **tune_m}))
        _append(log_path, {"step": log_rows[-1]["step"], "final_eval": True, **tune_m})

    state_path = (
        client.save_state(args.name).result().path
        if getattr(args, "save_state", False)
        else None
    )
    final_sampler = client.save_weights_for_sampler(args.name).result()
    final_external_path = (
        client.save_weights_external(f"{args.name}-ext").result().path
        if save_external
        else None
    )
    chosen_sampler = best_sampler_path or final_sampler.path
    ckpt = {
        "name": args.name,
        "state": state_path,
        "sampler": chosen_sampler,
        "final_sampler": final_sampler.path,
        "best_sampler": best_sampler_path or None,
        "external": best_external_path or final_external_path,
        "final_external": final_external_path,
        "best_external": best_external_path or None,
        "best_step": best_step if best_step >= 0 else None,
        "stopped_early": stopped_early,
        "train_minutes": round((time.monotonic() - train_t0) / 60.0, 1),
        "model": args.model,
        "method": "grpo",
        "loss_fn": loss_fn,
        "group_size": group_size,
        "false_pass_penalty": fp_pen,
        "false_doubt_penalty": fd_pen,
        "short_bonus": short_bonus,
        "lr": lr_base,
        "epochs": args.epochs,
        "effort": args.effort,
    }
    _append(os.path.join(args.out, "checkpoints.jsonl"), ckpt)
    print(json.dumps(ckpt))
    return ckpt, log_rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["prepare", "train"])
    p.add_argument("--model", default=FREE_MODEL)
    p.add_argument(
        "--renderer", default="", help="override tinker_cookbook renderer name"
    )
    p.add_argument(
        "--no-train-unembed",
        dest="train_unembed",
        action="store_false",
        help="leave lm_head/unembed_tokens frozen (clean PEFT LoRA export for Qwen)",
    )
    p.add_argument("--export")
    p.add_argument("--log")
    p.add_argument("--planted")
    p.add_argument("--balance-supported", action="store_true")
    p.add_argument("--extra-easy-per-class", type=int, default=0)
    p.add_argument("--multi-claim", action="store_true")
    p.add_argument("--max-claims-per-prompt", type=int, default=3)
    p.add_argument("--all-chunks", action="store_true")
    p.add_argument("--data")
    p.add_argument("--tune")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="citecheck-grpo-v1")
    p.add_argument("--effort", type=float, default=0.0)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--rollout-max-tokens", type=int, default=4096)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--loss-fn", default="importance_sampling")
    p.add_argument("--false-pass-penalty", type=float, default=-1.5)
    p.add_argument("--false-doubt-penalty", type=float, default=-1.0)
    p.add_argument("--bad-format-penalty", type=float, default=-2.0)
    p.add_argument("--short-bonus", type=float, default=0.0)
    p.add_argument("--short-tokens", type=int, default=700)
    p.add_argument("--save-best-tune", action="store_true")
    p.add_argument(
        "--save-external",
        action="store_true",
        help="also save downloadable external_weights LoRA checkpoints (for local GGUF export)",
    )
    p.add_argument(
        "--max-train-minutes",
        type=float,
        default=0.0,
        help="stop GRPO cleanly after N minutes so downstream eval/ZenML steps always run",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.step == "train" and not os.getenv("TINKER_API_KEY"):
        sys.exit("set TINKER_API_KEY first")

    if args.step == "prepare":
        cmd_prepare(args)
    else:
        train_grpo_loop(args, _read(args.data), _read(args.tune) if args.tune else [])


if __name__ == "__main__":
    main()
