# /// script
# requires-python = ">=3.12"
# dependencies = ["tinker>=0.40.1", "tinker-cookbook>=0.7.1", "torch>=2.0"]
# ///
"""Direct Preference Optimization (DPO) for Hinbox's citation checker on Tinker.

Runs on the free Inkling 2 Mini PEFT tier
(``thinkingmachines/Inkling-2-Mini:peft:65536:free``).

Steps:
- ``prepare``: extract clean single-claim teacher prompts from ``export_v3``
  where ``distill_v3`` was not 4/4 unanimous (mixed or 0/4), refusing any test
  article.
- ``collect``: sample ``--samples`` raw rollouts per prompt at ``--effort``
  (default 0.0) so chosen and rejected come from the same on-policy distribution
  with identical formatting. Resumable.
- ``pair``: build format-matched, length-matched ``(chosen, rejected)`` pairs
  from collected rollouts (readable replies only, matched on yes/no verdict).
- ``train``: run DPO with ``forward_backward_custom`` and ``compute_dpo_loss``,
  rendering at ``--effort`` with ``reduction="none"`` (avoiding the cookbook
  ``DPODatasetBuilderFromComparisons`` default of ``effort=0.9``) and
  precomputing reference logprobs once via ``create_sampling_client(base_model)``.

All outputs hold article text: keep ``--out`` under ``data/``.
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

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


def _resolve(x: Any) -> Any:
    return x.result() if hasattr(x, "result") else x


def _renderer(model: str, renderer_name: str = "") -> Tuple[Any, Any]:
    from scripts.tinker_citecheck import _renderer as _tc_renderer

    return _tc_renderer(model, renderer_name)


def _is_yes(level: Optional[str]) -> bool:
    return level == "supported"


def _assistant_parts(thinking: str, text: str) -> List[Dict[str, str]]:
    parts: List[Dict[str, str]] = []
    if thinking:
        parts.append({"type": "thinking", "thinking": thinking})
    parts.append({"type": "text", "text": text})
    return parts


def _reply_format(text: str) -> str:
    from scripts.tinker_citecheck import _json_items

    return "json" if _json_items(text) is not None else "plain"


def cmd_prepare(args: argparse.Namespace) -> None:
    from src.citecheck.hard import claim_prompt, label_kinds, parse_prompt, row_key
    from src.citecheck.items import article_split
    from src.utils.corrections import sentence_key

    planted = _read(args.planted)
    kinds = label_kinds(planted)
    ex_rows = _read(args.export)
    log_by_key = {r["key"]: r for r in _read(args.log)}

    out: List[Dict[str, Any]] = []
    seen = set()
    counts: Counter = Counter()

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
            kind = kinds.get((aid, sentence_key(claim)), "teachers")
            if args.teachers_only and kind != "teachers":
                continue
            g = gold.get(str(n))
            if g not in ("supported", "partial", "not_supported"):
                continue
            said = [a.get(str(n)) for a in ans if str(n) in a]
            if not said:
                continue
            right = sum(_is_yes(s) == _is_yes(g) for s in said)
            if right == len(said):
                continue  # 4/4 unanimous right: skip
            bucket = "0_of_4" if right == 0 else "mixed"
            dedup = (aid, sentence_key(claim))
            if dedup in seen:
                continue
            seen.add(dedup)
            single_prompt = claim_prompt(system, head, [(entity, claim)])
            out.append(
                {
                    "key": row_key(single_prompt),
                    "article_id": aid,
                    "gold": g,
                    "kind": kind,
                    "bucket": bucket,
                    "messages": single_prompt,
                }
            )
            counts[(kind, g, bucket)] += 1

    _write(args.out, out)
    print(f"wrote {len(out)} single-claim prompts to {args.out}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")


def cmd_collect(args: argparse.Namespace) -> None:
    import tinker

    from scripts.tinker_citecheck import (
        _parts,
        build_generation_prompt,
        reply_levels,
    )

    renderer, _ = _renderer(args.model, getattr(args, "renderer", ""))
    service = tinker.ServiceClient()
    if args.checkpoint in (None, "", "base"):
        sampler = _resolve(service.create_sampling_client(base_model=args.model))
    else:
        sampler = _resolve(service.create_sampling_client(model_path=args.checkpoint))

    done = {r["key"] for r in _read(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in _read(args.prompts) if r["key"] not in done]
    print(
        f"collecting rollouts for {len(todo)} prompts ({len(done)} already in {args.out})"
    )

    pending: List[Tuple[Dict[str, Any], Any, float]] = []
    queue = list(todo)
    finished = 0
    have_pair = 0

    while queue or pending:
        while queue and len(pending) < args.workers:
            row = queue.pop(0)
            temp = (
                args.hard_temperature
                if row.get("bucket") == "0_of_4"
                else args.temperature
            )
            n_samples = (
                args.hard_samples if row.get("bucket") == "0_of_4" else args.samples
            )
            params = tinker.SamplingParams(
                max_tokens=args.max_tokens,
                temperature=temp,
                stop=renderer.get_stop_sequences(),
            )
            model_input = build_generation_prompt(
                renderer, row["messages"], args.effort
            )
            fut = sampler.sample(
                prompt=model_input, num_samples=n_samples, sampling_params=params
            )
            pending.append((row, fut, time.perf_counter()))

        row, fut, t0 = pending.pop(0)
        resp = _resolve(fut)
        gold = row["gold"]
        rollouts = []
        n_right = n_wrong = n_unreadable = 0
        for i, seq in enumerate(resp.sequences):
            msg, _ = renderer.parse_response(seq.tokens)
            thinking, text = _parts(msg)
            levels = reply_levels(text)
            got = levels.get(1) if len(levels) == 1 else None
            readable = got in ("supported", "partial", "not_supported")
            correct = bool(readable and (_is_yes(got) == _is_yes(gold)))
            if not readable:
                n_unreadable += 1
            elif correct:
                n_right += 1
            else:
                n_wrong += 1
            rollouts.append(
                {
                    "sample": i,
                    "level": got,
                    "readable": readable,
                    "correct": correct,
                    "format": _reply_format(text) if readable else "unreadable",
                    "output_tokens": len(seq.tokens),
                    "thinking": thinking,
                    "text": text,
                }
            )
        has_both = n_right > 0 and n_wrong > 0
        have_pair += int(has_both)
        finished += 1
        _append(
            args.out,
            {
                "key": row["key"],
                "article_id": row["article_id"],
                "gold": gold,
                "kind": row.get("kind", "teachers"),
                "bucket": row.get("bucket", ""),
                "messages": row["messages"],
                "seconds": round(time.perf_counter() - t0, 1),
                "rollouts": rollouts,
            },
        )
        if finished % 10 == 0 or finished == len(todo):
            print(
                f"{finished}/{len(todo)}: pairs_so_far={have_pair} "
                f"(last gold={gold} right={n_right} wrong={n_wrong} bad={n_unreadable})"
            )


def _pick_pairs(
    rollouts: List[Dict[str, Any]], max_pairs: int
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Pick up to ``max_pairs`` disjoint (chosen, rejected) readable pairs,
    preferring same output format and closest output token length."""
    rights = [r for r in rollouts if r["readable"] and r["correct"]]
    wrongs = [r for r in rollouts if r["readable"] and not r["correct"]]
    if not rights or not wrongs:
        return []
    candidates = []
    for r in rights:
        for w in wrongs:
            same_fmt = 0 if r["format"] == w["format"] else 1
            len_gap = abs(r["output_tokens"] - w["output_tokens"])
            candidates.append((same_fmt, len_gap, r["sample"], w["sample"], r, w))
    candidates.sort(key=lambda x: x[:4])
    used_r, used_w, picked = set(), set(), []
    for _, _, rs, ws, r, w in candidates:
        if rs in used_r or ws in used_w:
            continue
        used_r.add(rs)
        used_w.add(ws)
        picked.append((r, w))
        if len(picked) >= max_pairs:
            break
    return picked


def cmd_pair(args: argparse.Namespace) -> None:
    rows = _read(args.rollouts)
    pairs: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    same_fmt = 0
    c_toks, r_toks = [], []

    for row in rows:
        picked = _pick_pairs(row["rollouts"], args.max_pairs_per_prompt)
        for chosen, rejected in picked:
            pairs.append(
                {
                    "key": row["key"],
                    "article_id": row["article_id"],
                    "gold": row["gold"],
                    "bucket": row.get("bucket", ""),
                    "messages": row["messages"],
                    "chosen": {
                        "role": "assistant",
                        "content": _assistant_parts(chosen["thinking"], chosen["text"]),
                    },
                    "rejected": {
                        "role": "assistant",
                        "content": _assistant_parts(
                            rejected["thinking"], rejected["text"]
                        ),
                    },
                    "chosen_tokens": chosen["output_tokens"],
                    "rejected_tokens": rejected["output_tokens"],
                    "same_format": chosen["format"] == rejected["format"],
                }
            )
            counts[row["gold"]] += 1
            same_fmt += int(chosen["format"] == rejected["format"])
            c_toks.append(chosen["output_tokens"])
            r_toks.append(rejected["output_tokens"])

    if args.balance:
        rng = random.Random(args.seed)
        pos = [p for p in pairs if p["gold"] == "supported"]
        neg = [p for p in pairs if p["gold"] != "supported"]
        n = min(len(pos), len(neg))
        rng.shuffle(pos)
        rng.shuffle(neg)
        pairs = pos[:n] + neg[:n]
        rng.shuffle(pairs)

    _write(args.out, pairs)
    n_p = len(pairs)
    mean_c = sum(c_toks) / len(c_toks) if c_toks else 0.0
    mean_r = sum(r_toks) / len(r_toks) if r_toks else 0.0
    print(f"wrote {n_p} pairs from {len(rows)} prompts to {args.out}")
    print(f"  by gold: {dict(counts)}")
    print(
        f"  same_format: {same_fmt}/{len(c_toks)} | mean tokens chosen={mean_c:.0f} rejected={mean_r:.0f}"
    )


def _build_pair_datums(
    pairs: List[Dict[str, Any]], renderer: Any, effort: float, max_length: int
) -> List[Tuple[Any, Any]]:
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    from scripts.tinker_citecheck import build_supervised_examples

    out = []
    skipped = 0
    for p in pairs:
        c_msgs = p["messages"] + [p["chosen"]]
        r_msgs = p["messages"] + [p["rejected"]]
        c_mi, c_w = build_supervised_examples(
            renderer, c_msgs, TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort
        )[0]
        r_mi, r_w = build_supervised_examples(
            renderer, r_msgs, TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort
        )[0]
        if c_mi.length > max_length or r_mi.length > max_length:
            skipped += 1
            continue
        # DPO sums sequence logprobs; reduction="none" avoids length bias.
        c_d = datum_from_model_input_weights(c_mi, c_w, max_length, reduction="none")
        r_d = datum_from_model_input_weights(r_mi, r_w, max_length, reduction="none")
        out.append((c_d, r_d))
    if skipped:
        print(f"skipped {skipped} pairs over max_length={max_length}")
    return out


def _full_seq(datum: Any) -> Any:
    target = datum.loss_fn_inputs["target_tokens"].data
    return (
        datum.model_input.append_int(int(target[-1])) if target else datum.model_input
    )


async def _compute_ref_logprobs(
    ref_client: Any,
    pair_datums: List[Tuple[Any, Any]],
    concurrency: int = 16,
    length_norm: bool = False,
) -> List[Tuple[Any, Any]]:
    import torch

    sem = asyncio.Semaphore(concurrency)

    async def one(datum: Any) -> Any:
        seq = _full_seq(datum)
        async with sem:
            lps = await ref_client.compute_logprobs(seq).coroutine()
        w = torch.tensor(datum.loss_fn_inputs["weights"].data, dtype=torch.float32)
        lp = torch.tensor(lps[1:], dtype=torch.float32)
        score = torch.dot(lp, w)
        return score / w.sum().clamp_min(1.0) if length_norm else score

    tasks = []
    for c_d, r_d in pair_datums:
        tasks.append((one(c_d), one(r_d)))
    flat = await asyncio.gather(*[t for pair in tasks for t in pair])
    return [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]


def _eval_dpo(
    client: Any,
    pair_datums: List[Tuple[Any, Any]],
    ref_sums: List[Tuple[Any, Any]],
    dpo_beta: float,
    length_norm: bool = False,
    chunk_pairs: int = 16,
) -> Dict[str, float]:
    import torch
    from tinker_cookbook.preference.train_dpo import compute_dpo_loss

    lps = []
    for start in range(0, len(pair_datums), chunk_pairs):
        sub = pair_datums[start : start + chunk_pairs]
        flat = [d for pair in sub for d in pair]
        ev = client.forward(flat, loss_fn="cross_entropy").result()
        lps.extend(x["logprobs"] for x in ev.loss_fn_outputs)
    c_lps, r_lps, c_refs, r_refs = [], [], [], []
    for i, (c_d, r_d) in enumerate(pair_datums):
        c_lp = lps[2 * i].to_torch().float()
        r_lp = lps[2 * i + 1].to_torch().float()
        c_w = c_d.loss_fn_inputs["weights"].to_torch().float()
        r_w = r_d.loss_fn_inputs["weights"].to_torch().float()
        c_s = torch.dot(c_lp, c_w)
        r_s = torch.dot(r_lp, r_w)
        if length_norm:
            c_s = c_s / c_w.sum().clamp_min(1.0)
            r_s = r_s / r_w.sum().clamp_min(1.0)
        c_lps.append(c_s)
        r_lps.append(r_s)
        c_refs.append(ref_sums[i][0])
        r_refs.append(ref_sums[i][1])
    _, metrics = compute_dpo_loss(c_lps, r_lps, c_refs, r_refs, dpo_beta)
    return {f"tune_{k}": v for k, v in metrics.items()}


def _make_dpo_loss(
    batch_pairs: List[Tuple[Any, Any]],
    batch_refs: List[Tuple[Any, Any]],
    beta: float,
    length_norm: bool = False,
    sft_alpha: float = 0.0,
):
    import torch
    from tinker_cookbook.preference.train_dpo import compute_dpo_loss

    def loss_fn(
        data: List[Any], logprobs_list: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        c_lps, r_lps, c_refs, r_refs, c_nlls = [], [], [], [], []
        for j, (c_d, r_d) in enumerate(batch_pairs):
            c_w = c_d.loss_fn_inputs["weights"].to_torch().float()
            r_w = r_d.loss_fn_inputs["weights"].to_torch().float()
            c_sum = torch.dot(logprobs_list[2 * j].float(), c_w)
            r_sum = torch.dot(logprobs_list[2 * j + 1].float(), r_w)
            c_mean = c_sum / c_w.sum().clamp_min(1.0)
            r_mean = r_sum / r_w.sum().clamp_min(1.0)
            c_lps.append(c_mean if length_norm else c_sum)
            r_lps.append(r_mean if length_norm else r_sum)
            c_nlls.append(-c_mean)
            c_refs.append(batch_refs[j][0])
            r_refs.append(batch_refs[j][1])
        dpo_loss, metrics = compute_dpo_loss(c_lps, r_lps, c_refs, r_refs, beta)
        if sft_alpha > 0.0:
            sft_nll = torch.stack(c_nlls).mean()
            total = dpo_loss + sft_alpha * sft_nll
            metrics["sft_nll"] = float(sft_nll.item())
            metrics["total_loss"] = float(total.item())
            return total, metrics
        return dpo_loss, metrics

    return loss_fn


def train_dpo_loop(
    args: argparse.Namespace,
    train_rows: List[Dict[str, Any]],
    tune_rows: List[Dict[str, Any]],
    steps: int = 0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run DPO training on ``train_rows`` (evaluating on ``tune_rows``);
    returns ``(checkpoint_row, log_rows)``."""
    import tinker

    renderer, _ = _renderer(args.model, getattr(args, "renderer", ""))
    train_pairs = _build_pair_datums(train_rows, renderer, args.effort, args.max_length)
    tune_pairs = (
        _build_pair_datums(tune_rows, renderer, args.effort, args.max_length)
        if tune_rows
        else []
    )
    print(f"DPO train pairs: {len(train_pairs)}, tune pairs: {len(tune_pairs)}")
    if not train_pairs:
        sys.exit("no training pairs")

    service = tinker.ServiceClient()
    init_state = getattr(args, "init_state", "")
    init_sampler = getattr(args, "init_sampler", "")
    if init_state:
        client = service.create_training_client_from_state(init_state).result()
        ref_client = service.create_sampling_client(
            model_path=init_sampler or init_state
        ).result()
    else:
        lora_kw: Dict[str, Any] = {"base_model": args.model, "rank": args.rank}
        if not getattr(args, "train_unembed", True):
            lora_kw["train_unembed"] = False
        client = service.create_lora_training_client(**lora_kw).result()
        ref_client = _resolve(service.create_sampling_client(base_model=args.model))

    t0 = time.perf_counter()
    length_norm = bool(getattr(args, "length_norm", False))
    sft_alpha = float(getattr(args, "sft_alpha", 0.0))
    print(
        f"precomputing reference logprobs (length_norm={length_norm}, sft_alpha={sft_alpha})..."
    )
    workers = getattr(args, "workers", 8)
    train_refs = asyncio.run(
        _compute_ref_logprobs(ref_client, train_pairs, workers, length_norm)
    )
    tune_refs = (
        asyncio.run(_compute_ref_logprobs(ref_client, tune_pairs, workers, length_norm))
        if tune_pairs
        else []
    )
    print(f"reference logprobs ready in {time.perf_counter() - t0:.1f}s")

    n = len(train_pairs)
    per_epoch = max(1, -(-n // args.batch_size))
    total_steps = steps or per_epoch * args.epochs
    rng = random.Random(getattr(args, "seed", 0))
    step = 0
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")
    log_rows: List[Dict[str, Any]] = []
    lr_base = args.lr or 1e-5

    while step < total_steps:
        epoch = step // per_epoch
        order = list(range(n))
        rng.shuffle(order)
        for start in range(0, n, args.batch_size):
            if step >= total_steps:
                break
            batch_idx = order[start : start + args.batch_size]
            batch_pairs = [train_pairs[i] for i in batch_idx]
            batch_refs = [train_refs[i] for i in batch_idx]
            flat = [d for pair in batch_pairs for d in pair]
            loss_fn = _make_dpo_loss(
                batch_pairs, batch_refs, args.beta, length_norm, sft_alpha
            )

            lr = lr_base * max(0.0, 1.0 - step / total_steps)
            fb = client.forward_backward_custom(flat, loss_fn).result()
            client.optim_step(
                tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
            ).result()

            rec: Dict[str, Any] = {
                "step": step,
                "epoch": epoch,
                "lr": lr,
                "num_pairs": len(batch_pairs),
                **{
                    k: v
                    for k, v in fb.metrics.items()
                    if k
                    in (
                        "dpo_loss",
                        "sft_nll",
                        "total_loss",
                        "accuracy",
                        "margin",
                        "chosen_reward",
                        "rejected_reward",
                    )
                },
            }
            if tune_pairs and (step % args.eval_every == 0 or step == total_steps - 1):
                rec.update(
                    _eval_dpo(client, tune_pairs, tune_refs, args.beta, length_norm)
                )
            print(json.dumps(rec))
            _append(log_path, rec)
            log_rows.append(rec)
            step += 1

    state = client.save_state(args.name).result()
    sampler = client.save_weights_for_sampler(args.name).result()
    ckpt = {
        "name": args.name,
        "state": state.path,
        "sampler": sampler.path,
        "model": args.model,
        "method": "dpo",
        "beta": args.beta,
        "length_norm": length_norm,
        "sft_alpha": sft_alpha,
        "lr": lr_base,
        "epochs": args.epochs,
        "effort": args.effort,
    }
    _append(os.path.join(args.out, "checkpoints.jsonl"), ckpt)
    print(json.dumps(ckpt))
    return ckpt, log_rows


def cmd_train(args: argparse.Namespace) -> None:
    train_dpo_loop(args, _read(args.data), _read(args.tune) if args.tune else [])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["prepare", "collect", "pair", "train"])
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
    p.add_argument("--teachers-only", action="store_true", default=True)
    p.add_argument("--prompts")
    p.add_argument("--rollouts")
    p.add_argument("--data")
    p.add_argument("--tune")
    p.add_argument("--checkpoint", default="base")
    p.add_argument("--init-state", default="")
    p.add_argument("--init-sampler", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="citecheck-dpo-v1")
    p.add_argument("--effort", type=float, default=0.0)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--hard-samples", type=int, default=12)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--hard-temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-pairs-per-prompt", type=int, default=1)
    p.add_argument("--balance", action="store_true")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--length-norm", action="store_true")
    p.add_argument("--sft-alpha", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.step in ("collect", "train") and not os.getenv("TINKER_API_KEY"):
        sys.exit("set TINKER_API_KEY first")

    {
        "prepare": cmd_prepare,
        "collect": cmd_collect,
        "pair": cmd_pair,
        "train": cmd_train,
    }[args.step](args)


if __name__ == "__main__":
    main()
