"""Local-only smoke checks that CI skips or only mocks.

Exercises:
- Local sentence-transformers embeddings in offline privacy mode (auto + CPU)
- PyArrow Parquet entity round-trip on the synthetic demo corpus
- Starlette web reader routes and full static site export
- OpenTelemetry JSONL + local OTLP/HTTP trace export

Run via `just smoke-local` (or `--only embeddings parquet frontend tracing`).
"""

import argparse
import asyncio
import os
import sys
import tempfile
import threading
import warnings
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_EMBEDDING_DIM = 384
FRONTEND_ROUTES = (
    "/",
    "/people",
    "/organizations",
    "/locations",
    "/events",
    "/sources",
    "/search",
)


@contextmanager
def _temp_env(updates: Dict[str, Optional[str]]) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def check_embeddings() -> str:
    """Verify local embeddings run offline on auto and CPU without FutureWarnings."""
    from src.utils.embeddings.base import EmbeddingConfig
    from src.utils.embeddings.local import LocalEmbeddingProvider
    from src.utils.embeddings.similarity import (
        compute_similarity,
        enable_local_privacy_mode,
    )

    sample = "Detainee transferred to Guantanamo Bay in 2006."
    with _temp_env({"HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE")}):
        enable_local_privacy_mode()
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise AssertionError(
                "enable_local_privacy_mode() did not set HF_HUB_OFFLINE=1"
            )

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            auto_provider = LocalEmbeddingProvider(
                EmbeddingConfig(
                    mode="local", model_name=DEFAULT_EMBEDDING_MODEL, device="auto"
                )
            )
            cpu_provider = LocalEmbeddingProvider(
                EmbeddingConfig(
                    mode="local", model_name=DEFAULT_EMBEDDING_MODEL, device="cpu"
                )
            )
            auto_vec = asyncio.run(auto_provider.embed_single(sample))
            cpu_vec = asyncio.run(cpu_provider.embed_single(sample))
            batch = asyncio.run(auto_provider.embed_batch([sample, "Second sentence."]))
            info = auto_provider.get_model_info()

    dim = info["embedding_dimension"]
    device = info["device"]
    if dim != EXPECTED_EMBEDDING_DIM or len(auto_vec) != EXPECTED_EMBEDDING_DIM:
        raise AssertionError(
            f"Expected {EXPECTED_EMBEDDING_DIM}-dim embedding, got dim={dim}, len={len(auto_vec)}"
        )
    if (
        batch.dimension != EXPECTED_EMBEDDING_DIM
        or len(batch.embeddings) != 2
        or any(len(v) != EXPECTED_EMBEDDING_DIM for v in batch.embeddings)
    ):
        raise AssertionError("Batch embedding returned unexpected shape")
    sim = compute_similarity(auto_vec, cpu_vec)
    if sim < 0.999:
        raise AssertionError(f"auto vs cpu cosine similarity too low: {sim:.6f}")
    return f"dim={dim}, device={device}, auto_vs_cpu_cos={sim:.6f}"


def check_parquet() -> str:
    """Verify synthetic demo corpus builds and round-trips cleanly through PyArrow."""
    from scripts.demo_reader_data import build as build_demo
    from src.utils.file_ops import load_existing_entities, write_entities_table

    with tempfile.TemporaryDirectory(prefix="hinbox-smoke-parquet-") as tmp:
        src_dir = os.path.join(tmp, "src")
        dst_dir = os.path.join(tmp, "dst")
        os.makedirs(src_dir, exist_ok=True)
        os.makedirs(dst_dir, exist_ok=True)
        build_demo(src_dir)

        loaded = load_existing_entities(src_dir)
        counts: Dict[str, int] = {}
        for table, records in loaded.items():
            counts[table] = len(records)
            write_entities_table(table, list(records.values()), dst_dir)

        reloaded = load_existing_entities(dst_dir)
        reloaded_counts = {table: len(records) for table, records in reloaded.items()}
        if counts != reloaded_counts or sum(counts.values()) == 0:
            raise AssertionError(
                f"Parquet round-trip mismatch: {counts} vs {reloaded_counts}"
            )
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    return summary


def check_frontend() -> str:
    """Verify Starlette reader routes return 200 and static site export succeeds."""
    from starlette.testclient import TestClient

    from scripts.demo_reader_data import build as build_demo
    from src.frontend.app import app
    from src.frontend.export import export_site

    with tempfile.TemporaryDirectory(prefix="hinbox-smoke-frontend-") as tmp:
        data_dir = os.path.join(tmp, "demo")
        site_dir = os.path.join(tmp, "site")
        os.makedirs(data_dir, exist_ok=True)
        build_demo(data_dir)

        env = {
            "HINBOX_OUTPUT_DIR": data_dir,
            "HINBOX_ARTICLES_PATH": os.path.join(data_dir, "articles.parquet"),
            "HINBOX_CORRECTIONS_PATH": os.path.join(data_dir, "corrections.jsonl"),
        }
        with _temp_env(env):
            client = TestClient(app)
            for route in FRONTEND_ROUTES:
                response = client.get(route)
                if response.status_code != 200:
                    raise AssertionError(f"GET {route} returned {response.status_code}")
            counts = export_site(site_dir)

        index_html = Path(site_dir) / "index.html"
        search_js = Path(site_dir) / "static" / "search-index.js"
        if not index_html.is_file() or not search_js.is_file():
            raise AssertionError("Static export missing index.html or search-index.js")
        if counts["pages"] < len(FRONTEND_ROUTES) or counts["broken_links"] != 0:
            raise AssertionError(f"Unexpected export counts: {counts}")
    return f"routes={len(FRONTEND_ROUTES)} OK, exported_pages={counts['pages']}, broken_links=0"


def check_tracing() -> str:
    """Verify OpenTelemetry writes JSONL spans and delivers OTLP/HTTP locally."""
    from src.utils.tracing import configure_tracing, shutdown_tracing, tracer

    received: List[int] = []

    class _Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            received.append(len(body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Collector)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with tempfile.TemporaryDirectory(prefix="hinbox-smoke-tracing-") as tmp:
            endpoint = f"http://127.0.0.1:{port}/v1/traces"
            env = {
                "HINBOX_TRACING": "on",
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": endpoint,
            }
            with _temp_env(env):
                trace_path = configure_tracing(
                    tmp, local=True, run_name="smoke", domain="demo"
                )
                if not trace_path:
                    raise AssertionError("configure_tracing() returned None")
                with tracer().start_as_current_span("smoke.local_check") as span:
                    span.set_attribute("smoke.ok", True)
                shutdown_tracing()

            jsonl = Path(trace_path)
            if not jsonl.is_file() or "smoke.local_check" not in jsonl.read_text(
                encoding="utf-8"
            ):
                raise AssertionError(f"Span missing from JSONL trace {trace_path}")
    finally:
        server.shutdown()
        server.server_close()

    total_bytes = sum(received)
    if total_bytes <= 0:
        raise AssertionError("Local OTLP/HTTP receiver received 0 bytes")
    return f"jsonl=OK, otlp_http={total_bytes} bytes"


CHECKS: Dict[str, Callable[[], str]] = {
    "embeddings": check_embeddings,
    "parquet": check_parquet,
    "frontend": check_frontend,
    "tracing": check_tracing,
}


def run_checks(selected: List[str]) -> Tuple[int, List[Tuple[str, bool, str]]]:
    results: List[Tuple[str, bool, str]] = []
    failures = 0
    for name in selected:
        try:
            detail = CHECKS[name]()
            results.append((name, True, detail))
        except Exception as exc:
            failures += 1
            results.append((name, False, f"{type(exc).__name__}: {exc}"))
    return failures, results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(CHECKS.keys()),
        default=list(CHECKS.keys()),
        help="Subset of smoke checks to run (default: all).",
    )
    args = parser.parse_args(argv)

    failures, results = run_checks(args.only)
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
