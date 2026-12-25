"""Tests for scripts/local_smoke.py (checks that do not require local-embeddings)."""

import subprocess
import sys

from scripts import local_smoke


def test_non_embedding_smoke_checks_pass() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.local_smoke",
            "--only",
            "parquet",
            "frontend",
            "tracing",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for name in ("parquet", "frontend", "tracing"):
        assert f"[PASS] {name}:" in proc.stdout


def test_main_returns_nonzero_when_a_check_fails(monkeypatch) -> None:
    def _boom() -> str:
        raise RuntimeError("broken")

    monkeypatch.setitem(local_smoke.CHECKS, "parquet", _boom)
    assert local_smoke.main(["--only", "parquet"]) == 1
