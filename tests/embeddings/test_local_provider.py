"""Local embedding model loading."""

import sys
import threading
import time
from types import SimpleNamespace

import pytest

from src.utils.embeddings.base import EmbeddingConfig
from src.utils.embeddings.local import LocalEmbeddingProvider


@pytest.mark.parametrize("cached", [True, False], ids=["cached", "missing"])
def test_loads_from_cache_before_trying_to_download(monkeypatch, cached):
    attempts = []

    class Model:
        device = "cpu"

        def __init__(self, name, *, local_files_only=False, **kwargs):
            attempts.append(local_files_only)
            if local_files_only and not cached:
                raise OSError("Model files are missing from the cache")
            if not local_files_only and cached:
                raise OSError("Network is unavailable")

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model)
    )
    provider = LocalEmbeddingProvider(EmbeddingConfig(model_name="all-MiniLM-L6-v2"))

    assert isinstance(provider._get_model(), Model)
    assert attempts == ([True] if cached else [True, False])


def test_four_threads_load_the_model_once(monkeypatch):
    loads = []

    class SlowModel:
        def __init__(self, name, **_):
            loads.append(name)
            time.sleep(0.2)  # a download: long enough for every thread to ask
            self.device = "cpu"

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=SlowModel),
    )
    provider = LocalEmbeddingProvider(EmbeddingConfig(model_name="all-MiniLM-L6-v2"))
    got = []
    threads = [
        threading.Thread(target=lambda: got.append(provider._get_model()))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1
    assert len(got) == 4 and all(m is got[0] for m in got)


@pytest.mark.asyncio
async def test_prefers_get_embedding_dimension_over_deprecated_name(monkeypatch):
    import numpy as np

    called = []

    class ModernModel:
        device = "cpu"
        max_seq_length = 256

        def __init__(self, name, **_):
            pass

        def encode(self, texts, **_):
            return np.ones((len(texts), 384), dtype=np.float32)

        def get_embedding_dimension(self):
            called.append("new")
            return 384

        def get_sentence_embedding_dimension(self):
            called.append("old")
            raise AssertionError("deprecated method should not be called")

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=ModernModel),
    )
    provider = LocalEmbeddingProvider(EmbeddingConfig(model_name="all-MiniLM-L6-v2"))
    res = await provider.embed_batch(["hello"])
    info = provider.get_model_info()
    assert res.dimension == 384
    assert info["embedding_dimension"] == 384
    assert called == ["new", "new"]


@pytest.mark.asyncio
async def test_falls_back_to_legacy_embedding_dimension_method(monkeypatch):
    import numpy as np

    class LegacyModel:
        device = "cpu"
        max_seq_length = 256

        def __init__(self, name, **_):
            pass

        def encode(self, texts, **_):
            return np.ones((len(texts), 384), dtype=np.float32)

        def get_sentence_embedding_dimension(self):
            return 384

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=LegacyModel),
    )
    provider = LocalEmbeddingProvider(EmbeddingConfig(model_name="all-MiniLM-L6-v2"))
    res = await provider.embed_batch(["hello"])
    assert res.dimension == 384
    assert provider.get_model_info()["embedding_dimension"] == 384
