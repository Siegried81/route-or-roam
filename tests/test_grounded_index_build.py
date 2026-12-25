"""The index build at the first question, when the start-up build failed.

The workflow searches one corpus from several threads at once, so the first
question alone can ask for the same missing index more than once.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from rr import grounded, settings


@pytest.fixture(autouse=True)
def _fresh_load_cache(monkeypatch):
    """Offline store and embedder, with no load or build failure left from or for another test."""
    monkeypatch.setattr(settings, "INGEST_ON_START", True)
    monkeypatch.setattr("rag.store.VectorStore.load", lambda path: "store")
    monkeypatch.setattr("rag.lexical.BM25Index.load", lambda path: "bm25")
    monkeypatch.setattr("rag.embed.get_embedder", lambda: "embedder")
    monkeypatch.setattr(grounded, "_build_failures", {})
    grounded._load.cache_clear()
    yield
    grounded._load.cache_clear()


def test_parallel_searches_build_a_missing_index_once(monkeypatch):
    built = []

    def slow_ensure_index(corpus):
        """Like grounded-rag's: check for the index, then take a while to build it."""
        if corpus not in built:
            threading.Event().wait(0.05)  # conftest turns time.sleep into a no-op
            built.append(corpus)

    monkeypatch.setattr("rag.ingest.ensure_index", slow_ensure_index)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(grounded._load, ["ai_act_sections"] * 4))

    assert built == ["ai_act_sections"]


def test_a_failed_build_is_not_retried_by_the_next_search(monkeypatch):
    attempts = []

    def broken(corpus):
        attempts.append(corpus)
        raise RuntimeError("embedder down")

    monkeypatch.setattr("rag.ingest.ensure_index", broken)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="embedder down"):
            grounded._load("ai_act_sections")
    assert attempts == ["ai_act_sections"]

    # Once the wait is over the build is tried again, and a success is kept.
    monkeypatch.setattr(grounded, "_BUILD_RETRY_S", 0.0)
    monkeypatch.setattr("rag.ingest.ensure_index", attempts.append)
    assert grounded._load("ai_act_sections")[0] == "store"
    assert len(attempts) == 2


def test_a_slow_build_does_not_hold_up_the_other_corpus(monkeypatch):
    other_done = threading.Event()
    waited = []

    def ensure_index(corpus):
        """The AI Act build ends only once the 10-K was served, or gives up."""
        if corpus == "ai_act_sections":
            waited.append(other_done.wait(2))
        else:
            other_done.set()

    monkeypatch.setattr("rag.ingest.ensure_index", ensure_index)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(grounded._load, ["ai_act_sections", "filings_sections"]))
    assert waited == [True]
