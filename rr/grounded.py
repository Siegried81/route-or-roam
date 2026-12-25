"""The single bridge to grounded-rag: path setup, corpus loading and search.

grounded-rag is imported in place from GROUNDED_RAG_PATH rather than copied, so
both systems retrieve, prompt and verify exactly as that project does, and any
fix made there applies here. This is the only module that touches sys.path; all
other rr modules import grounded-rag names from here.
"""

from __future__ import annotations

import sys
import threading
import time
from functools import lru_cache

from rr import settings

def _checkout_present() -> bool:
    """A grounded-rag checkout is one that carries its retrieval module."""
    return (settings.GROUNDED_RAG_PATH / "rag" / "retrieve.py").is_file()


# No checkout and permission to fetch one: download the archive once (a
# platform that clones only this repository). Otherwise a missing checkout is
# a configuration error, reported with the path that was looked at.
if not _checkout_present() and settings.FETCH_GROUNDED_RAG:
    from rr.checkout import fetch_checkout

    fetch_checkout(settings.GROUNDED_RAG_PATH, settings.GROUNDED_RAG_REPO, settings.GROUNDED_RAG_REF)
if not _checkout_present():
    raise ImportError(
        f"grounded-rag not found at {settings.GROUNDED_RAG_PATH}; set GROUNDED_RAG_PATH "
        "(or RR_FETCH_GROUNDED_RAG=1 to download it)."
    )
if str(settings.GROUNDED_RAG_PATH) not in sys.path:
    sys.path.insert(0, str(settings.GROUNDED_RAG_PATH))

import config as gr_config  # noqa: E402  (grounded-rag's config module)
from rag import answer as gr_answer  # noqa: E402
from rag.types import Chunk, Retrieved  # noqa: E402
from rag.verify import VerificationReport, verify_answer  # noqa: E402
from rag.verify import _numbers as _gr_figures  # noqa: E402

# Re-exported so the rest of rr never copies grounded-rag's prompt text.
SYSTEM_PROMPT = gr_answer.SYSTEM_PROMPT
REFUSAL_MESSAGE = gr_answer.REFUSAL_MESSAGE
# The exact refusal sentence in every language grounded-rag answers in (en/fr/nl).
REFUSAL_MESSAGE_SET = gr_answer.REFUSAL_MESSAGE_SET
VERIFY_MIN_GROUNDING = gr_config.VERIFY_MIN_GROUNDING

__all__ = [
    "Chunk", "Retrieved", "VerificationReport", "SYSTEM_PROMPT", "REFUSAL_MESSAGE",
    "REFUSAL_MESSAGE_SET",
    "VERIFY_MIN_GROUNDING", "search_corpus", "list_corpus_sections", "verify", "figures_in",
]

# The workflow searches in parallel, and lru_cache lets concurrent first calls
# through: without this, each would build (and pay for) the same missing index.
# One lock per corpus, so a slow build does not hold up the other one.
_BUILD_LOCKS = {corpus: threading.Lock() for corpus in settings.CORPORA}
# A failed build is not tried again for this long: a hanging embedder would
# otherwise make every search of a question wait for its own timeout in turn.
_BUILD_RETRY_S = 30.0
_build_failures: dict[str, tuple[float, str]] = {}


def _build_missing_index(corpus: str) -> None:
    """Build a corpus's index if its files are missing, one build at a time per corpus.

    grounded-rag builds it with the embedder it is configured with, so a present
    index costs nothing. A recent failure is raised again without a new attempt.
    A failed build loses its store.json: ensure_index takes two files on disk for
    a finished index, so one cut short would never be built again.
    """
    from rag.ingest import ensure_index

    with _BUILD_LOCKS[corpus]:
        failed_at, reason = _build_failures.get(corpus, (None, ""))
        if failed_at is not None and time.monotonic() - failed_at < _BUILD_RETRY_S:
            raise RuntimeError(f"index build for {corpus} just failed: {reason}")
        try:
            ensure_index(corpus)
        except Exception as exc:
            _build_failures[corpus] = (time.monotonic(), str(exc))
            (gr_config.index_path(corpus) / "store.json").unlink(missing_ok=True)
            raise


@lru_cache(maxsize=None)
def _load(corpus: str):
    """Load (store, bm25, embedder) for a corpus once per process.

    Mirrors grounded-rag's cli/run_eval: BM25 is optional (an older index is
    dense-only) and the embedder comes from grounded-rag's own config, so the
    query is embedded in the same space the index was built in.
    """
    from rag.embed import get_embedder
    from rag.lexical import BM25Index
    from rag.store import VectorStore

    if settings.INGEST_ON_START:
        _build_missing_index(corpus)
    store = VectorStore.load(gr_config.index_path(corpus))
    try:
        bm25 = BM25Index.load(gr_config.bm25_path(corpus))
    except FileNotFoundError:
        bm25 = None
    return store, bm25, get_embedder()


def search_corpus(query: str, corpus: str, k: int) -> list[Retrieved]:
    """Run grounded-rag's hybrid retrieval; [] means nothing cleared the relevance bar.

    Tests monkeypatch this function, so no index, embedder or network is needed offline.
    """
    from rag.retrieve import retrieve

    store, bm25, embedder = _load(corpus)
    return retrieve(query, store, embedder, top_k=k, bm25=bm25)


def list_corpus_sections(corpus: str) -> list[str]:
    """Return the section file names of a corpus, sorted, from grounded-rag's data folder."""
    folder = gr_config.corpus_dir(corpus)
    return sorted(p.name for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []


def verify(answer_text: str, sources: list[Retrieved]) -> VerificationReport:
    """grounded-rag's offline citation + grounding check, at grounded-rag's threshold."""
    return verify_answer(answer_text, sources, min_grounding=VERIFY_MIN_GROUNDING)


def figures_in(text: str) -> set[str]:
    """Every spelling of every figure in `text`, normalised as the verifier's figure check does.

    Taken from grounded-rag rather than re-implemented, so a figure found here
    compares equal to the strings its report lists as unsupported (separators
    removed, decimal comma to point, "25 billion" also as "25000000000").
    """
    return _gr_figures(text)
