"""Step 8: what one request cost, and how two pipelines compare. Pure functions, no I/O.

Honesty rule: a number is either measured, a true zero, or None ("unknown"). A failed model call
does not become a made-up 0.
"""
from __future__ import annotations

UNKNOWN_AFTER = frozenset({"MODEL_ERROR", "INTERNAL"})      # errors where we cannot say what was spent

COMPARED = ("elapsed_ms", "llm_calls", "input_tokens", "output_tokens", "total_tokens", "embedding_calls",
            "embedding_tokens", "all_tokens", "tables_in_context", "columns_in_context", "schema_chars")


def _plus(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else a + b


def resources(result) -> dict:
    """result is an AskResult (duck-typed so this module imports nothing from the service)."""
    usage, retrieval, stats = result.usage or {}, result.retrieval, result.schema_stats or {}
    unknown = result.status == "error" and (result.error or {}).get("code") in UNKNOWN_AFTER
    fallback = None if unknown else 0

    def used(key: str):
        return usage[key] if key in usage else fallback

    embedding_calls = retrieval["embedding_calls"] if retrieval else fallback
    embedding_tokens = retrieval["embedding_tokens"] if retrieval else fallback
    hits = []
    if retrieval and retrieval.get("index_source") in ("memory", "disk"):
        hits.append("schema_embeddings")
    if retrieval and retrieval.get("question_cached"):
        hits.append("question_embedding")
    return {
        "elapsed_ms": result.elapsed_ms,
        "attempts": result.attempts,
        "llm_calls": used("llm_calls"),
        "input_tokens": used("input_tokens"),
        "output_tokens": used("output_tokens"),
        "total_tokens": used("total_tokens"),
        "embedding_calls": embedding_calls,
        "embedding_tokens": embedding_tokens,
        "all_tokens": _plus(used("total_tokens"), embedding_tokens),
        "tables_in_context": stats.get("tables_in_context", 0),
        "total_tables": stats.get("total_tables", 0),
        "columns_in_context": stats.get("columns_in_context", 0),
        "schema_chars": stats.get("schema_chars", 0),
        "cache_hits": hits,
    }


def compare_resources(rag: dict, full: dict) -> dict:
    """For each measure: both values, how much RAG saved, and the percentage (None when unknowable)."""
    out: dict = {}
    for key in COMPARED:
        a, b = rag.get(key), full.get(key)
        saved = None if a is None or b is None else b - a
        percent = None if saved is None or not b else round(100 * saved / b, 1)
        out[key] = {"rag": a, "full": b, "saved": saved, "saved_percent": percent}
    out["cache_hits"] = {"rag": rag.get("cache_hits", []), "full": full.get("cache_hits", [])}
    return out