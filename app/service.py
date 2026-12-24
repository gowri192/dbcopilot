"""Steps 7 and 8: the service that answers one question, end to end (and can compare both pipelines).

    snapshot -> context (RAG or full schema) -> generate + validate -> execute -> result

Expected failures never raise out of `ask`: they come back as a result with status "error" or
"rejected", a stable error code, and a message that is safe to show. The API layer only maps
that to an HTTP status.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .config import Settings
from .database import Database, QueryError, SecurityConfigError
from .generation import Chat, ModelError, OpenAIChat, generate_query
from .metrics import compare_resources, resources
from .retrieval import EmbeddingError, OpenAIEmbedder, Retriever
from .schema_context import Notes, build_context, load_notes

logger = logging.getLogger("dbcopilot")

MODES = ("rag", "full")
MAX_FULL_SCHEMA_CHARS = 120_000          # roughly 30k tokens; beyond this the full-schema pipeline refuses

HTTP_STATUS = {                          # error code -> HTTP status; anything unknown is 500
    "INVALID_QUESTION": 422, "SCHEMA_TOO_LARGE": 413, "TIMEOUT": 504, "DB_ERROR": 502,
    "MODEL_ERROR": 502, "DB_IDENTITY": 503, "INTERNAL": 500,
}


@dataclass(frozen=True)
class AskResult:
    mode: str
    status: str                                   # "ok" | "clarify" | "rejected" | "error"
    sql: str | None = None                        # validated SQL that was run (ok only)
    explanation: str = ""
    missing: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    truncated: bool = False
    tables: list[str] = field(default_factory=list)            # tables the SQL used
    context_tables: list[dict] = field(default_factory=list)   # tables the model was shown, with reasons
    attempts: int = 0
    elapsed_ms: int = 0
    usage: dict = field(default_factory=dict)
    retrieval: dict | None = None
    error: dict | None = None                     # {"code", "message", "attempted_sql"?}
    schema_stats: dict = field(default_factory=dict)   # sizes of what the model was shown

    @property
    def http_status(self) -> int:
        if self.status == "rejected":
            return 422
        if self.status == "error":
            return HTTP_STATUS.get((self.error or {}).get("code", ""), 500)
        return 200

    def to_dict(self) -> dict:
        data = {k: getattr(self, k) for k in (
            "mode", "status", "sql", "explanation", "missing", "columns", "rows", "truncated", "tables",
            "context_tables", "attempts", "elapsed_ms", "usage", "retrieval", "error")}
        data["resources"] = resources(self)
        return data


class AskService:
    def __init__(self, db: Database, retriever: Retriever, chat: Chat, notes: Notes | None = None,
                 max_full_schema_chars: int = MAX_FULL_SCHEMA_CHARS):
        self._db, self._retriever, self._chat = db, retriever, chat
        self._notes = notes or Notes()
        self._max_full = max_full_schema_chars

    @property
    def database(self) -> Database:
        """Read access for tools like the evaluation runner, which runs reference queries."""
        return self._db

    # ------------------------------------------------------------------ schema views
    def schema(self, force: bool = False) -> dict:
        snap = self._db.snapshot(force=force)
        return {
            "fingerprint": snap.fingerprint,
            "tables": [{"key": k, "columns": len(t.columns), "foreign_keys": len(t.foreign_keys)}
                       for k, t in sorted(snap.tables.items())],
        }

    def preview(self, question: str) -> dict:
        """Which tables RAG would pick. No model call, no data query."""
        snap = self._db.snapshot()
        found = self._retriever.retrieve(question, snap)
        return {"tables": [{"key": t.key, "reason": t.reason, "score": t.score} for t in found.tables],
                "index_source": found.index_source}
    @property
    def database(self) -> Database:
        """Read access for tools like the evaluation runner, which runs reference queries."""
        return self._db

    # ------------------------------------------------------------------ the main call
    def ask(self, question: str, mode: str) -> AskResult:
        started = time.perf_counter()
        try:
            result = self._ask(" ".join(question.split()), mode)
        except SecurityConfigError:
            result = _error(mode, "DB_IDENTITY", "The database connection is not set up safely. "
                            "Ask an administrator to run scripts/grant_read_access.sql.")
        except (ModelError, EmbeddingError) as exc:
            result = _error(mode, "MODEL_ERROR", str(exc))
        except Exception:                                   # never leak: log the traceback, show a constant
            logger.exception("ask failed")
            result = _error(mode, "INTERNAL", "Something went wrong.")
        return _with(result, elapsed_ms=round((time.perf_counter() - started) * 1000))

    def compare(self, question: str) -> dict:
        """Both pipelines at the same time. Each branch reports its own success or failure."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            rag = pool.submit(self.ask, question, "rag")
            full = pool.submit(self.ask, question, "full")
            rag, full = rag.result(), full.result()
        return {"rag": rag, "full": full, "comparison": compare_resources(resources(rag), resources(full))}

    def _ask(self, question: str, mode: str) -> AskResult:
        if mode not in MODES:
            return _error(mode, "INVALID_QUESTION", "Mode must be 'rag' or 'full'.")
        if len(question) < 3:
            return _error(mode, "INVALID_QUESTION", "The question is too short.")

        snapshot = self._db.snapshot()
        retrieval = None
        if mode == "rag":
            found = self._retriever.retrieve(question, snapshot)
            ctx = build_context(snapshot, found.keys, self._notes)
            shown = [{"key": t.key, "reason": t.reason, "score": t.score} for t in found.tables]
            retrieval = {"index_source": found.index_source, "question_cached": found.question_cached,
                         "embedding_calls": found.embedding_calls, "embedding_tokens": found.embedding_tokens}
        else:
            ctx = build_context(snapshot, None, self._notes)
            shown = [{"key": k, "reason": "all", "score": None} for k in ctx.table_keys]
            if len(ctx.text) > self._max_full:
                return _error(mode, "SCHEMA_TOO_LARGE", "The whole schema is too large to send to the model. "
                              "Use the RAG pipeline.", context_tables=shown,
                              schema_stats=_stats(snapshot, ctx))

        stats = _stats(snapshot, ctx)
        try:
            outcome = generate_query(self._chat, ctx, question)
        except ModelError as exc:     # keep what the model was shown, so the comparison stays honest
            return _error(mode, "MODEL_ERROR", str(exc), context_tables=shown, schema_stats=stats, retrieval=retrieval)
        usage = {"llm_calls": outcome.usage.llm_calls, "input_tokens": outcome.usage.input_tokens,
                 "output_tokens": outcome.usage.output_tokens, "total_tokens": outcome.usage.total_tokens}
        base = dict(mode=mode, context_tables=shown, attempts=outcome.attempts, usage=usage, retrieval=retrieval,
                    schema_stats=stats)

        if outcome.status == "clarify":
            return AskResult(status="clarify", explanation=outcome.explanation, missing=list(outcome.missing), **base)
        if outcome.status == "rejected":
            return AskResult(status="rejected", error={"code": outcome.error_code, "message": outcome.error_message,
                                                       "attempted_sql": outcome.attempted_sql}, **base)
        try:
            data = self._db.execute(outcome.sql)
        except QueryError as exc:
            return AskResult(status="error", sql=outcome.sql, explanation=outcome.explanation,
                             error={"code": exc.code, "message": exc.message}, **base)
        return AskResult(status="ok", sql=outcome.sql, explanation=outcome.explanation, columns=data.columns,
                         rows=data.rows, truncated=data.truncated, tables=list(outcome.tables), **base)


def _stats(snapshot, ctx) -> dict:
    return {"tables_in_context": len(ctx.table_keys), "total_tables": len(snapshot.tables),
            "columns_in_context": sum(len(cols) for cols in ctx.catalog.values()), "schema_chars": len(ctx.text)}


def _error(mode: str, code: str, message: str, **extra) -> AskResult:
    return AskResult(mode=mode, status="error", error={"code": code, "message": message}, **extra)


def _with(result: AskResult, **changes) -> AskResult:
    return AskResult(**{**{k: getattr(result, k) for k in result.__dataclass_fields__}, **changes})


def build_service(settings: Settings) -> AskService:
    """One OpenAI client, one database, one retriever for the whole process."""
    from openai import OpenAI
    client = OpenAI(
        api_key=settings.openai_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    notes = load_notes(settings.notes_path)
    retriever = Retriever(OpenAIEmbedder(client, settings.embedding_model), settings.embedding_model,
                          settings.index_dir, notes=notes, top_k=settings.schema_top_k)
    return AskService(Database.from_settings(settings), retriever, OpenAIChat(client, settings.openai_model), notes)