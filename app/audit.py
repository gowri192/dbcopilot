"""Step 8: an append-only audit log, one JSON object per line.

What it records: who (a key id, never the key), when, which mode, the outcome, the SQL that ran, sizes.
What it NEVER records: result rows. Question text is off by default; only a short hash and the length
are kept, so you can see "the same question again" without storing what people asked.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .metrics import resources
from .schema_context import clean_text

logger = logging.getLogger("dbcopilot")
MAX_SQL_CHARS = 2000


class AuditLog:
    def __init__(self, path: str | Path | None, include_questions: bool = False,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self._path = Path(path) if path else None
        self._include_questions = include_questions
        self._now = now
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._path is not None

    def build(self, request_id: str, client: str, question: str, result) -> dict:
        normalized = " ".join(question.split())
        res = resources(result)
        record = {
            "ts": self._now().isoformat(timespec="seconds"),
            "request_id": request_id,
            "client": client,
            "mode": result.mode,
            "status": result.status,
            "error_code": (result.error or {}).get("code"),
            "question_chars": len(normalized),
            "question_sha256": hashlib.sha256(normalized.lower().encode()).hexdigest()[:16],
            "sql": (result.sql or "")[:MAX_SQL_CHARS] or None,
            "attempted_sql": ((result.error or {}).get("attempted_sql") or "")[:MAX_SQL_CHARS] or None,
            "tables": result.tables,
            "row_count": len(result.rows),
            "truncated": result.truncated,
            "attempts": result.attempts,
            "elapsed_ms": res["elapsed_ms"],
            "llm_calls": res["llm_calls"],
            "total_tokens": res["total_tokens"],
            "tables_in_context": res["tables_in_context"],
        }
        if self._include_questions:
            record["question"] = clean_text(normalized, 500)
        return record

    def record(self, request_id: str, client: str, question: str, result) -> None:
        """Never raises: a broken log must not break answering questions."""
        if self._path is None:
            return
        try:
            line = json.dumps(self.build(request_id, client, question, result), ensure_ascii=False)
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except Exception:
            logger.warning("audit log write failed")