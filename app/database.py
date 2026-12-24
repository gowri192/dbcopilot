"""Step 3: the database layer.

Three jobs:
1. Connect as a restricted identity and REFUSE to run if that identity has too many rights.
2. Read the schema (tables, columns, primary keys, foreign keys) into an immutable snapshot.
3. Run validated SELECTs with a row cap, a timeout, a rollback, and errors that leak nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time as dtime
from decimal import Decimal

from sqlalchemy import create_engine, event, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.pool import NullPool

from .config import Settings

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")   # same rule as config, re-checked here
_SYSTEM_SCHEMAS = {"sys", "INFORMATION_SCHEMA", "guest"}


# ----------------------------------------------------------------------------- errors
class SecurityConfigError(RuntimeError):
    """The restricted database identity is missing or has too many rights."""


class QueryError(Exception):
    """A query failed. `message` is safe to show; the original error is kept in __cause__."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


# ----------------------------------------------------------------------------- schema model
@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    ref_schema: str
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class TableInfo:
    schema: str
    name: str
    columns: tuple[tuple[str, str], ...]          # (column name, type text)
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.schema}.{self.name}"


def _fingerprint(tables: dict[str, TableInfo]) -> str:
    """Stable hash of the whole structure; any schema change gives a new value (used in Step 5)."""
    payload = [
        [t.schema, t.name, list(t.columns), list(t.primary_key),
         [[list(f.columns), f.ref_schema, f.ref_table, list(f.ref_columns)] for f in t.foreign_keys]]
        for _, t in sorted(tables.items())
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class SchemaSnapshot:
    tables: dict[str, TableInfo]
    fingerprint: str

    def catalog(self) -> dict[str, list[str]]:
        """The shape the validator (Step 2) expects: 'schema.table' -> column names."""
        return {key: [name for name, _ in t.columns] for key, t in self.tables.items()}


def reflect_schema(engine: Engine) -> SchemaSnapshot:
    inspector = inspect(engine)
    tables: dict[str, TableInfo] = {}
    for schema in inspector.get_schema_names():
        if schema in _SYSTEM_SCHEMAS or schema.startswith("db_"):
            continue
        for name in inspector.get_table_names(schema=schema):
            columns = tuple((c["name"], str(c["type"])) for c in inspector.get_columns(name, schema=schema))
            pk = tuple(inspector.get_pk_constraint(name, schema=schema).get("constrained_columns") or ())
            fks = tuple(
                ForeignKey(
                    columns=tuple(f["constrained_columns"]),
                    ref_schema=f.get("referred_schema") or schema,
                    ref_table=f["referred_table"],
                    ref_columns=tuple(f["referred_columns"]),
                )
                for f in inspector.get_foreign_keys(name, schema=schema)
            )
            info = TableInfo(schema, name, columns, pk, fks)
            tables[info.key] = info
    return SchemaSnapshot(tables, _fingerprint(tables))


# ----------------------------------------------------------------------------- restricted identity
_PERMISSION_CHECK = """
SELECT
  HAS_PERMS_BY_NAME(DB_NAME(), 'DATABASE', 'CONTROL')      AS has_control,
  HAS_PERMS_BY_NAME(DB_NAME(), 'DATABASE', 'CREATE TABLE') AS can_create,
  (SELECT COUNT(*) FROM sys.tables AS t
    WHERE HAS_PERMS_BY_NAME(QUOTENAME(SCHEMA_NAME(t.schema_id)) + N'.' + QUOTENAME(t.name), 'OBJECT', 'INSERT') = 1
       OR HAS_PERMS_BY_NAME(QUOTENAME(SCHEMA_NAME(t.schema_id)) + N'.' + QUOTENAME(t.name), 'OBJECT', 'UPDATE') = 1
       OR HAS_PERMS_BY_NAME(QUOTENAME(SCHEMA_NAME(t.schema_id)) + N'.' + QUOTENAME(t.name), 'OBJECT', 'DELETE') = 1
  ) AS writable_tables
"""


def secure_connection(dbapi_conn, user: str, timeout_ms: int) -> None:
    """Run on every NEW raw connection: become the reader, then prove it is safe.

    `dbapi_conn` is the raw DBAPI (pyodbc) connection, so this function can be tested with a fake.
    """
    if not _IDENT.match(user):                       # never trust the caller: this goes into SQL text
        raise SecurityConfigError("The read-only user name is not a simple identifier.")
    dbapi_conn.timeout = max(1, math.ceil(timeout_ms / 1000))     # per-query timeout, whole seconds
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute(f"EXECUTE AS USER = N'{user}' WITH NO REVERT")   # cannot switch back
        cursor.execute(f"SET LOCK_TIMEOUT {int(timeout_ms)}")
        cursor.execute("SELECT USER_NAME()")
        row = cursor.fetchone()
        if not row or str(row[0]).lower() != user.lower():
            raise SecurityConfigError("The connection is not running as the read-only user.")
        cursor.execute(_PERMISSION_CHECK)
        has_control, can_create, writable_tables = cursor.fetchone()
        if has_control or can_create or writable_tables:
            raise SecurityConfigError(
                "The read-only user can change data or objects (CONTROL, CREATE TABLE or a table write "
                "permission). Run scripts/grant_read_access.sql and try again.")
    finally:
        cursor.close()
    dbapi_conn.commit()

import pyodbc

pyodbc.pooling = False


def make_engine(settings: Settings) -> Engine:
    """No pooling: every connection is new, so every connection goes through secure_connection."""
    engine = create_engine(settings.database_url, poolclass=NullPool)

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn, _record):
        secure_connection(dbapi_conn, settings.readonly_user, settings.query_timeout_ms)

    return engine


# ----------------------------------------------------------------------------- safe execution
@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[list]
    truncated: bool


def plain_value(value):
    """Make a database value JSON-safe without losing meaning."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime, date, dtime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)                        # a string keeps money exact
    if isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        return "0x" + data[:32].hex() + ("..." if len(data) > 32 else "")
    return str(value)


class Database:
    def __init__(
        self,
        engine: Engine,
        *,
        max_rows: int,
        cache_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        reflector: Callable[[Engine], SchemaSnapshot] = reflect_schema,
    ):
        self._engine = engine
        self._max_rows = max_rows
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._reflector = reflector
        self._lock = threading.RLock()
        self._snapshot: SchemaSnapshot | None = None
        self._loaded_at = 0.0

    @classmethod
    def from_settings(cls, settings: Settings) -> "Database":
        return cls(make_engine(settings), max_rows=settings.max_rows)

    def snapshot(self, *, force: bool = False) -> SchemaSnapshot:
        """Cached for a few seconds. The new snapshot replaces the old one in a single assignment,
        so a request never sees half of a schema change."""
        with self._lock:
            fresh = self._snapshot is not None and self._clock() - self._loaded_at < self._cache_seconds
            if force or not fresh:
                self._snapshot = self._reflector(self._engine)
                self._loaded_at = self._clock()
            return self._snapshot

    def execute(self, sql: str) -> QueryResult:
        """Run ONE already-validated query. Always rolls back; never leaks driver details."""
        try:
            with self._engine.connect() as conn:
                try:
                    result = conn.exec_driver_sql(sql)
                    columns = list(result.keys())
                    fetched = result.fetchmany(self._max_rows + 1)    # one extra row detects truncation
                finally:
                    try:
                        conn.rollback()
                    except SQLAlchemyError:
                        pass
        except DBAPIError as exc:
            text = str(getattr(exc, "orig", "") or "").lower()
            if "timeout" in text or "timed out" in text or "hyt00" in text:
                raise QueryError("TIMEOUT", "The query took too long and was stopped.") from exc
            raise QueryError("DB_ERROR", "The database could not run the query.") from exc
        except SQLAlchemyError as exc:
            raise QueryError("DB_ERROR", "The database could not run the query.") from exc

        truncated = len(fetched) > self._max_rows
        rows = [[plain_value(v) for v in row] for row in fetched[: self._max_rows]]
        return QueryResult(columns, rows, truncated)