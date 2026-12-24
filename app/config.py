"""Settings: read once, validate strictly, fail fast with errors that never echo secrets."""
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from dotenv import load_dotenv


class ConfigError(ValueError):
    """Raised when an environment variable is missing or invalid."""


_USER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")


@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)
    openai_api_key: str = field(repr=False)
    openai_model: str
    readonly_user: str = "copilot_reader"
    max_rows: int = 200
    query_timeout_ms: int = 5000
    embedding_model: str = "text-embedding-3-small"
    schema_top_k: int = 3
    notes_path: str | None = None
    index_dir: str = "data/schema-index"
    audit_log_path: str | None = None
    audit_log_questions: bool = False
    api_keys: tuple[str, ...] = field(default=(), repr=False)
    rate_limit_per_minute: int = 0


def _required(env: Mapping[str, str], name: str) -> str:
    value = (env.get(name) or "").strip()
    if not value:
        raise ConfigError(f"{name} is required.")
    return value


def _int_in_range(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer.") from None
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}.")
    return value


def _flag(env: Mapping[str, str], name: str) -> bool:
    raw = (env.get(name) or "").strip().lower()
    if raw in ("", "0", "false", "no"):
        return False
    if raw in ("1", "true", "yes"):
        return True
    raise ConfigError(f"{name} must be true or false.")


def _api_keys(env: Mapping[str, str]) -> tuple[str, ...]:
    keys: list[str] = []
    for part in (env.get("API_KEYS") or "").split(","):
        key = part.strip()
        if not key:
            continue
        if len(key) < 16 or any(ch.isspace() for ch in key):
            raise ConfigError("Every API key must be at least 16 characters with no spaces.")
        if key not in keys:
            keys.append(key)
    return tuple(keys)


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from `env` (defaults to .env plus the process environment)."""
    if env is None:
        load_dotenv()
        env = os.environ

    database_url = _required(env, "DATABASE_URL")
    if not database_url.startswith("mssql+pyodbc://"):
        raise ConfigError("DATABASE_URL must start with mssql+pyodbc://")

    user = (env.get("MSSQL_READONLY_USER") or "copilot_reader").strip()
    if not _USER_RE.match(user):
        raise ConfigError("MSSQL_READONLY_USER must be a simple identifier (letters, digits, underscore).")

    embedding_model = (env.get("EMBEDDING_MODEL") or "text-embedding-3-small").strip()
    notes_path = (env.get("SCHEMA_NOTES_PATH") or "").strip() or None
    if notes_path and not os.path.isfile(notes_path):
        raise ConfigError("SCHEMA_NOTES_PATH must point to an existing file.")
    index_dir = (env.get("SCHEMA_INDEX_DIR") or "data/schema-index").strip()
    audit_log_path = (env.get("AUDIT_LOG_PATH") or "").strip() or None
    audit_log_questions = _flag(env, "AUDIT_LOG_QUESTIONS")
    api_keys = _api_keys(env)

    return Settings(
        database_url=database_url,
        openai_api_key=_required(env, "OPENAI_API_KEY"),
        openai_model=_required(env, "OPENAI_MODEL"),
        readonly_user=user,
        max_rows=_int_in_range(env, "MAX_ROWS", 200, 1, 10_000),
        query_timeout_ms=_int_in_range(env, "QUERY_TIMEOUT_MS", 5000, 1, 60_000),
        embedding_model=embedding_model,
        schema_top_k=_int_in_range(env, "SCHEMA_TOP_K", 3, 1, 20),
        notes_path=notes_path,
        index_dir=index_dir,
        audit_log_path=audit_log_path,
        audit_log_questions=audit_log_questions,
        api_keys=api_keys,
        rate_limit_per_minute=_int_in_range(env, "RATE_LIMIT_PER_MINUTE", 0, 0, 10_000),
    )