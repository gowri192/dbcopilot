import pytest

from app.config import ConfigError, load_settings


def test_defaults(good_env):
    s = load_settings(good_env)
    assert (s.max_rows, s.query_timeout_ms, s.schema_top_k) == (200, 5000, 3)
    assert s.readonly_user == "copilot_reader"
    assert s.embedding_model == "text-embedding-3-small"


def test_overrides(good_env):
    s = load_settings({**good_env, "MAX_ROWS": "50", "SCHEMA_TOP_K": "5"})
    assert (s.max_rows, s.schema_top_k) == (50, 5)


@pytest.mark.parametrize("name", ["DATABASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"])
def test_missing_required(good_env, name):
    del good_env[name]
    with pytest.raises(ConfigError, match=name):
        load_settings(good_env)


@pytest.mark.parametrize("name,value", [
    ("MAX_ROWS", "0"), ("MAX_ROWS", "10001"), ("MAX_ROWS", "abc"),
    ("QUERY_TIMEOUT_MS", "0"), ("QUERY_TIMEOUT_MS", "60001"),
    ("SCHEMA_TOP_K", "0"), ("SCHEMA_TOP_K", "21"),
])
def test_out_of_range_or_not_int(good_env, name, value):
    with pytest.raises(ConfigError, match=name):
        load_settings({**good_env, name: value})


def test_url_must_be_mssql(good_env):
    with pytest.raises(ConfigError, match="mssql\\+pyodbc"):
        load_settings({**good_env, "DATABASE_URL": "postgresql://u:SECRET-PW@h/d"})


@pytest.mark.parametrize("user", ["bad user", "x;DROP TABLE t", "1abc", "a" * 129, "a-b"])
def test_readonly_user_must_be_simple_identifier(good_env, user):
    with pytest.raises(ConfigError, match="MSSQL_READONLY_USER"):
        load_settings({**good_env, "MSSQL_READONLY_USER": user})


def test_errors_never_echo_secrets(good_env):
    with pytest.raises(ConfigError) as exc:
        load_settings({**good_env, "DATABASE_URL": "postgresql://u:SECRET-PW@h/d"})
    assert "SECRET" not in str(exc.value)