import hashlib
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

import app.main as main_module
from app.config import ConfigError, load_settings
from app.database import Database, QueryError, SecurityConfigError
from app.generation import ChatReply, ModelError
from app.main import create_app
from app.retrieval import EmbedBatch, Retriever, terms
from app.service import AskService, build_service


# ---------------------------------------------------------------- fakes and fixtures
class BagEmbedder:
    def embed(self, texts):
        vectors = []
        for t in texts:
            v = [0.0] * 256
            for w in terms(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
            vectors.append(v)
        return EmbedBatch(vectors, 0, 1)


class ScriptedChat:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def complete(self, messages):
        self.requests.append([dict(m) for m in messages])
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def reply(sql=None, missing=(), explanation="Spend per customer."):
    body = json.dumps({"missing_requirements": list(missing), "sql": sql, "explanation": explanation})
    return ChatReply(body, 100, 20)


SPEND_SQL = ("SELECT c.name, SUM(o.total) AS spend FROM main.orders o "
             "JOIN main.customers c ON c.id = o.customer_id GROUP BY c.name ORDER BY spend DESC")


@pytest.fixture
def stack(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 't.db'}")
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
        conn.exec_driver_sql("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), total NUMERIC)")
        conn.exec_driver_sql("CREATE TABLE secrets (id INTEGER PRIMARY KEY, token TEXT)")
        conn.exec_driver_sql("INSERT INTO customers VALUES (1,'Ann'),(2,'Bob'),(3,'Cy')")
        conn.exec_driver_sql("INSERT INTO orders VALUES (1,1,10.5),(2,1,20),(3,2,5)")
        conn.exec_driver_sql("INSERT INTO secrets VALUES (1,'hunter2')")
    return SimpleNamespace(
        engine=engine, db=Database(engine, max_rows=100),
        retriever=Retriever(BagEmbedder(), "m", tmp_path / "cache", top_k=1))


def service(stack, chat, **kw):
    return AskService(stack.db, stack.retriever, chat, **kw)


def order_count(stack):
    with stack.engine.connect() as conn:
        return conn.exec_driver_sql("SELECT COUNT(*) FROM orders").scalar()


# ---------------------------------------------------------------- the whole pipeline, real database
def test_ok_runs_the_validated_sql_and_returns_real_rows(stack):
    chat = ScriptedChat(reply(SPEND_SQL))
    result = service(stack, chat).ask("total per customer", "rag")
    assert result.status == "ok" and result.http_status == 200
    assert result.columns == ["name", "spend"] and result.rows == [["Ann", 30.5], ["Bob", 5.0]]
    assert result.tables == ["main.customers", "main.orders"]
    assert [(t["key"], t["reason"]) for t in result.context_tables] == [("main.orders", "match"), ("main.customers", "parent")]
    assert result.usage["llm_calls"] == 1 and result.retrieval["index_source"] == "built"
    assert result.elapsed_ms >= 0 and result.attempts == 1


def test_rag_hides_tables_that_full_mode_shows(stack):
    rag_chat, full_chat = ScriptedChat(reply(SPEND_SQL)), ScriptedChat(reply(SPEND_SQL))
    service(stack, rag_chat).ask("total per customer", "rag")
    full = service(stack, full_chat).ask("total per customer", "full")
    assert "main.secrets" not in rag_chat.requests[0][1]["content"]
    assert "main.secrets" in full_chat.requests[0][1]["content"]
    assert [t["reason"] for t in full.context_tables] == ["all", "all", "all"] and full.retrieval is None


def test_clarify_never_touches_the_database(stack, monkeypatch):
    monkeypatch.setattr(stack.db, "execute", lambda sql: pytest.fail("must not execute"))
    result = service(stack, ScriptedChat(reply(SPEND_SQL, missing=["Which month?"], explanation="Which month?"))).ask("spend last month", "rag")
    assert result.status == "clarify" and result.http_status == 200
    assert result.sql is None and result.rows == [] and result.missing == ["Which month?"]


def test_rejected_sql_is_never_executed_and_data_is_untouched(stack, monkeypatch):
    monkeypatch.setattr(stack.db, "execute", lambda sql: pytest.fail("must not execute"))
    result = service(stack, ScriptedChat(reply("DELETE FROM main.orders"))).ask("remove all orders", "rag")
    assert result.status == "rejected" and result.http_status == 422
    assert result.error["code"] == "NOT_SELECT" and result.error["attempted_sql"] == "DELETE FROM main.orders"
    assert result.rows == [] and result.sql is None and order_count(stack) == 3


def test_a_repair_attempt_still_ends_in_real_rows(stack):
    chat = ScriptedChat(reply("SELECT c.nme FROM main.customers c"), reply("SELECT c.name FROM main.customers c ORDER BY c.name"))
    result = service(stack, chat).ask("list customers", "rag")
    assert result.status == "ok" and result.attempts == 2 and result.usage["llm_calls"] == 2
    assert result.rows == [["Ann"], ["Bob"], ["Cy"]]


def test_row_cap_flag_is_passed_through(stack):
    capped = Database(stack.engine, max_rows=1)
    result = AskService(capped, stack.retriever, ScriptedChat(reply("SELECT c.name FROM main.customers c ORDER BY c.name"))).ask("list customers", "rag")
    assert result.rows == [["Ann"]] and result.truncated is True


# ---------------------------------------------------------------- failures map to stable codes
@pytest.mark.parametrize("code,status", [("TIMEOUT", 504), ("DB_ERROR", 502)])
def test_execution_failures(stack, monkeypatch, code, status):
    def boom(sql):
        raise QueryError(code, "safe message")
    monkeypatch.setattr(stack.db, "execute", boom)
    result = service(stack, ScriptedChat(reply(SPEND_SQL))).ask("total per customer", "rag")
    assert result.status == "error" and result.http_status == status
    assert result.error == {"code": code, "message": "safe message"} and result.sql is not None


def test_model_failure_is_a_502_with_a_constant_message(stack):
    result = service(stack, ScriptedChat(ModelError("The language model request failed."))).ask("total per customer", "rag")
    assert (result.http_status, result.error["code"]) == (502, "MODEL_ERROR")


def test_unsafe_database_identity_is_a_503_without_internals():
    class Unsafe:
        def snapshot(self, force=False):
            raise SecurityConfigError("user can write; CONTROL permission found")
    result = AskService(Unsafe(), None, ScriptedChat()).ask("anything at all", "rag")
    assert (result.http_status, result.error["code"]) == (503, "DB_IDENTITY")
    assert "grant_read_access" in result.error["message"] and "CONTROL" not in result.error["message"]


def test_unexpected_errors_are_constant_and_never_leak(stack):
    class Exploding:
        def snapshot(self, force=False):
            raise RuntimeError("boom secret-123")
    result = AskService(Exploding(), None, ScriptedChat()).ask("anything at all", "rag")
    assert (result.http_status, result.error["code"]) == (500, "INTERNAL")
    assert "boom" not in json.dumps(result.to_dict()) and "secret" not in json.dumps(result.to_dict())


def test_bad_questions_and_modes_never_reach_the_model(stack):
    chat = ScriptedChat()
    svc = service(stack, chat)
    assert svc.ask("  a  ", "rag").http_status == 422
    assert svc.ask("a fine question", "nonsense").error["code"] == "INVALID_QUESTION"
    assert chat.requests == []


def test_full_schema_too_large_refuses_before_calling_the_model(stack):
    chat = ScriptedChat()
    result = service(stack, chat, max_full_schema_chars=10).ask("total per customer", "full")
    assert (result.http_status, result.error["code"]) == (413, "SCHEMA_TOO_LARGE")
    assert chat.requests == [] and len(result.context_tables) == 3


# ---------------------------------------------------------------- schema and preview
def test_schema_summary_and_forced_refresh(stack, monkeypatch):
    calls = []
    real = stack.db.snapshot
    monkeypatch.setattr(stack.db, "snapshot", lambda force=False: (calls.append(force), real(force=force))[1])
    svc = service(stack, ScriptedChat())
    info = svc.schema()
    assert [t["key"] for t in info["tables"]] == ["main.customers", "main.orders", "main.secrets"]
    assert info["tables"][1] == {"key": "main.orders", "columns": 3, "foreign_keys": 1} and info["fingerprint"]
    svc.schema(force=True)
    assert calls == [False, True]


def test_preview_picks_tables_without_a_model_or_data_query(stack, monkeypatch):
    monkeypatch.setattr(stack.db, "execute", lambda sql: pytest.fail("must not execute"))
    chat = ScriptedChat()
    preview = service(stack, chat).preview("total per customer")
    assert [t["key"] for t in preview["tables"]] == ["main.orders", "main.customers"] and chat.requests == []


def test_result_has_a_stable_set_of_keys(stack):
    keys = set(service(stack, ScriptedChat(reply(SPEND_SQL))).ask("total per customer", "rag").to_dict())
    assert keys == {"mode", "status", "sql", "explanation", "missing", "columns", "rows", "truncated", "tables",
                    "context_tables", "attempts", "elapsed_ms", "usage", "retrieval", "error", "resources"}


# ---------------------------------------------------------------- the HTTP layer
def client_for(settings, svc, **kw):
    return TestClient(create_app(settings, service=svc), **kw)


def test_http_ok_rejected_and_error_statuses(settings, stack, monkeypatch):
    ok = client_for(settings, service(stack, ScriptedChat(reply(SPEND_SQL)))).post("/api/ask", json={"question": "total per customer"})
    assert ok.status_code == 200 and ok.json()["rows"] == [["Ann", 30.5], ["Bob", 5.0]] and ok.json()["mode"] == "rag"

    bad = client_for(settings, service(stack, ScriptedChat(reply("DROP TABLE main.orders")))).post("/api/ask", json={"question": "drop it"})
    assert bad.status_code == 422 and bad.json()["status"] == "rejected" and bad.json()["rows"] == []

    monkeypatch.setattr(stack.db, "execute", lambda sql: (_ for _ in ()).throw(QueryError("TIMEOUT", "too slow")))
    slow = client_for(settings, service(stack, ScriptedChat(reply(SPEND_SQL)))).post("/api/ask", json={"question": "total per customer"})
    assert slow.status_code == 504 and slow.json()["error"]["code"] == "TIMEOUT"


@pytest.mark.parametrize("body", [
    {"question": "hi"}, {"question": "x" * 2001}, {"question": "a fine question", "mode": "nonsense"}, {},
])
def test_http_rejects_bad_requests_before_any_work(settings, body):
    chat = ScriptedChat()
    assert client_for(settings, AskService(None, None, chat)).post("/api/ask", json=body).status_code == 422
    assert chat.requests == []


def test_http_schema_refresh_and_select(settings, stack):
    c = client_for(settings, service(stack, ScriptedChat()))
    assert len(c.get("/api/schema").json()["tables"]) == 3
    assert c.post("/api/schema/refresh").json()["fingerprint"]
    assert c.post("/api/schema/select", json={"question": "total per customer"}).json()["tables"][0]["key"] == "main.orders"


def test_http_unexpected_error_is_a_constant_500(settings):
    class Exploding:
        def schema(self, force=False):
            raise RuntimeError("boom secret-123")
    r = client_for(settings, Exploding(), raise_server_exceptions=False).get("/api/schema")
    assert r.status_code == 500 and r.json()["error"]["code"] == "INTERNAL"
    assert "boom" not in r.text and "secret" not in r.text


def test_service_is_built_lazily_and_only_once(settings, stack, monkeypatch):
    built = []
    monkeypatch.setattr(main_module, "build_service", lambda s: (built.append(s), service(stack, ScriptedChat(reply(SPEND_SQL), reply(SPEND_SQL))))[1])
    c = TestClient(create_app(settings))
    assert c.get("/api/health").status_code == 200 and built == []                    # health needs no database
    c.post("/api/ask", json={"question": "total per customer"})
    c.post("/api/ask", json={"question": "total per customer"})
    assert len(built) == 1


def test_build_service_creates_one_client_and_wires_everything(settings, monkeypatch):
    created = []
    monkeypatch.setattr("openai.OpenAI", lambda api_key, **kwargs: created.append(api_key) or SimpleNamespace())
    assert isinstance(build_service(settings), AskService) and created == ["sk-SECRET-KEY"]


# ---------------------------------------------------------------- the two new settings
def test_notes_and_index_settings(good_env, tmp_path):
    s = load_settings(good_env)
    assert s.notes_path is None and s.index_dir == "data/schema-index"
    notes = tmp_path / "notes.json"
    notes.write_text("{}", encoding="utf-8")
    s = load_settings({**good_env, "SCHEMA_NOTES_PATH": str(notes), "SCHEMA_INDEX_DIR": "cache/idx"})
    assert s.notes_path == str(notes) and s.index_dir == "cache/idx"


def test_missing_notes_file_stops_startup(good_env, tmp_path):
    with pytest.raises(ConfigError, match="SCHEMA_NOTES_PATH"):
        load_settings({**good_env, "SCHEMA_NOTES_PATH": str(tmp_path / "nope.json")})