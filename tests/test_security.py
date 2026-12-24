import dataclasses
import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.audit import AuditLog
from app.config import ConfigError, load_settings
from app.main import create_app
from app.metrics import compare_resources, resources
from app.security import ApiKeys, RateLimiter, key_id
from app.service import AskResult

KEY_A, KEY_B = "alpha-key-0123456789", "bravo-key-0123456789"


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- API keys
def test_keys_are_checked_and_identified_by_a_label_not_the_key():
    keys = ApiKeys([KEY_A, KEY_B])
    assert keys.enabled and keys.check(KEY_A) == key_id(KEY_A) and keys.check(KEY_B) == key_id(KEY_B)
    assert key_id(KEY_A) != key_id(KEY_B) and KEY_A not in key_id(KEY_A) and key_id(KEY_A).startswith("key-")


@pytest.mark.parametrize("presented", [None, "", "wrong", KEY_A[:-1], KEY_A + "x", KEY_A.upper()])
def test_anything_else_is_refused(presented):
    assert ApiKeys([KEY_A]).check(presented) is None


def test_no_keys_means_open_mode():
    assert ApiKeys([]).enabled is False


# ---------------------------------------------------------------- rate limiter
def test_limit_then_block_then_recover():
    clock = Clock()
    limiter = RateLimiter(3, clock=clock)
    assert [limiter.check("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert limiter.check("a") > 0
    clock.t = 61.0
    assert limiter.check("a") == 0.0


def test_retry_after_says_when_the_oldest_use_expires():
    clock = Clock()
    limiter = RateLimiter(2, clock=clock)
    assert limiter.check("a") == 0.0
    clock.t = 10.0
    assert limiter.check("a") == 0.0
    clock.t = 20.0
    assert limiter.check("a") == pytest.approx(40.0)            # first use was at t=0, expires at t=60


def test_a_blocked_request_does_not_extend_the_block():
    clock = Clock()
    limiter = RateLimiter(1, clock=clock)
    limiter.check("a")
    clock.t = 1.0
    assert limiter.check("a") == pytest.approx(59.0)
    clock.t = 2.0
    assert limiter.check("a") == pytest.approx(58.0)


def test_clients_do_not_share_a_budget():
    limiter = RateLimiter(1, clock=Clock())
    assert limiter.check("a") == 0.0 and limiter.check("a") > 0 and limiter.check("b") == 0.0


def test_cost_counts_several_units():
    limiter = RateLimiter(3, clock=Clock())
    assert limiter.check("a", cost=2) == 0.0
    assert limiter.check("a", cost=2) > 0                       # only one unit left
    assert limiter.check("a", cost=1) == 0.0
    assert limiter.check("z", cost=4) == 60.0                   # can never fit: wait a whole window


def test_zero_turns_the_limiter_off():
    limiter = RateLimiter(0)
    assert all(limiter.check("a") == 0.0 for _ in range(1000))


def test_memory_is_bounded():
    limiter = RateLimiter(5, clock=Clock(), max_clients=3)
    for i in range(10):
        limiter.check(f"client-{i}")
    assert len(limiter._clients) <= 3


# ---------------------------------------------------------------- settings
def test_new_settings_defaults(good_env):
    s = load_settings(good_env)
    assert (s.audit_log_path, s.audit_log_questions, s.api_keys, s.rate_limit_per_minute) == (None, False, (), 0)


def test_new_settings_parse(good_env):
    s = load_settings({**good_env, "AUDIT_LOG_PATH": "data/a.jsonl", "AUDIT_LOG_QUESTIONS": "true",
                       "API_KEYS": f" {KEY_A} , {KEY_B},{KEY_A},", "RATE_LIMIT_PER_MINUTE": "30"})
    assert s.audit_log_path == "data/a.jsonl" and s.audit_log_questions is True
    assert s.api_keys == (KEY_A, KEY_B) and s.rate_limit_per_minute == 30     # trimmed, de-duplicated


@pytest.mark.parametrize("flag,expected", [("1", True), ("YES", True), ("false", False), ("", False), ("0", False)])
def test_flag_values(good_env, flag, expected):
    assert load_settings({**good_env, "AUDIT_LOG_QUESTIONS": flag}).audit_log_questions is expected


@pytest.mark.parametrize("name,value", [("AUDIT_LOG_QUESTIONS", "maybe"), ("RATE_LIMIT_PER_MINUTE", "-1"),
                                        ("RATE_LIMIT_PER_MINUTE", "10001"), ("API_KEYS", "tooshort"),
                                        ("API_KEYS", "has a space inside it 1234567")])
def test_bad_new_settings_stop_startup_without_echoing_the_key(good_env, name, value):
    with pytest.raises(ConfigError) as exc:
        load_settings({**good_env, name: value})
    assert "tooshort" not in str(exc.value) and "space inside" not in str(exc.value)


def test_secrets_do_not_appear_when_settings_are_printed(settings):
    shown = repr(dataclasses.replace(settings, api_keys=(KEY_A,)))
    assert "SECRET" not in shown and "sk-" not in shown and KEY_A not in shown


# ---------------------------------------------------------------- the HTTP layer
def an_answer(mode):
    return AskResult(mode=mode, status="ok", sql="SELECT 1 AS x", columns=["x"], rows=[[1]], tables=["dbo.A"],
                     attempts=1, elapsed_ms=5, usage={"llm_calls": 1, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                     schema_stats={"tables_in_context": 1, "total_tables": 3, "columns_in_context": 2, "schema_chars": 40})


class FakeService:
    def __init__(self):
        self.asked = []

    def ask(self, question, mode):
        self.asked.append((question, mode))
        return an_answer(mode)

    def compare(self, question):
        rag, full = self.ask(question, "rag"), self.ask(question, "full")
        return {"rag": rag, "full": full, "comparison": compare_resources(resources(rag), resources(full))}

    def schema(self, force=False):
        return {"fingerprint": "fp", "tables": []}

    def preview(self, question):
        return {"tables": [], "index_source": "memory"}


def build(settings, **changes):
    service = FakeService()
    kwargs = {k: changes.pop(k) for k in ("limiter", "audit") if k in changes}
    app = create_app(dataclasses.replace(settings, **changes), service=service, **kwargs)
    return TestClient(app), service


ASK = {"question": "total per customer"}
GUARDED = [("post", "/api/ask", ASK), ("post", "/api/compare", ASK), ("get", "/api/schema", None),
           ("post", "/api/schema/refresh", None), ("post", "/api/schema/select", ASK)]


def test_open_mode_works_and_warns(settings, caplog):
    with caplog.at_level(logging.WARNING, logger="dbcopilot"):
        client, _ = build(settings)
    assert client.post("/api/ask", json=ASK).status_code == 200
    assert "API_KEYS is not set" in caplog.text


@pytest.mark.parametrize("method,path,body", GUARDED)
def test_every_guarded_route_demands_the_key(settings, method, path, body):
    client, service = build(settings, api_keys=(KEY_A,))
    r = getattr(client, method)(path, **({"json": body} if body else {}))
    assert r.status_code == 401 and r.json() == {"status": "error", "error": {"code": "UNAUTHORIZED", "message": "A valid API key is required."}}
    assert service.asked == []


def test_right_key_passes_wrong_key_fails_and_health_stays_open(settings):
    client, _ = build(settings, api_keys=(KEY_A, KEY_B))
    assert client.get("/api/health").status_code == 200
    assert client.post("/api/ask", json=ASK, headers={"X-API-Key": KEY_B}).status_code == 200
    assert client.post("/api/ask", json=ASK, headers={"X-API-Key": "nope-nope-nope-nope"}).status_code == 401


def test_authentication_is_checked_before_the_request_body(settings):
    client, _ = build(settings, api_keys=(KEY_A,))
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 401                      # no key, bad body
    assert client.post("/api/ask", json={"question": "hi"}, headers={"X-API-Key": KEY_A}).status_code == 422


def test_rate_limit_returns_429_with_retry_after_and_never_reaches_the_service(settings):
    clock = Clock()
    client, service = build(settings, limiter=RateLimiter(2, clock=clock))
    assert [client.post("/api/ask", json=ASK).status_code for _ in range(2)] == [200, 200]
    blocked = client.post("/api/ask", json=ASK)
    assert blocked.status_code == 429 and blocked.json()["error"]["code"] == "RATE_LIMITED"
    assert int(blocked.headers["Retry-After"]) >= 1 and len(service.asked) == 2
    clock.t = 61.0
    assert client.post("/api/ask", json=ASK).status_code == 200


def test_each_key_has_its_own_budget_and_compare_costs_two(settings):
    client, _ = build(settings, api_keys=(KEY_A, KEY_B), limiter=RateLimiter(2, clock=Clock()))
    a, b = {"X-API-Key": KEY_A}, {"X-API-Key": KEY_B}
    assert client.post("/api/compare", json=ASK, headers=a).status_code == 200      # uses both of A's units
    assert client.post("/api/ask", json=ASK, headers=a).status_code == 429
    assert client.post("/api/ask", json=ASK, headers=b).status_code == 200          # B is untouched


def test_compare_returns_both_pipelines_and_the_comparison(settings):
    client, _ = build(settings)
    body = client.post("/api/compare", json=ASK).json()
    assert set(body) == {"rag", "full", "comparison"} and body["rag"]["mode"] == "rag" and body["full"]["mode"] == "full"
    assert body["comparison"]["total_tokens"] == {"rag": 15, "full": 15, "saved": 0, "saved_percent": 0.0}
    assert body["rag"]["resources"]["tables_in_context"] == 1


def test_audit_records_the_key_label_and_request_id_but_never_the_key(settings, tmp_path, caplog):
    path = tmp_path / "audit.jsonl"
    client, _ = build(settings, api_keys=(KEY_A,), audit=AuditLog(path))
    with caplog.at_level(logging.DEBUG):
        r = client.post("/api/ask", json=ASK, headers={"X-API-Key": KEY_A})
        both = client.post("/api/compare", json=ASK, headers={"X-API-Key": KEY_A})
    rid = r.headers["X-Request-ID"]
    assert len(rid) == 12 and both.headers["X-Request-ID"] != rid
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [x["mode"] for x in records] == ["rag", "rag", "full"] and records[0]["request_id"] == rid
    assert records[1]["request_id"] == records[2]["request_id"] == both.headers["X-Request-ID"]
    assert {x["client"] for x in records} == {key_id(KEY_A)}
    assert KEY_A not in path.read_text(encoding="utf-8") and KEY_A not in caplog.text and "total per customer" not in path.read_text(encoding="utf-8")


def test_refused_requests_leave_no_audit_line(settings, tmp_path):
    path = tmp_path / "audit.jsonl"
    client, _ = build(settings, api_keys=(KEY_A,), audit=AuditLog(path))
    client.post("/api/ask", json=ASK)
    assert not path.exists()