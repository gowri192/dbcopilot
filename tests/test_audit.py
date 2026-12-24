import json
import threading
from datetime import datetime, timezone

from app.audit import AuditLog
from app.service import AskResult

NOW = lambda: datetime(2026, 12, 19, 10, 0, 0, tzinfo=timezone.utc)


def ok_result(**kw):
    base = dict(mode="rag", status="ok", sql="SELECT 1 AS x", columns=["x"], rows=[["secret-row-value"]],
                tables=["dbo.A"], attempts=1, elapsed_ms=10,
                usage={"llm_calls": 1, "input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
                schema_stats={"tables_in_context": 1, "total_tables": 4, "columns_in_context": 2, "schema_chars": 50})
    return AskResult(**{**base, **kw})


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_record_has_the_expected_fields_and_never_the_rows():
    rec = AuditLog("unused", now=NOW).build("req123", "key-ab12cd", "Top  customers by spend", ok_result())
    assert rec["ts"] == "2026-12-19T10:00:00+00:00" and rec["request_id"] == "req123" and rec["client"] == "key-ab12cd"
    assert (rec["mode"], rec["status"], rec["error_code"], rec["row_count"], rec["tables"]) == ("rag", "ok", None, 1, ["dbo.A"])
    assert rec["question_chars"] == 22 and len(rec["question_sha256"]) == 16 and "question" not in rec
    text = json.dumps(rec)
    assert "secret-row-value" not in text and "rows" not in rec and "columns" not in rec


def test_the_hash_ignores_case_and_spacing():
    log = AuditLog("unused", now=NOW)
    a = log.build("r", "c", "Top  Customers", ok_result())["question_sha256"]
    assert a == log.build("r", "c", "top customers", ok_result())["question_sha256"]
    assert a != log.build("r", "c", "top products", ok_result())["question_sha256"]


def test_question_text_is_stored_only_when_switched_on_and_is_cleaned():
    rec = AuditLog("unused", include_questions=True, now=NOW).build("r", "c", "line one\nline two " + "x" * 600, ok_result())
    assert rec["question"].startswith("line one line two") and len(rec["question"]) <= 500


def test_a_rejected_answer_logs_what_the_model_tried_but_no_executed_sql():
    bad = AskResult(mode="rag", status="rejected", attempts=2, error={"code": "NOT_SELECT", "message": "m", "attempted_sql": "DELETE FROM dbo.A"})
    rec = AuditLog("unused", now=NOW).build("r", "c", "remove everything", bad)
    assert (rec["status"], rec["error_code"], rec["sql"], rec["attempted_sql"], rec["row_count"]) == ("rejected", "NOT_SELECT", None, "DELETE FROM dbo.A", 0)


def test_very_long_sql_is_truncated():
    rec = AuditLog("unused", now=NOW).build("r", "c", "question", ok_result(sql="SELECT " + "1," * 5000))
    assert len(rec["sql"]) == 2000


def test_writes_one_json_line_per_call_and_creates_folders(tmp_path):
    path = tmp_path / "logs" / "deep" / "audit.jsonl"
    log = AuditLog(path, now=NOW)
    log.record("r1", "key-a", "first question", ok_result())
    log.record("r2", "key-b", "second question", ok_result(mode="full"))
    recs = lines(path)
    assert [r["request_id"] for r in recs] == ["r1", "r2"] and [r["mode"] for r in recs] == ["rag", "full"]


def test_disabled_log_writes_nothing(tmp_path):
    log = AuditLog(None)
    log.record("r", "c", "question", ok_result())
    assert log.enabled is False and list(tmp_path.iterdir()) == []


def test_concurrent_writes_never_interleave(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, now=NOW)
    threads = [threading.Thread(target=log.record, args=(f"r{i}", "c", f"question number {i}", ok_result())) for i in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r["request_id"] for r in lines(path)) == sorted(f"r{i}" for i in range(40))


def test_a_broken_log_never_breaks_a_request(tmp_path):
    directory = tmp_path / "is_a_directory"
    directory.mkdir()
    AuditLog(directory, now=NOW).record("r", "c", "question", ok_result())          # must not raise