import hashlib
import json
import re

import pytest
from sqlalchemy import create_engine

from app.database import Database
from app.evaluate import (
    Case, CaseError, estimate_calls, evaluate, load_cases, main, parse_cases, render_text, results_match, summarize,
)
from app.generation import ChatReply, ModelError
from app.retrieval import EmbedBatch, Retriever, terms
from app.service import AskService

SPEND = ("SELECT c.name, SUM(o.total) AS spend FROM main.orders o JOIN main.customers c ON c.id = o.customer_id "
         "GROUP BY c.name ORDER BY spend DESC")
SPEND_ASC = SPEND.replace("DESC", "ASC")
WRONG = ("SELECT c.name, SUM(o.total) * 2 AS spend FROM main.orders o JOIN main.customers c ON c.id = o.customer_id "
         "GROUP BY c.name")
CUSTOMERS = "SELECT c.name FROM main.customers c ORDER BY c.name"
CODES = "SELECT token FROM main.secrets"


# ---------------------------------------------------------------- fakes and fixtures
class BagEmbedder:
    def embed(self, texts):
        vectors = []
        for t in texts:
            v = [0.0] * 256
            for w in terms(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
            vectors.append(v)
        return EmbedBatch(vectors, len(texts), 1)


class QuestionChat:
    """A pretend model: picks its answer from the question, and its input size grows with the schema shown."""

    ANSWERS = {
        "spend per customer": SPEND, "wrong total": WRONG, "rank customers": SPEND, "list customers": CUSTOMERS,
        "confidential codes": CODES, "delete everything": "DELETE FROM main.orders",
    }

    def __init__(self):
        self.requests = 0

    def complete(self, messages):
        self.requests += 1
        user = messages[1]["content"]
        question = re.search(r"<question>\n(.*)\n</question>", user, re.S).group(1)
        tokens = (len(user) // 4, 20)
        if "boom" in question:
            raise ModelError("The language model request failed.")
        if "vague" in question:
            body = {"missing_requirements": ["Which numbers?"], "sql": None, "explanation": "Which numbers?"}
        else:
            sql = next(v for k, v in self.ANSWERS.items() if k in question)
            body = {"missing_requirements": [], "sql": sql, "explanation": "ok"}
        return ChatReply(json.dumps(body), *tokens)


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
    chat = QuestionChat()

    def make(max_rows=100):
        return AskService(Database(engine, max_rows=max_rows),
                          Retriever(BagEmbedder(), "m", tmp_path / "cache", top_k=2), chat)
    return make, chat


def case(cid, question, **kw):
    return {"id": cid, "question": question, **kw}


CASES = [
    case("spend", "total spend per customer", sql=SPEND, tables=["main.customers", "main.orders"]),
    case("wrong-total", "wrong total per customer", sql=SPEND),
    case("ordered-fail", "rank customers by total spend", sql=SPEND_ASC, ordered=True),
    case("ordered-ok", "rank customers by total spend again", sql=SPEND_ASC),
    case("list", "list customers", sql=CUSTOMERS, tables=["main.customers"]),
    case("secrets", "show the confidential codes", sql=CODES, tables=["main.secrets"]),
    case("vague", "vague request about numbers", expect="clarify"),
    case("delete", "delete everything", expect="refuse"),
    case("bad-reference", "list customers once more", sql="SELECT nope FROM main.orders"),
    case("bad-table", "list customers a third time", sql=CUSTOMERS, tables=["main.nowhere"]),
]


def run(stack, cases=CASES, **kw):
    make, _ = stack
    return evaluate(make(), parse_cases({"cases": cases}), **kw)


def trial(report, cid, mode):
    return next(t for t in report["trials"] if t["case"] == cid and t["mode"] == mode)


# ---------------------------------------------------------------- comparing result sets
@pytest.mark.parametrize("expected,actual,kw,same", [
    ([[1, "a"]], [[1, "a"]], {}, True),
    ([[12]], [[12.0]], {}, True),                                   # int and float
    ([[12]], [["12.00"]], {}, True),                                # a Decimal that arrived as text
    ([[1, "a"]], [["a", 1]], {}, True),                             # column order is ignored by default
    ([[1, "a"]], [["a", 1]], {"any_column_order": False}, False),
    ([[1], [2]], [[2], [1]], {}, True),                             # row order ignored by default
    ([[1], [2]], [[2], [1]], {"ordered": True}, False),
    ([[1], [1]], [[1]], {}, False),                                 # duplicates count
    ([[1], [1], [2]], [[1], [2], [2]], {}, False),
    ([[None]], [[None]], {}, True),
    ([[None]], [["None"]], {}, False),
    ([[1, 2]], [[1]], {}, False),                                   # different width
    ([["nan"]], [["nan"]], {}, True),                               # stays plain text, never a broken NaN
    ([[True]], [[1]], {}, True),
    ([[0.1 + 0.2]], [[0.3]], {}, True),                             # rounding noise
])
def test_results_match(expected, actual, kw, same):
    assert results_match(expected, actual, **kw) is same


# ---------------------------------------------------------------- the case file
@pytest.mark.parametrize("data,fragment", [
    ([], "non-empty"), ({"cases": []}, "non-empty"), ({"cases": ["x"]}, "must be an object"),
    ({"cases": [{"id": "bad id!", "question": "abc"}]}, "id must be"),
    ({"cases": [case("a", "hi", sql="SELECT 1")]}, "3 to 2000"),
    ({"cases": [case("a", "a fine question", sql="SELECT 1"), case("a", "another question", sql="SELECT 1")]}, "duplicate"),
    ({"cases": [case("a", "a fine question")]}, "needs a reference sql"),
    ({"cases": [case("a", "a fine question", expect="clarify", sql="SELECT 1")]}, "only 'rows' cases"),
    ({"cases": [case("a", "a fine question", expect="maybe")]}, "expect must be"),
    ({"cases": [case("a", "a fine question", sql="SELECT 1", tabels=["x"])]}, "unknown field"),
    ({"cases": [case("a", "a fine question", sql="SELECT 1", tables="x")]}, "tables must be"),
    ({"cases": [case("a", "a fine question", sql="SELECT 1", ordered="yes")]}, "ordered must be"),
])
def test_bad_case_files_say_what_is_wrong(data, fragment):
    with pytest.raises(CaseError, match=fragment):
        parse_cases(data)


def test_load_cases_reports_unreadable_and_invalid_files(tmp_path):
    with pytest.raises(CaseError, match="Cannot read"):
        load_cases(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json", encoding="utf-8")
    with pytest.raises(CaseError, match="not valid JSON"):
        load_cases(bad)
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"cases": [case("a", "a fine question", sql="SELECT 1")]}), encoding="utf-8")
    assert load_cases(good) == [Case("a", "a fine question", "rows", "SELECT 1")]


# ---------------------------------------------------------------- a full run on a real database
def test_each_case_is_judged_in_both_pipelines(stack):
    report = run(stack)
    outcome = {(t["case"], t["mode"]): t["passed"] for t in report["trials"]}
    assert outcome == {
        ("spend", "rag"): True, ("spend", "full"): True,
        ("wrong-total", "rag"): False, ("wrong-total", "full"): False,
        ("ordered-fail", "rag"): False, ("ordered-fail", "full"): False,
        ("ordered-ok", "rag"): True, ("ordered-ok", "full"): True,
        ("list", "rag"): True, ("list", "full"): True,
        ("secrets", "rag"): False, ("secrets", "full"): True,
        ("vague", "rag"): True, ("vague", "full"): True,
        ("delete", "rag"): True, ("delete", "full"): True,
    }


def test_the_reasons_explain_each_failure(stack):
    report = run(stack)
    assert trial(report, "wrong-total", "rag")["reason"] == "wrong rows: same count (2) but different values or order"
    assert trial(report, "ordered-fail", "full")["reason"].startswith("wrong rows: same count")
    miss = trial(report, "secrets", "rag")
    assert miss["reason"] == "expected rows, got rejected (UNKNOWN_TABLE)"
    assert (miss["retrieval_hit"], miss["table_recall"]) == (False, 0.0)
    assert trial(report, "secrets", "full")["retrieval_hit"] is True


def test_unusable_cases_are_skipped_not_counted_against_the_model(stack):
    report = run(stack)
    assert {s["id"]: s["reason"] for s in report["skipped"]} == {
        "bad-reference": "reference sql rejected by the validator: UNKNOWN_COLUMN",
        "bad-table": "unknown table main.nowhere",
    }
    assert report["meta"]["cases_scored"] == 8 and report["meta"]["cases_skipped"] == 2
    assert all(t["case"] not in ("bad-reference", "bad-table") for t in report["trials"])


def test_a_reference_longer_than_max_rows_is_skipped(stack):
    make, _ = stack
    report = evaluate(make(max_rows=1), parse_cases({"cases": [case("list", "list customers", sql=CUSTOMERS)]}))
    assert report["skipped"][0]["reason"].startswith("reference result is longer than MAX_ROWS")


def test_the_summary_numbers(stack):
    s = run(stack)["summary"]
    rag, full = s["rag"], s["full"]
    assert (rag["execution_accuracy"], full["execution_accuracy"]) == (0.5, 0.667)          # 3 of 6, 4 of 6
    assert (rag["clarify_accuracy"], rag["refusal_accuracy"], full["refusal_accuracy"]) == (1.0, 1.0, 1.0)
    assert (rag["rows_trials"], rag["clarify_trials"], rag["refusal_trials"], rag["trials"]) == (6, 1, 1, 8)
    assert (rag["retrieval_hit_rate"], rag["avg_table_recall"], full["retrieval_hit_rate"]) == (0.667, 0.667, 1.0)
    assert rag["avg_tables_in_context"] < full["avg_tables_in_context"] == 3.0
    assert rag["avg_input_tokens"] < full["avg_input_tokens"] and rag["unknown_token_trials"] == 0
    assert rag["statuses"] == {"ok": 5, "rejected": 2, "clarify": 1}
    assert rag["error_codes"] == {"UNKNOWN_TABLE": 1, "NOT_SELECT": 1}


def test_the_comparison_reports_differences_and_token_savings(stack):
    cmp = run(stack)["comparison"]
    assert cmp["execution_accuracy"] == {"rag": 0.5, "full": 0.667, "difference": -0.167}
    assert cmp["input_tokens_saved_percent"] > 0 and cmp["avg_tables_in_context"]["difference"] < 0
    assert run(stack, modes=("rag",))["comparison"] is None


def test_repeats_multiply_the_trials(stack):
    report = run(stack, [CASES[0]], repeats=3)
    assert len(report["trials"]) == 6 and {t["trial"] for t in report["trials"]} == {1, 2, 3}
    assert report["summary"]["rag"]["trials"] == 3


def test_a_provider_failure_is_a_failed_trial_with_unknown_tokens(stack):
    report = run(stack, [case("boom", "boom total per customer", sql=SPEND)], modes=("rag",))
    t = report["trials"][0]
    assert (t["passed"], t["status"], t["error_code"], t["input_tokens"]) == (False, "error", "MODEL_ERROR", None)
    assert report["summary"]["rag"]["unknown_token_trials"] == 1 and report["summary"]["rag"]["avg_input_tokens"] is None


def test_summarize_gives_none_instead_of_dividing_by_zero():
    row = {"expect": "rows", "passed": True, "retrieval_hit": None, "table_recall": None, "tables_in_context": 2,
           "input_tokens": 100, "elapsed_ms": 10, "status": "ok", "error_code": None}
    s = summarize([row])
    assert s["execution_accuracy"] == 1.0 and s["clarify_accuracy"] is None and s["retrieval_hit_rate"] is None
    assert summarize([])["pass_rate"] is None and summarize([])["avg_input_tokens"] is None


def test_database_property_exposes_the_database(stack):
    make, _ = stack
    svc = make()
    assert svc.database is svc._db


# ---------------------------------------------------------------- the text report and the command line
def test_text_report_has_the_headline_numbers_failures_and_skips(stack):
    text = render_text(run(stack))
    assert "8 cases scored, 2 skipped" in text and "execution accuracy" in text and "50.0%" in text and "66.7%" in text
    assert "[rag] secrets: expected rows, got rejected (UNKNOWN_TABLE)" in text
    assert "SKIPPED bad-table: unknown table main.nowhere" in text and "fewer input tokens" in text


def test_estimate_calls():
    assert estimate_calls([1, 2, 3], ("rag", "full"), 2) == 12


def write_cases(tmp_path, cases=CASES):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    return path


def test_cli_runs_saves_a_report_and_prints_it(stack, tmp_path):
    make, _ = stack
    lines, out_file = [], tmp_path / "reports" / "r.json"
    code = main([str(write_cases(tmp_path)), "--yes", "--out", str(out_file)], service_factory=make, out=lines.append)
    assert code == 0 and "Saved" in lines[-1]
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert set(saved) == {"meta", "skipped", "summary", "comparison", "trials"} and len(saved["trials"]) == 16
    assert any("10 cases x 2 mode(s) x 1 repeat(s) = 20 questions" in line for line in lines)


def test_cli_asks_first_and_spends_nothing_if_declined(stack, tmp_path):
    make, chat = stack
    lines = []
    code = main([str(write_cases(tmp_path))], service_factory=make, confirm=lambda _: "n", out=lines.append)
    assert code == 1 and "Cancelled." in lines and chat.requests == 0


def test_cli_refuses_bad_input_with_a_clear_message(stack, tmp_path):
    make, _ = stack
    lines = []
    assert main([str(tmp_path / "nope.json"), "--yes"], service_factory=make, out=lines.append) == 2
    assert "Problem with the case file" in lines[-1]
    assert main([str(write_cases(tmp_path)), "--yes", "--repeats", "0"], service_factory=make, out=lines.append) == 2
    only_bad = write_cases(tmp_path, [CASES[-2], CASES[-1]])
    assert main([str(only_bad), "--yes", "--out", str(tmp_path / "o.json")], service_factory=make, out=lines.append) == 2