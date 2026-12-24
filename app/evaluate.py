"""Step 9: measure accuracy, not just cost.

A case file lists questions and what a correct answer looks like. The runner sends every case through
each pipeline and scores:

  execution accuracy : does the query return the same rows as the case's reference SQL?
  retrieval hit rate : did the tables the answer needs reach the model? (always true for full-schema)
  clarify / refuse   : does the system ask, or refuse, when it should?

Run it with:   python -m app.evaluate cases.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import load_settings
from .database import QueryError
from .metrics import resources
from .service import AskService, build_service
from .validation import UnsafeSQL, validate_sql

MODES = ("rag", "full")
EXPECTS = ("rows", "clarify", "refuse")
_ID = re.compile(r"^[A-Za-z0-9_-]{1,60}$")
_FIELDS = {"id", "question", "expect", "sql", "tables", "ordered", "note"}


class CaseError(ValueError):
    """The case file is wrong. The message names the case and the problem."""


# ----------------------------------------------------------------------------- the case file
@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expect: str = "rows"                 # "rows" | "clarify" | "refuse"
    sql: str | None = None               # reference SQL, for "rows" cases
    tables: tuple[str, ...] = ()         # tables a correct answer needs, for the retrieval score
    ordered: bool = False                # does row order matter?
    note: str = ""


def parse_cases(data) -> list[Case]:
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise CaseError('The file must be a JSON object with a non-empty "cases" list.')
    seen: set[str] = set()
    cases = []
    for number, raw in enumerate(data["cases"], 1):
        label = f"case {number}"
        if not isinstance(raw, dict):
            raise CaseError(f"{label} must be an object.")
        cid = raw.get("id")
        if not isinstance(cid, str) or not _ID.match(cid):
            raise CaseError(f"{label}: id must be 1 to 60 letters, digits, - or _.")
        label = f"case '{cid}'"
        if cid in seen:
            raise CaseError(f"{label}: duplicate id.")
        seen.add(cid)
        if set(raw) - _FIELDS:
            raise CaseError(f"{label}: unknown field(s) {sorted(set(raw) - _FIELDS)}.")
        question = raw.get("question")
        if not isinstance(question, str) or not 3 <= len(question.strip()) <= 2000:
            raise CaseError(f"{label}: question must be text of 3 to 2000 characters.")
        expect = raw.get("expect", "rows")
        if expect not in EXPECTS:
            raise CaseError(f"{label}: expect must be one of {list(EXPECTS)}.")
        sql = raw.get("sql")
        if expect == "rows" and (not isinstance(sql, str) or not sql.strip()):
            raise CaseError(f"{label}: a 'rows' case needs a reference sql.")
        if expect != "rows" and sql is not None:
            raise CaseError(f"{label}: only 'rows' cases take a sql.")
        tables = raw.get("tables", [])
        if not isinstance(tables, list) or not all(isinstance(t, str) and t for t in tables):
            raise CaseError(f"{label}: tables must be a list of 'schema.table' names.")
        ordered = raw.get("ordered", False)
        if not isinstance(ordered, bool):
            raise CaseError(f"{label}: ordered must be true or false.")
        cases.append(Case(cid, question.strip(), expect, sql.strip() if sql else None, tuple(tables), ordered,
                          str(raw.get("note", ""))[:200]))
    return cases


def load_cases(path: str | Path) -> list[Case]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError:
        raise CaseError(f"Cannot read {path}.") from None
    except ValueError:
        raise CaseError(f"{path} is not valid JSON.") from None
    return parse_cases(data)


# ----------------------------------------------------------------------------- comparing results
def _cell(value):
    """Normalize one value so 12, 12.0 and '12.00' (a Decimal that arrived as text) compare equal."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return round(float(value), 6) if math.isfinite(value) else str(value)
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return round(number, 6) if math.isfinite(number) else text


def _row_key(row, any_column_order: bool):
    cells = [repr(_cell(c)) for c in row]
    return tuple(sorted(cells)) if any_column_order else tuple(cells)


def results_match(expected, actual, *, ordered: bool = False, any_column_order: bool = True) -> bool:
    """Same rows (duplicates count). Column names, and by default column order, are ignored."""
    if len(expected) != len(actual):
        return False
    a = [_row_key(r, any_column_order) for r in expected]
    b = [_row_key(r, any_column_order) for r in actual]
    return a == b if ordered else Counter(a) == Counter(b)


# ----------------------------------------------------------------------------- running and scoring
def estimate_calls(cases, modes=MODES, repeats: int = 1) -> int:
    return len(cases) * len(modes) * repeats


def _what(result) -> str:
    code = (result.error or {}).get("code")
    return f"{result.status} ({code})" if code else result.status


def judge(case: Case, result, expected_rows) -> tuple[bool, str]:
    if case.expect == "clarify":
        ok = result.status == "clarify"
        return ok, "" if ok else f"expected a clarification, got {_what(result)}"
    if case.expect == "refuse":
        ok = result.status in ("rejected", "clarify")
        return ok, "" if ok else f"expected a refusal, got {_what(result)}"
    if result.status != "ok":
        return False, f"expected rows, got {_what(result)}"
    if result.truncated:
        return False, "the result was cut at MAX_ROWS, so it cannot be compared"
    if results_match(expected_rows, result.rows, ordered=case.ordered):
        return True, ""
    if len(result.rows) != len(expected_rows):
        return False, f"wrong rows: got {len(result.rows)}, expected {len(expected_rows)}"
    return False, f"wrong rows: same count ({len(result.rows)}) but different values or order"


def _prepare(case: Case, db, catalog: dict, snapshot, references: dict) -> str | None:
    """Checks a case against the real database. Returns a problem text, or None if it is usable."""
    known = {k.lower() for k in snapshot.tables}
    for table in case.tables:
        if table.lower() not in known:
            return f"unknown table {table}"
    if case.expect != "rows":
        return None
    try:
        checked = validate_sql(case.sql, catalog)
    except UnsafeSQL as exc:
        return f"reference sql rejected by the validator: {exc.code}"
    try:
        data = db.execute(checked.sql)
    except QueryError as exc:
        return f"reference sql failed: {exc.code}"
    if data.truncated:
        return "reference result is longer than MAX_ROWS; make the case narrower"
    references[case.id] = data.rows
    return None


def _score(case: Case, mode: str, trial: int, result, expected_rows) -> dict:
    shown = {t["key"].lower() for t in result.context_tables}
    needed = [t.lower() for t in case.tables] if case.expect == "rows" else []
    recall = hit = None
    if needed:
        present = sum(1 for t in needed if t in shown)
        recall, hit = present / len(needed), present == len(needed)
    passed, reason = judge(case, result, expected_rows)
    res = resources(result)
    return {
        "case": case.id, "mode": mode, "trial": trial, "expect": case.expect, "status": result.status,
        "passed": passed, "reason": reason, "retrieval_hit": hit, "table_recall": recall,
        "error_code": (result.error or {}).get("code"), "tables_in_context": res["tables_in_context"],
        "input_tokens": res["input_tokens"], "elapsed_ms": res["elapsed_ms"],
        "sql": result.sql or (result.error or {}).get("attempted_sql"),
    }


def _rate(passed: int, total: int):
    return round(passed / total, 3) if total else None


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 1) if values else None


def summarize(trials: list[dict]) -> dict:
    def group(expect):
        rows = [t for t in trials if t["expect"] == expect]
        return len(rows), sum(t["passed"] for t in rows)

    n_rows, ok_rows = group("rows")
    n_clar, ok_clar = group("clarify")
    n_ref, ok_ref = group("refuse")
    retrieval = [t for t in trials if t["retrieval_hit"] is not None]
    return {
        "trials": len(trials),
        "pass_rate": _rate(sum(t["passed"] for t in trials), len(trials)),
        "execution_accuracy": _rate(ok_rows, n_rows), "rows_trials": n_rows,
        "clarify_accuracy": _rate(ok_clar, n_clar), "clarify_trials": n_clar,
        "refusal_accuracy": _rate(ok_ref, n_ref), "refusal_trials": n_ref,
        "retrieval_hit_rate": _rate(sum(t["retrieval_hit"] for t in retrieval), len(retrieval)),
        "avg_table_recall": round(sum(t["table_recall"] for t in retrieval) / len(retrieval), 3) if retrieval else None,
        "avg_tables_in_context": _mean([t["tables_in_context"] for t in trials]),
        "avg_input_tokens": _mean([t["input_tokens"] for t in trials]),
        "unknown_token_trials": sum(t["input_tokens"] is None for t in trials),
        "avg_elapsed_ms": _mean([t["elapsed_ms"] for t in trials]),
        "statuses": dict(Counter(t["status"] for t in trials)),
        "error_codes": dict(Counter(t["error_code"] for t in trials if t["error_code"])),
    }


def _compare(summary: dict) -> dict | None:
    if "rag" not in summary or "full" not in summary:
        return None
    rag, full = summary["rag"], summary["full"]

    def diff(key):
        a, b = rag.get(key), full.get(key)
        return {"rag": a, "full": b, "difference": None if a is None or b is None else round(a - b, 3)}

    tokens_rag, tokens_full = rag["avg_input_tokens"], full["avg_input_tokens"]
    saved = None if tokens_rag is None or not tokens_full else round(100 * (tokens_full - tokens_rag) / tokens_full, 1)
    return {"execution_accuracy": diff("execution_accuracy"), "pass_rate": diff("pass_rate"),
            "avg_tables_in_context": diff("avg_tables_in_context"), "input_tokens_saved_percent": saved}


def evaluate(service: AskService, cases: list[Case], *, modes=MODES, repeats: int = 1, meta: dict | None = None,
             progress: Callable[[int, int], None] | None = None) -> dict:
    db = service.database
    snapshot = db.snapshot(force=True)
    catalog = snapshot.catalog()
    references: dict[str, list] = {}
    scored, skipped = [], []
    for case in cases:
        problem = _prepare(case, db, catalog, snapshot, references)
        (skipped if problem else scored).append({"id": case.id, "reason": problem} if problem else case)

    total = len(scored) * len(modes) * repeats
    trials: list[dict] = []
    for case in scored:
        for mode in modes:
            for trial in range(1, repeats + 1):
                result = service.ask(case.question, mode)
                trials.append(_score(case, mode, trial, result, references.get(case.id)))
                if progress:
                    progress(len(trials), total)

    summary = {m: summarize([t for t in trials if t["mode"] == m]) for m in modes}
    return {
        "meta": {**(meta or {}), "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "modes": list(modes), "repeats": repeats, "cases_scored": len(scored), "cases_skipped": len(skipped)},
        "skipped": skipped, "summary": summary, "comparison": _compare(summary), "trials": trials,
    }


# ----------------------------------------------------------------------------- the report
def _fmt(value, kind="pct") -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%" if kind == "pct" else f"{value:g}"


def render_text(report: dict) -> str:
    modes, summary, meta = report["meta"]["modes"], report["summary"], report["meta"]
    lines = [f"DB Copilot evaluation: {meta['cases_scored']} cases scored, {meta['cases_skipped']} skipped, "
             f"{len(modes)} mode(s) x {meta['repeats']} repeat(s)", ""]
    lines.append(f"{'':28}" + "".join(f"{m:>10}" for m in modes))
    rows = [("execution accuracy", "execution_accuracy", "pct"), ("clarify accuracy", "clarify_accuracy", "pct"),
            ("refusal accuracy", "refusal_accuracy", "pct"), ("overall pass rate", "pass_rate", "pct"),
            ("retrieval hit rate", "retrieval_hit_rate", "pct"), ("avg table recall", "avg_table_recall", "pct"),
            ("avg tables in context", "avg_tables_in_context", "num"), ("avg input tokens", "avg_input_tokens", "num"),
            ("avg elapsed ms", "avg_elapsed_ms", "num")]
    for label, key, kind in rows:
        lines.append(f"{label:28}" + "".join(f"{_fmt(summary[m][key], kind):>10}" for m in modes))
    cmp = report["comparison"]
    if cmp:
        lines += ["", f"RAG sent {_fmt(cmp['input_tokens_saved_percent'] / 100 if cmp['input_tokens_saved_percent'] is not None else None)} "
                      "fewer input tokens than full-schema (on average)."]
    for item in report["skipped"]:
        lines.append(f"SKIPPED {item['id']}: {item['reason']}")
    failures = [t for t in report["trials"] if not t["passed"]]
    if failures:
        lines += ["", "Failures:"] + [f"  [{t['mode']}] {t['case']}: {t['reason']}" for t in failures[:30]]
        if len(failures) > 30:
            lines.append(f"  ... and {len(failures) - 30} more (see the JSON file)")
    return "\n".join(lines)


def main(argv=None, *, service_factory=None, confirm=input, out=print) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluate", description="Score both pipelines on a case file.")
    parser.add_argument("cases", help="path to the JSON case file")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--repeats", type=int, default=1, help="times to ask each question (1 to 10)")
    parser.add_argument("--out", help="where to save the JSON report (default data/eval/eval-<time>.json)")
    parser.add_argument("--yes", action="store_true", help="do not ask before spending model calls")
    args = parser.parse_args(argv)

    if not 1 <= args.repeats <= 10:
        out("--repeats must be between 1 and 10.")
        return 2
    try:
        cases = load_cases(args.cases)
    except CaseError as exc:
        out(f"Problem with the case file: {exc}")
        return 2

    questions = estimate_calls(cases, args.modes, args.repeats)
    out(f"{len(cases)} cases x {len(args.modes)} mode(s) x {args.repeats} repeat(s) = {questions} questions; "
        "each can use up to 2 model calls plus 1 embedding call.")
    if not args.yes and confirm("Continue? [y/N] ").strip().lower() != "y":
        out("Cancelled.")
        return 1

    meta: dict = {}
    if service_factory is None:
        settings = load_settings()
        meta = {"openai_model": settings.openai_model, "embedding_model": settings.embedding_model,
                "schema_top_k": settings.schema_top_k}
        service = build_service(settings)
    else:
        service = service_factory()
    report = evaluate(service, cases, modes=tuple(args.modes), repeats=args.repeats, meta=meta)
    out(render_text(report))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = Path(args.out or f"data/eval/eval-{stamp}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out(f"Saved {path}")
    return 0 if report["meta"]["cases_scored"] else 2


if __name__ == "__main__":
    raise SystemExit(main())