import assert from "node:assert/strict";
import { test } from "node:test";

import {
  badge, cellText, comparisonRows, describeFailure, differenceText, isResult, listOrNone, number,
} from "../../app/static/format.js";

test("number formats with thousands separators and never invents a value", () => {
  assert.equal(number(1234567), "1,234,567");
  assert.equal(number(0), "0");
  assert.equal(number(null), "unknown");
  assert.equal(number(undefined), "unknown");
});

test("cellText: NULL is marked, everything else becomes text", () => {
  assert.deepEqual(cellText(null), { text: "NULL", isNull: true, full: null });
  assert.equal(cellText(undefined).isNull, true);
  assert.equal(cellText("NULL").isNull, false);                 // the word NULL in a text column is not a missing value
  assert.equal(cellText(true).text, "true");
  assert.equal(cellText(12.5).text, "12.5");
  assert.equal(cellText({ a: 1 }).text, '{"a":1}');
  assert.deepEqual(cellText("short"), { text: "short", isNull: false, full: null });
});

test("cellText shortens very long text and keeps the full text for the tooltip", () => {
  const cell = cellText("x".repeat(600));
  assert.equal(cell.text.length, 500);
  assert.ok(cell.text.endsWith("…"));
  assert.equal(cell.full.length, 600);
});

test("badge names each status and survives an unknown one", () => {
  assert.deepEqual(badge("ok"), { text: "Answered", className: "badge badge-ok" });
  assert.equal(badge("clarify").text, "Needs more detail");
  assert.equal(badge("rejected").text, "Refused, not run");
  assert.equal(badge("error").className, "badge badge-error");
  assert.equal(badge("surprise").text, "Unknown");
});

test("isResult tells an answer from an authentication or rate-limit error", () => {
  assert.equal(isResult({ mode: "rag", status: "ok" }), true);
  assert.equal(isResult({ status: "error", error: { code: "UNAUTHORIZED" } }), false);
  assert.equal(isResult(null), false);
  assert.equal(isResult([]), false);
  assert.equal(isResult("text"), false);
});

test("describeFailure gives a useful sentence for each situation", () => {
  assert.match(describeFailure(401, null, null), /API key/);
  assert.equal(describeFailure(429, null, "7"), "Too many requests. Try again in 7 seconds.");
  assert.equal(describeFailure(429, null, null), "Too many requests. Try again shortly.");
  assert.match(describeFailure(422, { detail: [{}] }, null), /3 to 2000/);
  assert.equal(describeFailure(502, { error: { code: "MODEL_ERROR", message: "The language model request failed." } }, null),
    "The language model request failed. (MODEL_ERROR)");
  assert.equal(describeFailure(500, null, null), "The server had a problem. Try again.");
  assert.equal(describeFailure(404, null, null), "The request failed (HTTP 404).");
});

test("differenceText: positive means RAG used less", () => {
  assert.equal(differenceText(3128, 79.4), "3,128 less with RAG (79.4%)");
  assert.equal(differenceText(-100, -33.3), "100 more with RAG (33.3%)");
  assert.equal(differenceText(0, 0), "same");
  assert.equal(differenceText(null, null), "unknown");
  assert.equal(differenceText(5, null), "5 less with RAG");
});

test("comparisonRows keeps a fixed order and shows unknown for anything missing", () => {
  const rows = comparisonRows({ input_tokens: { rag: 812, full: 3940, saved: 3128, saved_percent: 79.4 }, llm_calls: { rag: null, full: 1, saved: null, saved_percent: null } });
  assert.equal(rows.length, 11);
  assert.deepEqual(rows.map((r) => r.key).slice(0, 3), ["elapsed_ms", "llm_calls", "input_tokens"]);
  const tokens = rows.find((r) => r.key === "input_tokens");
  assert.deepEqual([tokens.rag, tokens.full, tokens.difference], ["812", "3,940", "3,128 less with RAG (79.4%)"]);
  const calls = rows.find((r) => r.key === "llm_calls");
  assert.deepEqual([calls.rag, calls.full, calls.difference], ["unknown", "1", "unknown"]);
  assert.equal(rows.find((r) => r.key === "schema_chars").rag, "unknown");
  assert.equal(comparisonRows(undefined).length, 11);
});

test("listOrNone", () => {
  assert.equal(listOrNone(["a", "b"]), "a, b");
  assert.equal(listOrNone([]), "none");
  assert.equal(listOrNone(undefined), "none");
});