import assert from "node:assert/strict";
import { test } from "node:test";

import { JSDOM } from "jsdom";

import { renderCompare, renderComparison, renderResult, renderRows } from "../../app/static/render.js";

const EVIL = [
  "<img src=x onerror=alert(1)>", "<script>alert(1)</script>", '"><svg onload=alert(1)>', "javascript:alert(1)",
  "<iframe src=//evil.example></iframe>",
];

function page() {
  const window = new JSDOM("<!doctype html><body><div id='root'></div></body>").window;
  return { window, doc: window.document, root: window.document.getElementById("root") };
}

const resources = { elapsed_ms: 412, attempts: 1, llm_calls: 1, input_tokens: 812, output_tokens: 64, embedding_calls: 0,
                    tables_in_context: 2, total_tables: 9, cache_hits: ["schema_embeddings"] };

const okResult = (extra = {}) => ({
  mode: "rag", status: "ok", sql: "SELECT c.name, SUM(o.total) AS spend FROM dbo.Orders o", explanation: "Spend per customer.",
  columns: ["name", "spend"], rows: [["Ann", 30.5], ["Bob", null]], truncated: false, tables: ["dbo.Customers", "dbo.Orders"],
  context_tables: [{ key: "dbo.Orders", reason: "match", score: 0.33 }, { key: "dbo.Customers", reason: "parent", score: null }],
  resources, error: null, missing: [], ...extra,
});

// ---------------------------------------------------------------- the table of rows
test("renderRows builds a real table with headers, NULL marking and a row count", () => {
  const { doc, root } = page();
  root.append(...renderRows(doc, ["name", "spend"], [["Ann", 30.5], ["Bob", null]], false));
  assert.deepEqual([...root.querySelectorAll("th")].map((th) => th.textContent), ["name", "spend"]);
  const cells = [...root.querySelectorAll("tbody td")];
  assert.deepEqual(cells.map((c) => c.textContent), ["Ann", "30.5", "Bob", "NULL"]);
  assert.equal(cells[1].className, "num");
  assert.equal(cells[3].className, "null");
  assert.equal(root.querySelector(".small").textContent, "2 rows");
  assert.equal(root.querySelector(".notice"), null);
});

test("renderRows says when more rows exist and handles a single row", () => {
  const { doc, root } = page();
  root.append(...renderRows(doc, ["n"], [[1]], true));
  assert.equal(root.querySelector(".small").textContent, "1 row");
  assert.match(root.querySelector(".notice").textContent, /More rows exist/);
});

// ---------------------------------------------------------------- one card per status
test("an answered card shows the SQL, tables, rows, context and cost", () => {
  const { doc, root } = page();
  root.append(renderResult(doc, okResult(), { requestId: "abc123def456" }));
  assert.match(root.querySelector("h3").textContent, /RAG pipeline/);
  assert.equal(root.querySelector(".badge-ok").textContent, "Answered");
  assert.equal(root.querySelector("pre code").textContent, okResult().sql);
  assert.deepEqual([...root.querySelectorAll(".chips")[0].children].map((li) => li.textContent), ["dbo.Customers", "dbo.Orders"]);
  assert.match(root.textContent, /Tables the model saw \(2\)/);
  assert.match(root.textContent, /dbo\.Orders \(match, score 0\.33\)/);
  assert.match(root.textContent, /dbo\.Customers \(parent\)/);
  const cost = root.querySelector(".meta:last-of-type").textContent;
  assert.match(cost, /Time412 ms/);
  assert.match(cost, /Tables shown2 of 9/);
  assert.match(cost, /Cache hitsschema_embeddings/);
  assert.match(root.textContent, /Request id: abc123def456/);
});

test("a clarification lists what the model needs and shows no SQL", () => {
  const { doc, root } = page();
  root.append(renderResult(doc, { mode: "full", status: "clarify", explanation: "Which month?", missing: ["Which month?", "Which region?"], context_tables: [], resources }));
  assert.match(root.querySelector("h3").textContent, /Full-schema pipeline/);
  assert.equal(root.querySelector(".badge-clarify").textContent, "Needs more detail");
  assert.deepEqual([...root.querySelectorAll("ul li")].map((li) => li.textContent), ["Which month?", "Which region?"]);
  assert.equal(root.querySelector("pre"), null);
});

test("a refused answer shows the rejected SQL as never run", () => {
  const { doc, root } = page();
  root.append(renderResult(doc, { mode: "rag", status: "rejected", error: { code: "NOT_SELECT", message: "Only a single read-only SELECT query is allowed.", attempted_sql: "DELETE FROM dbo.Orders" } }));
  assert.equal(root.querySelector(".badge-rejected").textContent, "Refused, not run");
  assert.match(root.textContent, /Rejected SQL \(never run\)/);
  assert.equal(root.querySelector("pre code").textContent, "DELETE FROM dbo.Orders");
  assert.match(root.querySelector(".notice").textContent, /NOT_SELECT/);
});

test("an error card shows the code and message without any SQL block", () => {
  const { doc, root } = page();
  root.append(renderResult(doc, { mode: "rag", status: "error", error: { code: "TIMEOUT", message: "The query took too long and was stopped." } }));
  assert.equal(root.querySelector(".badge-error").textContent, "Error");
  assert.match(root.querySelector(".notice").textContent, /too long.*TIMEOUT/);
  assert.equal(root.querySelector("pre"), null);
});

// ---------------------------------------------------------------- hostile data
test("hostile text from the server becomes text, never elements or attributes", () => {
  const { doc, root } = page();
  const [img, script, svg, js, iframe] = EVIL;
  root.append(
    renderResult(doc, okResult({
      explanation: img, sql: script, columns: [svg, js], rows: [[iframe, "x".repeat(600) + img]], tables: [img],
      context_tables: [{ key: script, reason: svg, score: 0.1 }], missing: [iframe],
    })),
    renderResult(doc, { mode: "full", status: "rejected", error: { code: svg, message: img, attempted_sql: script } }),
    renderResult(doc, { mode: "rag", status: "clarify", explanation: iframe, missing: [script, img] }),
  );
  assert.equal(root.querySelector("img, script, svg, iframe, object, embed, link, style, base, form"), null);
  assert.equal(root.querySelector("[href], [src], [srcdoc], [action], [formaction]"), null);
  for (const node of root.querySelectorAll("*")) {
    for (const attr of node.attributes) assert.ok(!attr.name.startsWith("on"), `unexpected attribute ${attr.name}`);
  }
  for (const text of EVIL) assert.ok(root.textContent.includes(text), `${text} should appear as visible text`);
  assert.ok(root.innerHTML.includes("&lt;img src=x onerror=alert(1)&gt;"));
});

test("the tooltip attribute is the only place data is allowed, and it is just text", () => {
  const { doc, root } = page();
  root.append(...renderRows(doc, ["c"], [[EVIL[0] + "y".repeat(600)]], false));
  const cell = root.querySelector("tbody td");
  assert.ok(cell.getAttribute("title").startsWith(EVIL[0]));
  assert.equal(cell.children.length, 0);
});

// ---------------------------------------------------------------- the copy button
test("copy hands over the SQL and reports success or failure", async () => {
  const { doc, root } = page();
  const copied = [];
  root.append(renderResult(doc, okResult(), { copy: async (text) => { copied.push(text); } }));
  const button = [...root.querySelectorAll("button")].find((b) => b.textContent === "Copy SQL");
  button.click();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(copied, [okResult().sql]);
  assert.equal(button.textContent, "Copied");

  const second = page();
  second.root.append(renderResult(second.doc, okResult(), { copy: async () => { throw new Error("blocked"); } }));
  const b2 = second.root.querySelector("button");
  b2.click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(b2.textContent, "Copy failed");
  assert.equal(page().root.querySelector("button"), null);
  const none = page(); none.root.append(renderResult(none.doc, okResult()));
  assert.equal(none.root.querySelector("button"), null);                         // no copy function, no button
});

// ---------------------------------------------------------------- the comparison and the tabs
const comparison = {
  input_tokens: { rag: 812, full: 3940, saved: 3128, saved_percent: 79.4 },
  llm_calls: { rag: 1, full: null, saved: null, saved_percent: null },
  cache_hits: { rag: ["schema_embeddings"], full: [] },
};

test("the comparison table lists each measure with RAG, full and the difference", () => {
  const { doc, root } = page();
  root.append(renderComparison(doc, comparison));
  assert.deepEqual([...root.querySelectorAll("thead th")].map((t) => t.textContent), ["Measure", "RAG", "Full schema", "Difference"]);
  const row = (label) => [...root.querySelectorAll("tbody tr")].find((r) => r.querySelector("th").textContent === label);
  assert.deepEqual([...row("Input tokens").children].map((c) => c.textContent), ["Input tokens", "812", "3,940", "3,128 less with RAG (79.4%)"]);
  assert.deepEqual([...row("Model calls").children].map((c) => c.textContent), ["Model calls", "1", "unknown", "unknown"]);
  assert.deepEqual([...row("Cache hits").children].map((c) => c.textContent), ["Cache hits", "schema_embeddings", "none", ""]);
});

function mountCompare() {
  const p = page();
  p.window.document.body.append(p.root);
  p.root.append(renderCompare(p.doc, { rag: okResult(), full: okResult({ mode: "full" }), comparison }, { requestId: "req1" }));
  return p;
}

test("compare view has accessible tabs and starts on Answers", () => {
  const { root } = mountCompare();
  const tabs = [...root.querySelectorAll('[role="tab"]')];
  assert.deepEqual(tabs.map((t) => t.textContent), ["Answers", "Comparison"]);
  assert.deepEqual(tabs.map((t) => t.getAttribute("aria-selected")), ["true", "false"]);
  assert.equal(root.querySelector("#panel-answers").hidden, false);
  assert.equal(root.querySelector("#panel-comparison").hidden, true);
  assert.equal(root.querySelector('[role="tablist"]').getAttribute("aria-label"), "Results view");
  assert.equal(root.querySelectorAll("#panel-answers article.card").length, 2);
  assert.match(root.textContent, /Request id: req1/);
});

test("clicking a tab switches the panels and the selection", () => {
  const { root } = mountCompare();
  root.querySelector("#tab-comparison").click();
  assert.equal(root.querySelector("#panel-comparison").hidden, false);
  assert.equal(root.querySelector("#panel-answers").hidden, true);
  assert.equal(root.querySelector("#tab-comparison").getAttribute("aria-selected"), "true");
  assert.equal(root.querySelector("#tab-answers").getAttribute("tabindex"), "-1");
});

test("arrow keys, Home and End move between tabs and focus follows", () => {
  const { window, root } = mountCompare();
  const press = (key) => root.querySelector("#tab-answers").dispatchEvent(new window.KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
  press("ArrowRight");
  assert.equal(window.document.activeElement.id, "tab-comparison");
  root.querySelector("#tab-comparison").dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }));
  assert.equal(window.document.activeElement.id, "tab-answers");                    // wraps around
  root.querySelector("#tab-answers").dispatchEvent(new window.KeyboardEvent("keydown", { key: "End", bubbles: true, cancelable: true }));
  assert.equal(window.document.activeElement.id, "tab-comparison");
  root.querySelector("#tab-comparison").dispatchEvent(new window.KeyboardEvent("keydown", { key: "Home", bubbles: true, cancelable: true }));
  assert.equal(window.document.activeElement.id, "tab-answers");
  const other = new window.KeyboardEvent("keydown", { key: "x", bubbles: true, cancelable: true });
  root.querySelector("#tab-answers").dispatchEvent(other);
  assert.equal(other.defaultPrevented, false);
});