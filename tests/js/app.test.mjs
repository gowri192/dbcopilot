import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { JSDOM } from "jsdom";

import { createApp } from "../../app/static/app.js";

const HTML = readFileSync(new URL("../../app/static/index.html", import.meta.url), "utf8");
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

const resources = { elapsed_ms: 10, attempts: 1, llm_calls: 1, input_tokens: 100, output_tokens: 20, embedding_calls: 0,
                    tables_in_context: 2, total_tables: 5, cache_hits: [] };
const answer = (mode = "rag", extra = {}) => ({
  mode, status: "ok", sql: "SELECT 1 AS x", explanation: "One.", columns: ["x"], rows: [[1]], truncated: false,
  tables: ["dbo.A"], context_tables: [], resources, error: null, missing: [], ...extra,
});

function response(status, body, headers = {}) {
  return {
    status, ok: status >= 200 && status < 300,
    headers: { get: (name) => headers[name] ?? null },
    json: async () => { if (body === undefined) throw new SyntaxError("not json"); return body; },
  };
}

function start(handler, copy = null) {
  const window = new JSDOM(HTML, { url: "http://localhost/" }).window;
  const calls = [];
  const fetch = async (url, init) => { calls.push({ url, init, body: JSON.parse(init.body) }); return handler(url, init); };
  const app = createApp({ document: window.document, fetch, copy });
  const doc = window.document;
  return {
    window, doc, calls, app,
    ask: async (text, mode) => {
      doc.getElementById("question").value = text;
      if (mode) doc.querySelector(`input[name="mode"][value="${mode}"]`).checked = true;
      await app.submit();
    },
    status: () => doc.getElementById("status").textContent,
    results: () => doc.getElementById("results"),
  };
}

test("the page has the controls the script needs", () => {
  const { doc } = start(() => response(200, answer()));
  for (const id of ["ask-form", "question", "counter", "api-key", "key-details", "submit", "status", "results"]) {
    assert.ok(doc.getElementById(id), `missing #${id}`);
  }
  assert.equal(doc.querySelector('input[name="mode"]:checked').value, "compare");
  assert.equal(doc.getElementById("api-key").type, "password");
});

test("RAG: one POST to /api/ask with the question and mode, then a card", async () => {
  const t = start(() => response(200, answer("rag"), { "X-Request-ID": "abc123def456" }));
  await t.ask("  top customers by spend  ", "rag");
  assert.equal(t.calls.length, 1);
  assert.equal(t.calls[0].url, "/api/ask");
  assert.equal(t.calls[0].init.method, "POST");
  assert.deepEqual(t.calls[0].body, { question: "top customers by spend", mode: "rag" });
  assert.equal(t.calls[0].init.headers["Content-Type"], "application/json");
  assert.equal("X-API-Key" in t.calls[0].init.headers, false);                 // no key typed, no key sent
  assert.equal(t.results().querySelectorAll("article.card").length, 1);
  assert.match(t.results().textContent, /Request id: abc123def456/);
  assert.equal(t.status(), "Answer ready.");
  assert.equal(t.doc.getElementById("submit").disabled, false);
});

test("Full mode sends mode full", async () => {
  const t = start(() => response(200, answer("full")));
  await t.ask("anything at all", "full");
  assert.deepEqual(t.calls[0].body, { question: "anything at all", mode: "full" });
  assert.match(t.results().querySelector("h3").textContent, /Full-schema/);
});

test("Compare is the default: one POST to /api/compare and two tabs", async () => {
  const payload = { rag: answer("rag"), full: answer("full"), comparison: { cache_hits: { rag: [], full: [] } } };
  const t = start(() => response(200, payload, { "X-Request-ID": "req9" }));
  await t.ask("compare these please");
  assert.equal(t.calls[0].url, "/api/compare");
  assert.deepEqual(t.calls[0].body, { question: "compare these please" });
  assert.equal(t.results().querySelectorAll('[role="tab"]').length, 2);
  assert.equal(t.results().querySelectorAll("article.card").length, 2);
  assert.equal(t.status(), "Both pipelines finished.");
});

test("the API key is sent as a header only when typed, and is never stored", async () => {
  const t = start(() => response(200, answer()));
  t.doc.getElementById("api-key").value = "  my-secret-key-123456  ";
  await t.ask("a fine question", "rag");
  assert.equal(t.calls[0].init.headers["X-API-Key"], "my-secret-key-123456");
  assert.equal(JSON.stringify(t.calls[0].body).includes("secret"), false);        // not in the body
  assert.equal(t.window.localStorage.length, 0);
  assert.equal(t.window.sessionStorage.length, 0);
  assert.equal(t.doc.cookie, "");
  assert.equal(t.doc.documentElement.outerHTML.includes("my-secret-key-123456"), false);   // typed value is not in the markup
});

test("a question that is too short never reaches the server", async () => {
  const t = start(() => response(200, answer()));
  await t.ask("hi", "rag");
  assert.equal(t.calls.length, 0);
  assert.match(t.status(), /3 to 2000/);
  assert.equal(t.doc.activeElement.id, "question");
});

test("401 asks for the API key, opens its section and focuses it", async () => {
  const t = start(() => response(401, { status: "error", error: { code: "UNAUTHORIZED", message: "A valid API key is required." } }));
  await t.ask("a fine question", "rag");
  assert.match(t.status(), /API key/);
  assert.equal(t.doc.getElementById("key-details").open, true);
  assert.equal(t.doc.activeElement.id, "api-key");
  assert.equal(t.results().children.length, 0);
});

test("429 tells the person how long to wait", async () => {
  const t = start(() => response(429, { status: "error", error: { code: "RATE_LIMITED", message: "Too many requests." } }, { "Retry-After": "7" }));
  await t.ask("a fine question", "compare");
  assert.equal(t.status(), "Too many requests. Try again in 7 seconds.");
  assert.equal(t.results().children.length, 0);
});

test("a refused answer (HTTP 422) is shown as a card, not as a failure", async () => {
  const body = answer("rag", { status: "rejected", sql: null, columns: [], rows: [], explanation: "", error: { code: "NOT_SELECT", message: "Only a single read-only SELECT query is allowed.", attempted_sql: "DELETE FROM dbo.A" } });
  const t = start(() => response(422, body));
  await t.ask("delete everything", "rag");
  assert.equal(t.results().querySelector(".badge-rejected").textContent, "Refused, not run");
  assert.equal(t.status(), "The query was refused and nothing was run.");
});

test("an answer-level error (HTTP 502) is also shown as a card", async () => {
  const t = start(() => response(502, answer("rag", { status: "error", sql: null, error: { code: "MODEL_ERROR", message: "The language model request failed." } })));
  await t.ask("a fine question", "rag");
  assert.match(t.results().textContent, /language model request failed.*MODEL_ERROR/);
});

test("a server that cannot be reached, a timeout and a non-JSON reply each get a plain message", async () => {
  let t = start(() => { throw new TypeError("fetch failed"); });
  await t.ask("a fine question", "rag");
  assert.equal(t.status(), "Could not reach the server. Is it running?");
  assert.equal(t.doc.getElementById("submit").disabled, false);

  t = start(() => { const e = new Error("aborted"); e.name = "AbortError"; throw e; });
  await t.ask("a fine question", "rag");
  assert.equal(t.status(), "The request took too long and was stopped.");

  t = start(() => response(500, undefined));
  await t.ask("a fine question", "rag");
  assert.equal(t.status(), "The server had a problem. Try again.");
});

test("asking twice at once sends one request and the button is disabled meanwhile", async () => {
  let release;
  const t = start(() => new Promise((resolve) => { release = () => resolve(response(200, answer())); }));
  const first = t.ask("a fine question", "rag");
  await settle();
  assert.equal(t.doc.getElementById("submit").disabled, true);
  assert.equal(t.status(), "Working…");
  await t.app.submit();                                                           // ignored: already busy
  assert.equal(t.calls.length, 1);
  release();
  await first;
  assert.equal(t.doc.getElementById("submit").disabled, false);
  assert.equal(t.results().querySelectorAll("article.card").length, 1);
});

test("Ctrl+Enter submits, plain Enter does not, and the counter follows typing", async () => {
  const t = start(() => response(200, answer()));
  const box = t.doc.getElementById("question");
  box.value = "a fine question";
  box.dispatchEvent(new t.window.Event("input", { bubbles: true }));
  assert.equal(t.doc.getElementById("counter").textContent, "15 / 2000");
  box.dispatchEvent(new t.window.KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
  await settle();
  assert.equal(t.calls.length, 0);
  t.doc.querySelector('input[name="mode"][value="rag"]').checked = true;
  box.dispatchEvent(new t.window.KeyboardEvent("keydown", { key: "Enter", ctrlKey: true, bubbles: true, cancelable: true }));
  await settle();
  assert.equal(t.calls.length, 1);
});

test("the form's own submit event is handled without reloading the page", async () => {
  const t = start(() => response(200, answer()));
  t.doc.getElementById("question").value = "a fine question";
  t.doc.querySelector('input[name="mode"][value="rag"]').checked = true;
  const event = new t.window.Event("submit", { bubbles: true, cancelable: true });
  t.doc.getElementById("ask-form").dispatchEvent(event);
  await settle();
  assert.equal(event.defaultPrevented, true);
  assert.equal(t.calls.length, 1);
});

test("the copy button is wired to the copy function the page was given", async () => {
  const copied = [];
  const t = start(() => response(200, answer()), async (text) => { copied.push(text); });
  await t.ask("a fine question", "rag");
  [...t.results().querySelectorAll("button")].find((b) => b.textContent === "Copy SQL").click();
  await settle();
  assert.deepEqual(copied, ["SELECT 1 AS x"]);
});