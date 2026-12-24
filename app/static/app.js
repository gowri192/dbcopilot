// Wires the page to the API. Everything it needs comes in through createApp, so tests can pass fakes.
import { describeFailure, isResult } from "./format.js";
import { renderCompare, renderResult } from "./render.js";

const MIN_QUESTION = 3;
const MAX_QUESTION = 2000;
const TIMEOUT_MS = 120000;

export function createApp({ document: doc, fetch: fetchFn, copy = null }) {
  const $ = (id) => doc.getElementById(id);
  const results = $("results");
  let busy = false;

  const setStatus = (text) => { $("status").textContent = text; };
  const selectedMode = () => doc.querySelector('input[name="mode"]:checked').value;

  function setBusy(value) {
    busy = value;
    $("submit").disabled = value;
    results.setAttribute("aria-busy", value ? "true" : "false");
    if (value) { results.replaceChildren(); setStatus("Working…"); }
  }

  async function send(path, payload) {
    const headers = { "Content-Type": "application/json" };
    const key = $("api-key").value.trim();
    if (key) headers["X-API-Key"] = key;                       // sent as a header only; never stored anywhere
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    try {
      const response = await fetchFn(path, { method: "POST", headers, body: JSON.stringify(payload), signal: controller.signal });
      let body = null;
      try { body = await response.json(); } catch { body = null; }
      return { status: response.status, body, retryAfter: response.headers.get("Retry-After"), requestId: response.headers.get("X-Request-ID") };
    } finally {
      clearTimeout(timer);
    }
  }

  function showFailure(outcome) {
    results.replaceChildren();
    setStatus(describeFailure(outcome.status, outcome.body, outcome.retryAfter));
    if (outcome.status === 401) { $("key-details").open = true; $("api-key").focus(); }
  }

  const ANNOUNCE = {
    ok: "Answer ready.", clarify: "The model needs more detail.",
    rejected: "The query was refused and nothing was run.", error: "The request ended with an error.",
  };

  function show(mode, outcome) {
    const { body, status, requestId } = outcome;
    if (mode === "compare") {
      if (status === 200 && body && isResult(body.rag) && isResult(body.full) && body.comparison) {
        results.replaceChildren(renderCompare(doc, body, { copy, requestId }));
        setStatus("Both pipelines finished.");
      } else {
        showFailure(outcome);
      }
      return;
    }
    if (isResult(body)) {
      results.replaceChildren(renderResult(doc, body, { copy, requestId }));
      setStatus(ANNOUNCE[body.status] || "Done.");
    } else {
      showFailure(outcome);
    }
  }

  async function submit(event) {
    if (event) event.preventDefault();
    if (busy) return;
    const question = $("question").value.trim();
    if (question.length < MIN_QUESTION || question.length > MAX_QUESTION) {
      setStatus(`Type a question of ${MIN_QUESTION} to ${MAX_QUESTION} characters.`);
      $("question").focus();
      return;
    }
    const mode = selectedMode();
    setBusy(true);
    try {
      const outcome = mode === "compare"
        ? await send("/api/compare", { question })
        : await send("/api/ask", { question, mode });
      show(mode, outcome);
    } catch (error) {
      results.replaceChildren();
      setStatus(error && error.name === "AbortError" ? "The request took too long and was stopped."
                                                        : "Could not reach the server. Is it running?");
    } finally {
      setBusy(false);
    }
  }

  $("ask-form").addEventListener("submit", submit);
  $("question").addEventListener("input", () => { $("counter").textContent = `${$("question").value.length} / ${MAX_QUESTION}`; });
  $("question").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); submit(); }
  });
  return { submit };
}