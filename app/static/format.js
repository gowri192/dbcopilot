// Pure helpers: no DOM, no network. Easy to test.

const MAX_CELL = 500;

export const COMPARISON_ROWS = [
  ["elapsed_ms", "Time (ms)"], ["llm_calls", "Model calls"], ["input_tokens", "Input tokens"],
  ["output_tokens", "Output tokens"], ["total_tokens", "Model tokens, total"],
  ["embedding_calls", "Embedding calls"], ["embedding_tokens", "Embedding tokens"], ["all_tokens", "All tokens"],
  ["tables_in_context", "Tables shown to the model"], ["columns_in_context", "Columns shown to the model"],
  ["schema_chars", "Schema characters"],
];

export function number(value) {
  return value === null || value === undefined ? "unknown" : new Intl.NumberFormat("en-US").format(value);
}

/** One database value as display text. `full` is set when the text was shortened. */
export function cellText(value) {
  if (value === null || value === undefined) return { text: "NULL", isNull: true, full: null };
  let text;
  if (typeof value === "string") text = value;
  else if (typeof value === "boolean" || typeof value === "number") text = String(value);
  else text = JSON.stringify(value);
  const cut = text.length > MAX_CELL;
  return { text: cut ? text.slice(0, MAX_CELL - 1) + "…" : text, isNull: false, full: cut ? text : null };
}

export function badge(status) {
  const known = {
    ok: ["Answered", "ok"], clarify: ["Needs more detail", "clarify"],
    rejected: ["Refused, not run", "rejected"], error: ["Error", "error"],
  };
  const [text, kind] = known[status] || ["Unknown", "error"];
  return { text, className: `badge badge-${kind}` };
}

/** True for the JSON of one answer (as opposed to an authentication or rate-limit error). */
export function isResult(body) {
  return Boolean(body) && typeof body === "object" && typeof body.mode === "string" && typeof body.status === "string";
}

export function describeFailure(status, body, retryAfter) {
  if (status === 401) return "The server needs a valid API key. Open “API key” and enter it.";
  if (status === 429) {
    return retryAfter ? `Too many requests. Try again in ${retryAfter} seconds.` : "Too many requests. Try again shortly.";
  }
  if (status === 422 && body && body.detail) return "Check the question: it must be 3 to 2000 characters.";
  const message = body && body.error && typeof body.error.message === "string" ? body.error.message : null;
  if (message) {
    const code = typeof body.error.code === "string" ? ` (${body.error.code})` : "";
    return message + code;
  }
  if (status >= 500) return "The server had a problem. Try again.";
  return `The request failed (HTTP ${status}).`;
}

/** "saved" is full minus RAG, so positive means RAG used less. */
export function differenceText(saved, percent) {
  if (saved === null || saved === undefined) return "unknown";
  if (saved === 0) return "same";
  const pct = percent === null || percent === undefined ? "" : ` (${Math.abs(percent)}%)`;
  return saved > 0 ? `${number(saved)} less with RAG${pct}` : `${number(-saved)} more with RAG${pct}`;
}

export function comparisonRows(comparison) {
  return COMPARISON_ROWS.map(([key, label]) => {
    const item = (comparison && comparison[key]) || {};
    return { key, label, rag: number(item.rag), full: number(item.full), difference: differenceText(item.saved, item.saved_percent) };
  });
}

export function listOrNone(items) {
  return Array.isArray(items) && items.length ? items.join(", ") : "none";
}