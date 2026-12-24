// Builds the page from data. THE RULE: server data only ever becomes text (textContent), never markup.
// The only attribute that ever receives data is `title`, and never href, src or an on* handler.
import { badge, cellText, comparisonRows, listOrNone, number } from "./format.js";

export function el(doc, tag, options = {}, children = []) {
  const node = doc.createElement(tag);
  if (options.class) node.className = options.class;
  if (options.text !== undefined) node.textContent = options.text;
  for (const [name, value] of Object.entries(options.attrs || {})) node.setAttribute(name, value);
  for (const child of children) node.append(child);
  return node;
}

export function renderRows(doc, columns, rows, truncated) {
  const head = el(doc, "tr", {}, columns.map((name) => el(doc, "th", { text: name, attrs: { scope: "col" } })));
  const body = rows.map((row) => el(doc, "tr", {}, row.map((value) => {
    const cell = cellText(value);
    const classes = [cell.isNull ? "null" : "", typeof value === "number" ? "num" : ""].filter(Boolean).join(" ");
    return el(doc, "td", { text: cell.text, class: classes, attrs: cell.full ? { title: cell.full } : {} });
  })));
  const wrap = el(doc, "div", { class: "table-wrap" }, [el(doc, "table", {}, [el(doc, "thead", {}, [head]), el(doc, "tbody", {}, body)])]);
  const parts = [wrap];
  parts.push(el(doc, "p", { class: "small", text: `${rows.length} row${rows.length === 1 ? "" : "s"}` }));
  if (truncated) parts.push(el(doc, "p", { class: "notice", text: "More rows exist. Only the first rows are shown; ask a narrower question." }));
  return parts;
}

function definitionList(doc, pairs) {
  const dl = el(doc, "dl");
  for (const [term, value] of pairs) {
    dl.append(el(doc, "dt", { text: term }), el(doc, "dd", { text: value }));
  }
  return dl;
}

function resourcesBlock(doc, r) {
  if (!r) return null;
  return el(doc, "details", { class: "meta" }, [
    el(doc, "summary", { text: "Cost" }),
    definitionList(doc, [
      ["Time", `${number(r.elapsed_ms)} ms`], ["Model calls", number(r.llm_calls)],
      ["Input tokens", number(r.input_tokens)], ["Output tokens", number(r.output_tokens)],
      ["Embedding calls", number(r.embedding_calls)], ["Tables shown", `${number(r.tables_in_context)} of ${number(r.total_tables)}`],
      ["Cache hits", listOrNone(r.cache_hits)], ["Attempts", number(r.attempts)],
    ]),
  ]);
}

function contextBlock(doc, tables) {
  if (!Array.isArray(tables) || !tables.length) return null;
  const items = tables.map((t) => {
    const score = typeof t.score === "number" ? `, score ${t.score.toFixed(2)}` : "";
    return el(doc, "li", { text: `${t.key} (${t.reason}${score})` });
  });
  return el(doc, "details", { class: "meta" }, [
    el(doc, "summary", { text: `Tables the model saw (${tables.length})` }),
    el(doc, "ul", { class: "chips" }, items),
  ]);
}

function sqlBlock(doc, title, sql, copy) {
  const header = el(doc, "h4", { text: title });
  if (copy) {
    const button = el(doc, "button", { class: "secondary", text: "Copy SQL", attrs: { type: "button" } });
    button.addEventListener("click", async () => {
      try { await copy(sql); button.textContent = "Copied"; } catch { button.textContent = "Copy failed"; }
    });
    header.append(" ", button);
  }
  return [header, el(doc, "pre", {}, [el(doc, "code", { text: sql })])];
}

export function renderResult(doc, result, options = {}) {
  const title = result.mode === "full" ? "Full-schema pipeline" : "RAG pipeline";
  const b = badge(result.status);
  const card = el(doc, "article", { class: "card", attrs: { "data-mode": result.mode === "full" ? "full" : "rag" } });
  card.append(el(doc, "h3", {}, [title, el(doc, "span", { class: b.className, text: b.text })]));

  if (result.explanation) card.append(el(doc, "p", { text: result.explanation }));

  if (result.status === "clarify" && Array.isArray(result.missing) && result.missing.length) {
    card.append(el(doc, "h4", { text: "The model needs to know" }),
      el(doc, "ul", {}, result.missing.map((m) => el(doc, "li", { text: m }))));
  }
  if (result.status === "ok") {
    card.append(...sqlBlock(doc, "SQL that ran", result.sql || "", options.copy));
    if (Array.isArray(result.tables) && result.tables.length) {
      card.append(el(doc, "h4", { text: "Tables used" }), el(doc, "ul", { class: "chips" }, result.tables.map((t) => el(doc, "li", { text: t }))));
    }
    card.append(el(doc, "h4", { text: "Result" }), ...renderRows(doc, result.columns || [], result.rows || [], result.truncated));
  }
  if ((result.status === "rejected" || result.status === "error") && result.error) {
    card.append(el(doc, "p", { class: "notice", text: `${result.error.message || "Something went wrong."} (${result.error.code || "ERROR"})` }));
    if (result.error.attempted_sql) card.append(...sqlBlock(doc, "Rejected SQL (never run)", result.error.attempted_sql, null));
  }
  const context = contextBlock(doc, result.context_tables);
  if (context) card.append(context);
  const cost = resourcesBlock(doc, result.resources);
  if (cost) card.append(cost);
  if (options.requestId) card.append(el(doc, "p", { class: "small", text: `Request id: ${options.requestId}` }));
  return card;
}

export function renderComparison(doc, comparison) {
  const rows = comparisonRows(comparison).map((r) => el(doc, "tr", {}, [
    el(doc, "th", { text: r.label, attrs: { scope: "row" } }),
    el(doc, "td", { text: r.rag, class: "num" }), el(doc, "td", { text: r.full, class: "num" }),
    el(doc, "td", { text: r.difference }),
  ]));
  const hits = (comparison && comparison.cache_hits) || {};
  rows.push(el(doc, "tr", {}, [
    el(doc, "th", { text: "Cache hits", attrs: { scope: "row" } }),
    el(doc, "td", { text: listOrNone(hits.rag) }), el(doc, "td", { text: listOrNone(hits.full) }), el(doc, "td", { text: "" }),
  ]));
  const head = el(doc, "tr", {}, ["Measure", "RAG", "Full schema", "Difference"].map((t) => el(doc, "th", { text: t, attrs: { scope: "col" } })));
  return el(doc, "div", {}, [
    el(doc, "div", { class: "table-wrap" }, [el(doc, "table", {}, [el(doc, "thead", {}, [head]), el(doc, "tbody", {}, rows)])]),
    el(doc, "p", { class: "small", text: "One question is one data point. The first RAG request also pays to build the table vectors." }),
  ]);
}

/** Two tabs: Answers (both cards) and Comparison (the table). Arrow keys, Home and End move between tabs. */
export function renderCompare(doc, payload, options = {}) {
  const defs = [["answers", "Answers"], ["comparison", "Comparison"]];
  const tabs = defs.map(([id, label], i) => el(doc, "button", {
    class: "tab", text: label,
    attrs: { type: "button", role: "tab", id: `tab-${id}`, "aria-controls": `panel-${id}`,
             "aria-selected": i === 0 ? "true" : "false", tabindex: i === 0 ? "0" : "-1" },
  }));
  const cards = el(doc, "div", { class: "cards" }, [
    renderResult(doc, payload.rag, { copy: options.copy }), renderResult(doc, payload.full, { copy: options.copy })]);
  const bodies = [cards, renderComparison(doc, payload.comparison)];
  const panels = defs.map(([id], i) => {
    const panel = el(doc, "div", { attrs: { role: "tabpanel", id: `panel-${id}`, "aria-labelledby": `tab-${id}` } }, [bodies[i]]);
    panel.hidden = i !== 0;
    return panel;
  });

  const select = (index, focus) => {
    tabs.forEach((tab, i) => {
      tab.setAttribute("aria-selected", i === index ? "true" : "false");
      tab.setAttribute("tabindex", i === index ? "0" : "-1");
      panels[i].hidden = i !== index;
    });
    if (focus) tabs[index].focus();
  };
  tabs.forEach((tab, i) => tab.addEventListener("click", () => select(i, false)));
  const list = el(doc, "div", { class: "tablist", attrs: { role: "tablist", "aria-label": "Results view" } }, tabs);
  list.addEventListener("keydown", (event) => {
    const current = tabs.findIndex((t) => t.getAttribute("aria-selected") === "true");
    const moves = { ArrowRight: (current + 1) % tabs.length, ArrowLeft: (current - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1 };
    if (event.key in moves) { event.preventDefault(); select(moves[event.key], true); }
  });
  const wrapper = el(doc, "div", { class: "compare" }, [list, ...panels]);
  if (options.requestId) wrapper.append(el(doc, "p", { class: "small", text: `Request id: ${options.requestId}` }));
  return wrapper;
}