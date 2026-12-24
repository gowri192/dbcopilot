"""Step 4: turn tables into text.

Two different texts, for two different readers:
  prompt_table()       exact and complete: what the model reads when it writes SQL
  embedding_document() plain-language and size-bounded: what retrieval embeds in Step 5

Everything that came from the database or from a notes file is untrusted text, so it is cleaned
(one line, printable characters only, length-capped) before it goes anywhere near a prompt.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .database import SchemaSnapshot, TableInfo

_SIMPLE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


# ----------------------------------------------------------------------------- cleaning
def _printable(text: str) -> str:
    return "".join(ch if ch.isprintable() else " " for ch in text)


def clean_text(text: str, limit: int = 300) -> str:
    """One line, printable characters only, at most `limit` characters."""
    one_line = " ".join(_printable(str(text)).split())
    return one_line if len(one_line) <= limit else one_line[: limit - 3].rstrip() + "..."


def ident(name: str) -> str:
    """Write a name the way T-SQL needs it: plain if simple, otherwise [bracketed]."""
    name = " ".join(_printable(name).split())
    return name if _SIMPLE.match(name) else "[" + name.replace("]", "]]") + "]"


def type_text(sql_type: str) -> str:
    return re.sub(r",\s+", ",", clean_text(sql_type, 60)).lower()


def words(name: str) -> str:
    """'CustomerId' -> 'customer id', 'order_items' -> 'order items'. Helps retrieval match 'customer'."""
    spaced = _CAMEL.sub(" ", clean_text(name, 128)).replace("_", " ")
    return " ".join(spaced.split()).lower()


# ----------------------------------------------------------------------------- notes
class Notes:
    """Optional human descriptions: 'dbo.Orders' -> text, 'dbo.Orders.Status' -> text."""

    def __init__(self, mapping: Mapping[str, str] | None = None):
        self._m = {k.lower(): clean_text(v) for k, v in (mapping or {}).items()}

    def table(self, key: str) -> str | None:
        return self._m.get(key.lower())

    def column(self, key: str, column: str) -> str | None:
        return self._m.get(f"{key}.{column}".lower())


def load_notes(path: str | Path | None) -> Notes:
    if not path:
        return Notes()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise ValueError("Schema notes must be a JSON object that maps text to text.")
    return Notes(data)


# ----------------------------------------------------------------------------- the prompt text
def prompt_table(table: TableInfo, notes: Notes | None = None, max_columns: int | None = None) -> str:
    notes = notes or Notes()
    fk_target: dict[str, str] = {}
    for fk in table.foreign_keys:
        for col, ref_col in zip(fk.columns, fk.ref_columns):
            fk_target[col] = f"{ident(fk.ref_schema)}.{ident(fk.ref_table)}.{ident(ref_col)}"

    head = f"TABLE {ident(table.schema)}.{ident(table.name)}"
    if (note := notes.table(table.key)):
        head += f" -- {note}"
    lines = [head]
    shown = table.columns if max_columns is None else table.columns[:max_columns]
    for name, sql_type in shown:
        line = f"  {ident(name)} {type_text(sql_type)}"
        if name in table.primary_key:
            line += " PK"
        if name in fk_target:
            line += f" FK -> {fk_target[name]}"
        if (note := notes.column(table.key, name)):
            line += f" -- {note}"
        lines.append(line)
    hidden = len(table.columns) - len(shown)
    if hidden > 0:
        lines.append(f"  ... ({hidden} more columns not shown)")
    return "\n".join(lines)


def join_hints(tables: Sequence[TableInfo]) -> list[str]:
    """One line per foreign key whose two tables are both in the context."""
    present = {t.key.lower() for t in tables}
    hints = []
    for t in tables:
        for fk in t.foreign_keys:
            if f"{fk.ref_schema}.{fk.ref_table}".lower() not in present:
                continue
            pairs = " AND ".join(
                f"{ident(t.schema)}.{ident(t.name)}.{ident(c)} = "
                f"{ident(fk.ref_schema)}.{ident(fk.ref_table)}.{ident(rc)}"
                for c, rc in zip(fk.columns, fk.ref_columns))
            hints.append(pairs)
    return hints


# ----------------------------------------------------------------------------- the retrieval text
def embedding_document(table: TableInfo, notes: Notes | None = None, max_chars: int = 6000) -> str:
    notes = notes or Notes()
    head = f"Table: {words(table.name)} ({table.key})."
    if (note := notes.table(table.key)):
        head += f" {note.rstrip('.')}."
    refs = sorted({words(fk.ref_table) for fk in table.foreign_keys})
    prefix = head + (f" References: {', '.join(refs)}." if refs else "")

    pieces = []
    for name, _ in table.columns:
        piece = words(name)
        if (note := notes.column(table.key, name)):
            piece += f" ({note})"
        pieces.append(piece)

    budget = max_chars - len(prefix) - 60            # room for the label and the "and N more" tail
    chosen, used, more = [], 0, 0
    for i, piece in enumerate(pieces):
        if used + len(piece) + 2 > budget:
            more = len(pieces) - i
            break
        chosen.append(piece)
        used += len(piece) + 2
    doc = f"{prefix} Columns: {', '.join(chosen)}" + (f" and {more} more columns." if more else ".")
    return doc[:max_chars]


# ----------------------------------------------------------------------------- the context
@dataclass(frozen=True)
class SchemaContext:
    """Exactly what the model is shown, and exactly what the validator will allow."""
    table_keys: tuple[str, ...]
    text: str
    catalog: dict[str, list[str]]

    @property
    def is_empty(self) -> bool:
        return not self.table_keys


def build_context(
    snapshot: SchemaSnapshot,
    keys: Sequence[str] | None = None,
    notes: Notes | None = None,
    max_columns: int | None = None,
) -> SchemaContext:
    """keys=None means the whole schema (the full-schema pipeline); a list means retrieved tables."""
    if keys is None:
        ordered = sorted(snapshot.tables)
    else:
        ordered, seen = [], set()
        for key in keys:
            if key not in snapshot.tables:
                raise ValueError(f"Unknown table key: {key}")
            if key not in seen:
                ordered.append(key)
                seen.add(key)
    tables = [snapshot.tables[k] for k in ordered]
    text = "\n\n".join(prompt_table(t, notes, max_columns) for t in tables)
    if (hints := join_hints(tables)):
        text += "\n\nJOIN HINTS\n" + "\n".join(hints)
    full_catalog = snapshot.catalog()
    return SchemaContext(tuple(ordered), text, {k: full_catalog[k] for k in ordered})