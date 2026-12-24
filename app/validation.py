"""Step 2: static validation of model-generated T-SQL.

Pure module: no database, no network. Contract:
    validate_sql(sql, catalog) -> ValidationResult   (or raises UnsafeSQL)

Design rules
1. What we validate is what we run: the returned SQL is regenerated from the parse tree
   (comments dropped), never the original text.
2. Deny by default: only listed statement shapes and function classes pass.
3. Every rejection carries a machine-readable `code` and a message written so it can be
   fed back to the model for a repair attempt (Step 6).
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify


class Code:
    EMPTY = "EMPTY"
    TOO_LONG = "TOO_LONG"
    PARSE_ERROR = "PARSE_ERROR"
    MULTI_STATEMENT = "MULTI_STATEMENT"
    NOT_SELECT = "NOT_SELECT"
    FORBIDDEN_CONSTRUCT = "FORBIDDEN_CONSTRUCT"
    FORBIDDEN_FUNCTION = "FORBIDDEN_FUNCTION"
    TABLE_FUNCTION = "TABLE_FUNCTION"
    WILDCARD = "WILDCARD"
    CROSS_DATABASE = "CROSS_DATABASE"
    UNKNOWN_TABLE = "UNKNOWN_TABLE"
    AMBIGUOUS_TABLE = "AMBIGUOUS_TABLE"
    UNKNOWN_COLUMN = "UNKNOWN_COLUMN"
    AMBIGUOUS_COLUMN = "AMBIGUOUS_COLUMN"
    TOO_COMPLEX = "TOO_COMPLEX"


class UnsafeSQL(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ValidationResult:
    sql: str                       # normalized T-SQL: this is what gets executed
    tables: tuple[str, ...]        # 'schema.table' in catalog casing, sorted


# Statement kinds that must never appear anywhere in the tree (names checked with getattr
# so a missing class in another sqlglot version cannot break import).
_FORBIDDEN_NAMES = (
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Merge",
    "TruncateTable", "Into", "Grant", "Revoke", "Use", "Set", "Transaction", "Commit",
    "Rollback", "Declare", "Execute", "Lock", "Parameter", "SessionParameter",
    "ForClause", "QueryOption",
)
_LABELS = {
    "ForClause": "FOR XML / FOR JSON",
    "QueryOption": "OPTION (...) query hints",
    "Parameter": "variables (@name)",
    "SessionParameter": "system variables (@@name)",
    "Into": "SELECT ... INTO",
}
_FORBIDDEN = tuple(getattr(exp, n) for n in _FORBIDDEN_NAMES if hasattr(exp, n))

# sqlglot maps T-SQL functions to its own classes (STRING_AGG -> GroupConcat, LEN -> Length),
# so the allowlist is by sqlglot class name, and errors show the T-SQL spelling instead.
ALLOWED_FUNCTION_CLASSES = frozenset({
    # aggregates
    "Count", "Sum", "Avg", "Min", "Max", "Stddev", "StddevPop", "StddevSamp", "Variance",
    "VariancePop", "GroupConcat", "PercentileCont", "PercentileDisc",
    # conditional and conversion
    "Coalesce", "Nullif", "If", "Case", "Cast", "TryCast", "Convert", "Exists",
    # date and time
    "Year", "Month", "Day", "Extract", "TimeToStr", "DateAdd", "DateDiff", "DateFromParts",
    "CurrentTimestamp", "CurrentDate", "LastDay", "TsOrDsToDate", "TsOrDsAdd", "TsOrDsDiff",
    "TimeStrToTime", "DateStrToDate", "DatetimeAdd", "DatetimeDiff", "DateTrunc",
    # strings
    "Length", "Left", "Right", "Substring", "StrPosition", "Replace", "Upper", "Lower",
    "Trim", "Concat", "ConcatWs", "Stuff",
    # math
    "Round", "Floor", "Ceil", "Abs", "Pow", "Sqrt", "Sign", "Exp", "Ln", "Log",
    "Greatest", "Least",
    # window
    "RowNumber", "Rank", "DenseRank", "Ntile", "Lag", "Lead", "FirstValue", "LastValue",
    "NthValue",
})
# T-SQL functions sqlglot does not model (they arrive as Anonymous); only harmless ones.
ALLOWED_ANONYMOUS = frozenset({"VAR", "VARP", "STDEVP", "STR", "ISNUMERIC", "ISDATE"})

_SIMPLE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _ident(name: str) -> exp.Identifier:
    return exp.to_identifier(name, quoted=not _SIMPLE_IDENT.match(name))


def _display(node: exp.Expression) -> str:
    """T-SQL spelling of a function, e.g. 'STRING_AGG', for error messages."""
    try:
        head = node.sql(dialect="tsql", comments=False).split("(")[0].strip().upper()
    except Exception:
        head = type(node).__name__.upper()
    return head or type(node).__name__.upper()


def _select_depth(node: exp.Expression) -> int:
    depth, parent = 0, node.parent
    while parent is not None:
        if isinstance(parent, exp.Select):
            depth += 1
        parent = parent.parent
    return depth


def _build_indexes(catalog: Mapping[str, Collection[str]]):
    """Returns (exact, bare, nested): lookups by (schema, table), by table, and sqlglot schema."""
    exact: dict[tuple[str, str], tuple[str, str]] = {}
    bare: dict[str, list[tuple[str, str]]] = {}
    nested: dict[str, dict[str, dict[str, str]]] = {}
    for key, columns in catalog.items():
        schema, _, table = key.partition(".")
        if not table:
            raise ValueError(f"Catalog key must be 'schema.table', got {key!r}")
        exact[(schema.lower(), table.lower())] = (schema, table)
        bare.setdefault(table.lower(), []).append((schema, table))
        nested.setdefault(schema.lower(), {})[table.lower()] = {c.lower(): "VARCHAR" for c in columns}
    return exact, bare, nested


def validate_sql(
    sql: str,
    catalog: Mapping[str, Collection[str]],
    *,
    max_chars: int = 4000,
    max_tables: int = 10,
    max_depth: int = 5,
) -> ValidationResult:
    """catalog maps 'schema.table' -> column names. Raises UnsafeSQL on any problem."""
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        raise UnsafeSQL(Code.EMPTY, "The query is empty.")
    if len(text) > max_chars:
        raise UnsafeSQL(Code.TOO_LONG, f"The query is longer than {max_chars} characters; write a simpler one.")

    # --- parse (every sqlglot failure, including tokenizer errors, becomes PARSE_ERROR) ---
    try:
        statements = [s for s in sqlglot.parse(text, read="tsql") if s is not None]
    except SqlglotError as exc:
        raise UnsafeSQL(Code.PARSE_ERROR, f"Could not parse as T-SQL: {str(exc)[:200]}") from None
    if not statements:
        raise UnsafeSQL(Code.EMPTY, "The query is empty.")
    if len(statements) > 1:
        raise UnsafeSQL(Code.MULTI_STATEMENT, "Exactly one statement is allowed.")

    stmt = statements[0]
    while isinstance(stmt, exp.Subquery) and not stmt.args.get("alias"):   # allow ( SELECT ... )
        stmt = stmt.this
    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        raise UnsafeSQL(Code.NOT_SELECT, "Only a single read-only SELECT query is allowed.")

    # --- forbidden constructs ---
    bad = next(stmt.find_all(_FORBIDDEN), None)
    if bad is not None:
        raise UnsafeSQL(Code.FORBIDDEN_CONSTRUCT,
                        f"{_LABELS.get(type(bad).__name__, type(bad).__name__)} is not allowed; "
                        "only a plain read-only SELECT is permitted.")

    # --- wildcards: SELECT * / t.* hide which columns are read; COUNT(*) is fine ---
    for star in stmt.find_all(exp.Star):
        if not isinstance(star.parent, exp.Count):
            raise UnsafeSQL(Code.WILDCARD, "Do not use * or table.*; list the columns you need.")

    # --- functions: deny by default ---
    for fn in stmt.find_all(exp.Func):
        if isinstance(fn, exp.Connector):          # AND / OR are operators, not function calls
            continue
        if isinstance(fn.parent, exp.Table):       # FROM OPENROWSET(...), FROM fn(...)
            raise UnsafeSQL(Code.TABLE_FUNCTION, "Table-valued functions (OPENROWSET, etc.) are not allowed.")
        if isinstance(fn, exp.Anonymous):
            if fn.name.upper() not in ALLOWED_ANONYMOUS:
                raise UnsafeSQL(Code.FORBIDDEN_FUNCTION, f"Function {fn.name.upper()} is not allowed.")
        elif type(fn).__name__ not in ALLOWED_FUNCTION_CLASSES:
            raise UnsafeSQL(Code.FORBIDDEN_FUNCTION, f"Function {_display(fn)} is not allowed.")

    # --- complexity ---
    if max((_select_depth(s) for s in stmt.find_all(exp.Select)), default=0) >= max_depth:
        raise UnsafeSQL(Code.TOO_COMPLEX, f"Subqueries are nested deeper than {max_depth - 1} levels.")

    # --- tables: resolve every reference against the catalog ---
    exact, bare, nested = _build_indexes(catalog)
    cte_names = {c.alias.lower() for c in stmt.find_all(exp.CTE) if c.alias}
    used: set[tuple[str, str]] = set()
    for table in list(stmt.find_all(exp.Table)):
        if not isinstance(table.this, exp.Identifier):
            raise UnsafeSQL(Code.TABLE_FUNCTION, "Table-valued functions (OPENROWSET, etc.) are not allowed.")
        if table.args.get("hints"):
            raise UnsafeSQL(Code.FORBIDDEN_CONSTRUCT, "Table hints such as WITH (NOLOCK) are not allowed.")
        if table.args.get("catalog"):
            raise UnsafeSQL(Code.CROSS_DATABASE, "Cross-database and linked-server names are not allowed.")
        name, schema = table.name, table.db
        if not schema and name.lower() in cte_names:
            continue
        if schema:
            hit = exact.get((schema.lower(), name.lower()))
            if hit is None:
                raise UnsafeSQL(Code.UNKNOWN_TABLE,
                                f"Table {schema}.{name} is not in the provided schema. "
                                f"Available: {', '.join(sorted(catalog)[:15])}.")
        else:
            hits = bare.get(name.lower(), [])
            if not hits:
                raise UnsafeSQL(Code.UNKNOWN_TABLE,
                                f"Table {name} is not in the provided schema. "
                                f"Available: {', '.join(sorted(catalog)[:15])}.")
            if len(hits) > 1:
                options = ", ".join(f"{s}.{t}" for s, t in hits)
                raise UnsafeSQL(Code.AMBIGUOUS_TABLE, f"Table {name} exists in several schemas ({options}); qualify it.")
            hit = hits[0]
        table.set("db", _ident(hit[0]))          # always run schema-qualified, in catalog casing
        table.set("this", _ident(hit[1]))
        used.add(hit)
    if len(used) > max_tables:
        raise UnsafeSQL(Code.TOO_COMPLEX, f"The query touches {len(used)} tables; the limit is {max_tables}.")

    # --- columns: resolve with sqlglot on a COPY (qualify lowercases and rewrites the tree) ---
    try:
        qualify(stmt.copy(), schema=nested, dialect="tsql", validate_qualify_columns=True,
                quote_identifiers=False, identify=False)
    except SqlglotError as exc:
        msg = str(exc)[:200]
        found = re.search(r"Column '([^']+)'", msg) or re.search(r"Unknown column: (\S+)", msg)
        if found:
            # sqlglot lowercases names and reports ambiguity as "could not be resolved"; sort that out here.
            col = found.group(1).lower()
            shown = next((c.name for c in stmt.find_all(exp.Column) if c.name.lower() == col), found.group(1))
            owners = [f"{s}.{t}" for s, t in sorted(used) if col in nested[s.lower()][t.lower()]]
            if len(owners) > 1:
                raise UnsafeSQL(Code.AMBIGUOUS_COLUMN,
                                f"Column '{shown}' exists in {', '.join(owners)}; "
                                "qualify it with a table alias.") from None
            available = "; ".join(f"{s}.{t}({', '.join(list(catalog[f'{s}.{t}'])[:30])})" for s, t in sorted(used))
            raise UnsafeSQL(Code.UNKNOWN_COLUMN,
                            f"Column '{shown}' was not found. Columns available in the tables used: "
                            f"{available[:600] or 'none'}.") from None
        raise UnsafeSQL(Code.UNKNOWN_COLUMN, f"Column problem: {msg}") from None

    return ValidationResult(
        sql=stmt.sql(dialect="tsql", comments=False),
        tables=tuple(sorted(f"{s}.{t}" for s, t in used)),
    )