"""Step 5: hybrid retrieval.

Given a question and the schema, pick the few tables worth showing the model.

  1. semantic score  : cosine similarity between the question and each table's embedding
  2. lexical score   : how many question words appear in the table or column names
  3. hybrid ranking  : 0.7 * semantic + 0.3 * lexical, then keep the top k
  4. FK expansion    : add the bridge tables that join the picks, then their parent tables

Table vectors are cached on disk under a key made from everything that affects them, so a schema,
note or model change can never reuse stale vectors.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from sqlalchemy import exc

from .database import SchemaSnapshot
from .schema_context import Notes, embedding_document, words

INDEX_VERSION = 1
SEMANTIC_WEIGHT = 0.7
LEXICAL_WEIGHT = 0.3


# ----------------------------------------------------------------------------- embedders
@dataclass(frozen=True)
class EmbedBatch:
    vectors: list[list[float]]
    tokens: int | None          # None when the provider did not report usage
    calls: int

class EmbeddingError(RuntimeError):
    """The embedding request failed. The message is safe to show; the cause is chained."""


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> EmbedBatch: ...


class OpenAIEmbedder:
    """Takes a client created once at startup, so no client is built per request."""

    def __init__(self, client, model: str, batch_size: int = 64):
        self._client, self._model, self._batch = client, model, batch_size

    def embed(self, texts: Sequence[str]) -> EmbedBatch:
        vectors: list[list[float]] = []
        tokens: int | None = 0
        calls = 0
        for start in range(0, len(texts), self._batch):
            try:
                response = self._client.embeddings.create(model=self._model, input=list(texts[start:start + self._batch]))
            except Exception as exc:                       # never let provider text or keys reach the user
                raise EmbeddingError("The embedding request failed.") from exc
            calls += 1
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index if d.index is not None else 0))
            used = getattr(getattr(response, "usage", None), "total_tokens", None)
            tokens = None if (used is None or tokens is None) else tokens + used
        return EmbedBatch(vectors, tokens, calls)


def _normalize(vectors) -> np.ndarray:
    m = np.asarray(vectors, dtype=np.float32)
    if m.ndim != 2 or m.shape[1] == 0 or not np.isfinite(m).all():
        raise ValueError("Embeddings must form a finite 2-D array.")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def _sum_tokens(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else a + b


# ----------------------------------------------------------------------------- lexical side
_STOP = frozenset(
    "a an all and are as at be between by each for from give has have how in is it last list many me "
    "much of on or per show tell that the their there these this those to top was were what when "
    "where which who with".split())
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    """Crude on purpose. It is applied to BOTH sides, so 'orders' and 'order' meet."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def terms(text: str) -> frozenset[str]:
    out = set()
    for w in _TOKEN.findall(text.lower()):
        if len(w) >= 2 and w not in _STOP:
            out.add(_stem(w))
    return frozenset(out)


def lexical_score(question_terms: frozenset[str], name_terms: frozenset[str], column_terms: frozenset[str]) -> float:
    """Fraction of the question explained by names: a table-name hit counts double a column hit."""
    if not question_terms:
        return 0.0
    in_name = len(question_terms & name_terms)
    in_columns = len((question_terms & column_terms) - name_terms)
    return min(1.0, (2 * in_name + in_columns) / (2 * len(question_terms)))


# ----------------------------------------------------------------------------- foreign-key expansion
def _shortest_path(adjacent: dict[str, set[str]], start: str, goal: str, max_hops: int) -> list[str] | None:
    if start == goal:
        return [start]
    previous: dict[str, str | None] = {start: None}
    queue = deque([(start, 0)])
    while queue:
        node, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for nxt in sorted(adjacent.get(node, ())):               # sorted: deterministic results
            if nxt in previous:
                continue
            previous[nxt] = node
            if nxt == goal:
                path = [nxt]
                while previous[path[-1]] is not None:
                    path.append(previous[path[-1]])
                return path[::-1]
            queue.append((nxt, depth + 1))
    return None


def expand_by_foreign_keys(
    snapshot: SchemaSnapshot,
    matches: Sequence[str],
    max_tables: int,
    max_hops: int = 4,
    max_parent_depth: int = 4,
) -> list[tuple[str, str]]:
    """Returns [(table key, reason)] with reason 'match', 'bridge' or 'parent'.

    Priority when the cap bites: matches first, then bridges, then parents.
    """
    tables = snapshot.tables
    adjacent: dict[str, set[str]] = {k: set() for k in tables}
    parents: dict[str, list[str]] = {k: [] for k in tables}
    for key, table in tables.items():
        for fk in table.foreign_keys:
            ref = f"{fk.ref_schema}.{fk.ref_table}"
            if ref in tables and ref != key:                     # ignore self-references
                adjacent[key].add(ref)
                adjacent[ref].add(key)
                if ref not in parents[key]:
                    parents[key].append(ref)

    result: list[tuple[str, str]] = []
    present: set[str] = set()

    def add(key: str, reason: str) -> bool:
        if key in present:
            return True
        if len(result) >= max_tables:
            return False
        result.append((key, reason))
        present.add(key)
        return True

    for key in matches:
        if not add(key, "match"):
            break

    chosen = [k for k, _ in result]                              # bridges: tables on the join path between picks
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            for middle in (_shortest_path(adjacent, chosen[i], chosen[j], max_hops) or [])[1:-1]:
                add(middle, "bridge")

    queue = deque((k, 0) for k, _ in result)                     # parents: what each table points to, transitively
    while queue:
        key, depth = queue.popleft()
        if depth >= max_parent_depth:
            continue
        for parent in parents.get(key, []):
            if parent in present:
                continue
            if not add(parent, "parent"):
                queue.clear()
                break
            queue.append((parent, depth + 1))
    return result


# ----------------------------------------------------------------------------- disk cache
def _load_index(path: Path, key: str, keys: list[str]) -> np.ndarray | None:
    """Returns the cached matrix only if every detail matches; anything odd means 'rebuild'."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != INDEX_VERSION or data.get("key") != key or data.get("keys") != keys:
            return None
        matrix = _normalize(data["vectors"])
        return matrix if matrix.shape[0] == len(keys) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _save_index(path: Path, key: str, keys: list[str], matrix: np.ndarray) -> None:
    """Atomic: write a temp file, then replace. A cache that cannot be written is not an error."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"version": INDEX_VERSION, "key": key, "keys": keys,
                                   "vectors": matrix.tolist()}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass


# ----------------------------------------------------------------------------- the retriever
@dataclass(frozen=True)
class RetrievedTable:
    key: str
    score: float | None          # hybrid score for matches; None for bridge and parent tables
    reason: str                  # "match" | "bridge" | "parent"


@dataclass(frozen=True)
class RetrievalResult:
    tables: tuple[RetrievedTable, ...]
    index_source: str            # "memory" | "disk" | "built"
    question_cached: bool
    embedding_calls: int         # calls made during THIS retrieval (index build counts when it happened)
    embedding_tokens: int | None

    @property
    def keys(self) -> list[str]:
        return [t.key for t in self.tables]


@dataclass
class _Index:
    fingerprint: str
    keys: list[str]
    matrix: np.ndarray
    name_terms: list[frozenset[str]]
    column_terms: list[frozenset[str]]


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        model: str,
        cache_dir: str | Path,
        notes: Notes | None = None,
        top_k: int = 3,
        max_tables: int = 12,
        question_cache_size: int = 128,
    ):
        self._embedder, self._model, self._dir = embedder, model, Path(cache_dir)
        self._notes = notes or Notes()
        self._top_k, self._max_tables, self._cache_size = top_k, max_tables, question_cache_size
        self._lock = threading.Lock()
        self._index: _Index | None = None
        self._questions: OrderedDict[str, np.ndarray] = OrderedDict()

    # -- index -----------------------------------------------------------------
    def _index_for(self, snapshot: SchemaSnapshot):
        if self._index is not None and self._index.fingerprint == snapshot.fingerprint:
            return self._index, "memory", 0, 0
        keys = sorted(snapshot.tables)
        docs = [embedding_document(snapshot.tables[k], self._notes) for k in keys]
        key = hashlib.sha256(json.dumps([INDEX_VERSION, self._model, keys, docs]).encode()).hexdigest()
        path = self._dir / f"index-{key[:32]}.json"

        matrix, source, calls, tokens = _load_index(path, key, keys), "disk", 0, 0
        if matrix is None:
            batch = self._embedder.embed(docs)
            if len(batch.vectors) != len(docs):
                raise RuntimeError("The embedding service returned the wrong number of vectors.")
            matrix, source, calls, tokens = _normalize(batch.vectors), "built", batch.calls, batch.tokens
            _save_index(path, key, keys, matrix)

        name_terms, column_terms = [], []
        for k in keys:
            table = snapshot.tables[k]
            name_terms.append(terms(words(table.name)))
            cols = set()
            for column, _ in table.columns:
                cols |= terms(words(column))
                cols |= terms(self._notes.column(k, column) or "")
            cols |= terms(self._notes.table(k) or "")
            column_terms.append(frozenset(cols))
        self._index = _Index(snapshot.fingerprint, keys, matrix, name_terms, column_terms)
        return self._index, source, calls, tokens

    # -- question ----------------------------------------------------------------
    def _question_vector(self, question: str):
        cache_key = " ".join(question.lower().split())
        hit = self._questions.get(cache_key)
        if hit is not None:
            self._questions.move_to_end(cache_key)
            return hit, True, 0, 0
        batch = self._embedder.embed([question])
        if len(batch.vectors) != 1:
            raise RuntimeError("The embedding service returned the wrong number of vectors.")
        vector = _normalize(batch.vectors)[0]
        self._questions[cache_key] = vector
        while len(self._questions) > self._cache_size:
            self._questions.popitem(last=False)
        return vector, False, batch.calls, batch.tokens

    # -- the public call -----------------------------------------------------------
    def retrieve(self, question: str, snapshot: SchemaSnapshot) -> RetrievalResult:
        question = " ".join(question.split())
        if not question:
            raise ValueError("The question is empty.")
        if not snapshot.tables:
            return RetrievalResult((), "memory", False, 0, 0)

        with self._lock:
            index, source, index_calls, index_tokens = self._index_for(snapshot)
            vector, cached, q_calls, q_tokens = self._question_vector(question)
            if vector.shape[0] != index.matrix.shape[1]:
                raise RuntimeError("Question and table embeddings have different sizes.")

        similarity = index.matrix @ vector
        q_terms = terms(question)
        scored = []
        for i, key in enumerate(index.keys):
            semantic = max(0.0, float(similarity[i]))
            lexical = lexical_score(q_terms, index.name_terms[i], index.column_terms[i])
            scored.append((key, SEMANTIC_WEIGHT * semantic + LEXICAL_WEIGHT * lexical))
        scored.sort(key=lambda item: (-item[1], item[0]))         # ties break by name: deterministic

        picks = scored[: max(1, min(self._top_k, self._max_tables))]
        score_of = dict(picks)
        expanded = expand_by_foreign_keys(snapshot, [k for k, _ in picks], self._max_tables)
        tables = tuple(RetrievedTable(k, score_of.get(k), reason) for k, reason in expanded)
        return RetrievalResult(tables, source, cached, index_calls + q_calls, _sum_tokens(index_tokens, q_tokens))