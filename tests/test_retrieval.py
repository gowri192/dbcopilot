import hashlib
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine

from app.database import ForeignKey, SchemaSnapshot, TableInfo, _fingerprint, reflect_schema
from app.retrieval import (
    EmbedBatch, OpenAIEmbedder, Retriever, expand_by_foreign_keys, lexical_score, terms,
)
from app.schema_context import Notes, build_context
from app.validation import validate_sql


# ---------------------------------------------------------------- test data
def table(name, columns, fks=(), schema="dbo"):
    cols = tuple((c, "INT") for c in columns)
    return TableInfo(schema, name, cols, (columns[0],), tuple(fks))


def fk(col, ref, ref_col="Id"):
    return ForeignKey((col,), "dbo", ref, (ref_col,))


CUSTOMERS = table("Customers", ["Id", "Name", "Country"])
PRODUCTS = table("Products", ["Id", "Title", "Price"])
ORDERS = table("Orders", ["Id", "CustomerId", "Total", "Status"], [fk("CustomerId", "Customers")])
ITEMS = table("OrderItems", ["OrderId", "ProductId", "Qty"], [fk("OrderId", "Orders"), fk("ProductId", "Products")])
EMPLOYEES = table("Employees", ["Id", "Name", "ManagerId"], [fk("ManagerId", "Employees")])


def snap(*tables):
    mapping = {t.key: t for t in tables}
    return SchemaSnapshot(mapping, _fingerprint(mapping))


SHOP = snap(CUSTOMERS, PRODUCTS, ORDERS, ITEMS, EMPLOYEES)


class FakeEmbedder:
    """Bag-of-words vectors, with optional synonyms, so ranking behaves like a tiny real model."""

    def __init__(self, synonyms=None, dim=512, tokens=True):
        self.synonyms, self.dim, self.report_tokens = synonyms or {}, dim, tokens
        self.calls, self.texts = 0, []

    def embed(self, texts):
        self.calls += 1
        self.texts.extend(texts)
        vectors = []
        for text in texts:
            v = [0.0] * self.dim
            for w in terms(text):
                w = self.synonyms.get(w, w)
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            vectors.append(v)
        return EmbedBatch(vectors, sum(len(t.split()) for t in texts) if self.report_tokens else None, 1)


class ConstantEmbedder:
    """Every text gets the same vector, so the semantic score is a tie and only lexical can decide."""

    def embed(self, texts):
        return EmbedBatch([[1.0, 0.0, 0.0] for _ in texts], 0, 1)


def retriever(tmp_path, embedder=None, **kw):
    return Retriever(embedder or FakeEmbedder(), kw.pop("model", "fake-model"), tmp_path, **kw)


# ---------------------------------------------------------------- lexical side
def test_terms_drop_stopwords_and_unify_plurals():
    assert terms("Top customers by spend") == {"customer", "spend"}
    assert terms("the ORDERS of a category") == {"order", "category"}


def test_lexical_score_counts_name_hits_double():
    q = frozenset({"customer", "total"})
    assert lexical_score(q, frozenset({"customer"}), frozenset()) == 0.5
    assert lexical_score(q, frozenset(), frozenset({"customer"})) == 0.25
    assert lexical_score(q, frozenset({"customer", "total"}), frozenset()) == 1.0
    assert lexical_score(frozenset(), frozenset({"x"}), frozenset({"x"})) == 0.0


# ---------------------------------------------------------------- hybrid ranking
def test_semantic_synonyms_find_the_right_table(tmp_path):
    r = retriever(tmp_path, FakeEmbedder({"revenue": "total", "client": "customer"}), top_k=1)
    result = r.retrieve("revenue by client", SHOP)
    assert result.tables[0].key == "dbo.Orders" and result.tables[0].reason == "match"


def test_lexical_side_rescues_exact_identifiers(tmp_path):
    sku = table("tbl_sku_map", ["map_id", "sku_code"])
    shop = snap(CUSTOMERS, PRODUCTS, sku)
    result = retriever(tmp_path, ConstantEmbedder(), top_k=1).retrieve("which sku codes exist", shop)
    assert result.keys == ["dbo.tbl_sku_map"]


def test_scores_are_between_zero_and_one_and_sorted(tmp_path):
    result = retriever(tmp_path, top_k=3).retrieve("customers and orders", SHOP)
    matches = [t for t in result.tables if t.reason == "match"]
    assert len(matches) == 3
    assert all(0.0 <= t.score <= 1.0 for t in matches)
    assert [t.score for t in matches] == sorted((t.score for t in matches), reverse=True)


def test_top_k_larger_than_schema_is_fine(tmp_path):
    result = retriever(tmp_path, top_k=50).retrieve("anything about orders", SHOP)
    assert len(result.tables) == 5


def test_ties_break_by_name(tmp_path):
    result = retriever(tmp_path, ConstantEmbedder(), top_k=2).retrieve("zzzz qqqq", SHOP)
    assert result.keys[:2] == ["dbo.Customers", "dbo.Employees"]


# ---------------------------------------------------------------- foreign-key expansion
def test_parents_are_added_transitively():
    assert expand_by_foreign_keys(SHOP, ["dbo.OrderItems"], 12) == [
        ("dbo.OrderItems", "match"), ("dbo.Orders", "parent"),
        ("dbo.Products", "parent"), ("dbo.Customers", "parent"),
    ]


def test_bridge_tables_join_two_distant_matches():
    assert expand_by_foreign_keys(SHOP, ["dbo.Customers", "dbo.Products"], 12) == [
        ("dbo.Customers", "match"), ("dbo.Products", "match"),
        ("dbo.Orders", "bridge"), ("dbo.OrderItems", "bridge"),
    ]


def test_hop_limit_stops_far_bridges():
    keys = [k for k, _ in expand_by_foreign_keys(SHOP, ["dbo.Customers", "dbo.Products"], 12, max_hops=2)]
    assert keys == ["dbo.Customers", "dbo.Products"]


def test_cap_keeps_matches_first_then_bridges_then_parents():
    assert expand_by_foreign_keys(SHOP, ["dbo.OrderItems"], 3) == [
        ("dbo.OrderItems", "match"), ("dbo.Orders", "parent"), ("dbo.Products", "parent")]
    assert [k for k, _ in expand_by_foreign_keys(SHOP, ["dbo.Customers", "dbo.Products", "dbo.Employees"], 2)] == [
        "dbo.Customers", "dbo.Products"]


def test_cycles_and_self_references_terminate():
    assert expand_by_foreign_keys(SHOP, ["dbo.Employees"], 12) == [("dbo.Employees", "match")]
    a = table("A", ["Id", "BId"], [fk("BId", "B")])
    b = table("B", ["Id", "AId"], [fk("AId", "A")])
    result = expand_by_foreign_keys(snap(a, b), ["dbo.A"], 12)
    assert result == [("dbo.A", "match"), ("dbo.B", "parent")]


def test_retriever_applies_expansion_and_labels_reasons(tmp_path):
    result = retriever(tmp_path, top_k=1).retrieve("quantity of each order item", SHOP)
    assert result.tables[0].key == "dbo.OrderItems"
    assert {t.reason for t in result.tables[1:]} == {"parent"}
    assert all(t.score is None for t in result.tables[1:])


# ---------------------------------------------------------------- caches
def test_index_is_built_once_then_read_from_disk(tmp_path):
    first = FakeEmbedder()
    r1 = retriever(tmp_path, first).retrieve("orders", SHOP)
    assert (r1.index_source, first.calls, r1.embedding_calls) == ("built", 2, 2)      # documents + question

    second = FakeEmbedder()
    r2 = retriever(tmp_path, second).retrieve("orders", SHOP)
    assert (r2.index_source, second.calls, r2.embedding_calls) == ("disk", 1, 1)      # question only
    assert len(second.texts) == 1


def test_same_retriever_uses_memory_and_question_cache(tmp_path):
    emb = FakeEmbedder()
    r = retriever(tmp_path, emb)
    r.retrieve("Top  customers", SHOP)
    again = r.retrieve("top customers", SHOP)                  # different case and spacing, same question
    assert (again.index_source, again.question_cached, again.embedding_calls) == ("memory", True, 0)
    assert emb.calls == 2


def test_notes_schema_and_model_changes_create_new_indexes(tmp_path):
    retriever(tmp_path).retrieve("orders", SHOP)
    retriever(tmp_path, notes=Notes({"dbo.Orders": "One row per order"})).retrieve("orders", SHOP)
    retriever(tmp_path, model="other-model").retrieve("orders", SHOP)
    retriever(tmp_path).retrieve("orders", snap(CUSTOMERS, PRODUCTS, ORDERS, ITEMS, EMPLOYEES, table("Extra", ["Id"])))
    assert len(list(tmp_path.glob("index-*.json"))) == 4


def test_schema_change_in_a_running_retriever_rebuilds(tmp_path):
    emb = FakeEmbedder()
    r = retriever(tmp_path, emb)
    r.retrieve("orders", SHOP)
    changed = snap(CUSTOMERS, PRODUCTS, ORDERS, ITEMS, EMPLOYEES, table("Extra", ["Id"]))
    assert r.retrieve("orders", changed).index_source == "built"


def test_corrupt_cache_is_rebuilt_without_error(tmp_path):
    retriever(tmp_path).retrieve("orders", SHOP)
    path = next(tmp_path.glob("index-*.json"))
    path.write_text("{ this is not json", encoding="utf-8")
    result = retriever(tmp_path).retrieve("orders", SHOP)
    assert result.index_source == "built"
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1      # rewritten properly


def test_cache_with_wrong_shape_is_rebuilt(tmp_path):
    retriever(tmp_path).retrieve("orders", SHOP)
    path = next(tmp_path.glob("index-*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["vectors"] = data["vectors"][:-1]                                    # one table missing
    path.write_text(json.dumps(data), encoding="utf-8")
    assert retriever(tmp_path).retrieve("orders", SHOP).index_source == "built"
    data["vectors"] = [[1.0, "x"]] * 5
    path.write_text(json.dumps(data), encoding="utf-8")
    assert retriever(tmp_path).retrieve("orders", SHOP).index_source == "built"


def test_no_temp_files_are_left_behind(tmp_path):
    retriever(tmp_path).retrieve("orders", SHOP)
    assert [p.suffix for p in tmp_path.iterdir()] == [".json"]


# ---------------------------------------------------------------- edges and accounting
def test_empty_schema_makes_no_embedding_calls(tmp_path):
    emb = FakeEmbedder()
    result = retriever(tmp_path, emb).retrieve("anything", snap())
    assert result.tables == () and emb.calls == 0


def test_empty_question_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        retriever(tmp_path).retrieve("   ", SHOP)


def test_tokens_are_summed_or_unknown(tmp_path):
    known = retriever(tmp_path).retrieve("orders", SHOP)
    assert isinstance(known.embedding_tokens, int) and known.embedding_tokens > 0
    unknown = retriever(tmp_path / "b", FakeEmbedder(tokens=False)).retrieve("orders", SHOP)
    assert unknown.embedding_tokens is None


def test_wrong_vector_count_is_an_error(tmp_path):
    class Broken:
        def embed(self, texts):
            return EmbedBatch([[1.0]], 0, 1)
    with pytest.raises(RuntimeError):
        retriever(tmp_path, Broken()).retrieve("orders", SHOP)


# ---------------------------------------------------------------- the OpenAI wrapper (fake client)
class FakeOpenAI:
    def __init__(self, usage=True):
        self.embeddings, self.requests, self.usage = self, [], usage

    def create(self, model, input):
        self.requests.append(list(input))
        data = [SimpleNamespace(index=i, embedding=[float(i), 1.0]) for i in reversed(range(len(input)))]
        usage = SimpleNamespace(total_tokens=10 * len(input)) if self.usage else None
        return SimpleNamespace(data=data, usage=usage)


def test_openai_embedder_batches_orders_and_sums_tokens():
    client = FakeOpenAI()
    batch = OpenAIEmbedder(client, "m", batch_size=2).embed(["a", "b", "c", "d", "e"])
    assert [len(r) for r in client.requests] == [2, 2, 1] and batch.calls == 3
    assert [v[0] for v in batch.vectors] == [0.0, 1.0, 0.0, 1.0, 0.0]         # out-of-order replies put back in order
    assert batch.tokens == 50


def test_openai_embedder_reports_unknown_tokens():
    assert OpenAIEmbedder(FakeOpenAI(usage=False), "m").embed(["a"]).tokens is None


# ---------------------------------------------------------------- steps 2 to 5 together
def test_question_to_validated_sql_catalog(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 't.db'}")
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
        conn.exec_driver_sql("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), total NUMERIC)")
        conn.exec_driver_sql("CREATE TABLE products (id INTEGER PRIMARY KEY, title TEXT)")
    snapshot = reflect_schema(engine)
    result = Retriever(FakeEmbedder(), "m", tmp_path / "cache", top_k=1).retrieve("total per customer", snapshot)
    ctx = build_context(snapshot, result.keys)
    assert "main.products" not in ctx.catalog                                  # not retrieved, so not allowed
    validate_sql("SELECT c.name, o.total FROM main.orders o JOIN main.customers c ON c.id = o.customer_id", ctx.catalog)