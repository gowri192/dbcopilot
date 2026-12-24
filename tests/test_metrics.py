import hashlib
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine

from app.database import Database
from app.generation import ChatReply, ModelError
from app.metrics import COMPARED, compare_resources, resources
from app.retrieval import EmbedBatch, EmbeddingError, OpenAIEmbedder, Retriever, terms
from app.service import AskResult, AskService


def result(**kw):
    base = dict(mode="rag", status="ok", attempts=1, elapsed_ms=400,
                usage={"llm_calls": 1, "input_tokens": 800, "output_tokens": 60, "total_tokens": 860},
                retrieval={"index_source": "disk", "question_cached": True, "embedding_calls": 0, "embedding_tokens": 0},
                schema_stats={"tables_in_context": 2, "total_tables": 9, "columns_in_context": 6, "schema_chars": 500})
    return AskResult(**{**base, **kw})


# ---------------------------------------------------------------- resources()
def test_resources_of_a_rag_answer():
    assert resources(result()) == {
        "elapsed_ms": 400, "attempts": 1, "llm_calls": 1, "input_tokens": 800, "output_tokens": 60,
        "total_tokens": 860, "embedding_calls": 0, "embedding_tokens": 0, "all_tokens": 860,
        "tables_in_context": 2, "total_tables": 9, "columns_in_context": 6, "schema_chars": 500,
        "cache_hits": ["schema_embeddings", "question_embedding"],
    }


def test_full_mode_uses_no_embeddings_and_has_no_cache_hits():
    res = resources(result(mode="full", retrieval=None))
    assert (res["embedding_calls"], res["embedding_tokens"], res["cache_hits"]) == (0, 0, [])


def test_a_freshly_built_index_is_not_a_cache_hit():
    retrieval = {"index_source": "built", "question_cached": False, "embedding_calls": 2, "embedding_tokens": 120}
    res = resources(result(retrieval=retrieval))
    assert res["cache_hits"] == [] and res["embedding_calls"] == 2 and res["all_tokens"] == 980


def test_nothing_spent_is_a_true_zero_but_a_failed_model_call_is_unknown():
    refused = resources(AskResult(mode="rag", status="error", error={"code": "INVALID_QUESTION", "message": "x"}))
    assert (refused["llm_calls"], refused["total_tokens"], refused["all_tokens"]) == (0, 0, 0)
    for code in ("MODEL_ERROR", "INTERNAL"):
        res = resources(AskResult(mode="rag", status="error", error={"code": code, "message": "x"}))
        assert (res["llm_calls"], res["total_tokens"], res["embedding_calls"], res["all_tokens"]) == (None, None, None, None)


def test_unknown_token_counts_stay_unknown():
    res = resources(result(usage={"llm_calls": 1, "input_tokens": None, "output_tokens": None, "total_tokens": None}))
    assert res["total_tokens"] is None and res["all_tokens"] is None


# ---------------------------------------------------------------- compare_resources()
def test_compare_reports_savings_and_percentages():
    rag = {**resources(result()), "input_tokens": 200, "total_tokens": 250, "schema_chars": 500}
    full = {**resources(result()), "input_tokens": 1000, "total_tokens": 1060, "schema_chars": 2000, "elapsed_ms": 300}
    cmp = compare_resources(rag, full)
    assert cmp["input_tokens"] == {"rag": 200, "full": 1000, "saved": 800, "saved_percent": 80.0}
    assert cmp["schema_chars"]["saved_percent"] == 75.0
    assert cmp["elapsed_ms"] == {"rag": 400, "full": 300, "saved": -100, "saved_percent": -33.3}    # RAG can be slower
    assert set(COMPARED) <= set(cmp) and cmp["cache_hits"]["rag"] == ["schema_embeddings", "question_embedding"]


def test_compare_never_invents_numbers():
    rag = {"llm_calls": None, "embedding_calls": 0}
    full = {"llm_calls": 1, "embedding_calls": 0}
    cmp = compare_resources(rag, full)
    assert cmp["llm_calls"] == {"rag": None, "full": 1, "saved": None, "saved_percent": None}
    assert cmp["embedding_calls"] == {"rag": 0, "full": 0, "saved": 0, "saved_percent": None}    # 0 / 0: no percentage


# ---------------------------------------------------------------- through the real service
class BagEmbedder:
    def embed(self, texts):
        vectors = []
        for t in texts:
            v = [0.0] * 256
            for w in terms(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
            vectors.append(v)
        return EmbedBatch(vectors, len(texts), 1)


SPEND_SQL = ("SELECT c.name, SUM(o.total) AS spend FROM main.orders o "
             "JOIN main.customers c ON c.id = o.customer_id GROUP BY c.name ORDER BY spend DESC")


def reply():
    return ChatReply(json.dumps({"missing_requirements": [], "sql": SPEND_SQL, "explanation": "Spend."}), 100, 20)


class ByContentChat:
    """Answers normally, except when the whole schema (including `secrets`) is in the prompt."""

    def complete(self, messages):
        if "main.secrets" in messages[1]["content"]:
            raise ModelError("The language model request failed.")
        return reply()


class AlwaysChat:
    def complete(self, messages):
        return reply()


@pytest.fixture
def svc_factory(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 't.db'}")
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
        conn.exec_driver_sql("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), total NUMERIC)")
        conn.exec_driver_sql("CREATE TABLE secrets (id INTEGER PRIMARY KEY, token TEXT)")
        conn.exec_driver_sql("INSERT INTO customers VALUES (1,'Ann'),(2,'Bob')")
        conn.exec_driver_sql("INSERT INTO orders VALUES (1,1,10.5),(2,2,5)")
    return lambda chat: AskService(Database(engine, max_rows=100),
                                   Retriever(BagEmbedder(), "m", tmp_path / "cache", top_k=1), chat)


def test_rag_sends_less_than_full_and_to_dict_carries_resources(svc_factory):
    svc = svc_factory(AlwaysChat())
    rag, full = svc.ask("total per customer", "rag"), svc.ask("total per customer", "full")
    r, f = rag.to_dict()["resources"], full.to_dict()["resources"]
    assert (r["tables_in_context"], f["tables_in_context"], f["total_tables"]) == (2, 3, 3)
    assert (r["columns_in_context"], f["columns_in_context"]) == (5, 7)
    assert r["schema_chars"] < f["schema_chars"]


def test_compare_runs_both_and_one_failure_does_not_hide_the_other(svc_factory):
    both = svc_factory(ByContentChat()).compare("total per customer")
    assert (both["rag"].mode, both["full"].mode) == ("rag", "full")
    assert both["rag"].status == "ok" and both["rag"].rows == [["Ann", 10.5], ["Bob", 5.0]]
    assert both["full"].status == "error" and both["full"].error["code"] == "MODEL_ERROR"
    cmp = both["comparison"]
    assert cmp["tables_in_context"]["saved"] == 1 and cmp["llm_calls"]["saved"] is None     # full's spend is unknown


def test_compare_with_both_working_reports_real_savings(svc_factory):
    cmp = svc_factory(AlwaysChat()).compare("total per customer")["comparison"]
    assert cmp["schema_chars"]["saved"] > 0 and cmp["columns_in_context"]["saved"] == 2
    assert cmp["input_tokens"] == {"rag": 100, "full": 100, "saved": 0, "saved_percent": 0.0}


# ---------------------------------------------------------------- provider failures keep the facts we have
def test_a_failed_embedding_request_is_a_constant_embedding_error():
    class Client:
        embeddings = SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("401 bad key sk-SECRET")))
    with pytest.raises(EmbeddingError) as exc:
        OpenAIEmbedder(Client(), "m").embed(["a"])
    assert str(exc.value) == "The embedding request failed." and "SECRET" not in str(exc.value)


def test_embedding_provider_failure_is_a_502_not_a_vague_500(svc_factory):
    class Down:
        def embed(self, texts):
            raise EmbeddingError("The embedding request failed.")
    svc = svc_factory(AlwaysChat())
    svc._retriever = Retriever(Down(), "m", "unused-cache", top_k=1)
    result = svc.ask("total per customer", "rag")
    assert (result.http_status, result.error["code"], result.error["message"]) == (502, "MODEL_ERROR", "The embedding request failed.")


def test_a_model_failure_keeps_the_context_that_was_built(svc_factory):
    result = svc_factory(ByContentChat()).ask("total per customer", "full")
    assert result.error["code"] == "MODEL_ERROR" and len(result.context_tables) == 3
    assert result.to_dict()["resources"]["tables_in_context"] == 3 and result.to_dict()["resources"]["llm_calls"] is None