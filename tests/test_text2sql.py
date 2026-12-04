"""Agent plumbing and the execution-accuracy comparator, with a scripted fake LLM."""

from __future__ import annotations

from decimal import Decimal

import pytest

from glp1.evaluate import results_match, summarize
from glp1.text2sql import Text2SQL, extract_sql


def test_extract_sql_strips_fences_and_prose():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("Here you go:\nSELECT a FROM t") == "SELECT a FROM t"


@pytest.mark.parametrize(
    "pred,gold,ordered,ok",
    [
        ([(1, "a")], [("a", 1)], False, True),  # column order ignored
        ([(Decimal("1.0000001"),)], [(1.0,)], False, True),  # numeric tolerance
        ([("b",), ("a",)], [("a",), ("b",)], False, True),
        ([("b",), ("a",)], [("a",), ("b",)], True, False),  # order matters when ordered
        ([(1.0,)], [(1.1,)], False, False),
        ([(1, 2), (2, 1)], [(1, 2), (1, 2)], False, False),  # no per-row column shuffling
        ([("a", 1), ("b", 2)], [(1, "a"), (2, "b")], False, True),  # one mapping for all rows
        (None, [(1,)], False, False),
    ],
)
def test_results_match(pred, gold, ordered, ok):
    assert results_match(pred, gold, ordered) is ok


def test_agent_repairs_once(spark):
    replies = iter(["SELECT nope FROM missing_table", "SELECT 2 AS x"])

    def fake(messages, model):
        return {"choices": [{"message": {"content": next(replies)}}], "model": model}

    rec = Text2SQL(spark, model="fake", llm=fake).answer("q")
    assert rec["repaired"] and rec["rows"] == [(2,)] and rec["error"] is None


def test_repair_counts_both_calls(spark):
    replies = iter(["SELECT nope FROM missing_table", "SELECT 2 AS x"])

    def fake(messages, model):
        return {"choices": [{"message": {"content": next(replies)}}], "model": model,
                "usage": {"total_tokens": 10}, "_latency_s": 0.5}

    rec = Text2SQL(spark, model="fake", llm=fake).answer("q")
    assert rec["tokens"] == 20 and rec["latency_s"] == 1.0


def test_summary_by_type():
    recs = [{"type": "a", "correct": True, "error": None, "repaired": False},
            {"type": "a", "correct": False, "error": "x", "repaired": True},
            {"type": "b", "correct": True, "error": None, "repaired": False}]
    s = summarize(recs)
    assert s["execution_accuracy"] == 2 / 3 and s["ex_a"] == 0.5 and s["sql_errors"] == 1
    assert {"latency_p50_s", "latency_p95_s", "mean_tokens"}.isdisjoint(s)


@pytest.mark.parametrize(
    "metrics,p50,p95,mean_tokens",
    [
        ([{"latency_s": 0.0, "tokens": 0}], 0.0, 0.0, 0),
        ([{"latency_s": 2.0, "tokens": 30}, {"latency_s": 1.0, "tokens": None},
          {"latency_s": None, "tokens": 10}, {}], 1.5, 1.95, 20),
    ],
)
def test_summary_serving_metrics(metrics, p50, p95, mean_tokens):
    records = [dict(type="a", correct=False, error="x", repaired=True, **m) for m in metrics]
    summary = summarize(records)
    assert summary["latency_p50_s"] == pytest.approx(p50)
    assert summary["latency_p95_s"] == pytest.approx(p95)
    assert summary["mean_tokens"] == mean_tokens
