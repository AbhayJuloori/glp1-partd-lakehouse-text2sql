"""Execution accuracy of the text to SQL agent on the golden set, logged to MLflow.

A prediction is correct when its result set equals the reference result set:
numbers compared with relative tolerance 1e-6, strings exactly, row order only
for questions marked ordered, column order ignored.

    python -m glp1.evaluate [--model ID] [--limit N]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import defaultdict
from decimal import Decimal
from statistics import mean, median, quantiles

from glp1.config import LAKE_DIR, REPO_ROOT, read_table
from glp1.text2sql import DEFAULT_MODEL, PROMPT_VERSION, Text2SQL

sys.path.insert(0, str(REPO_ROOT / "eval"))
from golden import GOLDEN  # noqa: E402

TABLES = ["partd_year_totals", "glp1_molecule_year", "glp1_brand_year", "glp1_state_year",
          "glp1_specialty_year", "fact_glp1", "prescriber_year"]


def _norm(v):
    if isinstance(v, (Decimal, int, float)) and not isinstance(v, bool):
        return float(v)
    return v


def _row_key(row):
    return tuple(_norm(v) for v in row)


def _eq(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, float) and isinstance(y, float):
            if not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9):
                return False
        elif x != y:
            return False
    return True


def _rows_match(p, g, ordered: bool) -> bool:
    if ordered:
        return all(_eq(a, b) for a, b in zip(p, g))
    remaining = list(g)  # greedy multiset match tolerates near-equal floats
    for a in p:
        hit = next((i for i, b in enumerate(remaining) if _eq(a, b)), None)
        if hit is None:
            return False
        remaining.pop(hit)
    return True


def results_match(pred, gold, ordered: bool) -> bool:
    """Execution match. Column order may differ from the reference, but one column mapping
    must hold for every row; values are never reshuffled within a row."""
    if pred is None or len(pred) != len(gold):
        return False
    p = [_row_key(r) for r in pred]
    g = [_row_key(r) for r in gold]
    if not g:
        return True
    width = len(g[0])
    if any(len(r) != width for r in p + g):
        return False
    for perm in itertools.permutations(range(width)):
        if _rows_match([tuple(r[i] for i in perm) for r in p], g, ordered):
            return True
    return False


def register(spark):
    for t in TABLES:
        read_table(spark, "gold", t).createOrReplaceTempView(t)


def evaluate(spark, agent, golden=GOLDEN, sleep_s: float = 3.0) -> list[dict]:
    out = []
    for qid, qtype, ordered, question, ref_sql in golden:
        gold_rows = [tuple(r) for r in spark.sql(ref_sql).collect()]
        rec = agent.answer(question)
        rec.update(id=qid, type=qtype, ordered=ordered, ref_sql=ref_sql,
                   correct=results_match(rec.get("rows"), gold_rows, ordered),
                   gold_rows=[list(map(_norm, r)) for r in gold_rows[:10]])
        rec["rows"] = None if rec.get("rows") is None else [list(map(_norm, r)) for r in rec["rows"][:10]]
        out.append(rec)
        print(f"{qid:6s} {'OK ' if rec['correct'] else 'MISS'} {rec['sql'][:90]!r}", flush=True)
        time.sleep(sleep_s)
    return out


def summarize(records: list[dict]) -> dict:
    by = defaultdict(list)
    for r in records:
        by[r["type"]].append(r["correct"])
    s = {"n": len(records), "execution_accuracy": sum(r["correct"] for r in records) / len(records),
         "sql_errors": sum(r["error"] is not None for r in records),
         "repaired": sum(r["repaired"] for r in records)}
    for t, v in sorted(by.items()):
        s[f"ex_{t}"] = sum(v) / len(v)
        s[f"n_{t}"] = len(v)
    latencies = [r["latency_s"] for r in records if r.get("latency_s") is not None]
    tokens = [r["tokens"] for r in records if r.get("tokens") is not None]
    if latencies:
        s["latency_p50_s"] = median(latencies)
        s["latency_p95_s"] = (
            quantiles(latencies, n=20, method="inclusive")[-1] if len(latencies) > 1 else latencies[0]
        )
    if tokens:
        s["mean_tokens"] = mean(tokens)
    return s


def main(argv=None) -> int:
    import mlflow

    from glp1.spark import get_spark

    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)
    spark = get_spark()
    register(spark)
    golden = GOLDEN[: args.limit] if args.limit else GOLDEN
    agent = Text2SQL(spark, model=args.model)

    mlflow.set_tracking_uri(f"sqlite:///{REPO_ROOT / 'mlflow.db'}")
    mlflow.set_experiment("glp1-text2sql")
    with mlflow.start_run(run_name=f"{args.model}-{PROMPT_VERSION}"):
        mlflow.log_params({"model": args.model, "prompt_version": PROMPT_VERSION, "n_questions": len(golden),
                           "temperature": 0, "repair_rounds": 1})
        mlflow.log_text(agent.system, "system_prompt.txt")
        records = evaluate(spark, agent, golden)
        summary = summarize(records)
        mlflow.log_metrics(summary)
        mlflow.log_table({k: [json.dumps(r.get(k), default=str) if isinstance(r.get(k), (list, dict)) else r.get(k)
                              for r in records]
                          for k in ["id", "type", "question", "sql", "ref_sql", "correct", "repaired", "error",
                                    "latency_s", "tokens", "returned_model"]}, "predictions.json")
    reports = LAKE_DIR / "_reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "text2sql_eval.json").write_text(json.dumps({"model": args.model, "summary": summary, "records": records},
                                                           indent=1, default=str))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
