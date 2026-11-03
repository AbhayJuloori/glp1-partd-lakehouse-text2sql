"""Classify each miss from the last evaluation by re-running the stored SQL (no model calls).

Categories
- extra_columns: the prediction contains the reference result as a subset of its
  columns (right rows, right order where it matters) plus columns nobody asked for
- wrong_result: the query ran but returns different rows or values
- sql_error / llm_unavailable: nothing to compare

Strict execution accuracy stays the headline number; this only explains misses.

    python -m glp1.diagnose
"""

from __future__ import annotations

import itertools
import json
import sys

from glp1.config import LAKE_DIR, REPO_ROOT
from glp1.evaluate import register, results_match

sys.path.insert(0, str(REPO_ROOT / "eval"))
from golden import GOLDEN  # noqa: E402


def classify(spark, rec: dict, ref_sql: str, ordered: bool) -> str:
    if rec["correct"]:
        return "correct"
    if rec.get("error"):
        return "llm_unavailable" if str(rec["error"]).startswith("llm_unavailable") else "sql_error"
    pred = [tuple(r) for r in spark.sql(rec["sql"]).collect()]
    gold = [tuple(r) for r in spark.sql(ref_sql).collect()]
    if pred and gold and len(pred[0]) > len(gold[0]):
        for cols in itertools.combinations(range(len(pred[0])), len(gold[0])):
            if results_match([tuple(r[i] for i in cols) for r in pred], gold, ordered):
                return "extra_columns"
    return "wrong_result"


def main() -> int:
    from glp1.spark import get_spark

    path = LAKE_DIR / "_reports" / "text2sql_eval.json"
    ev = json.loads(path.read_text())
    ref = {g[0]: (g[4], g[2]) for g in GOLDEN}
    spark = get_spark()
    register(spark)
    counts: dict[str, int] = {}
    for rec in ev["records"]:
        sql, ordered = ref[rec["id"]]
        rec["miss_category"] = classify(spark, rec, sql, ordered)
        counts[rec["miss_category"]] = counts.get(rec["miss_category"], 0) + 1
    ev["miss_categories"] = counts
    path.write_text(json.dumps(ev, indent=1, default=str))

    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{REPO_ROOT / 'mlflow.db'}")
    runs = mlflow.search_runs(experiment_names=["glp1-text2sql"], order_by=["start_time DESC"], max_results=1)
    if len(runs):
        with mlflow.start_run(run_id=runs.iloc[0]["run_id"]):
            mlflow.log_metrics({f"miss_{k}": v for k, v in counts.items() if k != "correct"})
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
