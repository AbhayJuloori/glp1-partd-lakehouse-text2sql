"""End to end run: bronze -> silver -> gold -> reconciliation.

    python -m glp1.run [--from-layer bronze|silver|gold]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pyspark.sql import functions as F

from glp1.config import LAKE_DIR, YEARS, read_table
from glp1.pipeline import build_bronze, build_gold, build_silver
from glp1.reconcile import count_source_lines, reconcile
from glp1.spark import get_spark

GOLD = ["prescriber_year", "fact_glp1", "partd_year_totals", "glp1_molecule_year", "glp1_brand_year",
        "glp1_state_year", "glp1_specialty_year"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--from-layer", default="bronze", choices=["bronze", "silver", "gold"])
    args = p.parse_args(argv)
    t0 = time.time()
    spark = get_spark()
    bronze = build_bronze(spark) if args.from_layer == "bronze" else read_table(spark, "bronze", "partd_prescriber_drug")
    print(f"bronze {time.time() - t0:.0f}s", flush=True)
    if args.from_layer in ("bronze", "silver"):
        silver, quarantine = build_silver(spark, bronze)
    else:
        silver, quarantine = read_table(spark, "silver", "prescriber_drug"), read_table(spark, "silver", "_quarantine")
    print(f"silver {time.time() - t0:.0f}s", flush=True)
    gold = build_gold(spark, silver)
    print(f"gold {time.time() - t0:.0f}s", flush=True)

    checks = reconcile(bronze, silver, quarantine, gold, count_source_lines(YEARS))
    reports = LAKE_DIR / "_reports"
    reports.mkdir(parents=True, exist_ok=True)
    layer_counts = {
        "bronze": {r["data_year"]: r["n"] for r in bronze.groupBy("data_year").agg(F.count("*").alias("n")).collect()},
        "silver": {r["data_year"]: r["n"] for r in silver.groupBy("data_year").agg(F.count("*").alias("n")).collect()},
        "quarantine": [r.asDict() for r in quarantine.withColumn("rule", F.explode(F.split("failed_rules", ",")))
                       .groupBy("data_year", "rule").count().orderBy("data_year", "rule").collect()],
        "gold": {n: gold[n].count() for n in GOLD},
    }
    (reports / "reconciliation.json").write_text(json.dumps(checks, indent=2))
    (reports / "layer_counts.json").write_text(json.dumps(layer_counts, indent=2, default=str))
    for n in ["partd_year_totals", "glp1_molecule_year", "glp1_brand_year", "glp1_state_year", "glp1_specialty_year"]:
        gold[n].toPandas().to_parquet(reports / f"{n}.parquet", index=False)
    failed = [c for c in checks if not c["passed"]]
    print(json.dumps(layer_counts, indent=1, default=str))
    print(f"reconciliation: {len(checks) - len(failed)} passed, {len(failed)} failed; total {time.time() - t0:.0f}s")
    for c in failed:
        print("  FAIL", c)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
