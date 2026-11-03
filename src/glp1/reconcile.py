"""Row count and sum checks from source file to gold marts; non-zero exit on any miss."""

from __future__ import annotations

from decimal import Decimal

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from glp1.config import raw_file


def _check(stage, name, left, right, tol=0.0) -> dict:
    lv, rv = Decimal(str(left or 0)), Decimal(str(right or 0))
    return {"stage": stage, "check": name, "left": float(lv), "right": float(rv), "diff": float(lv - rv),
            "passed": abs(lv - rv) <= Decimal(str(tol))}


def count_source_lines(years) -> dict[int, int]:
    out = {}
    for y in years:
        with open(raw_file(y), "rb") as fh:
            out[y] = sum(1 for line in fh if line.strip()) - 1
    return out


def _by_year(df: DataFrame, expr) -> dict:
    return {r["data_year"]: r["v"] for r in df.groupBy("data_year").agg(expr.alias("v")).collect()}


def reconcile(bronze, silver, quarantine, gold, source_lines: dict | None = None) -> list[dict]:
    checks = []
    b = _by_year(bronze, F.count("*"))
    s = _by_year(silver, F.count("*"))
    q = _by_year(quarantine, F.count("*"))
    for y in sorted(b):
        if source_lines is not None:
            checks.append(_check("1 source = bronze", f"{y} rows", source_lines[y], b[y]))
        checks.append(_check("2 bronze = silver + quarantine", f"{y} rows", b[y], s.get(y, 0) + q.get(y, 0)))

    tot = {r["data_year"]: r for r in gold["partd_year_totals"].collect()}
    s_claims = _by_year(silver, F.sum("claims"))
    s_cost = _by_year(silver, F.sum("drug_cost"))
    for y in sorted(s):
        checks.append(_check("3 silver = gold", f"{y} all-drug claims", s_claims[y], tot[y]["claims"]))
        checks.append(_check("3 silver = gold", f"{y} all-drug cost", s_cost[y], tot[y]["drug_cost"], 0.01))

    core = gold["fact_glp1"].filter(~F.col("is_insulin_combo"))
    f_claims = _by_year(core, F.sum("claims"))
    f_cost = _by_year(core, F.sum("drug_cost"))
    for name in ["glp1_molecule_year", "glp1_brand_year", "glp1_state_year", "glp1_specialty_year"]:
        a_claims = _by_year(gold[name], F.sum("claims"))
        a_cost = _by_year(gold[name], F.sum("drug_cost"))
        for y in sorted(f_claims):
            checks.append(_check("4 fact = marts", f"{y} {name} claims", f_claims[y], a_claims.get(y)))
            checks.append(_check("4 fact = marts", f"{y} {name} cost", f_cost[y], a_cost.get(y), 0.01))
    for y in sorted(f_claims):
        checks.append(_check("4 fact = marts", f"{y} partd_year_totals glp1 claims", f_claims[y], tot[y]["glp1_claims"]))
    return checks
