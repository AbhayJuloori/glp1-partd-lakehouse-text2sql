"""Pipeline rules, GLP-1 classification, mart totals and reconciliation on a hand-built fixture."""

from __future__ import annotations

from pyspark.sql import functions as F

import glp1.config as cfg
from glp1.reconcile import count_source_lines, reconcile


def test_quarantine_rules(layers):
    q = {r["failed_rules"] for r in layers["quarantine"].collect()}
    assert q == {"npi_10_digits", "claims_below_cms_floor", "duplicate_key"}
    assert layers["silver"].count() == 13 - 3


def test_glp1_classification_by_generic_name(layers):
    f = {(r["brand_name"], r["molecule"], r["is_insulin_combo"]) for r in layers["gold"]["fact_glp1"].collect()}
    assert ("Xultophy", "Liraglutide", True) in f
    assert ("Rybelsus", "Semaglutide", False) in f
    assert not any(b in {"Metformin Hcl", "Lisinopril", "Atorvastatin Calcium"} for b, _, _ in f)


def test_molecule_mart_excludes_insulin_combos(layers):
    m = {(r["data_year"], r["molecule"]): r for r in layers["gold"]["glp1_molecule_year"].collect()}
    assert m[(2022, "Liraglutide")]["claims"] == 20
    assert m[(2023, "Semaglutide")]["claims"] == 175
    assert m[(2023, "Semaglutide")]["prescribers"] == 2
    assert m[(2022, "Dulaglutide")]["benes_lower_bound"] is None  # only row is suppressed


def test_year_totals_and_shares(layers):
    t = {r["data_year"]: r for r in layers["gold"]["partd_year_totals"].collect()}
    assert t[2022]["claims"] == 100 + 50 + 200 + 20 + 15 + 300
    assert t[2022]["glp1_claims"] == 170
    assert abs(t[2022]["glp1_claim_share"] - 170 / 685) < 1e-12
    assert t[2023]["glp1_prescribers"] == 2


def test_reconciliation_passes(layers, raw_dir, monkeypatch):
    monkeypatch.setattr(cfg, "RAW_DIR", raw_dir)
    checks = reconcile(layers["bronze"], layers["silver"], layers["quarantine"], layers["gold"],
                       count_source_lines((2022, 2023)))
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]


def test_reconciliation_catches_dropped_rows(layers):
    broken = layers["silver"].filter(F.col("brand_name") != "Lisinopril")
    checks = reconcile(layers["bronze"], broken, layers["quarantine"], layers["gold"])
    assert any(not c["passed"] for c in checks)
