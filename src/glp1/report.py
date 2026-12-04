"""Charts and docs/assets/kpis.json from the run reports.

    python -m glp1.report
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from glp1.config import LAKE_DIR, REPO_ROOT  # noqa: E402

ASSETS = REPO_ROOT / "docs" / "assets"
REPORTS = LAKE_DIR / "_reports"
COLORS = {"Semaglutide": "#2f6fb0", "Tirzepatide": "#d9822b", "Dulaglutide": "#3c8d5a", "Liraglutide": "#8e6bb8",
          "Exenatide": "#9aa0a6", "Lixisenatide": "#c4c7cc", "Albiglutide": "#e0e2e5"}


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(ASSETS / name, dpi=150)
    plt.close(fig)


def _f(df):
    return df.apply(lambda c: c.astype(float) if c.dtype == object and c.map(lambda v: hasattr(v, "as_tuple")).any() else c)


def _clean(o):
    """NaN (empty sums of suppressed counts) is not valid JSON; write null."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    if hasattr(o, "as_tuple"):
        return float(o)
    return o


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    tot = _f(pd.read_parquet(REPORTS / "partd_year_totals.parquet")).sort_values("data_year")
    mol = _f(pd.read_parquet(REPORTS / "glp1_molecule_year.parquet"))
    brand = _f(pd.read_parquet(REPORTS / "glp1_brand_year.parquet"))
    state = _f(pd.read_parquet(REPORTS / "glp1_state_year.parquet"))
    spec = _f(pd.read_parquet(REPORTS / "glp1_specialty_year.parquet"))

    fig, ax = plt.subplots(figsize=(7, 3.8))
    piv = mol.pivot_table(index="data_year", columns="molecule", values="drug_cost", aggfunc="sum").fillna(0) / 1e9
    order = piv.sum().sort_values(ascending=False).index
    bottom = None
    for m in order:
        ax.bar(piv.index.astype(str), piv[m], bottom=bottom, color=COLORS.get(m, "#999"), label=m, width=0.6)
        bottom = piv[m] if bottom is None else bottom + piv[m]
    for x, v in zip(piv.index.astype(str), piv.sum(axis=1)):
        ax.text(x, v, f"${v:.1f}B", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Part D drug cost ($B)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax, "GLP-1 drug cost by molecule")
    _save(fig, "cost_by_molecule.png")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(tot["data_year"].astype(str), tot["glp1_cost_share"], marker="o", color="#2f6fb0", label="share of Part D cost")
    ax.plot(tot["data_year"].astype(str), tot["glp1_claim_share"], marker="o", color="#d9822b", label="share of Part D claims")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "GLP-1 share of all Part D")
    _save(fig, "glp1_share.png")

    y = int(tot["data_year"].max())
    top_spec = spec[spec.data_year == y].sort_values("claims", ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(top_spec["specialty"], top_spec["claims"] / 1e6, color="#2f6fb0")
    ax.set_xlabel("GLP-1 claims (millions)", fontsize=9)
    _style(ax, f"GLP-1 claims by prescriber specialty, {y}")
    _save(fig, "claims_by_specialty.png")

    st = state[(state.data_year == y) & (state.state.str.len() == 2)].copy()
    st = st.merge(pd.DataFrame({"state": st.state}), on="state")
    top_st = st.sort_values("claims", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(top_st["state"], top_st["claims"] / 1e6, color="#3c8d5a")
    ax.set_xlabel("GLP-1 claims (millions)", fontsize=9)
    _style(ax, f"Top 15 states by GLP-1 claims, {y}")
    _save(fig, "claims_by_state.png")

    kpis = {
        "totals": tot.to_dict("records"),
        "molecule_year": mol.sort_values(["data_year", "drug_cost"], ascending=[True, False]).to_dict("records"),
        "brand_latest": brand[brand.data_year == y].sort_values("claims", ascending=False).head(12).to_dict("records"),
        "specialty_latest": spec[spec.data_year == y].sort_values("claims", ascending=False).head(10).to_dict("records"),
        "reconciliation": json.loads((REPORTS / "reconciliation.json").read_text()),
        "layers": json.loads((REPORTS / "layer_counts.json").read_text()),
    }
    ev = REPORTS / "text2sql_eval.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        s = e["summary"]  # Includes serving metrics when available in the evaluation.
        kpis["text2sql"] = {"model": e["model"], "summary": s, "miss_categories": e.get("miss_categories"),
                            "records": [{k: r.get(k) for k in ["id", "type", "question", "sql", "ref_sql", "correct", "error", "repaired", "miss_category"]}
                                        for r in e["records"]]}
        types = [k[3:] for k in s if k.startswith("ex_") and k != "execution_accuracy"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.bar(types, [s[f"ex_{t}"] for t in types], color="#2f6fb0")
        for i, t in enumerate(types):
            ax.text(i, s[f"ex_{t}"], f"{s[f'ex_{t}']:.0%}", ha="center", va="bottom", fontsize=9)
        ax.axhline(s["execution_accuracy"], color="#d9822b", ls="--", lw=1)
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _style(ax, f"Text to SQL execution accuracy by question type (overall {s['execution_accuracy']:.0%})")
        _save(fig, "text2sql_accuracy.png")
    (ASSETS / "kpis.json").write_text(json.dumps(_clean(kpis), indent=1, default=float, allow_nan=False))
    print("report written")


if __name__ == "__main__":
    main()
