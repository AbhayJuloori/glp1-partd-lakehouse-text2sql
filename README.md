# GLP-1 prescribing lakehouse and text to SQL on CMS Part D

A medallion pipeline in PySpark and Delta Lake over five years of CMS Medicare Part D
Prescribers by Provider and Drug files (2019 to 2023, 128.5 million rows), with gold marts
tracking GLP-1 claims, spend and prescribers by molecule, brand, specialty and state. On
top, a text to SQL agent answers commercial questions in Spark SQL from documented table
schemas; it is scored by execution accuracy on 40 hand-written questions split by question
type, with prompts, SQL and scores logged to MLflow.

**Demo page:** https://abhayjuloori.github.io/glp1-partd-lakehouse-text2sql/

## Problem

Commercial analytics teams in diabetes and obesity want to know how fast GLP-1 use is
growing, which molecules and brands are winning, and who prescribes them. Part D prescriber
files answer that, but they are 25 million rows a year, brand names change every year, and
small cells are suppressed. And most of the people asking the questions do not write SQL,
so a natural-language interface is useful only if you can show how often it is right.

## Data

[CMS Medicare Part D Prescribers by Provider and Drug](https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers/medicare-part-d-prescribers-by-provider-and-drug),
data years 2019 to 2023 (about 3.6 GB of CSV per year). One row per prescriber NPI x brand
x generic. CMS omits rows with fewer than 11 claims and blanks beneficiary counts under 11.
`scripts/download_data.py` downloads the files and retries when data.cms.gov rate-limits
(it answers with an HTML "Deny" page, which the script detects).

| Data year | Rows (bronze = silver) |
|---|---|
| 2019 | 25,401,870 |
| 2020 | 25,209,729 |
| 2021 | 25,231,862 |
| 2022 | 25,869,521 |
| 2023 | 26,794,878 |

## Method

```
CSV (5 years) ─► bronze  all strings + data_year, _source_file, _ingested_at   (partitioned by year)
              ─► silver  typed; rules: cast, 10-digit NPI, generic name present,
                         claims >= 11 (CMS floor), no negative amounts, unique key
                         failures -> _quarantine
              ─► gold    prescriber_year, partd_year_totals, fact_glp1,
                         glp1_{molecule,brand,state,specialty}_year
              ─► reconciliation (65 checks, non-zero exit on any miss)
gold + docs/schema.md ─► text to SQL agent ─► Spark SQL ─► execution accuracy vs golden set ─► MLflow
```

- **GLP-1 by generic name.** Rows are classified on `Gnrc_Name` (semaglutide,
  tirzepatide, liraglutide, dulaglutide, exenatide, lixisenatide, albiglutide), because brand
  lists change every year (Mounjaro arrives in 2022, Wegovy rows in 2023). Insulin + GLP-1
  combinations (Xultophy, Soliqua) are kept in `fact_glp1` with `is_insulin_combo` and
  excluded from the marts.
- **Reconciliation.** Source file lines = bronze rows per year; bronze = silver + quarantine;
  silver all-drug claims and cost = `partd_year_totals`; GLP-1 fact claims and cost = each of
  the four marts and the year totals.
- **Text to SQL agent** (`src/glp1/text2sql.py`). The model sees only
  [docs/schema.md](docs/schema.md) and a short rule block, returns one Spark SQL query at
  temperature 0, and gets one repair round if Spark raises. Model:
  **`nvidia/nemotron-3-ultra-550b-a55b:free`** through OpenRouter (a free model; the first
  choice, `google/gemma-4-31b-it:free`, was rate-limited upstream at run time).
- **Golden set** (`eval/golden.py`). 40 questions with hand-written reference SQL, 8 each
  of aggregation, filter, time window, ranking, and join/ratio. A prediction counts only if
  its result set equals the reference result set (numbers to 1e-6 relative, row order
  only where the question implies it, columns may come in any order but one column mapping
  must hold for every row). Each run logs parameters, the
  system prompt, per-type accuracy and a per-question table to MLflow (`mlflow.db`).
  `src/glp1/diagnose.py` re-runs the stored SQL to classify misses without new model calls.

## Results

Full pipeline: 17 minutes for 128.5 million rows on a 16 GB laptop (Spark local[4]).
Reconciliation 65 of 65; quarantine 0 rows (the published files pass every rule).

| GLP-1 in Part D | 2019 | 2023 |
|---|---|---|
| Claims | 3.64M | 14.08M |
| Total drug cost | $3.93B | $19.05B |
| Share of all Part D drug cost | 2.9% | 9.0% |
| Share of all Part D claims | 0.28% | 1.01% |
| Prescribers with any GLP-1 row | 71,577 | 171,805 |

| Molecule | 2019 claims | 2023 claims | 2023 cost | 2023 cost per 30-day fill |
|---|---|---|---|---|
| Semaglutide | 387,438 | 7,171,085 | $9.67B | $954 |
| Dulaglutide | 1,849,035 | 4,851,616 | $6.67B | $983 |
| Tirzepatide | – | 1,521,598 | $1.97B | $1,096 |
| Liraglutide | 1,085,898 | 425,747 | $0.62B | $992 |
| Exenatide | 316,291 | 112,470 | $0.13B | $844 |

In 2023 family practice (4.06M claims), internal medicine (3.56M) and nurse practitioners
(2.81M) each wrote more GLP-1 claims than endocrinology (2.00M).

**Text to SQL** (40 questions, one run):

| Question type | Execution accuracy |
|---|---|
| Aggregation | 8 / 8 |
| Filter | 6 / 8 |
| Time window | 8 / 8 |
| Ranking | 3 / 8 |
| Join / ratio | 8 / 8 |
| **Overall** | **33 / 40 = 82.5%** |

No query failed to run and none needed the repair round. (A December fix stopped the
comparator from reordering values inside each row; every counted answer but one returns a
single column, and that one matches the reference column order, so the score is unchanged.) All 7 misses are the same kind:
the model returned the right rows plus a metric column the question did not ask for (for
example the state *and* its claims for "top 5 states"). Strict result-set matching scores
those as wrong, and that is the number reported; the split by question type shows the
weakness is in ranking and list questions, not in the arithmetic. For context, frontier
models score roughly 55 to 75% execution accuracy on the much harder BIRD benchmark; this
golden set uses a small, documented schema, so the numbers are not comparable.

## Limitations

- Suppression: rows under 11 claims are missing and beneficiary counts under 11 are blank,
  so totals are what CMS publishes and beneficiary counts are lower bounds.
- Part D excluded drugs used only for weight loss in these years, so this is mostly type 2
  diabetes use, not the obesity market.
- Drug cost is gross, before manufacturer rebates.
- The golden set is 40 questions written by the author: small, and easier than public
  benchmarks. One run of one free model; results can change with the model version.
- Runs locally on Spark 3.5 and Delta 3.2, not on a Databricks workspace.

## How to run

Needs Python 3.10 to 3.12, Java 17, about 30 GB of free disk, and an OpenRouter key for the agent.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py               # ~18 GB
python -m glp1.run                            # bronze -> silver -> gold -> reconciliation
OPENROUTER_API_KEY=... python -m glp1.evaluate   # 40 questions, logs to MLflow
python -m glp1.diagnose                       # classify misses (no model calls)
python -m glp1.report                         # charts + docs/assets/kpis.json
mlflow ui --backend-store-uri sqlite:///mlflow.db
SPARK_MASTER=local[2] pytest -q
```

## Layout

```
src/glp1/   config, pipeline (bronze/silver/gold), reconcile, run,
            text2sql (agent), evaluate (golden set + MLflow), diagnose, report
eval/       golden.py: 40 questions with reference SQL
docs/       demo page, schema.md (the agent's only view of the data)
tests/      fixture pipeline tests, comparator and agent tests with a fake model
```
