# Gold table schemas (given to the text to SQL agent)

All tables are Spark SQL tables. `data_year` is the Part D data year (2019 to 2023).
Money is US dollars of total drug cost paid by Part D plans, beneficiaries and others.
GLP-1 marts exclude fixed-ratio insulin combinations (Xultophy, Soliqua) unless noted.
CMS omits prescriber-drug rows with fewer than 11 claims, and blanks beneficiary counts
under 11, so beneficiary counts are lower bounds.

## partd_year_totals — one row per data_year, all Part D drugs
| column | type | meaning |
|---|---|---|
| data_year | int | data year |
| rows | bigint | prescriber x drug rows |
| prescribers | bigint | distinct prescriber NPIs (any drug) |
| claims | bigint | all-drug claims |
| drug_cost | decimal | all-drug total cost |
| glp1_claims | bigint | GLP-1 claims |
| glp1_drug_cost | decimal | GLP-1 total cost |
| glp1_prescribers | bigint | distinct NPIs with any GLP-1 row |
| glp1_claim_share | double | glp1_claims / claims |
| glp1_cost_share | double | glp1_drug_cost / drug_cost |

## glp1_molecule_year — one row per data_year x molecule
Columns: data_year, molecule ('Semaglutide', 'Tirzepatide', 'Liraglutide', 'Dulaglutide',
'Exenatide', 'Lixisenatide', 'Albiglutide'), claims, fills_30day, drug_cost, prescribers
(distinct NPIs), benes_lower_bound, rows_benes_suppressed, rows, cost_per_fill
(drug_cost / fills_30day).

## glp1_brand_year — one row per data_year x molecule x brand_name
Same measure columns as glp1_molecule_year plus brand_name (for example 'Ozempic',
'Rybelsus', 'Wegovy', 'Mounjaro', 'Trulicity', 'Victoza', 'Saxenda', 'Byetta', 'Bydureon Bcise').

## glp1_state_year — one row per data_year x state
Same measure columns plus state (two-letter postal code; also territories and 'XX' for unknown).

## glp1_specialty_year — one row per data_year x specialty
Same measure columns plus specialty (CMS prescriber type, for example 'Internal Medicine',
'Family Practice', 'Endocrinology', 'Nurse Practitioner', 'Physician Assistant', 'Cardiology').

## fact_glp1 — one row per data_year x prescriber (npi) x brand_name, GLP-1 drugs only
Columns: data_year, npi (string), state, specialty, brand_name, generic_name, molecule,
is_insulin_combo (boolean; true for insulin + GLP-1 combinations), claims, fills_30day,
day_supply, drug_cost, benes (null when suppressed), benes_suppressed (boolean), ge65_claims.

## prescriber_year — one row per data_year x npi, all prescribers in Part D
Columns: data_year, npi, last_org_name, first_name, city, state, specialty.
