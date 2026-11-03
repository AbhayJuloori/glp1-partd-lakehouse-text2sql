"""Bronze, silver and gold layers.

bronze  every source column as a string, plus data_year, _source_file, _ingested_at
silver  typed and rule-checked prescriber x drug x year rows; failures in _quarantine
gold    prescriber_year, partd_year_totals, fact_glp1 and four GLP-1 aggregate marts
"""

from __future__ import annotations

from datetime import datetime, timezone

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from glp1.config import GLP1_MOLECULES, INSULIN_COMBO_MARKERS, YEARS, raw_file, read_table, write_table

SILVER_SPEC = {
    "npi": ("Prscrbr_NPI", "string"),
    "last_org_name": ("Prscrbr_Last_Org_Name", "string"),
    "first_name": ("Prscrbr_First_Name", "string"),
    "city": ("Prscrbr_City", "string"),
    "state": ("Prscrbr_State_Abrvtn", "string"),
    "state_fips": ("Prscrbr_State_FIPS", "string"),
    "specialty": ("Prscrbr_Type", "string"),
    "specialty_source": ("Prscrbr_Type_Src", "string"),
    "brand_name": ("Brnd_Name", "string"),
    "generic_name": ("Gnrc_Name", "string"),
    "claims": ("Tot_Clms", "bigint"),
    "fills_30day": ("Tot_30day_Fills", "double"),
    "day_supply": ("Tot_Day_Suply", "bigint"),
    "drug_cost": ("Tot_Drug_Cst", "decimal(14,2)"),
    "benes": ("Tot_Benes", "bigint"),
    "ge65_claims": ("GE65_Tot_Clms", "bigint"),
    "ge65_drug_cost": ("GE65_Tot_Drug_Cst", "decimal(14,2)"),
    "ge65_suppress_flag": ("GE65_Sprsn_Flag", "string"),
    "benes_suppress_flag": ("GE65_Bene_Sprsn_Flag", "string"),
}
KEY = ["data_year", "npi", "brand_name", "generic_name"]


# ---- bronze -----------------------------------------------------------------


def build_bronze(spark: SparkSession, years=YEARS, write: bool = True) -> DataFrame:
    ts = datetime.now(timezone.utc).replace(microsecond=0)
    parts = []
    for y in years:
        df = spark.read.option("header", "true").option("mode", "PERMISSIVE").csv(str(raw_file(y)))
        parts.append(df.withColumn("data_year", F.lit(y)).withColumn("_source_file", F.lit(raw_file(y).name)))
    bronze = parts[0]
    for p in parts[1:]:
        bronze = bronze.unionByName(p, allowMissingColumns=True)
    bronze = bronze.withColumn("_ingested_at", F.lit(ts).cast("timestamp"))
    if write:
        write_table(bronze, "bronze", "partd_prescriber_drug", ["data_year"])
        bronze = read_table(spark, "bronze", "partd_prescriber_drug")
    return bronze


# ---- silver -----------------------------------------------------------------


def _clean(col: str) -> Column:
    v = F.trim(F.col(col))
    return F.when(v == "", None).otherwise(v)


def cast_rows(b: DataFrame) -> DataFrame:
    exprs, fails = [], []
    for out, (raw, dtype) in SILVER_SPEC.items():
        r = _clean(raw)
        t = r.cast(dtype)
        exprs.append(t.alias(out))
        fails.append(F.when(r.isNotNull() & t.isNull(), F.lit(out)))
    return b.select("data_year", *exprs, F.concat_ws(",", *fails).alias("_cast_failures"), "_source_file")


RULES = {
    "cast_failure": F.col("_cast_failures") == "",
    "npi_10_digits": F.col("npi").rlike(r"^\d{10}$"),
    "null_generic_name": F.col("generic_name").isNotNull(),
    "claims_below_cms_floor": F.col("claims") >= 11,  # CMS publishes only rows with 11+ claims
    "negative_amount": (F.col("drug_cost") >= 0) & (F.col("day_supply") >= 0),
    "fills_below_claims": F.col("fills_30day") >= F.col("claims") * 0.999,
}


def build_silver(spark: SparkSession, bronze: DataFrame, write: bool = True) -> tuple[DataFrame, DataFrame]:
    typed = cast_rows(bronze)
    failures = [F.when(F.coalesce(v, F.lit(False)) == F.lit(False), F.lit(k)) for k, v in RULES.items()]
    flagged = typed.withColumn("_failed_rules", F.concat_ws(",", *failures))
    w = Window.partitionBy(*KEY).orderBy(F.col("claims").desc())
    flagged = flagged.withColumn("_rn", F.row_number().over(w))
    flagged = flagged.withColumn(
        "_failed_rules",
        F.when((F.col("_rn") > 1) & (F.col("_failed_rules") == ""), F.lit("duplicate_key")).otherwise(F.col("_failed_rules")),
    )
    silver = (
        flagged.filter(F.col("_failed_rules") == "")
        .drop("_failed_rules", "_rn", "_cast_failures", "_source_file")
        .withColumn("benes_suppressed", F.col("benes").isNull())
    )
    quarantine = flagged.filter(F.col("_failed_rules") != "").select(
        "data_year",
        F.to_json(F.struct(*[F.col(k) for k in KEY])).alias("record_key"),
        F.col("_failed_rules").alias("failed_rules"),
        F.to_json(F.struct(*SILVER_SPEC.keys())).alias("record"),
    )
    if write:
        write_table(silver, "silver", "prescriber_drug", ["data_year"])
        write_table(quarantine, "silver", "_quarantine")
        silver = read_table(spark, "silver", "prescriber_drug")
        quarantine = read_table(spark, "silver", "_quarantine")
    return silver, quarantine


# ---- gold -------------------------------------------------------------------


def molecule_expr() -> Column:
    g = F.lower(F.col("generic_name"))
    expr = None
    for key, label in GLP1_MOLECULES.items():
        cond = g.contains(key)
        expr = F.when(cond, F.lit(label)) if expr is None else expr.when(cond, F.lit(label))
    return expr


def fact_glp1(silver: DataFrame) -> DataFrame:
    g = F.lower(F.col("generic_name"))
    combo = None
    for m in INSULIN_COMBO_MARKERS:
        combo = g.contains(m) if combo is None else combo | g.contains(m)
    return (
        silver.withColumn("molecule", molecule_expr())
        .filter(F.col("molecule").isNotNull())
        .withColumn("is_insulin_combo", combo)
        .select(
            "data_year", "npi", "state", "specialty", "brand_name", "generic_name", "molecule", "is_insulin_combo",
            "claims", "fills_30day", "day_supply", "drug_cost", "benes", "benes_suppressed", "ge65_claims",
        )
    )


def prescriber_year(silver: DataFrame) -> DataFrame:
    w = Window.partitionBy("data_year", "npi").orderBy(F.col("claims").desc())
    return (
        silver.withColumn("_rn", F.row_number().over(w))
        .filter("_rn = 1")
        .select("data_year", "npi", "last_org_name", "first_name", "city", "state", "specialty")
    )


def partd_year_totals(silver: DataFrame, glp: DataFrame) -> DataFrame:
    allr = silver.groupBy("data_year").agg(
        F.count("*").alias("rows"),
        F.countDistinct("npi").alias("prescribers"),
        F.sum("claims").alias("claims"),
        F.sum("drug_cost").alias("drug_cost"),
    )
    g = glp.filter(~F.col("is_insulin_combo")).groupBy("data_year").agg(
        F.sum("claims").alias("glp1_claims"),
        F.sum("drug_cost").alias("glp1_drug_cost"),
        F.countDistinct("npi").alias("glp1_prescribers"),
    )
    return (
        allr.join(g, "data_year", "left")
        .withColumn("glp1_claim_share", F.col("glp1_claims") / F.col("claims"))
        .withColumn("glp1_cost_share", F.col("glp1_drug_cost") / F.col("drug_cost"))
    )


def _agg(df: DataFrame, keys: list[str]) -> DataFrame:
    return (
        df.groupBy(*keys)
        .agg(
            F.sum("claims").alias("claims"),
            F.sum("fills_30day").alias("fills_30day"),
            F.sum("drug_cost").alias("drug_cost"),
            F.countDistinct("npi").alias("prescribers"),
            F.sum("benes").alias("benes_lower_bound"),
            F.sum(F.col("benes_suppressed").cast("int")).alias("rows_benes_suppressed"),
            F.count("*").alias("rows"),
        )
        .withColumn("cost_per_fill", F.col("drug_cost") / F.col("fills_30day"))
    )


def build_gold(spark: SparkSession, silver: DataFrame, write: bool = True) -> dict[str, DataFrame]:
    glp = fact_glp1(silver)
    core = glp.filter(~F.col("is_insulin_combo"))
    gold = {
        "prescriber_year": prescriber_year(silver),
        "fact_glp1": glp,
        "partd_year_totals": partd_year_totals(silver, glp),
        "glp1_molecule_year": _agg(core, ["data_year", "molecule"]),
        "glp1_brand_year": _agg(core, ["data_year", "molecule", "brand_name"]),
        "glp1_state_year": _agg(core, ["data_year", "state"]),
        "glp1_specialty_year": _agg(core, ["data_year", "specialty"]),
    }
    if write:
        for name, df in gold.items():
            write_table(df, "gold", name)
            gold[name] = read_table(spark, "gold", name)
    return gold
