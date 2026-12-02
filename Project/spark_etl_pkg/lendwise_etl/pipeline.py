import os
import shutil
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

REQUIRED_COLS = ["loan_id", "loan_amount", "apr", "term_months", "purpose", "emp_length", "dti", "credit_score", "outcome", "realized_yield"]

def create_spark_session(app_name="LendWiseETL"):
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    # keeping simple for now, spark runs locally across threads instead of a cluster
    return SparkSession.builder.appName(app_name).master("local[*]").getOrCreate()

def rdd_cohort_summary(spark, rows):
    valid = spark.sparkContext.parallelize(rows).filter(lambda r: r[1] > 0)
    total_principal = valid.map(lambda r: float(r[1])).reduce(lambda a, b: a + b)
    by_purpose = (
        valid.map(lambda r: (r[0], (float(r[1]), 1)))
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
        .map(lambda kv: (kv[0], float(kv[1][0]), int(kv[1][1])))
    )
    return by_purpose.toDF(["purpose", "total_principal", "loan_count"]), total_principal

def audit_dataframe(df):
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    nulls = sum(df.filter(F.col(c).isNull()).count() for c in REQUIRED_COLS if c in df.columns)
    dups = -1
    if "loan_id" in df.columns:
        dups = df.groupBy("loan_id").count().filter(F.col("count") > 1).count()
    bad_vals = -1
    if not missing:
        bad_vals = df.filter((F.col("loan_amount") <= 0) | (F.col("apr") <= 0) | (F.col("dti") < 0)).count()
    return {
        "row_count": df.count(),
        "missing_columns": missing,
        "total_nulls": nulls,
        "duplicate_loan_ids": dups,
        "invalid_range_rows": bad_vals,
        "passed": (not missing and nulls == 0 and dups == 0 and bad_vals == 0),
    }

def compute_cohort_metrics(df):
    enriched = (
        df.withColumn("risk_band", F.when(F.col("credit_score") < 640, "HIGH").when(F.col("credit_score") < 720, "MEDIUM").otherwise("LOW"))
        .withColumn("is_default", F.when(F.col("outcome") == 1, 1.0).otherwise(0.0))
        .withColumn("is_prepaid", F.when(F.col("outcome") == 2, 1.0).otherwise(0.0))
    )
    return enriched.groupBy("purpose", "risk_band").agg(
        F.count("*").alias("loan_count"),
        F.round(F.avg("loan_amount"), 2).alias("avg_loan_amount"),
        F.round(F.avg("is_default"), 4).alias("default_rate"),
        F.round(F.avg("is_prepaid"), 4).alias("prepayment_rate"),
        F.round(F.avg("realized_yield"), 4).alias("avg_realized_yield"),
    ).orderBy("purpose", "risk_band")

@F.udf(DoubleType())
def _expected_yield_udf(apr, dti, credit_score, emp_length):
    if apr is None or dti is None or credit_score is None or emp_length is None:
        return None
    penalty = max(0.0, (700.0 - float(credit_score)) * 0.00025 + float(dti) * 0.001 - float(emp_length) * 0.001)
    return round(float(apr) - penalty, 5)

def score_listings_with_udf(df, num_partitions=4):
    return df.repartition(num_partitions).withColumn(
        "udf_expected_yield", _expected_yield_udf(F.col("apr"), F.col("dti"), F.col("credit_score"), F.col("emp_length"))
    )

def run_spark_pipeline(csv_path, parquet_out_path, explain_plan=True):
    spark = create_spark_session()
    try:
        df = spark.read.csv(csv_path, header=True, inferSchema=True)
        audit = audit_dataframe(df)
        sample_rows = [(r["purpose"], float(r["loan_amount"])) for r in df.select("purpose", "loan_amount").limit(200).collect()]
        rdd_df, rdd_total = rdd_cohort_summary(spark, sample_rows)
        cohort_pdf = compute_cohort_metrics(df).toPandas()
        scored_df = score_listings_with_udf(df)
        if explain_plan:
            scored_df.explain(True)
        os.makedirs(os.path.dirname(parquet_out_path), exist_ok=True)
        try:
            scored_df.write.mode("overwrite").parquet(parquet_out_path)
        except Exception:
            # pyarrow fallback on windows when local hadoop winutils is absent
            shutil.rmtree(parquet_out_path, ignore_errors=True)
            os.makedirs(parquet_out_path, exist_ok=True)
            scored_df.toPandas().to_parquet(os.path.join(parquet_out_path, "part-00000.parquet"), index=False)
        return {"audit": audit, "rdd_sample_total": rdd_total, "rdd_summary": rdd_df.toPandas(), "cohort_metrics": cohort_pdf, "parquet_path": parquet_out_path}
    finally:
        spark.stop()
