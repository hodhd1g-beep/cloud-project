import sys
import json
import time
import boto3
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType, DoubleType
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import RegressionEvaluator, MulticlassClassificationEvaluator, ClusteringEvaluator
from pyspark.ml.stat import Correlation

args = {}
for opt in ["JOB_NAME"]:
    if f"--{opt}" in sys.argv:
        args[opt] = getResolvedOptions(sys.argv, [opt])[opt]

job_name = args.get("JOB_NAME", "F15-spark")

def get_opt(name, default=None):
    flag = f"--{name}"
    if flag in sys.argv:
        idx = sys.argv.index(flag)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return default

BUCKET = "cloud-dist-project-2026-yousef"
DEFAULT_INPUT = f"s3://{BUCKET}/household_power_consumption.txt"
input_path = get_opt("input_path", DEFAULT_INPUT)
executors_arg = get_opt("executors", None)

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(job_name, args)

if executors_arg is not None:
    executors_label = str(executors_arg)
else:
    try:
        conf_exec = spark.conf.get("spark.executor.instances", None)
        if conf_exec and int(conf_exec) >= 1:
            executors_label = str(int(conf_exec))
        else:
            status_map = sc._jsc.sc().getExecutorMemoryStatus()
            detected = max(1, status_map.size() - 1)
            executors_label = str(detected)
    except Exception:
        executors_label = "1"

output_key = get_opt("output_key", f"results/run_{executors_label}_executors.json")
print(f"STARTING JOB: {job_name} | executors={executors_label} | output_key={output_key}")

start_time = time.time()

lower_path = input_path.lower()

if lower_path.endswith(".json"):
    df = spark.read.option("multiLine", "true").json(input_path)
elif lower_path.endswith(".parquet"):
    df = spark.read.parquet(input_path)
else:
    # Auto-detect delimiter for CSV / TXT (; or , or tab)
    sample_lines = spark.read.text(input_path).limit(5).collect()
    sample_text = "\n".join([r[0] for r in sample_lines]) if sample_lines else ""
    if sample_text.count(";") >= sample_text.count(",") and sample_text.count(";") > 0:
        sep = ";"
    elif sample_text.count("\t") > sample_text.count(","):
        sep = "\t"
    else:
        sep = ","
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("sep", sep)
        .option("nullValue", "?")
        .csv(input_path)
    )


raw_rows = df.count()
num_cols = len(df.columns)

null_exprs = [F.sum(F.when(F.col(c).isNull() | F.isnan(F.col(c)) if isinstance(df.schema[c].dataType, DoubleType) else F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in df.columns]
null_counts_row = df.select(null_exprs).collect()[0].asDict() if raw_rows > 0 else {}
missing_total = sum(int(v or 0) for v in null_counts_row.values())


df_nodup = df.dropDuplicates()
duplicates_removed = raw_rows - df_nodup.count()


candidate_numeric = []
for field in df_nodup.schema.fields:
    cname = field.name
    if isinstance(field.dataType, NumericType):
        df_nodup = df_nodup.withColumn(cname, F.col(cname).cast(DoubleType()))
        candidate_numeric.append(cname)
    else:
        # Use try_cast so malformed strings (e.g. 'STUDENT4') return NULL instead of throwing an error
        test_col = F.expr(f"try_cast(`{cname}` as double)")
        non_null_cast = df_nodup.select(F.count(test_col)).collect()[0][0]
        total_non_null = df_nodup.select(F.count(F.col(cname))).collect()[0][0]
        if total_non_null > 0 and (non_null_cast / total_non_null) >= 0.7:
            df_nodup = df_nodup.withColumn(cname, test_col)
            candidate_numeric.append(cname)

if candidate_numeric:
    df_clean = df_nodup.dropna(subset=candidate_numeric)
else:
    df_clean = df_nodup.dropna()

clean_rows = df_clean.count()


if clean_rows == 0 and df_nodup.count() > 0:
    df_clean = df_nodup.fillna(0, subset=candidate_numeric)
    clean_rows = df_clean.count()


descriptive_stats = {}
if candidate_numeric and clean_rows > 0:
    summary_df = df_clean.select(candidate_numeric).summary("count", "min", "max", "mean", "stddev")
    rows = {r["summary"]: r.asDict() for r in summary_df.collect()}
    for c in candidate_numeric:
        descriptive_stats[c] = {
            "count": int(float(rows["count"][c])) if rows.get("count", {}).get(c) is not None else 0,
            "min": round(float(rows["min"][c]), 4) if rows.get("min", {}).get(c) is not None else None,
            "max": round(float(rows["max"][c]), 4) if rows.get("max", {}).get(c) is not None else None,
            "mean": round(float(rows["mean"][c]), 4) if rows.get("mean", {}).get(c) is not None else None,
            "stddev": round(float(rows["stddev"][c]), 4) if rows.get("stddev", {}).get(c) is not None else None,
        }


ml_results = {
    "linear_regression": {},
    "random_forest": {},
    "kmeans": {},
    "pearson_correlation": {}
}

if len(candidate_numeric) >= 2 and clean_rows >= 5:
    label_col = candidate_numeric[0]
    feature_cols = candidate_numeric[1:]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="skip")
    vec_df = assembler.transform(df_clean).select("raw_features", F.col(label_col).alias("label"))

    train_df, test_df = vec_df.randomSplit([0.8, 0.2], seed=42)
    if test_df.count() == 0:
        train_df = vec_df
        test_df = vec_df

    try:
        lr = LinearRegression(featuresCol="raw_features", labelCol="label", maxIter=20)
        lr_model = lr.fit(train_df)
        lr_preds = lr_model.transform(test_df)
        rmse = RegressionEvaluator(metricName="rmse").evaluate(lr_preds)
        r2 = RegressionEvaluator(metricName="r2").evaluate(lr_preds)
        ml_results["linear_regression"] = {
            "target": label_col,
            "features": feature_cols,
            "rmse": round(float(rmse), 4),
            "r2": round(float(r2), 4)
        }
    except Exception as e:
        ml_results["linear_regression"] = {"error": str(e)}

    try:
        median_val = float(df_clean.approxQuantile(label_col, [0.5], 0.05)[0])
        clf_df = vec_df.withColumn("class_label", F.when(F.col("label") >= median_val, 1.0).otherwise(0.0))
        tr_c, te_c = clf_df.randomSplit([0.8, 0.2], seed=42)
        if te_c.count() == 0:
            tr_c, te_c = clf_df, clf_df
        rf = RandomForestClassifier(featuresCol="raw_features", labelCol="class_label", numTrees=20, maxDepth=5, seed=42)
        rf_model = rf.fit(tr_c)
        rf_preds = rf_model.transform(te_c)
        acc = MulticlassClassificationEvaluator(labelCol="class_label", metricName="accuracy").evaluate(rf_preds)
        f1 = MulticlassClassificationEvaluator(labelCol="class_label", metricName="f1").evaluate(rf_preds)
        ml_results["random_forest"] = {
            "target_threshold_median": round(median_val, 4),
            "accuracy": round(float(acc), 4),
            "f1_score": round(float(f1), 4)
        }
    except Exception as e:
        ml_results["random_forest"] = {"error": str(e)}

    try:
        full_assembler = VectorAssembler(inputCols=candidate_numeric, outputCol="all_features", handleInvalid="skip")
        full_vec = full_assembler.transform(df_clean)
        scaler = StandardScaler(inputCol="all_features", outputCol="scaled_features", withStd=True, withMean=True)
        scaled_df = scaler.fit(full_vec).transform(full_vec)

        k_val = min(3, max(2, clean_rows - 1))
        kmeans = KMeans(featuresCol="scaled_features", k=k_val, seed=42)
        km_model = kmeans.fit(scaled_df)
        km_preds = km_model.transform(scaled_df)
        sil = ClusteringEvaluator(featuresCol="scaled_features").evaluate(km_preds)
        counts = {str(r["prediction"]): int(r["count"]) for r in km_preds.groupBy("prediction").count().collect()}
        ml_results["kmeans"] = {
            "k": k_val,
            "silhouette": round(float(sil), 4),
            "cluster_counts": counts
        }
    except Exception as e:
        ml_results["kmeans"] = {"error": str(e)}

    try:
        corr_assembler = VectorAssembler(inputCols=candidate_numeric, outputCol="corr_features", handleInvalid="skip")
        corr_vec = corr_assembler.transform(df_clean).select("corr_features")
        matrix = Correlation.corr(corr_vec, "corr_features", "pearson").head()[0].toArray()
        corr_dict = {}
        for i, col_i in enumerate(candidate_numeric):
            corr_dict[col_i] = {
                candidate_numeric[j]: round(float(matrix[i][j]), 4)
                for j in range(len(candidate_numeric))
            }
        ml_results["pearson_correlation"] = corr_dict
    except Exception as e:
        ml_results["pearson_correlation"] = {"error": str(e)}
else:
    msg = "Not enough numeric columns or rows for MLlib tasks."
    ml_results["note"] = msg

execution_time = round(time.time() - start_time, 2)

result = {
    "job_name": job_name,
    "input_path": input_path,
    "executors": str(executors_label),
    "execution_time_sec": execution_time,
    "data_preparation": {
        "raw_rows": raw_rows,
        "columns": num_cols,
        "numeric_columns": candidate_numeric,
        "missing_values_found": missing_total,
        "duplicates_removed": duplicates_removed,
        "clean_rows": clean_rows
    },
    "descriptive_statistics": descriptive_stats,
    "ml_results": ml_results
}

s3 = boto3.client("s3")
s3.put_object(
    Bucket=BUCKET,
    Key=output_key,
    Body=json.dumps(result, indent=2).encode("utf-8"),
    ContentType="application/json"
)

print(f"SAVED RESULT TO: s3://{BUCKET}/{output_key} (executors={executors_label})")

job.commit()
