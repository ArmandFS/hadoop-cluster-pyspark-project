import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, FloatType
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.stat import Correlation

#initialize spark
spark = SparkSession.builder \
    .appName("CustomerChurn_Preprocessing") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

data_path = "churn_dataset.csv"

#load the data
print("\n" + "="*60)
print("STEP 1: LOADING RAW DATA")
print("="*60)

df = spark.read.csv(data_path, header=True, inferSchema=True)

print(f"Raw shape: {df.count()} rows x {len(df.columns)} columns")
print("\nSchema:")
df.printSchema()

# EDA
print("\n" + "="*60)
print("STEP 2: EXPLORATORY DATA ANALYSIS")
print("="*60)

#class distribution
print("\n--- Target Variable (churn) Distribution ---")
df.groupBy("churn").count().orderBy("churn").show()

churn_rate = df.filter(F.col("churn") == 1).count() / df.count() * 100
print(f"Churn rate: {churn_rate:.2f}%")

#Missing values per column
print("\n--- Missing Values per Column ---")
missing = [(c, df.filter(F.col(c).isNull()).count()) for c in df.columns]
for col_name, cnt in missing:
    if cnt > 0:
        print(f"  {col_name:<35} {cnt:>8} ({cnt/df.count()*100:.2f}%)")

#Basic stats for numeric columns
print("\n--- Descriptive Statistics (numeric columns) ---")
numeric_cols = ["age", "annual_income", "tenure", "monthlycharges",
                "totalcharges", "num_services", "customer_satisfaction",
                "num_complaints", "avg_monthly_gb", "credit_score",
                "days_since_last_interaction", "late_payments"]
df.select(numeric_cols).describe().show()

# Categorical column distributions
print("\n--- Categorical Column Distributions ---")
for col_name in ["gender", "contract", "payment_method",
                  "education", "marital_status", "paperless_billing"]:
    print(f"\n{col_name}:")
    df.groupBy(col_name).count().orderBy("count", ascending=False).show()

# Churn rate by contract type (useful insight for report)
print("\n--- Churn Rate by Contract Type ---")
df.groupBy("contract").agg(
    F.count("*").alias("total"),
    F.sum("churn").alias("churned"),
    (F.sum("churn") / F.count("*") * 100).alias("churn_rate_%")
).orderBy("churn_rate_%", ascending=False).show()

# Churn rate by senior citizen
print("\n--- Churn Rate by Senior Citizen ---")
df.groupBy("senior_citizen").agg(
    F.count("*").alias("total"),
    F.sum("churn").alias("churned"),
    (F.sum("churn") / F.count("*") * 100).alias("churn_rate_%")
).orderBy("senior_citizen").show()

# feature engineering
print("\n" + "="*60)
print("STEP 3: FEATURE ENGINEERING")
print("="*60)

#Extract date features from signup_date
df = df.withColumn("signup_date", F.to_timestamp("signup_date"))
df = df.withColumn("signup_year",       F.year("signup_date"))
df = df.withColumn("signup_month",      F.month("signup_date"))
df = df.withColumn("signup_dayofweek",  F.dayofweek("signup_date"))
df = df.withColumn("account_age_days",
    F.datediff(F.current_date(), F.to_date("signup_date")))

# Ratio features
df = df.withColumn("charges_per_service",
    F.when(F.col("num_services") > 0,
           F.col("monthlycharges") / F.col("num_services")).otherwise(0))

df = df.withColumn("totalcharges_per_tenure",
    F.when(F.col("tenure") > 0,
           F.col("totalcharges") / F.col("tenure")).otherwise(0))

df = df.withColumn("complaints_per_year",
    F.when(F.col("tenure") > 0,
           F.col("num_complaints") / (F.col("tenure") / 12)).otherwise(0))

df = df.withColumn("gb_per_service",
    F.when(F.col("num_services") > 0,
           F.col("avg_monthly_gb") / F.col("num_services")).otherwise(0))

# Binary flag: high value customer
df = df.withColumn("is_high_value",
    F.when(F.col("annual_income") > 80000, 1).otherwise(0))

# Binary flag: long tenure customer
df = df.withColumn("is_loyal",
    F.when(F.col("tenure") > 24, 1).otherwise(0))

# Total number of add-on services
df = df.withColumn("total_addons",
    F.col("has_online_security") + F.col("has_online_backup") +
    F.col("has_device_protection") + F.col("has_tech_support") +
    F.col("has_streaming_tv") + F.col("has_streaming_movies"))

print("Engineered features added:")
engineered = ["signup_year", "signup_month", "signup_dayofweek",
              "account_age_days", "charges_per_service",
              "totalcharges_per_tenure", "complaints_per_year",
              "gb_per_service", "is_high_value", "is_loyal", "total_addons"]
for f in engineered:
    print(f"  + {f}")

# handle the missing values and categorical encoding in the next steps, after assembling the feature vector
print("\n" + "="*60)
print("STEP 4: HANDLING MISSING VALUES")
print("="*60)

# Impute numeric nulls with median
cols_to_impute = {
    "annual_income":         df.approxQuantile("annual_income", [0.5], 0.01)[0],
    "num_complaints":        df.approxQuantile("num_complaints", [0.5], 0.01)[0],
    "avg_monthly_gb":        df.approxQuantile("avg_monthly_gb", [0.5], 0.01)[0],
    "credit_score":          df.approxQuantile("credit_score", [0.5], 0.01)[0],
    "customer_satisfaction": df.approxQuantile("customer_satisfaction", [0.5], 0.01)[0],
    # re-impute engineered cols that depend on imputed cols
    "complaints_per_year":   0.0,
    "gb_per_service":        0.0,
}

for col_name, median_val in cols_to_impute.items():
    df = df.withColumn(col_name,
        F.when(F.col(col_name).isNull(), median_val)
         .otherwise(F.col(col_name)))
    print(f"  Imputed {col_name} nulls with median: {median_val:.4f}")

# encode categorical values
print("\n" + "="*60)
print("STEP 5: ENCODING CATEGORICAL FEATURES")
print("="*60)

categorical_cols = ["gender", "contract", "payment_method",
                    "education", "marital_status", "paperless_billing"]

for col_name in categorical_cols:
    indexer = StringIndexer(inputCol=col_name, outputCol=col_name + "_indexed",
                            handleInvalid="keep")
    df = indexer.fit(df).transform(df)
    print(f"  StringIndexer: {col_name} -> {col_name}_indexed")

# assemble feature vector
print("\n" + "="*60)
print("STEP 6: ASSEMBLING FEATURE VECTOR")
print("="*60)

# Drop columns not used as features
drop_cols = ["customer_id", "signup_date", "churn"] + categorical_cols

feature_cols = [c for c in df.columns if c not in drop_cols]

print(f"\nTotal features: {len(feature_cols)}")
print("Feature list:")
for i, f in enumerate(feature_cols, 1):
    print(f"  {i:02d}. {f}")

assembler = VectorAssembler(inputCols=feature_cols, outputCol="rawFeatures",
                             handleInvalid="skip")
df_assembled = assembler.transform(df).select("rawFeatures", "churn") \
                        .withColumnRenamed("churn", "label")

# scale the features
print("\n" + "="*60)
print("STEP 7: STANDARD SCALING")
print("="*60)

scaler = StandardScaler(inputCol="rawFeatures", outputCol="features",
                        withMean=True, withStd=True)
scaler_model = scaler.fit(df_assembled)
df_scaled = scaler_model.transform(df_assembled).select("features", "label")

print("StandardScaler applied (mean=0, std=1)")
print(f"\nFinal dataset:")
print(f"  Rows:     {df_scaled.count()}")
print(f"  Features: {len(feature_cols)}")
print(f"  Columns:  {df_scaled.columns}")

# save the preprocessed data for the ML script
print("\n" + "="*60)
print("STEP 8: SAVING PREPROCESSED DATA")
print("="*60)

# Save as parquet for efficient loading in the ML script
output_path = "churn_preprocessed"
df_scaled.write.mode("overwrite").parquet(output_path)
print(f"Preprocessed data saved to: {output_path}/")

# Also save unscaled version (needed for PCA comparison in assignment part f)
df_unscaled = df_assembled
output_path_unscaled = "churn_preprocessed_unscaled"
df_unscaled.write.mode("overwrite").parquet(output_path_unscaled)
print(f"Unscaled data saved to:     {output_path_unscaled}/")

print("\n" + "="*60)
print("PREPROCESSING COMPLETE")
print("="*60)
print(f"  Features engineered: {len(engineered)}")
print(f"  Total features:      {len(feature_cols)}")
print(f"  Missing values:      imputed with median")
print(f"  Categorical cols:    StringIndexed ({len(categorical_cols)} columns)")
print(f"  Scaling:             StandardScaler (mean=0, std=1)")

spark.stop()