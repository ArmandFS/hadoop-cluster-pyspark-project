import time
import math
import os
from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import (MulticlassClassificationEvaluator,
                                   BinaryClassificationEvaluator)
from pyspark.ml.feature import PCA


# ENVIRONMENT FLAG
# Set IS_LOCAL = True when running on MacBook
# Set IS_LOCAL = False when submitting to Hadoop cluster
IS_LOCAL = True

# INITIALIZE SPARK
# Give the driver more heap memory to handle large RF models

builder = SparkSession.builder \
    .appName("CustomerChurn_RandomForest") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "4g") \
    .config("spark.sql.shuffle.partitions", "8")

spark = builder.getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# configuration for environments
# Local: fewer trees + shallower depth to avoid OOM
# Cluster: full model — change IS_LOCAL = False above

if IS_LOCAL:
    NUM_TREES = 20    
    MAX_DEPTH = 5     
    print("Running in LOCAL mode (reduced model size)")
    print("Set IS_LOCAL = False for full cluster run\n")
else:
    NUM_TREES = 100   
    MAX_DEPTH = 10
    print("Running in CLUSTER mode (full model size)\n")

SEEDS         = list(range(1, 11))
PCA_K         = 20   

SCALED_PATH   = "churn_preprocessed"
UNSCALED_PATH = "churn_preprocessed_unscaled"


# helper functions

lines = []

def log(msg=""):
    print(msg)
    lines.append(str(msg))

def stats(values):
    avg = sum(values) / len(values)
    sd  = math.sqrt(sum((x - avg) ** 2 for x in values) / len(values))
    return max(values), min(values), avg, sd

def run_experiment(data, label, seeds, pca_k=None):
    """
    Run 10-seed Random Forest experiment on the given dataset.
    If pca_k is set, apply PCA first.
    Returns dict of metric lists.
    """
    log(f"\n{'='*65}")
    log(f"EXPERIMENT: {label}")
    log(f"{'='*65}")

    # Optionally apply PCA
    if pca_k:
        log(f"Applying PCA: 40 features -> {pca_k} components")
        pca = PCA(k=pca_k, inputCol="features", outputCol="pcaFeatures")
        pca_model = pca.fit(data)
        data = pca_model.transform(data) \
                        .drop("features") \
                        .withColumnRenamed("pcaFeatures", "features")
        # Log explained variance
        explained = sum(pca_model.explainedVariance[:pca_k]) * 100
        log(f"Variance explained by {pca_k} components: {explained:.2f}%")

    # Evaluators
    acc_eval  = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy")
    f1_eval   = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1")
    prec_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction",
        metricName="weightedPrecision")
    rec_eval  = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction",
        metricName="weightedRecall")
    auc_eval  = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC")

    accuracies, f1_scores, precisions = [], [], []
    recalls, auc_scores, runtimes     = [], [], []

    log(f"\n{'Run':<6} {'Seed':<6} {'Acc':>7} {'F1':>7} "
        f"{'Prec':>7} {'Rec':>7} {'AUC':>7} {'Time':>8}")
    log("-" * 65)

    for i, seed in enumerate(seeds):
        start = time.time()

        train, test = data.randomSplit([0.7, 0.3], seed=seed)

        rf = RandomForestClassifier(
            labelCol="label",
            featuresCol="features",
            numTrees=NUM_TREES,
            maxDepth=MAX_DEPTH,
            seed=seed
        )
        model     = rf.fit(train)
        preds     = model.transform(test)

        accuracy  = acc_eval.evaluate(preds)
        f1        = f1_eval.evaluate(preds)
        precision = prec_eval.evaluate(preds)
        recall    = rec_eval.evaluate(preds)
        auc       = auc_eval.evaluate(preds)
        duration  = time.time() - start

        accuracies.append(accuracy)
        f1_scores.append(f1)
        precisions.append(precision)
        recalls.append(recall)
        auc_scores.append(auc)
        runtimes.append(duration)

        log(f"{i+1:<6} {seed:<6} {accuracy:>7.4f} {f1:>7.4f} "
            f"{precision:>7.4f} {recall:>7.4f} {auc:>7.4f} "
            f"{duration:>7.2f}s")

    # Aggregate stats
    log(f"\n{'--- Summary ---'}")
    log(f"{'Metric':<12} {'Max':>7} {'Min':>7} {'Avg':>7} {'StdDev':>8}")
    log("-" * 45)

    results = {}
    for name, values in [("Accuracy",  accuracies),
                          ("F1",        f1_scores),
                          ("Precision", precisions),
                          ("Recall",    recalls),
                          ("AUC-ROC",   auc_scores)]:
        hi, lo, avg, sd = stats(values)
        log(f"{name:<12} {hi:>7.4f} {lo:>7.4f} {avg:>7.4f} {sd:>8.4f}")
        results[name] = {"max": hi, "min": lo, "avg": avg, "std": sd}

    hi, lo, avg, sd = stats(runtimes)
    log(f"{'Avg Runtime':<12} {avg:>7.2f}s")
    results["runtime_avg"] = avg

    return results


# load the data and run experiments
log("="*65)
log("CUSTOMER CHURN PREDICTION — RANDOM FOREST")
log("="*65)
log(f"Mode:      {'LOCAL' if IS_LOCAL else 'CLUSTER'}")
log(f"Seeds:     {SEEDS}")
log(f"NumTrees:  {NUM_TREES}")
log(f"MaxDepth:  {MAX_DEPTH}")
log(f"PCA k:     {PCA_K}")

log("\nLoading preprocessed data...")
scaled_data   = spark.read.parquet(SCALED_PATH)

unscaled_data = spark.read.parquet(UNSCALED_PATH) \
                     .withColumnRenamed("rawFeatures", "features")


#put .cache() on cluster
#scaled_data.cache()
#unscaled_data.cache()

log(f"Scaled   rows: {scaled_data.count()}")
log(f"Unscaled rows: {unscaled_data.count()}")

# RUN 4 EXPERIMENTS
# (e) scaled vs unscaled
# (f) with PCA vs without PCA (on scaled data)


# Experiment 1: Scaled, no PCA (baseline)
r1 = run_experiment(scaled_data,   "SCALED — No PCA   (Baseline)",  SEEDS)

# Experiment 2: Unscaled, no PCA  — assignment part (e)
r2 = run_experiment(unscaled_data, "UNSCALED — No PCA",             SEEDS)

# Experiment 3: Scaled + PCA      — assignment part (f)
r3 = run_experiment(scaled_data,   "SCALED — With PCA",             SEEDS,
                    pca_k=PCA_K)

# Experiment 4: Unscaled + PCA    — bonus comparison
r4 = run_experiment(unscaled_data, "UNSCALED — With PCA",           SEEDS,
                    pca_k=PCA_K)

# Final comparison table

log("\n")
log("="*65)
log("FINAL COMPARISON — AVERAGE METRICS ACROSS 10 RUNS")
log("="*65)

header = f"{'Experiment':<28} {'Acc':>7} {'F1':>7} {'AUC':>7} {'Time':>8}"
log(header)
log("-" * 65)

experiments = [
    ("Scaled, No PCA (baseline)", r1),
    ("Unscaled, No PCA",          r2),
    ("Scaled, With PCA",          r3),
    ("Unscaled, With PCA",        r4),
]

for name, r in experiments:
    log(f"{name:<28} "
        f"{r['Accuracy']['avg']:>7.4f} "
        f"{r['F1']['avg']:>7.4f} "
        f"{r['AUC-ROC']['avg']:>7.4f} "
        f"{r['runtime_avg']:>7.2f}s")



# save the results to txt file
output_file = "churn_rf_results.txt"
with open(output_file, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\nResults saved to {output_file}")

spark.stop()