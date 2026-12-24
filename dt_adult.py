import argparse
import csv
import os
import re
import statistics
import time

from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

# Settings 

SEED = 42
N_WORKERS = 3
TRAIN_FRAC = 0.70          # 70% train
VAL_FRAC = 0.15            # 15% validation, remaining 15% test
MAX_DEPTHS = [4, 6, 8, 10, 12, 15, 20]
MIN_INSTANCES = [1, 20]
IMPURITIES = ["gini", "entropy"]
MAX_BINS = 64             
TIME_REPEATS = 3           # final fit is timed 3 times, the median is reported
OUT_DIR = "results"

COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
           "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
           "hours_per_week", "native_country", "income"]
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = ["workclass", "marital_status", "occupation", "relationship", "race", "sex",
               "native_country"]
FEATURES = NUMERIC + CATEGORICAL


def log(msg=""):
    print(msg, flush=True)


def to_uri(path):
    if "://" in path:
        return path
    return "file://" + os.path.abspath(path)


def write_csv(name, header, rows):
    with open(os.path.join(OUT_DIR, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# 1. Loading and cleaning

def load(spark, paths):
    schema = StructType([StructField(c, StringType()) for c in COLUMNS])
    df = (spark.read
          .option("ignoreLeadingWhiteSpace", "true")
          .option("ignoreTrailingWhiteSpace", "true")
          .option("comment", "|")            # first line of adult.test is "|1x3 Cross validator"
          .schema(schema)
          .csv([to_uri(p) for p in paths]))
    df = df.dropna(how="all")                # blank lines at the end of the files
    # adult.test writes the label as "<=50K." / ">50K."; remove the trailing dot
    df = df.withColumn("income", F.regexp_replace("income", r"\.$", ""))
    return df


def clean(df):
    stats = {"raw_rows": df.count()}
    missing = None
    for c in COLUMNS:
        cond = F.col(c) == "?"
        missing = cond if missing is None else (missing | cond)
    stats["rows_with_missing"] = df.filter(missing).count()
    for c in ["workclass", "occupation", "native_country"]:
        stats[f"missing_{c}"] = df.filter(F.col(c) == "?").count()
    df = df.filter(~missing)

    # exact repeats of a complete original record (all 15 columns identical)
    before = df.count()
    df = df.dropDuplicates()
    stats["duplicates_removed"] = before - df.count()

    # fnlwgt (census sampling weight, not a property of the person) and education (same
    # information as education_num) are not used as features; they are kept only until the
    # row ids are assigned, so that every complete record has a unique, stable position
    for c in NUMERIC + ["fnlwgt"]:
        df = df.withColumn(c, F.col(c).cast("int"))
    df = df.withColumn("label", F.when(F.col("income") == ">50K", 1.0).otherwise(0.0))

    stats["clean_rows"] = df.count()
    return df, stats


# 2. Workers and train / validation / test splits

def split(df):
    """Stratified (by label), deterministic and independent of file order or partitioning."""
    order_cols = [c for c in COLUMNS if c != "income"] + ["label"]
    df = df.withColumn("row_id", F.row_number().over(Window.orderBy(*order_cols)))
    df = df.drop("fnlwgt", "education")

    # step 1: three equal, non-overlapping workers
    h1 = F.xxhash64(F.col("row_id"), F.lit(SEED))
    w1 = Window.partitionBy("label").orderBy(h1, "row_id")
    df = df.withColumn("r1", F.percent_rank().over(w1))
    df = df.withColumn("worker", F.least(F.floor(F.col("r1") * N_WORKERS), F.lit(N_WORKERS - 1)) + 1)

    # step 2: inside every worker, its own 70 / 15 / 15 split
    h2 = F.xxhash64(F.col("row_id"), F.lit(SEED + 1))
    w2 = Window.partitionBy("worker", "label").orderBy(h2, "row_id")
    df = df.withColumn("r2", F.percent_rank().over(w2))
    df = df.withColumn("split", F.when(F.col("r2") < TRAIN_FRAC, "train")
                       .when(F.col("r2") < TRAIN_FRAC + VAL_FRAC, "val")
                       .otherwise("test"))
    return df.drop("r1", "r2")


# 3. Preprocessing (fitted on the training data of each model only)

class Prep:
    def __init__(self, train):
        self.indexer = StringIndexer(
            inputCols=CATEGORICAL, outputCols=[c + "_idx" for c in CATEGORICAL],
            handleInvalid="keep", stringOrderType="frequencyDesc").fit(train)
        self.assembler = VectorAssembler(
            inputCols=NUMERIC + [c + "_idx" for c in CATEGORICAL], outputCol="features")
        self.labels = dict(zip(CATEGORICAL, self.indexer.labelsArray))

    def transform(self, df):
        out = self.assembler.transform(self.indexer.transform(df))
        # fixed partitioning and row order: the tree samples rows to choose split thresholds,
        # so this keeps the result identical on any machine and any number of cores
        return (out.select("row_id", "worker", "label", "features")
                .repartition(4, "row_id").sortWithinPartitions("row_id").cache())



# 4. Decision tree, metrics

def make_tree(depth, min_inst, impurity):
    return DecisionTreeClassifier(labelCol="label", featuresCol="features",
                                  maxDepth=depth, minInstancesPerNode=min_inst,
                                  impurity=impurity, maxBins=MAX_BINS, seed=SEED)


def evaluate(model, df):
    """Accuracy and macro-averaged precision / recall / F1 (both classes weighted equally)."""
    counts = {(int(r["label"]), int(r["prediction"])): r["count"]
              for r in model.transform(df).groupBy("label", "prediction").count().collect()}
    cm = [[counts.get((a, p), 0) for p in (0, 1)] for a in (0, 1)]
    n = sum(map(sum, cm))
    per_class = {}
    for c in (0, 1):
        tp = cm[c][c]
        pred_c = cm[0][c] + cm[1][c]
        true_c = cm[c][0] + cm[c][1]
        p = tp / pred_c if pred_c else 0.0
        r = tp / true_c if true_c else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        per_class[c] = (p, r, f, true_c)
    return {
        "accuracy": (cm[0][0] + cm[1][1]) / n,
        "precision": (per_class[0][0] + per_class[1][0]) / 2,
        "recall": (per_class[0][1] + per_class[1][1]) / 2,
        "f1": (per_class[0][2] + per_class[1][2]) / 2,
        "precision_pos": per_class[1][0], "recall_pos": per_class[1][1], "f1_pos": per_class[1][2],
        "precision_neg": per_class[0][0], "recall_neg": per_class[0][1], "f1_neg": per_class[0][2],
        "cm": cm, "n": n,
    }


def tree_text(model, prep, max_lines=None):
    """toDebugString with feature names and category names instead of indices."""
    names = NUMERIC + CATEGORICAL

    def cats(feat, idx_text):
        labels = prep.labels[feat]
        out = []
        for v in idx_text.split(","):
            i = int(float(v))
            out.append(labels[i] if i < len(labels) else "<unseen>")
        return "{" + ", ".join(out) + "}"

    def repl(m):
        feat = names[int(m.group(1))]
        if m.group(2):
            return f"{feat} {m.group(2)} {cats(feat, m.group(3))}"
        return feat

    lines = model.toDebugString.splitlines()[1:]
    text = [re.sub(r"feature (\d+)(?: (not in|in) \{([^}]*)\})?", repl, ln) for ln in lines]
    text = [t.replace("Predict: 0.0", "Predict: <=50K").replace("Predict: 1.0", "Predict: >50K")
            for t in text]
    return text if max_lines is None else text[:max_lines]


def run_model(name, train, val, test):
    log(f"\n--- {name} ---")
    sizes = {"train": train.count(), "val": val.count(), "test": test.count()}
    sizes["total"] = sum(sizes.values())
    log(f"Rows              : train {sizes['train']:,} | validation {sizes['val']:,} | "
        f"test {sizes['test']:,} | total {sizes['total']:,}")

    prep = Prep(train)
    tr, va, te = prep.transform(train), prep.transform(val), prep.transform(test)
    tr.count(); va.count(); te.count()

    # tuning on the validation set
    tuning = []
    for imp in IMPURITIES:
        for mi in MIN_INSTANCES:
            for d in MAX_DEPTHS:
                m = make_tree(d, mi, imp).fit(tr)
                met = evaluate(m, va)
                tuning.append({"model": name, "impurity": imp, "minInstancesPerNode": mi,
                               "maxDepth": d, "val_accuracy": met["accuracy"],
                               "val_f1": met["f1"], "nodes": m.numNodes})
    best = max(tuning, key=lambda t: (round(t["val_f1"], 6), -t["maxDepth"],
                                      t["minInstancesPerNode"], t["impurity"] == "gini"))
    log(f"Selected          : impurity={best['impurity']}, maxDepth={best['maxDepth']}, "
        f"minInstancesPerNode={best['minInstancesPerNode']} "
        f"(validation macro F1 {best['val_f1']:.4f}, accuracy {best['val_accuracy']:.4f})")

    # final model: timed fit on the training set
    tree = make_tree(best["maxDepth"], best["minInstancesPerNode"], best["impurity"])
    times = []
    for _ in range(TIME_REPEATS):
        t0 = time.perf_counter()
        model = tree.fit(tr)
        times.append(time.perf_counter() - t0)
    train_time = statistics.median(times)

    met = evaluate(model, te)
    log(f"Tree              : depth {model.depth}, {model.numNodes} nodes")
    log(f"Training time     : {train_time:.3f} s (median of {TIME_REPEATS}: "
        + ", ".join(f"{t:.3f}" for t in times) + ")")
    log(f"Test              : accuracy {met['accuracy']:.4f} | precision {met['precision']:.4f} | "
        f"recall {met['recall']:.4f} | F1 {met['f1']:.4f}   (macro)")
    log(f"Test, class >50K  : precision {met['precision_pos']:.4f} | recall {met['recall_pos']:.4f} | "
        f"F1 {met['f1_pos']:.4f}")
    log(f"Confusion matrix  : [[TN {met['cm'][0][0]}, FP {met['cm'][0][1]}], "
        f"[FN {met['cm'][1][0]}, TP {met['cm'][1][1]}]]")
    return {"name": name, "sizes": sizes, "best": best, "tuning": tuning, "model": model,
            "prep": prep, "test": te, "metrics": met, "time": train_time, "times": times}


# 5. Figures

def plot_confusion(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4))
    for ax, r in zip(axes, results):
        cm = r["metrics"]["cm"]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                total = sum(cm[i])
                ax.text(j, i, f"{cm[i][j]:,}\n({cm[i][j] / total:.1%})", ha="center", va="center",
                        color="white" if cm[i][j] > max(map(max, cm)) * 0.6 else "black")
        ax.set_xticks([0, 1], ["<=50K", ">50K"])
        ax.set_yticks([0, 1], ["<=50K", ">50K"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{r['name']} (n = {r['metrics']['n']:,})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close(fig)


def plot_comparison(results, avg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels = [r["name"] for r in results] + ["Worker average"]
    values = [[r["metrics"][m] for m in metrics] for r in results] + [[avg[m] for m in metrics]]
    colors = ["#2f4b7c", "#ffa600", "#ff6361", "#bc5090", "#7a7a7a"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1.3]})
    width = 0.16
    for i, (lab, vals) in enumerate(zip(labels, values)):
        xs = [k + (i - 2) * width for k in range(len(metrics))]
        ax1.bar(xs, vals, width, label=lab, color=colors[i])
    ax1.set_xticks(range(len(metrics)), ["Accuracy", "Precision", "Recall", "F1-score"])
    lo = min(min(v) for v in values)
    ax1.set_ylim(max(0, lo - 0.05), 1.0)
    ax1.set_ylabel("Test score (macro average)")
    ax1.legend(ncol=5, fontsize=8, loc="upper center")
    ax1.set_title("Test metrics")
    times = [r["time"] for r in results] + [avg["time"]]
    ax2.bar(range(len(labels)), times, color=colors)
    ax2.set_xticks(range(len(labels)), ["Central", "W1", "W2", "W3", "W avg"])
    ax2.set_ylabel("Seconds")
    ax2.set_title("Training time (median of 3 fits)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "metrics_comparison.png"), dpi=150)
    plt.close(fig)


def plot_tuning(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.8), sharey=True)
    for ax, r in zip(axes, results):
        for imp in IMPURITIES:
            for mi in MIN_INSTANCES:
                pts = [(t["maxDepth"], t["val_f1"]) for t in r["tuning"]
                       if t["impurity"] == imp and t["minInstancesPerNode"] == mi]
                ax.plot(*zip(*pts), marker="o", ms=3, label=f"{imp}, min leaf {mi}")
        b = r["best"]
        ax.scatter([b["maxDepth"]], [b["val_f1"]], s=120, facecolors="none", edgecolors="black",
                   zorder=5, label="selected")
        ax.set_title(r["name"])
        ax.set_xlabel("maxDepth")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation macro F1")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "validation_tuning.png"), dpi=150)
    plt.close(fig)


# main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*",
                    default=[os.path.join("data", "adult.data"), os.path.join("data", "adult.test")])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    spark = (SparkSession.builder
             .appName("ICS474-DecisionTree-Adult")
             .master(os.environ.get("SPARK_MASTER", "local[4]"))
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    log(f"Spark {spark.version}, master {spark.sparkContext.master}")
    log(f"Input files       : {', '.join(args.files)}")

    # 1. load and clean
    log("\n=== 1. Data ===")
    df, st = clean(load(spark, args.files))
    log(f"Raw rows          : {st['raw_rows']:,}")
    log(f"Rows with '?'     : {st['rows_with_missing']:,} (workclass {st['missing_workclass']:,}, "
        f"occupation {st['missing_occupation']:,}, native_country {st['missing_native_country']:,}) "
        "-> removed")
    log(f"Duplicates removed: {st['duplicates_removed']:,}")
    log(f"Clean rows        : {st['clean_rows']:,}")
    log(f"Features ({len(FEATURES)})     : numeric {NUMERIC}; categorical {CATEGORICAL}")
    dist = {r["income"]: r["count"] for r in df.groupBy("income").count().collect()}
    log(f"Target            : <=50K {dist['<=50K']:,} ({dist['<=50K'] / st['clean_rows']:.1%}), "
        f">50K {dist['>50K']:,} ({dist['>50K'] / st['clean_rows']:.1%})")
    write_csv("data_summary.csv", ["item", "value"],
              list(st.items()) + [("class_<=50K", dist["<=50K"]), ("class_>50K", dist[">50K"])])

    # 2. split
    log("\n=== 2. Workers and splits ===")
    df = split(df).cache()
    df.count()
    prof = (df.groupBy("worker", "split")
            .agg(F.count("*").alias("n"), F.avg("label").alias("pos_rate"),
                 F.avg("age").alias("mean_age"), F.avg("hours_per_week").alias("mean_hours"),
                 F.avg("education_num").alias("mean_edu"),
                 F.avg((F.col("sex") == "Male").cast("double")).alias("male"),
                 F.avg((F.col("marital_status") == "Married-civ-spouse").cast("double")).alias("married"),
                 F.avg((F.col("capital_gain") > 0).cast("double")).alias("cap_gain"))
            .collect())
    order = {"train": 0, "val": 1, "test": 2}
    prof = sorted(prof, key=lambda r: (r["worker"], order[r["split"]]))
    log(f"{'worker':>6} {'split':>5} {'rows':>6} {'>50K':>6} {'age':>5} {'hours':>5} "
        f"{'edu':>5} {'male':>5} {'married':>7} {'capgain>0':>9}")
    for r in prof:
        log(f"{r['worker']:>6} {r['split']:>5} {r['n']:>6,} {r['pos_rate']:>6.1%} {r['mean_age']:>5.1f} "
            f"{r['mean_hours']:>5.1f} {r['mean_edu']:>5.2f} {r['male']:>5.1%} {r['married']:>7.1%} "
            f"{r['cap_gain']:>9.1%}")
    write_csv("worker_split_profile.csv",
              ["worker", "split", "rows", "share_gt50K", "mean_age", "mean_hours_per_week",
               "mean_education_num", "share_male", "share_married_civ_spouse", "share_capital_gain_gt0"],
              [[r["worker"], r["split"], r["n"], round(r["pos_rate"], 4), round(r["mean_age"], 2),
                round(r["mean_hours"], 2), round(r["mean_edu"], 3), round(r["male"], 4),
                round(r["married"], 4), round(r["cap_gain"], 4)] for r in prof])
    overlap = df.groupBy("row_id").count().filter("count > 1").count()
    log(f"Rows in more than one worker/split: {overlap}")

    def part(worker=None, s="train"):
        d = df.filter(F.col("split") == s)
        return d if worker is None else d.filter(F.col("worker") == worker)

    # 3. models: workers first, then the centralized model on the union of the worker splits
    log("\n=== 3. Models (same grid, same tuning rule, same metrics for every model) ===")
    log(f"Grid: impurity {IMPURITIES} x minInstancesPerNode {MIN_INSTANCES} x maxDepth {MAX_DEPTHS}, "
        f"maxBins {MAX_BINS}; selection by validation macro F1")
    make_tree(5, 1, "gini").fit(Prep(part()).transform(part()))     # warm-up fit, not timed
    workers = [run_model(f"Worker {w}", part(w, "train"), part(w, "val"), part(w, "test"))
               for w in range(1, N_WORKERS + 1)]
    central = run_model("Centralized DT", part(None, "train"), part(None, "val"), part(None, "test"))
    results = [central] + workers

    # 4. comparison table
    log("\n=== 4. Comparison (test sets; precision / recall / F1 are macro averages) ===")
    keys = ["accuracy", "precision", "recall", "f1"]
    avg = {k: sum(w["metrics"][k] for w in workers) / N_WORKERS for k in keys}
    avg["time"] = sum(w["time"] for w in workers) / N_WORKERS
    avg["train"] = sum(w["sizes"]["train"] for w in workers) / N_WORKERS
    avg["total"] = sum(w["sizes"]["total"] for w in workers) / N_WORKERS
    rows = [
        ["Dataset size (train+val+test)"] + [r["sizes"]["total"] for r in results] + [round(avg["total"])],
        ["Training set size"] + [r["sizes"]["train"] for r in results] + [round(avg["train"])],
        ["Accuracy"] + [round(r["metrics"]["accuracy"], 4) for r in results] + [round(avg["accuracy"], 4)],
        ["Precision"] + [round(r["metrics"]["precision"], 4) for r in results] + [round(avg["precision"], 4)],
        ["Recall"] + [round(r["metrics"]["recall"], 4) for r in results] + [round(avg["recall"], 4)],
        ["F1-score"] + [round(r["metrics"]["f1"], 4) for r in results] + [round(avg["f1"], 4)],
        ["Training time (s)"] + [round(r["time"], 3) for r in results] + [round(avg["time"], 3)],
    ]
    header = ["Metric", "Centralized DT", "Worker 1", "Worker 2", "Worker 3", "Worker average"]
    write_csv("comparison_table.csv", header, rows)
    log(f"{header[0]:<30}" + "".join(f"{h:>16}" for h in header[1:]))
    for row in rows:
        fmt = (lambda v: f"{v:>16,.0f}") if "size" in row[0] else \
              (lambda v: f"{v:>16.3f}") if "time" in row[0] else (lambda v: f"{v:>16.4f}")
        log(f"{row[0]:<30}" + "".join(fmt(v) for v in row[1:]))
    log(f"Sum of worker training times: {sum(w['time'] for w in workers):.3f} s "
        f"(sequential); slowest worker: {max(w['time'] for w in workers):.3f} s (if run in parallel)")

    # detailed metrics, selected settings, tuning results
    write_csv("test_metrics_detailed.csv",
              ["model", "test_rows", "accuracy", "macro_precision", "macro_recall", "macro_f1",
               "precision_gt50K", "recall_gt50K", "f1_gt50K", "precision_le50K", "recall_le50K",
               "f1_le50K", "TN", "FP", "FN", "TP"],
              [[r["name"], r["metrics"]["n"]] +
               [round(r["metrics"][k], 4) for k in ["accuracy", "precision", "recall", "f1",
                                                     "precision_pos", "recall_pos", "f1_pos",
                                                     "precision_neg", "recall_neg", "f1_neg"]] +
               [r["metrics"]["cm"][0][0], r["metrics"]["cm"][0][1],
                r["metrics"]["cm"][1][0], r["metrics"]["cm"][1][1]] for r in results])
    write_csv("selected_models.csv",
              ["model", "impurity", "maxDepth", "minInstancesPerNode", "val_macro_f1",
               "val_accuracy", "tree_depth", "tree_nodes", "train_time_median_s", "train_times_s"],
              [[r["name"], r["best"]["impurity"], r["best"]["maxDepth"],
                r["best"]["minInstancesPerNode"], round(r["best"]["val_f1"], 4),
                round(r["best"]["val_accuracy"], 4), r["model"].depth, r["model"].numNodes,
                round(r["time"], 3), " ".join(f"{t:.3f}" for t in r["times"])] for r in results])
    write_csv("tuning_results.csv",
              ["model", "impurity", "minInstancesPerNode", "maxDepth", "val_accuracy", "val_macro_f1", "nodes"],
              [[t["model"], t["impurity"], t["minInstancesPerNode"], t["maxDepth"],
                round(t["val_accuracy"], 4), round(t["val_f1"], 4), t["nodes"]]
               for r in results for t in r["tuning"]])

    # 5. same test data for both approaches
    log("\n=== 5. Cross-evaluation on identical test sets ===")
    cross = []
    for w in workers:
        wid = int(w["name"].split()[-1])
        c_on_w = evaluate(central["model"], central["test"].filter(F.col("worker") == wid))
        w_on_all = evaluate(w["model"], w["prep"].transform(part(None, "test")))
        cross.append([w["name"], round(w["metrics"]["accuracy"], 4), round(c_on_w["accuracy"], 4),
                      round(w["metrics"]["f1"], 4), round(c_on_w["f1"], 4),
                      round(w_on_all["accuracy"], 4), round(w_on_all["f1"], 4)])
        log(f"{w['name']} test set : worker model acc {w['metrics']['accuracy']:.4f} / F1 {w['metrics']['f1']:.4f}"
            f" | centralized model acc {c_on_w['accuracy']:.4f} / F1 {c_on_w['f1']:.4f}")
        log(f"Full test set      : {w['name']} model acc {w_on_all['accuracy']:.4f} / F1 {w_on_all['f1']:.4f}"
            f" | centralized model acc {central['metrics']['accuracy']:.4f} / F1 {central['metrics']['f1']:.4f}")
    write_csv("cross_evaluation.csv",
              ["worker", "worker_model_acc_on_own_test", "central_model_acc_on_same_test",
               "worker_model_f1_on_own_test", "central_model_f1_on_same_test",
               "worker_model_acc_on_full_test", "worker_model_f1_on_full_test"], cross)

    # 6. feature importance and trees
    log("\n=== 6. Feature importance ===")
    imp = {r["name"]: r["model"].featureImportances.toArray() for r in results}
    ranked = sorted(range(len(FEATURES)), key=lambda i: -imp["Centralized DT"][i])
    log(f"{'feature':<16}" + "".join(f"{r['name']:>16}" for r in results))
    for i in ranked:
        log(f"{FEATURES[i]:<16}" + "".join(f"{imp[r['name']][i]:>16.3f}" for r in results))
    write_csv("feature_importances.csv", ["feature"] + [r["name"] for r in results],
              [[FEATURES[i]] + [round(imp[r["name"]][i], 4) for r in results] for i in ranked])
    for r in results:
        fname = "tree_" + r["name"].lower().replace(" ", "_").replace("centralized_dt", "centralized") + ".txt"
        with open(os.path.join(OUT_DIR, fname), "w") as f:
            f.write(f"{r['name']}: depth {r['model'].depth}, {r['model'].numNodes} nodes\n")
            f.write("\n".join(tree_text(r["model"], r["prep"])) + "\n")
    log("\nFirst levels of the centralized tree:")
    for ln in tree_text(central["model"], central["prep"], 14):
        log("  " + ln)

    plot_confusion(results)
    plot_comparison(results, avg)
    plot_tuning(results)
    log(f"\nOutputs written to {os.path.abspath(OUT_DIR)}/")
    spark.stop()


if __name__ == "__main__":
    main()
