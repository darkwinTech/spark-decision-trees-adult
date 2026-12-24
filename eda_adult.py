import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from dt_adult import NUMERIC, OUT_DIR, clean, load, write_csv


def plot_eda(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange = "#2f4b7c", "#ffa600"

    def rates(col_expr, order):
        rows = {r["g"]: r["rate"] for r in
                df.groupBy(col_expr.alias("g")).agg(F.avg("label").alias("rate")).collect()}
        return [rows[k] * 100 for k in order]

    marital = (F.when(F.col("marital_status") == "Married-civ-spouse", "Married\n(civ. spouse)")
               .when(F.col("marital_status") == "Never-married", "Never\nmarried")
               .otherwise("Divorced/\nother"))
    m_order = ["Married\n(civ. spouse)", "Divorced/\nother", "Never\nmarried"]
    edu = (F.when(F.col("education_num") <= 8, "<=8").when(F.col("education_num") == 9, "9 (HS)")
           .when(F.col("education_num") == 10, "10").when(F.col("education_num") <= 12, "11-12")
           .when(F.col("education_num") == 13, "13 (BSc)").otherwise("14-16"))
    e_order = ["<=8", "9 (HS)", "10", "11-12", "13 (BSc)", "14-16"]
    age = (F.when(F.col("age") <= 25, "17-25").when(F.col("age") <= 35, "26-35")
           .when(F.col("age") <= 45, "36-45").when(F.col("age") <= 55, "46-55")
           .when(F.col("age") <= 65, "56-65").otherwise("66-90"))
    a_order = ["17-25", "26-35", "36-45", "46-55", "56-65", "66-90"]

    # numeric summary (Table 3 of the report)
    rows = []
    for c in NUMERIC:
        a = df.agg(F.avg(c), F.stddev(c), F.min(c), F.median(c), F.max(c)).first()
        by = {r["label"]: r["m"] for r in df.groupBy("label").agg(F.avg(c).alias("m")).collect()}
        rows.append([c] + [round(float(v), 2) for v in a] + [round(by[0.0], 2), round(by[1.0], 2)])
    write_csv("eda_numeric_summary.csv",
              ["feature", "mean", "std", "min", "median", "max", "mean_le50K", "mean_gt50K"], rows)

    counts = {r["income"]: r["count"] for r in df.groupBy("income").count().collect()}
    total = sum(counts.values())
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
    vals = [counts["<=50K"], counts[">50K"]]
    ax[0].bar(["<=50K", ">50K"], vals, color=[blue, orange])
    for i, v in enumerate(vals):
        ax[0].text(i, v + 300, f"{v:,}\n({v / total:.1%})", ha="center", fontsize=9)
    ax[0].set_ylim(0, max(vals) * 1.18)
    ax[0].set_title("Target classes")
    ax[0].set_ylabel("Records")
    for a, title, expr, order in [(ax[1], "By marital status", marital, m_order),
                                  (ax[2], "By education_num", edu, e_order),
                                  (ax[3], "By age group", age, a_order)]:
        r = rates(expr, order)
        a.bar(range(len(r)), r, color=orange)
        a.set_xticks(range(len(r)), order, fontsize=8)
        for i, v in enumerate(r):
            a.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
        a.set_ylim(0, 75)
        a.set_title(title)
        a.set_ylabel("Share earning >50K (%)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "eda.png"), dpi=150)
    plt.close(fig)



if __name__ == "__main__":
    files = sys.argv[1:] or [os.path.join("data", "adult.data"), os.path.join("data", "adult.test")]
    os.makedirs(OUT_DIR, exist_ok=True)
    spark = (SparkSession.builder.appName("ICS474-Adult-EDA").master("local[4]")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    df, stats = clean(load(spark, files))
    print(f"Clean rows: {stats['clean_rows']:,}")
    plot_eda(df)
    with open(os.path.join(OUT_DIR, "eda_numeric_summary.csv")) as f:
        print(f.read())
    print(f"Written: {OUT_DIR}/eda.png and {OUT_DIR}/eda_numeric_summary.csv")
    spark.stop()
