# Centralized vs Worker-Level Decision Trees in PySpark

What do you lose when three workers each train on their own third of the data, instead of one model training on all of it? This project measures it with Spark MLlib decision trees that predict whether a person earns more than $50K, using the [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) census data.

Built by Aleen Alqarni for ICS 474: Big Data Analytics, King Fahd University of Petroleum and Minerals. The full write-up is in [docs/report.pdf](docs/report.pdf).

**The answer: about one percentage point.** The centralized tree reached 85.3% test accuracy, and the workers averaged 84.2%. At this data size, splitting the data did not make training faster either.

## Results

| Test metric | Centralized | Worker 1 | Worker 2 | Worker 3 | Worker average |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training rows | 31,623 | 10,541 | 10,541 | 10,541 | 10,541 |
| Accuracy | **0.8526** | 0.8433 | 0.8406 | 0.8420 | 0.8420 |
| Macro precision | **0.8148** | 0.7978 | 0.7870 | 0.7996 | 0.7948 |
| Macro recall | 0.7695 | 0.7623 | **0.7821** | 0.7525 | 0.7656 |
| Macro F1 | **0.7877** | 0.7771 | 0.7845 | 0.7709 | 0.7775 |
| Training time (s) | 0.674 | 0.526 | 0.440 | 0.818 | 0.595 |

![Test metrics and training time for the centralized tree, each worker and the worker average](results/metrics_comparison.png)

- **The gap comes from the training data, not from easier test sets.** When the centralized tree is scored on each worker's own test set, it beats that worker every time on accuracy and macro F1.
- **Training time follows tree depth more than row count.** Worker 3 has a third of the rows but the deepest tree (19 levels), and it was the slowest. Fits this short vary by up to about 0.1 s, so small differences mean little.
- **All four trees find the same main signals.** Marital status, education and capital gain carry about 71% to 83% of the feature importance in each tree.

### Errors by class

Every model is better at recognising people who earn $50K or less, who are 75% of the data. The centralized tree finds 60% of the higher earners.

![Confusion matrices for the centralized tree and the three workers](results/confusion_matrices.png)

## How the experiment works

```mermaid
flowchart TD
    D["Adult dataset<br/>48,842 rows"] --> C["Clean<br/>45,175 rows"]
    C --> W1["Worker 1<br/>15,058 rows"] & W2["Worker 2<br/>15,058 rows"] & W3["Worker 3<br/>15,059 rows"]
    W1 --> T1["Tune, train, test"]
    W2 --> T2["Tune, train, test"]
    W3 --> T3["Tune, train, test"]
    W1 & W2 & W3 --> U["Union of the workers' splits"]
    U --> T0["Tune, train, test<br/>(centralized)"]
    T0 & T1 & T2 & T3 --> E["Compare"]
```

1. **Clean.** Remove 3,620 rows with missing values and 47 duplicates. Twelve features are used.
2. **Split.** Divide the rows into three equal workers, stratified by income. Each worker is then split 70/15/15 into train, validation and test. The centralized splits are the unions of the worker splits, so both approaches see the same records.
3. **Tune.** Every model tries the same 28 settings and keeps the one with the best validation macro F1.
4. **Test.** Each selected tree is evaluated on test data that played no part in tuning.

### The data

About a quarter of the people earn more than $50K. The share rises with education and is much higher among married people.

![Class balance, and the share earning over $50K by marital status, education and age](results/eda.png)

### Tuning

The circles mark the chosen settings. The workers picked depths of 12, 8 and 20 even though their data is almost identically distributed, which shows how sensitive a single tree is to its sample.

![Validation macro F1 by tree depth for each model and setting](results/validation_tuning.png)

| Model | Impurity | Max depth | Min rows per leaf | Nodes |
| --- | --- | ---: | ---: | ---: |
| Centralized | entropy | 15 | 20 | 211 |
| Worker 1 | gini | 12 | 1 | 569 |
| Worker 2 | gini | 8 | 1 | 145 |
| Worker 3 | gini | 20 | 20 | 147 |

## Run it

You need Java 17 and Python 3. The results here come from Spark 4.0.1 in local mode with four threads, on an Ubuntu virtual machine.

```bash
pip install -r requirements.txt
```

Download `adult.data` and `adult.test` as described in [data/README.md](data/README.md), then run from the repo folder:

```bash
spark-submit dt_adult.py data/adult.data data/adult.test 2>/dev/null | tee results/output.txt
```

For the exploratory figure and table:

```bash
spark-submit eda_adult.py data/adult.data data/adult.test 2>/dev/null
```

Splits and trees use fixed seeds, so the metrics should not change between runs. Training times will.

## Files

| Path | Content |
| --- | --- |
| `dt_adult.py` | The whole experiment: cleaning, splits, tuning, training and comparison |
| `eda_adult.py` | Exploratory analysis, using the same cleaning code |
| [`results/output.txt`](results/output.txt) | Full console log |
| [`results/`](results) | Figures, and CSV files with metrics, tuning, cross-evaluation and feature importance |
| `results/tree_*.txt` | Each tree written out as if/then rules |
| [`docs/report.pdf`](docs/report.pdf) | Full report |

## Limitations

- The workers are simulated on one machine and train one after another.
- The split is random and stratified, which is the best case for the workers. If each one held a different region or occupation, the gap would probably be larger.
- The three worker trees are compared separately. Combining them, for example by majority vote, was not tested.
- The data is from the 1994 US census and includes attributes such as sex, race and marital status. The model is a course exercise, not something to base decisions about people on.
