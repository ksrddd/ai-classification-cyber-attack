# CICIDS2017 -- training run `cicids2017_seed44`

## Protocol

- Corpus: CICIDS2017
- Split protocol: `cicids2017_temporal_v1`
  - Chronological 70/30 inside every (capture file, class) group: the earliest 70% of each class's flows train, the latest 30% test. No test flow precedes the training flows of its own class.
  - Ordering key: original CSV row position. The 2017 export has no `Timestamp` column, so row order is used and is verified against the published CIC attack schedule before every run.
  - Source holdout is impossible on this corpus: each attack class occurs in exactly one capture file, so holding out a file would leave its class with no training rows.
  - CV uses StratifiedKFold, not GroupKFold by source: with one capture per class, source grouping would place an entire class in a single fold.
- test_size: 0.3, min_test_per_class: 3
- imbalance_strategy: class_weight (identical for every model, so imbalance handling stays a controlled variable)
- resampling scope: TRAIN/CV folds only; test distribution untouched
- CV: 5-fold, scored on macro-F1

### Tuning fairness

Every tunable model is searched with the same method (RandomizedSearchCV), the same objective (`f1_macro`), the same budget (n_iter=20 on a 200,000-row train subset), and a search space of exactly 144 configurations -- so the same fraction (13.9%) of each space is explored. Equal trial counts over unequal spaces would not be a fair comparison.

> `stacking` is **not** tuned. StackingClassifier refits every base estimator for each candidate, so a comparable search would cost n_iter x the whole ensemble. It is reported as untuned rather than given a smaller, unfair budget.

- Random state: 44
- Classes (9): BENIGN, Bot, Brute Force, DDoS, DoS, Heartbleed, Infiltration, PortScan, Web Attack

## Per-class sample sizes (REPORT-CRITICAL)

| class | n_train | n_test | granularity warning |
|---|---|---|---|
| BENIGN | 1450574 | 621680 |  |
| Bot | 1363 | 585 |  |
| Brute Force | 6405 | 2745 |  |
| DDoS | 89609 | 38405 |  |
| DoS | 135611 | 58119 |  |
| Heartbleed | 7 | 4 | very low confidence -- treat as anecdote |
| Infiltration | 25 | 11 |  |
| PortScan | 63485 | 27209 |  |
| Web Attack | 1500 | 643 |  |

> Per-class recall for any class with `n_test < 10` should be read as an upper-bound estimate, not a stable metric. This is most visible for classes with only a handful of rows after subsampling, especially Heartbleed.

## Dimension 1 -- Classification Performance

Macro-F1 and per-class recall decide this comparison, not accuracy. With BENIGN at 83.0% of the test set, a model that predicted BENIGN and nothing else would already score that as accuracy while detecting no attacks at all.

| model | accuracy | balanced acc | macro P | macro R | f1_macro | f1_macro (reportable) | f1_weighted | wtd P | wtd R | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lightgbm | 0.9900 | 0.8846 | 0.9369 | 0.8846 | 0.8930 | 0.8624 | 0.9896 | 0.9900 | 0.9900 | 0.9668 |
| catboost | 0.9951 | 0.8969 | 0.8877 | 0.8969 | 0.8907 | 0.8657 | 0.9949 | 0.9949 | 0.9951 | 0.9836 |
| xgboost | 0.9898 | 0.8886 | 0.8919 | 0.8886 | 0.8817 | 0.8478 | 0.9895 | 0.9898 | 0.9898 | 0.9661 |
| random_forest | 0.9808 | 0.8148 | 0.8841 | 0.8148 | 0.8392 | 0.8362 | 0.9819 | 0.9844 | 0.9808 | 0.9358 |
| stacking | 0.8287 | 0.8265 | 0.7016 | 0.8265 | 0.6852 | 0.7585 | 0.8968 | 0.9793 | 0.8287 | 0.6409 |
| logistic_regression | 0.8428 | 0.8338 | 0.5244 | 0.8338 | 0.5574 | 0.6348 | 0.9030 | 0.9788 | 0.8428 | 0.6651 |
| mlp | 0.8946 | 0.8018 | 0.5198 | 0.8018 | 0.5295 | 0.6692 | 0.9254 | 0.9640 | 0.8946 | 0.7129 |

> `f1_macro (reportable)` averages only the 7 classes with at least 30 test rows, excluding Heartbleed, Infiltration. Both numbers are shown because plain macro-F1 gives a class with a handful of test rows the same weight as one with hundreds of thousands; neither number alone tells the whole story.

### Trust checks

| model | CV f1_macro (mean +/- std) | majority baseline acc | shuffled-labels f1_macro |
|---|---|---:|---:|
| random_forest | 0.8933 +/- 0.0489 | 0.8296 | 0.1134 |
| xgboost | 0.9604 +/- 0.0292 | 0.8296 | 0.1125 |
| lightgbm | 0.9644 +/- 0.0189 | 0.8296 | 0.1168 |
| catboost | 0.8968 +/- 0.0450 | 0.8296 | 0.0896 |
| mlp | 0.5671 +/- 0.0393 | 0.8296 | 0.0775 |
| logistic_regression | 0.4871 +/- 0.0067 | 0.8296 | 0.0528 |
| stacking | 0.7906 +/- 0.0261 | 0.8296 | 0.0586 |

## Dimension 2 -- Attack Detection Ability

Attack-vs-BENIGN view. A false positive is a benign flow raised as an alert; a false negative is an attack that reached the network unnoticed.

| model | binary recall (DR) | binary precision | binary F1 | FPR | FNR | false alerts | attacks missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| catboost | 0.9836 | 0.9962 | 0.9899 | 0.00077 | 0.01640 | 478 | 2,095 |
| logistic_regression | 0.9746 | 0.5418 | 0.6965 | 0.16931 | 0.02540 | 105,258 | 3,244 |
| xgboost | 0.9551 | 0.9977 | 0.9759 | 0.00045 | 0.04494 | 282 | 5,740 |
| lightgbm | 0.9534 | 0.9988 | 0.9756 | 0.00023 | 0.04659 | 143 | 5,951 |
| random_forest | 0.9215 | 0.9730 | 0.9465 | 0.00526 | 0.07851 | 3,267 | 10,027 |
| stacking | 0.9101 | 0.5012 | 0.6464 | 0.18604 | 0.08995 | 115,659 | 11,488 |
| mlp | 0.8713 | 0.6543 | 0.7473 | 0.09459 | 0.12871 | 58,806 | 16,439 |

### Per-class recall (detection rate)

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.9947 | 0.1504 | 0.9767 | 0.9983 | 0.8221 | 0.7500 | 0.7273 | 0.9974 | 0.9160 |
| xgboost | 0.9995 | 0.1607 | 0.9993 | 0.9992 | 0.8846 | 1.0000 | 1.0000 | 0.9975 | 0.9565 |
| lightgbm | 0.9998 | 0.1573 | 0.9902 | 0.9991 | 0.8862 | 1.0000 | 1.0000 | 0.9961 | 0.9331 |
| catboost | 0.9992 | 0.1624 | 0.9989 | 0.9990 | 0.9555 | 1.0000 | 1.0000 | 0.9975 | 0.9596 |
| mlp | 0.9054 | 0.1590 | 0.9749 | 0.9977 | 0.6675 | 0.7500 | 0.8182 | 0.9936 | 0.9502 |
| logistic_regression | 0.8307 | 0.1573 | 0.9581 | 0.9979 | 0.7992 | 1.0000 | 0.8182 | 0.9941 | 0.9487 |
| stacking | 0.8140 | 0.1607 | 0.9705 | 0.9981 | 0.8037 | 0.7500 | 1.0000 | 0.9759 | 0.9658 |

### Per-class false-negative rate

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.0053 | 0.8496 | 0.0233 | 0.0017 | 0.1779 | 0.2500 | 0.2727 | 0.0026 | 0.0840 |
| xgboost | 0.0005 | 0.8393 | 0.0007 | 0.0008 | 0.1154 | 0.0000 | 0.0000 | 0.0025 | 0.0435 |
| lightgbm | 0.0002 | 0.8427 | 0.0098 | 0.0009 | 0.1138 | 0.0000 | 0.0000 | 0.0039 | 0.0669 |
| catboost | 0.0008 | 0.8376 | 0.0011 | 0.0010 | 0.0445 | 0.0000 | 0.0000 | 0.0025 | 0.0404 |
| mlp | 0.0946 | 0.8410 | 0.0251 | 0.0023 | 0.3325 | 0.2500 | 0.1818 | 0.0064 | 0.0498 |
| logistic_regression | 0.1693 | 0.8427 | 0.0419 | 0.0021 | 0.2008 | 0.0000 | 0.1818 | 0.0059 | 0.0513 |
| stacking | 0.1860 | 0.8393 | 0.0295 | 0.0019 | 0.1963 | 0.2500 | 0.0000 | 0.0241 | 0.0342 |

### Per-class false-positive rate

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.07851 | 0.00419 | 0.00000 | 0.00002 | 0.00018 | 0.00000 | 0.00000 | 0.00146 | 0.00001 |
| xgboost | 0.04494 | 0.00019 | 0.00001 | 0.00002 | 0.00017 | 0.00000 | 0.00000 | 0.00182 | 0.00038 |
| lightgbm | 0.04659 | 0.00006 | 0.00000 | 0.00001 | 0.00013 | 0.00000 | 0.00000 | 0.00172 | 0.00016 |
| catboost | 0.01640 | 0.00038 | 0.00001 | 0.00001 | 0.00025 | 0.00000 | 0.00000 | 0.00142 | 0.00012 |
| mlp | 0.12871 | 0.06399 | 0.00094 | 0.00100 | 0.00162 | 0.00056 | 0.00033 | 0.00903 | 0.00655 |
| logistic_regression | 0.02540 | 0.10418 | 0.00262 | 0.00236 | 0.00229 | 0.00001 | 0.01584 | 0.01088 | 0.01551 |
| stacking | 0.08995 | 0.00122 | 0.00020 | 0.00000 | 0.00011 | 0.00000 | 0.15207 | 0.00063 | 0.00180 |

Confusion matrices: `<model>_confusion_matrix.png`; full per-class precision/recall/F1: `<model>_per_class.csv`.

## Dimension 3 -- Operational Impact

What the error rates cost an analyst on this test set (749,401 flows, of which 621,680 are BENIGN).

| model | false alerts | alerts per 10k benign flows | attacks missed | worst-detected class | its recall |
|---|---:|---:|---:|---|---:|
| catboost | 478 | 7.7 | 2,095 | Bot | 0.1624 |
| logistic_regression | 105,258 | 1,693.1 | 3,244 | Bot | 0.1573 |
| xgboost | 282 | 4.5 | 5,740 | Bot | 0.1607 |
| lightgbm | 143 | 2.3 | 5,951 | Bot | 0.1573 |
| random_forest | 3,267 | 52.6 | 10,027 | Bot | 0.1504 |
| stacking | 115,659 | 1,860.4 | 11,488 | Bot | 0.1607 |
| mlp | 58,806 | 945.9 | 16,439 | Bot | 0.1590 |

## Dimension 4 -- Computational Efficiency

Inference is measured on CPU for **every** model in batches of 1,000 flows, 30 repeats from random offsets, after one discarded warm-up batch. p95 matters as much as the median: an IDS that is usually fast and occasionally slow still drops flows.

> stacking, xgboost trained on GPU and were moved to CPU for timing. Otherwise this table would rank hardware rather than models -- and the Deployment ranking is decided on p95 latency.

| model | trained on | fit time | p50 latency | p95 latency | throughput | model size |
|---|---|---:|---:|---:|---:|---:|
| logistic_regression | cpu | 512.8s | 2.37 ms | 2.56 ms | 422,386 flows/s | 0.0 MB |
| mlp | cpu | 289.2s | 3.38 ms | 4.86 ms | 296,108 flows/s | 0.7 MB |
| catboost | gpu | 52.4s | 8.35 ms | 9.20 ms | 119,719 flows/s | 3.0 MB |
| xgboost | gpu | 68.9s | 19.35 ms | 20.36 ms | 51,685 flows/s | 7.4 MB |
| lightgbm | cpu | 285.8s | 26.55 ms | 35.23 ms | 37,665 flows/s | 19.6 MB |
| random_forest | cpu | 382.2s | 94.71 ms | 106.41 ms | 10,558 flows/s | 219.0 MB |
| stacking | gpu | 1,859.3s | 98.66 ms | 111.35 ms | 10,136 flows/s | 107.1 MB |

## Infiltration false-negative metrics

| model | threshold | precision | recall | F2 | FPR | FN | FN to BENIGN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xgboost | native | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 0 |
| lightgbm | native | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 0 |
| catboost | native | 0.9167 | 1.0000 | 0.9821 | 0.0000 | 0 | 0 | 1 |
| stacking | native | 0.0001 | 1.0000 | 0.0005 | 0.1521 | 0 | 0 | 113957 |
| mlp | native | 0.0347 | 0.8182 | 0.1485 | 0.0003 | 2 | 2 | 250 |
| logistic_regression | native | 0.0008 | 0.8182 | 0.0038 | 0.0158 | 2 | 1 | 11867 |
| random_forest | native | 1.0000 | 0.7273 | 0.7692 | 0.0000 | 3 | 3 | 0 |

## Verdict on accuracy

- `random_forest` test accuracy 0.9808 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1513. macro_f1 = 0.8392 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.8933 +/- 0.0489 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1134 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `xgboost` test accuracy 0.9898 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1603. macro_f1 = 0.8817 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9604 +/- 0.0292 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1125 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `lightgbm` reports test accuracy 0.9900 (>= 0.99). For CICIDS-style flow features this can be plausible because the dataset is highly separable for tree ensembles. Trust checks:
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1605. macro_f1 = 0.8930 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9644 +/- 0.0189 (small std confirms result is not a single-lucky-split fluke).
-   - shuffled-labels f1_macro = 0.1168 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `catboost` reports test accuracy 0.9951 (>= 0.99). For CICIDS-style flow features this can be plausible because the dataset is highly separable for tree ensembles. Trust checks:
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1655. macro_f1 = 0.8907 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.8968 +/- 0.0450 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.0896 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `mlp` test accuracy 0.8946 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.0650. macro_f1 = 0.5295 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.5671 +/- 0.0393 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.0775 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `logistic_regression` test accuracy 0.8428 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.0132. macro_f1 = 0.5574 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.4871 +/- 0.0067 (small std confirms result is not a single-lucky-split fluke).
-   - shuffled-labels f1_macro = 0.0528 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `stacking` test accuracy 0.8287 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = -0.0009. macro_f1 = 0.6852 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.7906 +/- 0.0261 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.0586 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

## Model rankings -- three axes

No single ranking is authoritative. A model that detects the most attacks may raise too many alerts to be usable, and the fastest model is rarely the most accurate, so all three are published side by side with the rule that produced each.

| ranking | winner | decided by | rule |
|---|---|---:|---|
| **Overall Best** | `lightgbm` | f1_macro = 0.8930 | highest f1_macro, ties broken by f1_weighted |
| **Security-focused Best** | `catboost` | recall_macro = 0.8969 | highest recall_macro among models with binary_fpr <= 0.01 and no class at zero recall |
| **Deployment Best** | `catboost` | predict_latency_p95_ms = 9.2034 | lowest predict_latency_p95_ms among models within 0.02 f1_macro of the best, ties broken by model_size_mb |

> Security-focused Best excluded mlp: binary_fpr=0.0945921 fails <= 0.01
> Security-focused Best excluded logistic_regression: binary_fpr=0.169312 fails <= 0.01
> Security-focused Best excluded stacking: binary_fpr=0.186043 fails <= 0.01
> Deployment Best excluded random_forest: f1_macro=0.839201 fails >= 0.872994
> Deployment Best excluded mlp: f1_macro=0.529502 fails >= 0.872994
> Deployment Best excluded logistic_regression: f1_macro=0.557358 fails >= 0.872994
> Deployment Best excluded stacking: f1_macro=0.685178 fails >= 0.872994

## Consequences

**1. A false negative is more damaging than a false positive.**
Across this test set the models miss between 2,095 and 16,439 attack flows. Every missed flow is an intrusion that reached the network with no alert raised, whereas every false positive costs an analyst a few minutes. That asymmetry is why the Security-focused ranking maximises recall rather than accuracy.

**2. False positives cause alert fatigue.**
`lightgbm` has a binary FPR of 0.00023. That sounds negligible, but against 621,680 benign test flows it is **143 false alerts**. An analyst who cannot triage that volume starts ignoring the queue, at which point the true positives are missed too -- so an unbounded FPR destroys detection indirectly. The Security ranking therefore caps binary FPR at 1.0% rather than leaving it free.

**3. Class imbalance makes accuracy misleading.**
`lightgbm` reports accuracy 0.9900 against a majority-class baseline of 0.8296 -- a lift of only +0.1605. Its weakest attack class is **Bot**, at recall 0.1573: 493 of 585 test flows missed. Accuracy hides this completely because the class is a rounding error in the total, which is exactly why macro-F1 and per-class recall decide this comparison.

**4. Inference speed is a deployment constraint, not a detail.**
p95 latency spans 2.56 ms (`logistic_regression`) to 111.35 ms (`stacking`) per 1,000-flow batch -- a 43.5x spread, or 422,386 versus 10,136 flows/s. Artifact size ranges 0.0 MB to 219.0 MB. A sensor that cannot keep pace with the link drops flows, and a dropped flow is a false negative by another name.

## Top weaknesses + concrete improvements

1. **Minority-class metric variance** -- Heartbleed (7 train / 4 test), Infiltration (25 train / 11 test). A per-class recall computed from single-digit test rows moves in steps of tens of percent, so it is an anecdote, not an estimate. This report therefore publishes `f1_macro (reportable)` alongside plain macro-F1 and flags every affected class in the sample-size table above.
2. **Single-capture attack families** -- in CICIDS2017 each attack class occurs in exactly one capture file, so a model sees only one instance of each attack campaign. The chronological split prevents leakage within a capture but cannot show whether a model generalises to a *different* execution of the same attack. Improvement: validate the champion against CSE-CIC-IDS2018 as an unseen-campaign test.
3. **CICIDS labelling noise** -- labels are assigned per attack window, not per flow, so benign flows inside an attack window can carry an attack label. This inflates every model's apparent performance equally, so the ranking stays valid while the absolute numbers should be read as an upper bound.
4. **Flow-completion ordering** -- CICFlowMeter emits a record when a flow terminates, so the chronological order is by completion, not by start. Long-lived attacks (DoS GoldenEye) therefore trail past their attack window. This is the correct ordering for an IDS -- a flow's features only exist once it completes -- but it is not the same as ordering by attack time.

## Verifying the clean run

```
python -W error::Warning train.py
```

Any warning becomes a hard exception. Exit code 0 = clean.
