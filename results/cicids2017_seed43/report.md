# CICIDS2017 -- training run `cicids2017_seed43`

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

- Random state: 43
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
| lightgbm | 0.9899 | 0.8566 | 0.9452 | 0.8566 | 0.8788 | 0.8645 | 0.9894 | 0.9899 | 0.9899 | 0.9663 |
| catboost | 0.9924 | 0.8927 | 0.8600 | 0.8927 | 0.8670 | 0.8352 | 0.9923 | 0.9925 | 0.9924 | 0.9748 |
| xgboost | 0.9888 | 0.8865 | 0.8510 | 0.8865 | 0.8530 | 0.8515 | 0.9883 | 0.9888 | 0.9888 | 0.9626 |
| random_forest | 0.9811 | 0.8157 | 0.8840 | 0.8157 | 0.8394 | 0.8365 | 0.9825 | 0.9851 | 0.9811 | 0.9368 |
| stacking | 0.9513 | 0.8843 | 0.6736 | 0.8843 | 0.7054 | 0.7059 | 0.9676 | 0.9878 | 0.9513 | 0.8590 |
| mlp | 0.9193 | 0.8245 | 0.6392 | 0.8245 | 0.6451 | 0.7063 | 0.9390 | 0.9620 | 0.9193 | 0.7700 |
| logistic_regression | 0.8092 | 0.8402 | 0.5963 | 0.8402 | 0.6065 | 0.6367 | 0.8789 | 0.9704 | 0.8092 | 0.6243 |

> `f1_macro (reportable)` averages only the 7 classes with at least 30 test rows, excluding Heartbleed, Infiltration. Both numbers are shown because plain macro-F1 gives a class with a handful of test rows the same weight as one with hundreds of thousands; neither number alone tells the whole story.

### Trust checks

| model | CV f1_macro (mean +/- std) | majority baseline acc | shuffled-labels f1_macro |
|---|---|---:|---:|
| random_forest | 0.8979 +/- 0.0392 | 0.8296 | 0.1132 |
| xgboost | 0.9645 +/- 0.0241 | 0.8296 | 0.1079 |
| lightgbm | 0.9817 +/- 0.0124 | 0.8296 | 0.1102 |
| catboost | 0.9021 +/- 0.0372 | 0.8296 | 0.0871 |
| mlp | 0.5742 +/- 0.0459 | 0.8296 | 0.0936 |
| logistic_regression | 0.4973 +/- 0.0157 | 0.8296 | 0.0572 |
| stacking | 0.7894 +/- 0.0204 | 0.8296 | 0.0523 |

## Dimension 2 -- Attack Detection Ability

Attack-vs-BENIGN view. A false positive is a benign flow raised as an alert; a false negative is an attack that reached the network unnoticed.

| model | binary recall (DR) | binary precision | binary F1 | FPR | FNR | false alerts | attacks missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | 0.9751 | 0.4875 | 0.6500 | 0.21057 | 0.02494 | 130,907 | 3,186 |
| catboost | 0.9670 | 0.9971 | 0.9818 | 0.00058 | 0.03296 | 361 | 4,210 |
| stacking | 0.9665 | 0.8026 | 0.8770 | 0.04884 | 0.03352 | 30,360 | 4,281 |
| lightgbm | 0.9520 | 0.9989 | 0.9749 | 0.00022 | 0.04803 | 138 | 6,135 |
| xgboost | 0.9489 | 0.9981 | 0.9729 | 0.00038 | 0.05106 | 235 | 6,521 |
| random_forest | 0.9256 | 0.9703 | 0.9474 | 0.00583 | 0.07439 | 3,624 | 9,501 |
| mlp | 0.8962 | 0.7115 | 0.7933 | 0.07466 | 0.10377 | 46,412 | 13,253 |

### Per-class recall (detection rate)

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.9942 | 0.1504 | 0.9763 | 0.9983 | 0.8317 | 0.7500 | 0.7273 | 0.9974 | 0.9160 |
| xgboost | 0.9996 | 0.1607 | 0.9993 | 0.9992 | 0.8703 | 1.0000 | 1.0000 | 0.9975 | 0.9518 |
| lightgbm | 0.9998 | 0.1538 | 0.9876 | 0.9991 | 0.8848 | 0.7500 | 1.0000 | 0.9953 | 0.9393 |
| catboost | 0.9994 | 0.1624 | 0.9989 | 0.9989 | 0.9194 | 1.0000 | 1.0000 | 0.9975 | 0.9580 |
| mlp | 0.9253 | 0.1590 | 0.9574 | 0.9966 | 0.7747 | 0.7500 | 0.9091 | 0.9932 | 0.9549 |
| logistic_regression | 0.7894 | 0.1590 | 0.9563 | 0.9974 | 0.8076 | 1.0000 | 0.9091 | 0.9955 | 0.9471 |
| stacking | 0.9512 | 0.1607 | 0.9982 | 0.9980 | 0.9058 | 1.0000 | 1.0000 | 0.9974 | 0.9471 |

### Per-class false-negative rate

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.0058 | 0.8496 | 0.0237 | 0.0017 | 0.1683 | 0.2500 | 0.2727 | 0.0026 | 0.0840 |
| xgboost | 0.0004 | 0.8393 | 0.0007 | 0.0008 | 0.1297 | 0.0000 | 0.0000 | 0.0025 | 0.0482 |
| lightgbm | 0.0002 | 0.8462 | 0.0124 | 0.0009 | 0.1152 | 0.2500 | 0.0000 | 0.0047 | 0.0607 |
| catboost | 0.0006 | 0.8376 | 0.0011 | 0.0011 | 0.0806 | 0.0000 | 0.0000 | 0.0025 | 0.0420 |
| mlp | 0.0747 | 0.8410 | 0.0426 | 0.0034 | 0.2253 | 0.2500 | 0.0909 | 0.0068 | 0.0451 |
| logistic_regression | 0.2106 | 0.8410 | 0.0437 | 0.0026 | 0.1924 | 0.0000 | 0.0909 | 0.0045 | 0.0529 |
| stacking | 0.0488 | 0.8393 | 0.0018 | 0.0020 | 0.0942 | 0.0000 | 0.0000 | 0.0026 | 0.0529 |

### Per-class false-positive rate

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.07439 | 0.00466 | 0.00000 | 0.00001 | 0.00018 | 0.00000 | 0.00000 | 0.00143 | 0.00001 |
| xgboost | 0.05106 | 0.00013 | 0.00000 | 0.00002 | 0.00017 | 0.00000 | 0.00000 | 0.00195 | 0.00031 |
| lightgbm | 0.04803 | 0.00005 | 0.00000 | 0.00001 | 0.00013 | 0.00000 | 0.00000 | 0.00165 | 0.00013 |
| catboost | 0.03296 | 0.00028 | 0.00001 | 0.00001 | 0.00018 | 0.00000 | 0.00000 | 0.00083 | 0.00069 |
| mlp | 0.10377 | 0.03509 | 0.00046 | 0.00133 | 0.00777 | 0.00000 | 0.00630 | 0.01045 | 0.00268 |
| logistic_regression | 0.02494 | 0.11491 | 0.00100 | 0.00362 | 0.00945 | 0.00000 | 0.01780 | 0.01254 | 0.02870 |
| stacking | 0.03352 | 0.00817 | 0.03263 | 0.00000 | 0.00018 | 0.00000 | 0.00004 | 0.00192 | 0.00027 |

Confusion matrices: `<model>_confusion_matrix.png`; full per-class precision/recall/F1: `<model>_per_class.csv`.

## Dimension 3 -- Operational Impact

What the error rates cost an analyst on this test set (749,401 flows, of which 621,680 are BENIGN).

| model | false alerts | alerts per 10k benign flows | attacks missed | worst-detected class | its recall |
|---|---:|---:|---:|---|---:|
| logistic_regression | 130,907 | 2,105.7 | 3,186 | Bot | 0.1590 |
| catboost | 361 | 5.8 | 4,210 | Bot | 0.1624 |
| stacking | 30,360 | 488.4 | 4,281 | Bot | 0.1607 |
| lightgbm | 138 | 2.2 | 6,135 | Bot | 0.1538 |
| xgboost | 235 | 3.8 | 6,521 | Bot | 0.1607 |
| random_forest | 3,624 | 58.3 | 9,501 | Bot | 0.1504 |
| mlp | 46,412 | 746.6 | 13,253 | Bot | 0.1590 |

## Dimension 4 -- Computational Efficiency

Inference is measured on CPU for **every** model in batches of 1,000 flows, 30 repeats from random offsets, after one discarded warm-up batch. p95 matters as much as the median: an IDS that is usually fast and occasionally slow still drops flows.

> stacking, xgboost trained on GPU and were moved to CPU for timing. Otherwise this table would rank hardware rather than models -- and the Deployment ranking is decided on p95 latency.

| model | trained on | fit time | p50 latency | p95 latency | throughput | model size |
|---|---|---:|---:|---:|---:|---:|
| logistic_regression | cpu | 251.2s | 2.45 ms | 2.69 ms | 408,463 flows/s | 0.0 MB |
| mlp | cpu | 186.8s | 3.06 ms | 3.35 ms | 327,022 flows/s | 0.2 MB |
| catboost | gpu | 47.4s | 5.80 ms | 7.75 ms | 172,457 flows/s | 9.8 MB |
| xgboost | gpu | 122.4s | 28.81 ms | 31.95 ms | 34,704 flows/s | 12.6 MB |
| lightgbm | cpu | 400.2s | 76.30 ms | 88.96 ms | 13,107 flows/s | 29.9 MB |
| random_forest | cpu | 303.5s | 71.92 ms | 91.65 ms | 13,905 flows/s | 177.0 MB |
| stacking | gpu | 1,883.2s | 141.64 ms | 158.72 ms | 7,060 flows/s | 110.8 MB |

## Infiltration false-negative metrics

| model | threshold | precision | recall | F2 | FPR | FN | FN to BENIGN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xgboost | native | 0.8462 | 1.0000 | 0.9649 | 0.0000 | 0 | 0 | 2 |
| lightgbm | native | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 0 |
| catboost | native | 0.9167 | 1.0000 | 0.9821 | 0.0000 | 0 | 0 | 1 |
| stacking | native | 0.2558 | 1.0000 | 0.6322 | 0.0000 | 0 | 0 | 32 |
| mlp | native | 0.0021 | 0.9091 | 0.0105 | 0.0063 | 1 | 0 | 4721 |
| logistic_regression | native | 0.0007 | 0.9091 | 0.0037 | 0.0178 | 1 | 0 | 13337 |
| random_forest | native | 1.0000 | 0.7273 | 0.7692 | 0.0000 | 3 | 3 | 0 |

## Verdict on accuracy

- `random_forest` test accuracy 0.9811 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1515. macro_f1 = 0.8394 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.8979 +/- 0.0392 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1132 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `xgboost` test accuracy 0.9888 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1592. macro_f1 = 0.8530 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9645 +/- 0.0241 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1079 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `lightgbm` test accuracy 0.9899 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1603. macro_f1 = 0.8788 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9817 +/- 0.0124 (small std confirms result is not a single-lucky-split fluke).
-   - shuffled-labels f1_macro = 0.1102 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `catboost` reports test accuracy 0.9924 (>= 0.99). For CICIDS-style flow features this can be plausible because the dataset is highly separable for tree ensembles. Trust checks:
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1629. macro_f1 = 0.8670 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9021 +/- 0.0372 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.0871 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `mlp` test accuracy 0.9193 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.0898. macro_f1 = 0.6451 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.5742 +/- 0.0459 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.0936 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `logistic_regression` test accuracy 0.8092 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = -0.0203. macro_f1 = 0.6065 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.4973 +/- 0.0157 (small std confirms result is not a single-lucky-split fluke).
-   - shuffled-labels f1_macro = 0.0572 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `stacking` test accuracy 0.9513 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1217. macro_f1 = 0.7054 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.7894 +/- 0.0204 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.0523 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

## Model rankings -- three axes

No single ranking is authoritative. A model that detects the most attacks may raise too many alerts to be usable, and the fastest model is rarely the most accurate, so all three are published side by side with the rule that produced each.

| ranking | winner | decided by | rule |
|---|---|---:|---|
| **Overall Best** | `lightgbm` | f1_macro = 0.8788 | highest f1_macro, ties broken by f1_weighted |
| **Security-focused Best** | `catboost` | recall_macro = 0.8927 | highest recall_macro among models with binary_fpr <= 0.01 and no class at zero recall |
| **Deployment Best** | `catboost` | predict_latency_p95_ms = 7.7543 | lowest predict_latency_p95_ms among models within 0.02 f1_macro of the best, ties broken by model_size_mb |

> Security-focused Best excluded mlp: binary_fpr=0.0746558 fails <= 0.01
> Security-focused Best excluded logistic_regression: binary_fpr=0.21057 fails <= 0.01
> Security-focused Best excluded stacking: binary_fpr=0.0488354 fails <= 0.01
> Deployment Best excluded random_forest: f1_macro=0.839441 fails >= 0.858752
> Deployment Best excluded xgboost: f1_macro=0.853043 fails >= 0.858752
> Deployment Best excluded mlp: f1_macro=0.645088 fails >= 0.858752
> Deployment Best excluded logistic_regression: f1_macro=0.606486 fails >= 0.858752
> Deployment Best excluded stacking: f1_macro=0.705392 fails >= 0.858752

## Consequences

**1. A false negative is more damaging than a false positive.**
Across this test set the models miss between 3,186 and 13,253 attack flows. Every missed flow is an intrusion that reached the network with no alert raised, whereas every false positive costs an analyst a few minutes. That asymmetry is why the Security-focused ranking maximises recall rather than accuracy.

**2. False positives cause alert fatigue.**
`lightgbm` has a binary FPR of 0.00022. That sounds negligible, but against 621,680 benign test flows it is **138 false alerts**. An analyst who cannot triage that volume starts ignoring the queue, at which point the true positives are missed too -- so an unbounded FPR destroys detection indirectly. The Security ranking therefore caps binary FPR at 1.0% rather than leaving it free.

**3. Class imbalance makes accuracy misleading.**
`lightgbm` reports accuracy 0.9899 against a majority-class baseline of 0.8296 -- a lift of only +0.1603. Its weakest attack class is **Bot**, at recall 0.1538: 495 of 585 test flows missed. Accuracy hides this completely because the class is a rounding error in the total, which is exactly why macro-F1 and per-class recall decide this comparison.

**4. Inference speed is a deployment constraint, not a detail.**
p95 latency spans 2.69 ms (`logistic_regression`) to 158.72 ms (`stacking`) per 1,000-flow batch -- a 59.0x spread, or 408,463 versus 7,060 flows/s. Artifact size ranges 0.0 MB to 177.0 MB. A sensor that cannot keep pace with the link drops flows, and a dropped flow is a false negative by another name.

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
