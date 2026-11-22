# CICIDS2017 -- training run `cicids2017_seed45`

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

- Random state: 45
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
| lightgbm | 0.9893 | 0.8569 | 0.9347 | 0.8569 | 0.8770 | 0.8623 | 0.9888 | 0.9892 | 0.9893 | 0.9642 |
| xgboost | 0.9899 | 0.8882 | 0.8693 | 0.8882 | 0.8668 | 0.8508 | 0.9896 | 0.9899 | 0.9899 | 0.9665 |
| random_forest | 0.9823 | 0.8166 | 0.8846 | 0.8166 | 0.8407 | 0.8382 | 0.9834 | 0.9856 | 0.9823 | 0.9408 |
| catboost | 0.9950 | 0.8967 | 0.8088 | 0.8967 | 0.8404 | 0.8329 | 0.9950 | 0.9952 | 0.9950 | 0.9835 |
| stacking | 0.9607 | 0.8873 | 0.6424 | 0.8873 | 0.6700 | 0.7040 | 0.9726 | 0.9879 | 0.9607 | 0.8820 |
| logistic_regression | 0.8180 | 0.8409 | 0.5339 | 0.8409 | 0.5628 | 0.6417 | 0.8855 | 0.9727 | 0.8180 | 0.6345 |
| mlp | 0.9352 | 0.8307 | 0.5039 | 0.8307 | 0.5297 | 0.6740 | 0.9502 | 0.9694 | 0.9352 | 0.8054 |

> `f1_macro (reportable)` averages only the 7 classes with at least 30 test rows, excluding Heartbleed, Infiltration. Both numbers are shown because plain macro-F1 gives a class with a handful of test rows the same weight as one with hundreds of thousands; neither number alone tells the whole story.

### Trust checks

| model | CV f1_macro (mean +/- std) | majority baseline acc | shuffled-labels f1_macro |
|---|---|---:|---:|
| random_forest | 0.8964 +/- 0.0534 | 0.8296 | 0.1135 |
| xgboost | 0.9613 +/- 0.0307 | 0.8296 | 0.1102 |
| lightgbm | 0.9764 +/- 0.0212 | 0.8296 | 0.1151 |
| catboost | 0.9025 +/- 0.0566 | 0.8296 | 0.0882 |
| mlp | 0.5239 +/- 0.0713 | 0.8296 | 0.0587 |
| logistic_regression | 0.5003 +/- 0.0167 | 0.8296 | 0.0519 |
| stacking | 0.7813 +/- 0.0252 | 0.8296 | 0.0598 |

## Dimension 2 -- Attack Detection Ability

Attack-vs-BENIGN view. A false positive is a benign flow raised as an alert; a false negative is an attack that reached the network unnoticed.

| model | binary recall (DR) | binary precision | binary F1 | FPR | FNR | false alerts | attacks missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| catboost | 0.9859 | 0.9948 | 0.9903 | 0.00107 | 0.01412 | 664 | 1,804 |
| logistic_regression | 0.9751 | 0.5009 | 0.6618 | 0.19963 | 0.02488 | 124,107 | 3,178 |
| stacking | 0.9640 | 0.8414 | 0.8985 | 0.03733 | 0.03603 | 23,205 | 4,602 |
| xgboost | 0.9549 | 0.9980 | 0.9760 | 0.00039 | 0.04511 | 242 | 5,761 |
| lightgbm | 0.9493 | 0.9988 | 0.9734 | 0.00024 | 0.05070 | 151 | 6,476 |
| random_forest | 0.9284 | 0.9746 | 0.9510 | 0.00496 | 0.07156 | 3,086 | 9,140 |
| mlp | 0.8966 | 0.7721 | 0.8297 | 0.05438 | 0.10337 | 33,807 | 13,203 |

### Per-class recall (detection rate)

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.9950 | 0.1504 | 0.9767 | 0.9983 | 0.8381 | 0.7500 | 0.7273 | 0.9974 | 0.9160 |
| xgboost | 0.9996 | 0.1607 | 0.9985 | 0.9991 | 0.8853 | 1.0000 | 1.0000 | 0.9975 | 0.9533 |
| lightgbm | 0.9998 | 0.1573 | 0.9978 | 0.9991 | 0.8765 | 0.7500 | 1.0000 | 0.9950 | 0.9362 |
| catboost | 0.9989 | 0.1624 | 0.9993 | 0.9990 | 0.9580 | 1.0000 | 1.0000 | 0.9974 | 0.9549 |
| mlp | 0.9456 | 0.1607 | 0.9632 | 0.9979 | 0.7617 | 1.0000 | 0.7273 | 0.9946 | 0.9253 |
| logistic_regression | 0.8004 | 0.1573 | 0.9566 | 0.9971 | 0.8044 | 1.0000 | 0.9091 | 0.9943 | 0.9487 |
| stacking | 0.9627 | 0.1607 | 0.9982 | 0.9980 | 0.9045 | 1.0000 | 1.0000 | 0.9974 | 0.9642 |

### Per-class false-negative rate

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.0050 | 0.8496 | 0.0233 | 0.0017 | 0.1619 | 0.2500 | 0.2727 | 0.0026 | 0.0840 |
| xgboost | 0.0004 | 0.8393 | 0.0015 | 0.0009 | 0.1147 | 0.0000 | 0.0000 | 0.0025 | 0.0467 |
| lightgbm | 0.0002 | 0.8427 | 0.0022 | 0.0009 | 0.1235 | 0.2500 | 0.0000 | 0.0050 | 0.0638 |
| catboost | 0.0011 | 0.8376 | 0.0007 | 0.0010 | 0.0420 | 0.0000 | 0.0000 | 0.0026 | 0.0451 |
| mlp | 0.0544 | 0.8393 | 0.0368 | 0.0021 | 0.2383 | 0.0000 | 0.2727 | 0.0054 | 0.0747 |
| logistic_regression | 0.1996 | 0.8427 | 0.0434 | 0.0029 | 0.1956 | 0.0000 | 0.0909 | 0.0057 | 0.0513 |
| stacking | 0.0373 | 0.8393 | 0.0018 | 0.0020 | 0.0955 | 0.0000 | 0.0000 | 0.0026 | 0.0358 |

### Per-class false-positive rate

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.07156 | 0.00394 | 0.00000 | 0.00001 | 0.00018 | 0.00000 | 0.00000 | 0.00140 | 0.00001 |
| xgboost | 0.04511 | 0.00015 | 0.00000 | 0.00002 | 0.00017 | 0.00000 | 0.00000 | 0.00176 | 0.00034 |
| lightgbm | 0.05070 | 0.00007 | 0.00000 | 0.00001 | 0.00013 | 0.00000 | 0.00000 | 0.00179 | 0.00016 |
| catboost | 0.01412 | 0.00055 | 0.00003 | 0.00003 | 0.00024 | 0.00000 | 0.00001 | 0.00112 | 0.00066 |
| mlp | 0.10337 | 0.02752 | 0.00233 | 0.00069 | 0.00115 | 0.00027 | 0.00190 | 0.00956 | 0.00421 |
| logistic_regression | 0.02488 | 0.11377 | 0.00105 | 0.00319 | 0.00797 | 0.00001 | 0.01941 | 0.01144 | 0.02223 |
| stacking | 0.03603 | 0.00594 | 0.02500 | 0.00003 | 0.00027 | 0.00000 | 0.00026 | 0.00129 | 0.00050 |

Confusion matrices: `<model>_confusion_matrix.png`; full per-class precision/recall/F1: `<model>_per_class.csv`.

## Dimension 3 -- Operational Impact

What the error rates cost an analyst on this test set (749,401 flows, of which 621,680 are BENIGN).

| model | false alerts | alerts per 10k benign flows | attacks missed | worst-detected class | its recall |
|---|---:|---:|---:|---|---:|
| catboost | 664 | 10.7 | 1,804 | Bot | 0.1624 |
| logistic_regression | 124,107 | 1,996.3 | 3,178 | Bot | 0.1573 |
| stacking | 23,205 | 373.3 | 4,602 | Bot | 0.1607 |
| xgboost | 242 | 3.9 | 5,761 | Bot | 0.1607 |
| lightgbm | 151 | 2.4 | 6,476 | Bot | 0.1573 |
| random_forest | 3,086 | 49.6 | 9,140 | Bot | 0.1504 |
| mlp | 33,807 | 543.8 | 13,203 | Bot | 0.1607 |

## Dimension 4 -- Computational Efficiency

Inference is measured on CPU for **every** model in batches of 1,000 flows, 30 repeats from random offsets, after one discarded warm-up batch. p95 matters as much as the median: an IDS that is usually fast and occasionally slow still drops flows.

> stacking, xgboost trained on GPU and were moved to CPU for timing. Otherwise this table would rank hardware rather than models -- and the Deployment ranking is decided on p95 latency.

| model | trained on | fit time | p50 latency | p95 latency | throughput | model size |
|---|---|---:|---:|---:|---:|---:|
| logistic_regression | cpu | 354.0s | 2.45 ms | 2.92 ms | 407,664 flows/s | 0.0 MB |
| mlp | cpu | 583.8s | 3.43 ms | 3.83 ms | 291,511 flows/s | 0.7 MB |
| catboost | gpu | 27.2s | 5.24 ms | 5.50 ms | 191,011 flows/s | 1.5 MB |
| xgboost | gpu | 115.6s | 27.23 ms | 28.97 ms | 36,720 flows/s | 10.2 MB |
| lightgbm | cpu | 190.5s | 34.98 ms | 39.75 ms | 28,585 flows/s | 15.0 MB |
| random_forest | cpu | 367.1s | 71.87 ms | 96.03 ms | 13,915 flows/s | 221.9 MB |
| stacking | gpu | 1,786.3s | 337.30 ms | 920.11 ms | 2,965 flows/s | 110.5 MB |

## Infiltration false-negative metrics

| model | threshold | precision | recall | F2 | FPR | FN | FN to BENIGN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xgboost | native | 0.9167 | 1.0000 | 0.9821 | 0.0000 | 0 | 0 | 1 |
| lightgbm | native | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 0 |
| catboost | native | 0.5789 | 1.0000 | 0.8730 | 0.0000 | 0 | 0 | 8 |
| stacking | native | 0.0537 | 1.0000 | 0.2209 | 0.0003 | 0 | 0 | 194 |
| logistic_regression | native | 0.0007 | 0.9091 | 0.0034 | 0.0194 | 1 | 0 | 14543 |
| random_forest | native | 1.0000 | 0.7273 | 0.7692 | 0.0000 | 3 | 3 | 0 |
| mlp | native | 0.0056 | 0.7273 | 0.0271 | 0.0019 | 3 | 3 | 1423 |

## Verdict on accuracy

- `random_forest` test accuracy 0.9823 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1528. macro_f1 = 0.8407 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.8964 +/- 0.0534 (std is moderate; the test score is real but CV folds vary -- treat the headline as best-case rather than mean).
-   - shuffled-labels f1_macro = 0.1135 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `xgboost` test accuracy 0.9899 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1604. macro_f1 = 0.8668 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9613 +/- 0.0307 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1102 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `lightgbm` test accuracy 0.9893 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1597. macro_f1 = 0.8770 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9764 +/- 0.0212 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1151 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `catboost` reports test accuracy 0.9950 (>= 0.99). For CICIDS-style flow features this can be plausible because the dataset is highly separable for tree ensembles. Trust checks:
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1654. macro_f1 = 0.8404 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9025 +/- 0.0566 (std is moderate; the test score is real but CV folds vary -- treat the headline as best-case rather than mean).
-   - shuffled-labels f1_macro = 0.0882 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `mlp` test accuracy 0.9352 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1057. macro_f1 = 0.5297 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.5239 +/- 0.0713 (std is moderate; the test score is real but CV folds vary -- treat the headline as best-case rather than mean).
-   - shuffled-labels f1_macro = 0.0587 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `logistic_regression` test accuracy 0.8180 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = -0.0116. macro_f1 = 0.5628 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.5003 +/- 0.0167 (small std confirms result is not a single-lucky-split fluke).
-   - shuffled-labels f1_macro = 0.0519 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `stacking` test accuracy 0.9607 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1312. macro_f1 = 0.6700 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.7813 +/- 0.0252 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.0598 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

## Model rankings -- three axes

No single ranking is authoritative. A model that detects the most attacks may raise too many alerts to be usable, and the fastest model is rarely the most accurate, so all three are published side by side with the rule that produced each.

| ranking | winner | decided by | rule |
|---|---|---:|---|
| **Overall Best** | `lightgbm` | f1_macro = 0.8770 | highest f1_macro, ties broken by f1_weighted |
| **Security-focused Best** | `catboost` | recall_macro = 0.8967 | highest recall_macro among models with binary_fpr <= 0.01 and no class at zero recall |
| **Deployment Best** | `xgboost` | predict_latency_p95_ms = 28.9715 | lowest predict_latency_p95_ms among models within 0.02 f1_macro of the best, ties broken by model_size_mb |

> Security-focused Best excluded mlp: binary_fpr=0.0543801 fails <= 0.01
> Security-focused Best excluded logistic_regression: binary_fpr=0.199632 fails <= 0.01
> Security-focused Best excluded stacking: binary_fpr=0.0373263 fails <= 0.01
> Deployment Best excluded random_forest: f1_macro=0.840705 fails >= 0.857019
> Deployment Best excluded catboost: f1_macro=0.840439 fails >= 0.857019
> Deployment Best excluded mlp: f1_macro=0.529676 fails >= 0.857019
> Deployment Best excluded logistic_regression: f1_macro=0.562776 fails >= 0.857019
> Deployment Best excluded stacking: f1_macro=0.669957 fails >= 0.857019

## Consequences

**1. A false negative is more damaging than a false positive.**
Across this test set the models miss between 1,804 and 13,203 attack flows. Every missed flow is an intrusion that reached the network with no alert raised, whereas every false positive costs an analyst a few minutes. That asymmetry is why the Security-focused ranking maximises recall rather than accuracy.

**2. False positives cause alert fatigue.**
`lightgbm` has a binary FPR of 0.00024. That sounds negligible, but against 621,680 benign test flows it is **151 false alerts**. An analyst who cannot triage that volume starts ignoring the queue, at which point the true positives are missed too -- so an unbounded FPR destroys detection indirectly. The Security ranking therefore caps binary FPR at 1.0% rather than leaving it free.

**3. Class imbalance makes accuracy misleading.**
`lightgbm` reports accuracy 0.9893 against a majority-class baseline of 0.8296 -- a lift of only +0.1597. Its weakest attack class is **Bot**, at recall 0.1573: 493 of 585 test flows missed. Accuracy hides this completely because the class is a rounding error in the total, which is exactly why macro-F1 and per-class recall decide this comparison.

**4. Inference speed is a deployment constraint, not a detail.**
p95 latency spans 2.92 ms (`logistic_regression`) to 920.11 ms (`stacking`) per 1,000-flow batch -- a 315.6x spread, or 407,664 versus 2,965 flows/s. Artifact size ranges 0.0 MB to 221.9 MB. A sensor that cannot keep pace with the link drops flows, and a dropped flow is a false negative by another name.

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
