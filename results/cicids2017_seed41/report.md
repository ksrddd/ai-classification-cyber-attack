# CICIDS2017 -- training run `cicids2017_seed41`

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

- Random state: 41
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
| lightgbm | 0.9901 | 0.8848 | 0.9471 | 0.8848 | 0.8961 | 0.8664 | 0.9897 | 0.9901 | 0.9901 | 0.9670 |
| catboost | 0.9930 | 0.8929 | 0.8714 | 0.8929 | 0.8767 | 0.8587 | 0.9927 | 0.9928 | 0.9930 | 0.9766 |
| xgboost | 0.9905 | 0.8895 | 0.8808 | 0.8895 | 0.8746 | 0.8506 | 0.9902 | 0.9905 | 0.9905 | 0.9685 |
| random_forest | 0.9812 | 0.8161 | 0.8839 | 0.8161 | 0.8395 | 0.8366 | 0.9827 | 0.9854 | 0.9812 | 0.9371 |
| stacking | 0.9817 | 0.8849 | 0.7032 | 0.8849 | 0.7239 | 0.7754 | 0.9847 | 0.9887 | 0.9817 | 0.9399 |
| logistic_regression | 0.8616 | 0.8359 | 0.5320 | 0.8359 | 0.5666 | 0.6331 | 0.9137 | 0.9778 | 0.8616 | 0.6874 |
| mlp | 0.9292 | 0.8455 | 0.5103 | 0.8455 | 0.5322 | 0.6762 | 0.9433 | 0.9632 | 0.9292 | 0.7852 |

> `f1_macro (reportable)` averages only the 7 classes with at least 30 test rows, excluding Heartbleed, Infiltration. Both numbers are shown because plain macro-F1 gives a class with a handful of test rows the same weight as one with hundreds of thousands; neither number alone tells the whole story.

### Trust checks

| model | CV f1_macro (mean +/- std) | majority baseline acc | shuffled-labels f1_macro |
|---|---|---:|---:|
| random_forest | 0.9102 +/- 0.0315 | 0.8296 | 0.1158 |
| xgboost | 0.9628 +/- 0.0336 | 0.8296 | 0.1103 |
| lightgbm | 0.9726 +/- 0.0217 | 0.8296 | 0.1138 |
| catboost | 0.9155 +/- 0.0283 | 0.8296 | 0.0939 |
| mlp | 0.5458 +/- 0.0142 | 0.8296 | 0.0889 |
| logistic_regression | 0.4928 +/- 0.0128 | 0.8296 | 0.0712 |
| stacking | 0.7602 +/- 0.0055 | 0.8296 | 0.0562 |

## Dimension 2 -- Attack Detection Ability

Attack-vs-BENIGN view. A false positive is a benign flow raised as an alert; a false negative is an attack that reached the network unnoticed.

| model | binary recall (DR) | binary precision | binary F1 | FPR | FNR | false alerts | attacks missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| catboost | 0.9683 | 0.9972 | 0.9825 | 0.00056 | 0.03169 | 350 | 4,047 |
| logistic_regression | 0.9669 | 0.5763 | 0.7222 | 0.14605 | 0.03309 | 90,797 | 4,226 |
| stacking | 0.9602 | 0.9525 | 0.9563 | 0.00983 | 0.03983 | 6,110 | 5,087 |
| xgboost | 0.9574 | 0.9979 | 0.9772 | 0.00042 | 0.04257 | 258 | 5,437 |
| lightgbm | 0.9521 | 0.9989 | 0.9749 | 0.00022 | 0.04792 | 136 | 6,121 |
| random_forest | 0.9275 | 0.9691 | 0.9479 | 0.00607 | 0.07246 | 3,772 | 9,255 |
| mlp | 0.8769 | 0.7651 | 0.8172 | 0.05532 | 0.12310 | 34,390 | 15,722 |

### Per-class recall (detection rate)

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.9939 | 0.1504 | 0.9760 | 0.9983 | 0.8355 | 0.7500 | 0.7273 | 0.9975 | 0.9160 |
| xgboost | 0.9996 | 0.1607 | 0.9985 | 0.9991 | 0.8933 | 1.0000 | 1.0000 | 0.9975 | 0.9565 |
| lightgbm | 0.9998 | 0.1521 | 0.9898 | 0.9991 | 0.8875 | 1.0000 | 1.0000 | 0.9954 | 0.9393 |
| catboost | 0.9994 | 0.1590 | 0.9989 | 0.9990 | 0.9261 | 1.0000 | 1.0000 | 0.9975 | 0.9565 |
| mlp | 0.9447 | 0.1607 | 0.9577 | 0.9980 | 0.6933 | 1.0000 | 0.9091 | 0.9946 | 0.9518 |
| logistic_regression | 0.8539 | 0.1573 | 0.9617 | 0.9978 | 0.7928 | 1.0000 | 0.8182 | 0.9946 | 0.9471 |
| stacking | 0.9902 | 0.1607 | 0.9880 | 0.9979 | 0.8814 | 1.0000 | 1.0000 | 0.9975 | 0.9487 |

### Per-class false-negative rate

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.0061 | 0.8496 | 0.0240 | 0.0017 | 0.1645 | 0.2500 | 0.2727 | 0.0025 | 0.0840 |
| xgboost | 0.0004 | 0.8393 | 0.0015 | 0.0009 | 0.1067 | 0.0000 | 0.0000 | 0.0025 | 0.0435 |
| lightgbm | 0.0002 | 0.8479 | 0.0102 | 0.0009 | 0.1125 | 0.0000 | 0.0000 | 0.0046 | 0.0607 |
| catboost | 0.0006 | 0.8410 | 0.0011 | 0.0010 | 0.0739 | 0.0000 | 0.0000 | 0.0025 | 0.0435 |
| mlp | 0.0553 | 0.8393 | 0.0423 | 0.0020 | 0.3067 | 0.0000 | 0.0909 | 0.0054 | 0.0482 |
| logistic_regression | 0.1461 | 0.8427 | 0.0383 | 0.0022 | 0.2072 | 0.0000 | 0.1818 | 0.0054 | 0.0529 |
| stacking | 0.0098 | 0.8393 | 0.0120 | 0.0021 | 0.1186 | 0.0000 | 0.0000 | 0.0025 | 0.0513 |

### Per-class false-positive rate

| model | BENIGN | Bot | Brute Force | DDoS | DoS | Heartbleed | Infiltration | PortScan | Web Attack |
|---|---|---|---|---|---|---|---|---|---|
| random_forest | 0.07246 | 0.00486 | 0.00000 | 0.00001 | 0.00018 | 0.00000 | 0.00000 | 0.00146 | 0.00001 |
| xgboost | 0.04257 | 0.00016 | 0.00000 | 0.00002 | 0.00017 | 0.00000 | 0.00000 | 0.00155 | 0.00036 |
| lightgbm | 0.04792 | 0.00005 | 0.00000 | 0.00001 | 0.00013 | 0.00000 | 0.00000 | 0.00147 | 0.00011 |
| catboost | 0.03169 | 0.00027 | 0.00001 | 0.00001 | 0.00017 | 0.00000 | 0.00000 | 0.00100 | 0.00023 |
| mlp | 0.12310 | 0.02782 | 0.00145 | 0.00295 | 0.00150 | 0.00023 | 0.00210 | 0.01061 | 0.00388 |
| logistic_regression | 0.03309 | 0.08522 | 0.00324 | 0.00213 | 0.00245 | 0.00001 | 0.01646 | 0.00989 | 0.01409 |
| stacking | 0.03983 | 0.00634 | 0.00000 | 0.00000 | 0.00032 | 0.00000 | 0.00031 | 0.00319 | 0.00148 |

Confusion matrices: `<model>_confusion_matrix.png`; full per-class precision/recall/F1: `<model>_per_class.csv`.

## Dimension 3 -- Operational Impact

What the error rates cost an analyst on this test set (749,401 flows, of which 621,680 are BENIGN).

| model | false alerts | alerts per 10k benign flows | attacks missed | worst-detected class | its recall |
|---|---:|---:|---:|---|---:|
| catboost | 350 | 5.6 | 4,047 | Bot | 0.1590 |
| logistic_regression | 90,797 | 1,460.5 | 4,226 | Bot | 0.1573 |
| stacking | 6,110 | 98.3 | 5,087 | Bot | 0.1607 |
| xgboost | 258 | 4.2 | 5,437 | Bot | 0.1607 |
| lightgbm | 136 | 2.2 | 6,121 | Bot | 0.1521 |
| random_forest | 3,772 | 60.7 | 9,255 | Bot | 0.1504 |
| mlp | 34,390 | 553.2 | 15,722 | Bot | 0.1607 |

## Dimension 4 -- Computational Efficiency

Inference is measured on CPU for **every** model in batches of 1,000 flows, 30 repeats from random offsets, after one discarded warm-up batch. p95 matters as much as the median: an IDS that is usually fast and occasionally slow still drops flows.

> stacking, xgboost trained on GPU and were moved to CPU for timing. Otherwise this table would rank hardware rather than models -- and the Deployment ranking is decided on p95 latency.

| model | trained on | fit time | p50 latency | p95 latency | throughput | model size |
|---|---|---:|---:|---:|---:|---:|
| logistic_regression | cpu | 536.9s | 2.64 ms | 3.27 ms | 378,558 flows/s | 0.0 MB |
| mlp | cpu | 538.9s | 3.69 ms | 4.40 ms | 271,242 flows/s | 0.7 MB |
| catboost | gpu | 44.5s | 5.80 ms | 6.20 ms | 172,435 flows/s | 3.0 MB |
| xgboost | gpu | 69.1s | 17.63 ms | 23.39 ms | 56,708 flows/s | 5.5 MB |
| lightgbm | cpu | 470.2s | 102.42 ms | 128.72 ms | 9,764 flows/s | 34.9 MB |
| random_forest | cpu | 406.9s | 116.73 ms | 129.14 ms | 8,567 flows/s | 207.0 MB |
| stacking | gpu | 1,803.2s | 115.30 ms | 137.74 ms | 8,673 flows/s | 110.7 MB |

## Infiltration false-negative metrics

| model | threshold | precision | recall | F2 | FPR | FN | FN to BENIGN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xgboost | native | 0.8462 | 1.0000 | 0.9649 | 0.0000 | 0 | 0 | 2 |
| lightgbm | native | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 0 |
| catboost | native | 0.7857 | 1.0000 | 0.9483 | 0.0000 | 0 | 0 | 3 |
| stacking | native | 0.0458 | 1.0000 | 0.1937 | 0.0003 | 0 | 0 | 229 |
| mlp | native | 0.0063 | 0.9091 | 0.0307 | 0.0021 | 1 | 0 | 1573 |
| logistic_regression | native | 0.0007 | 0.8182 | 0.0036 | 0.0165 | 2 | 1 | 12334 |
| random_forest | native | 1.0000 | 0.7273 | 0.7692 | 0.0000 | 3 | 3 | 0 |

## Verdict on accuracy

- `random_forest` test accuracy 0.9812 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1516. macro_f1 = 0.8395 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9102 +/- 0.0315 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1158 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `xgboost` reports test accuracy 0.9905 (>= 0.99). For CICIDS-style flow features this can be plausible because the dataset is highly separable for tree ensembles. Trust checks:
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1610. macro_f1 = 0.8746 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9628 +/- 0.0336 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1103 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `lightgbm` reports test accuracy 0.9901 (>= 0.99). For CICIDS-style flow features this can be plausible because the dataset is highly separable for tree ensembles. Trust checks:
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1606. macro_f1 = 0.8961 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9726 +/- 0.0217 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.1138 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `catboost` reports test accuracy 0.9930 (>= 0.99). For CICIDS-style flow features this can be plausible because the dataset is highly separable for tree ensembles. Trust checks:
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1634. macro_f1 = 0.8767 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.9155 +/- 0.0283 (std is acceptable; result is reasonably stable).
-   - shuffled-labels f1_macro = 0.0939 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `mlp` test accuracy 0.9292 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.0996. macro_f1 = 0.5322 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.5458 +/- 0.0142 (small std confirms result is not a single-lucky-split fluke).
-   - shuffled-labels f1_macro = 0.0889 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `logistic_regression` test accuracy 0.8616 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.0320. macro_f1 = 0.5666 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.4928 +/- 0.0128 (small std confirms result is not a single-lucky-split fluke).
-   - shuffled-labels f1_macro = 0.0712 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

- `stacking` test accuracy 0.9817 -- in the expected range.
-   - majority-class baseline accuracy = 0.8296. Model lift = +0.1521. macro_f1 = 0.7239 is the load-bearing number on this imbalanced dataset.
-   - 5-fold CV f1_macro = 0.7602 +/- 0.0055 (small std confirms result is not a single-lucky-split fluke).
-   - shuffled-labels f1_macro = 0.0562 (chance level = 0.1111). Collapse to ~chance confirms the pipeline is NOT leaking labels through preprocessing.

## Model rankings -- three axes

No single ranking is authoritative. A model that detects the most attacks may raise too many alerts to be usable, and the fastest model is rarely the most accurate, so all three are published side by side with the rule that produced each.

| ranking | winner | decided by | rule |
|---|---|---:|---|
| **Overall Best** | `lightgbm` | f1_macro = 0.8961 | highest f1_macro, ties broken by f1_weighted |
| **Security-focused Best** | `catboost` | recall_macro = 0.8929 | highest recall_macro among models with binary_fpr <= 0.01 and no class at zero recall |
| **Deployment Best** | `catboost` | predict_latency_p95_ms = 6.2045 | lowest predict_latency_p95_ms among models within 0.02 f1_macro of the best, ties broken by model_size_mb |

> Security-focused Best excluded mlp: binary_fpr=0.0553178 fails <= 0.01
> Security-focused Best excluded logistic_regression: binary_fpr=0.146051 fails <= 0.01
> Deployment Best excluded random_forest: f1_macro=0.839483 fails >= 0.876063
> Deployment Best excluded xgboost: f1_macro=0.874563 fails >= 0.876063
> Deployment Best excluded mlp: f1_macro=0.532219 fails >= 0.876063
> Deployment Best excluded logistic_regression: f1_macro=0.566615 fails >= 0.876063
> Deployment Best excluded stacking: f1_macro=0.723904 fails >= 0.876063

## Consequences

**1. A false negative is more damaging than a false positive.**
Across this test set the models miss between 4,047 and 15,722 attack flows. Every missed flow is an intrusion that reached the network with no alert raised, whereas every false positive costs an analyst a few minutes. That asymmetry is why the Security-focused ranking maximises recall rather than accuracy.

**2. False positives cause alert fatigue.**
`lightgbm` has a binary FPR of 0.00022. That sounds negligible, but against 621,680 benign test flows it is **136 false alerts**. An analyst who cannot triage that volume starts ignoring the queue, at which point the true positives are missed too -- so an unbounded FPR destroys detection indirectly. The Security ranking therefore caps binary FPR at 1.0% rather than leaving it free.

**3. Class imbalance makes accuracy misleading.**
`lightgbm` reports accuracy 0.9901 against a majority-class baseline of 0.8296 -- a lift of only +0.1606. Its weakest attack class is **Bot**, at recall 0.1521: 496 of 585 test flows missed. Accuracy hides this completely because the class is a rounding error in the total, which is exactly why macro-F1 and per-class recall decide this comparison.

**4. Inference speed is a deployment constraint, not a detail.**
p95 latency spans 3.27 ms (`logistic_regression`) to 137.74 ms (`stacking`) per 1,000-flow batch -- a 42.1x spread, or 378,558 versus 8,673 flows/s. Artifact size ranges 0.0 MB to 207.0 MB. A sensor that cannot keep pace with the link drops flows, and a dropped flow is a false negative by another name.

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
