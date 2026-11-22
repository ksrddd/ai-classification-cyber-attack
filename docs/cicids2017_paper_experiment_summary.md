# Seven flow classifiers on CICIDS2017

## Abstract draft

We compared seven supervised classifiers for nine-class network-flow classification using 2,497,980 cleaned CICIDS2017 records and a fixed 70/30 split ordered within each capture and class. Six models received the same randomized hyperparameter search budget. A fixed stacking ensemble served as a seventh comparator. On the original 749,401-flow test evaluation, CatBoost achieved a macro-F1 of 0.8873, detected 98.40% of attack flows, and raised 404 false alerts among 621,680 benign flows. Across five subsequent training seeds on the same test partition, LightGBM achieved the highest mean macro-F1 (0.8844 ± 0.0093), while CatBoost achieved the highest mean binary attack recall (97.82%). CatBoost's Bot recall ranged from 15.90% to 16.24% across the five seeds. These results show how the choice of metric changes the preferred classifier within this benchmark and how aggregate detection performance can obscure weak detection of an individual attack family.

## 1. Dataset and preprocessing

The unit of analysis was a labeled bidirectional flow in the eight `MachineLearningCVE` CSV files from CICIDS2017. The dataset creators collected benign and scripted attack traffic over five days in July 2017. The CSV variant used here contains 79 columns including `Label` and has no `Timestamp` column. The data audit counted 2,830,743 raw records. The cleaned corpus retained 2,497,980 records and 77 numeric predictors. [CIC dataset and capture schedule](https://www.unb.ca/cic/datasets/ids-2017.html) · [Original dataset paper](https://www.scitepress.org/papers/2018/66398/66398.pdf) · [Row-order audit](../results/split_audit/cicids2017/row_order_audit.json)

1. Read each CSV using Latin-1. Trim column-name whitespace, canonicalize packet-rate column aliases, and record the original zero-based CSV row position before filtering.
2. Remove the repeated `Fwd Header Length.1` column. Exclude direct flow identifiers, IP addresses, source port, timestamps, and the schema-only `Protocol` field if present. Retain `Destination Port` and the flow statistics. Keep source-file and row-position metadata outside the predictor matrix.
3. Normalize labels into nine families. Merge FTP-Patator and SSH-Patator into Brute Force, the four DoS subtypes into DoS, and the web brute-force, XSS, and SQL-injection labels into Web Attack. Standardize the spelling of Infiltration. Drop malformed header rows and unmapped labels.
4. Convert predictors to numeric `float32` and remove flows with non-finite or missing predictor values. Concatenate the cleaned captures and remove exact duplicates on the predictor columns plus the normalized label, keeping the first occurrence. Save the cleaned corpus as Parquet. The resulting 77-feature list is available in the run bundle. [Preprocessing implementation](../train.py#L456) · [Feature list](../results/cicids2017_temporal_v1/feature_columns.json)
5. Encode the fixed class vocabulary as integer targets. The implementation builds the label-to-integer mapping from the union of partition labels. All nine classes occur in training. Each estimator pipeline fits median imputation and standardization on its fit data, including each outer training fold during CV. The imputer also handles missing inputs at inference time. [Target encoding](../train.py#L2727) · [Pipeline](../train.py#L981)

## 2. Experimental methodology

Within each `(capture file, normalized class)` group, sort the cleaned records by their original CSV row positions. Assign the earliest `floor(0.70 × group size)` rows to training and the remainder to testing, retaining at least one row on each side for groups with two or more rows. A singleton goes to training. The split is deterministic and uses the full cleaned corpus. The configuration requires at least three test examples per class and specifies an empty calibration partition. All classifiers use their native multiclass predictions. [Split implementation](../src/data/temporal_split.py#L303) · [Split manifest](../configs/splits/cicids2017_temporal_70_30.json)

CSV position is a proxy for capture chronology. The training-time check agreed with the published schedule for the single comparable pair of merged attack labels. A separate raw-label audit agreed for all seven comparable subtype pairs and reproduced the manifest counts. The cutoff applies within each group. For example, some Wednesday training flows appear later in the file than the earliest Wednesday test flow from a different class. Each attack family occurs in a single capture file, so a whole-file holdout would remove that family from training. The benchmark measures later flows within known capture/class groups. [Published schedule](https://www.unb.ca/cic/datasets/ids-2017.html) · [Audit and group boundaries](../results/split_audit/cicids2017/row_order_audit.json)

| Class | Train | Test |
|---|---:|---:|
| BENIGN | 1,450,574 | 621,680 |
| Bot | 1,363 | 585 |
| Brute Force | 6,405 | 2,745 |
| DDoS | 89,609 | 38,405 |
| DoS | 135,611 | 58,119 |
| Heartbleed | 7 | 4 |
| Infiltration | 25 | 11 |
| PortScan | 63,485 | 27,209 |
| Web Attack | 1,500 | 643 |
| **Total** | **1,748,579** | **749,401** |

Use class weighting for model fitting and preserve the observed test distribution. The weighting scheme increases the relative contribution of minority classes across model families. Random Forest uses `balanced_subsample` with weights computed within each bootstrap sample. Logistic Regression and LightGBM use `class_weight="balanced"`. XGBoost and the MLP compute balanced per-row weights from the labels passed to each fit. CatBoost uses `auto_class_weights="Balanced"`. The stacking base learners and logistic meta-model use their respective balanced weighting mechanisms, with `class_weight="balanced"` for the stacking forest. No oversampling or undersampling was used for the full training fit. [Weighting and pipeline definitions](../train.py#L739)

### Hyperparameter selection

For each of the six tunable models, use `RandomizedSearchCV` with 20 draws from a discrete grid of 144 candidates (13.9%), five shuffled stratified folds, and mean macro-F1 as the selection criterion. Search uses approximately 200,000 training rows. The subset retains all members of classes with at most 200 training examples and samples the other classes proportionally without replacement. The chosen configuration is then fitted on all 1,748,579 training flows. A separate five-fold training-only diagnostic fits the configured baseline pipelines without applying the search winners. Its fold scores describe internal validation and are distinct from the performance of the selected configurations on the locked test. [Search grids](../train.py#L1236) · [Sampling logic](../train.py#L3377) · [Search and final refit](../train.py#L2933)

Stacking uses fixed LightGBM, XGBoost, and Random Forest base learners with 300, 200, and 200 trees, respectively. A balanced L-BFGS logistic regression (`C=1`, `max_iter=1000`) learns from their five-fold out-of-fold class probabilities, with raw-feature passthrough disabled. The shared preprocessing is fit on the outer training data before stacking's internal folds. [Stacking implementation](../train.py#L1111)

| Model | Discrete search space | Selected values, original run (seed 42) |
|---|---|---|
| Random Forest | `n_estimators` {200, 300, 400, 500}, `max_depth` {None, 20, 30, 40}, `min_samples_split` {2, 5, 10}, `min_samples_leaf` {1, 2, 4} | `n_estimators=300`, `max_depth=30`, `min_samples_split=2`, `min_samples_leaf=1` |
| XGBoost | `n_estimators` {200, 400, 600, 800}, `max_depth` {6, 8, 10}, `learning_rate` {0.03, 0.05, 0.10, 0.15}, `subsample` {0.8, 0.9, 1.0} | `n_estimators=800`, `max_depth=10`, `learning_rate=0.05`, `subsample=0.8` |
| LightGBM | `n_estimators` {400, 600, 800, 1000}, `num_leaves` {63, 127, 255}, `learning_rate` {0.03, 0.05, 0.10, 0.15}, `min_child_samples` {1, 2, 5} | `n_estimators=1000`, `num_leaves=127`, `learning_rate=0.10`, `min_child_samples=1` |
| CatBoost | `iterations` {300, 400, 500, 600}, `depth` {6, 8, 10}, `learning_rate` {0.03, 0.05, 0.10, 0.15}, `l2_leaf_reg` {1, 3, 5} | `iterations=500`, `depth=6`, `learning_rate=0.15`, `l2_leaf_reg=1` |
| MLP | `hidden_layer_sizes` {(128, 64), (256, 128, 64), (256, 128, 64, 32), (512, 256, 128)}, `alpha` {0.00001, 0.0001, 0.001}, `learning_rate_init` {0.0005, 0.001, 0.003, 0.005}, `batch_size` {256, 512, 1024} | `hidden_layer_sizes=(256, 128, 64, 32)`, `alpha=0.0001`, `learning_rate_init=0.0005`, `batch_size=256` |
| Logistic Regression | `C` {0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500}, `tol` {0.0001, 0.0005, 0.001}, `fit_intercept` {true, false} | `C=300`, `tol=0.0001`, `fit_intercept=true` |
| Stacking | Fixed comparator | Three base learners and a logistic meta-model as described above |

Fixed settings included histogram trees, `colsample_bytree=0.9`, and the `multi:softprob` objective for XGBoost. Standalone LightGBM used full row and feature fractions with bagging disabled. The MLP used ReLU, Adam, up to 500 iterations, and early stopping with a 10% internal validation fraction and patience of 20 iterations. Standalone Logistic Regression used L-BFGS with up to 2,000 iterations. The original selected values and the individual winners from each repeat are recorded as `best_params` in the per-model metrics. [Estimator configuration](../train.py#L981) · [Original run metrics](../results/cicids2017_temporal_v1/metrics.json)

### Evaluation measures

- **Classification.** Macro-F1 averages the F1 of all nine labels and is the primary multiclass outcome. Also report accuracy, support-weighted F1, macro recall (balanced accuracy here), MCC, and class-level precision, recall, F1, and support. The supplementary seven-class mean averages the existing classwise F1 values for the seven labels with at least 30 test cases. It uses predictions from the same nine-class task.
- **Attack detection and alert burden.** Collapse actual and predicted labels to attack versus BENIGN. Binary recall is the fraction of attack flows predicted as any attack. Binary FPR is benign flows predicted as attack divided by all benign flows. A wrong attack-family prediction is a multiclass error and counts as a binary detection. Report absolute false alerts and attacks missed alongside rates. Infiltration one-vs-rest FPR uses all non-Infiltration flows as the denominator.
- **Computational efficiency.** Measure CPU batch latency after one warm-up using 30 batches of 1,000 flows drawn from random test offsets. Report p50, p95, throughput as 1,000 divided by median batch time, and serialized pipeline size in MiB. Fit times are per-model final fits on the device shown and exclude tuning and validation. [Metric calculation](../train.py#L1456) · [Timing implementation](../train.py#L1652)

## 3. Original locked-test results

The tables below use `cicids2017_temporal_v1`, the original seed-42 bundle used in the project report. The constant BENIGN baseline achieves 0.8296 accuracy and 0.1008 nine-class macro-F1, with zero attack recall. [Original report](../results/cicids2017_temporal_v1/report.md) · [Run metrics](../results/cicids2017_temporal_v1/metrics.json)

| Model | Accuracy | Weighted F1 | Macro-F1 (9) | Macro-F1 (7) | Macro recall | MCC |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost | **0.9953** | **0.9952** | **0.8873** | 0.8613 | **0.8970** | **0.9844** |
| LightGBM | 0.9903 | 0.9898 | 0.8774 | **0.8627** | 0.8576 | 0.9676 |
| XGBoost | 0.9906 | 0.9902 | 0.8773 | 0.8542 | 0.8889 | 0.9687 |
| Random Forest | 0.9820 | 0.9832 | 0.8404 | 0.8378 | 0.8165 | 0.9397 |
| Stacking | 0.9581 | 0.9712 | 0.6822 | 0.7092 | 0.8852 | 0.8757 |
| Logistic Regression | 0.8428 | 0.9030 | 0.5574 | 0.6348 | 0.8338 | 0.6651 |
| MLP | 0.9331 | 0.9443 | 0.5369 | 0.6767 | 0.7112 | 0.7895 |

| Model | Attack recall (%) | Binary FPR (%) | False alerts | Attacks missed | Final fit (s) | CPU p50 / p95 (ms per 1,000) | Pipeline (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | **98.40** | 0.0650 | 404 | **2,049** | 44.6 (GPU) | 7.58 / 8.39 | 2.507 |
| LightGBM | 95.13 | **0.0219** | **136** | 6,220 | 549.6 (CPU) | 111.40 / 144.02 | 54.891 |
| XGBoost | 95.71 | 0.0380 | 236 | 5,483 | 154.6 (GPU) | 43.42 / 54.10 | 15.783 |
| Random Forest | 92.77 | 0.5305 | 3,298 | 9,232 | 314.6 (CPU) | 85.94 / 104.12 | 124.502 |
| Stacking | 96.61 | 4.0724 | 25,317 | 4,329 | 2,754.7 (mixed) | 119.79 / 137.95 | 109.283 |
| Logistic Regression | 97.46 | 16.9312 | 105,258 | 3,244 | 653.7 (CPU) | **4.30 / 5.15** | 0.014 |
| MLP | 84.59 | 4.7206 | 29,347 | 19,677 | 818.7 (CPU) | 10.05 / 12.50 | 0.747 |

CatBoost led the original run on nine-class macro-F1 and binary attack recall. Its 404 false alerts correspond to about 6.5 per 10,000 benign flows, and its median batch throughput was approximately 132,000 flows/s under the CPU measurement. LightGBM raised 268 fewer false alerts but missed 4,171 more attack flows. The stored project policy selected CatBoost for each of its three rankings. Overall maximizes macro-F1. Security maximizes macro recall subject to binary FPR ≤1% and positive recall in every class. Deployment minimizes CPU p95 among models within 0.02 macro-F1 of the best. The separately stored promotion rule selects by macro-F1 subject to Infiltration one-vs-rest FPR ≤2%. These are retrospective rankings of the evaluated models. [Ranking rules](../configs/ranking_policy.json) · [Published selection](../results/champion.json)

### CatBoost class-level results

| Class | Test support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| BENIGN | 621,680 | 0.9967 | 0.9994 | 0.9980 |
| Bot | 585 | 0.2875 | 0.1607 | 0.2061 |
| Brute Force | 2,745 | 0.9982 | 0.9985 | 0.9984 |
| DDoS | 38,405 | 0.9998 | 0.9990 | 0.9994 |
| DoS | 58,119 | 0.9975 | 0.9571 | 0.9769 |
| Heartbleed | 4 | 1.0000 | 1.0000 | 1.0000 |
| Infiltration | 11 | 0.9167 | 1.0000 | 0.9565 |
| PortScan | 27,209 | 0.9670 | 0.9976 | 0.9821 |
| Web Attack | 643 | 0.7913 | 0.9611 | 0.8680 |

CatBoost got 94 of 585 Bot flows right and labeled the other 491 BENIGN. All seven models had Bot recall between 0.1504 and 0.1607 in this run. CatBoost correctly classified 4 of 4 Heartbleed and 11 of 11 Infiltration test flows, with one Infiltration false positive. One additional miss would change observed recall by 25.0 percentage points for Heartbleed and 9.1 points for Infiltration. [CatBoost class report](../results/cicids2017_temporal_v1/catboost_per_class.csv) · [CatBoost confusion matrix](../results/cicids2017_temporal_v1/catboost_confusion_matrix.png) · [All-model class recall](../results/cicids2017_temporal_v1/report.md#per-class-recall-detection-rate)

## 4. Sensitivity to training seed

Five separate bundles used seeds 41–45 with the same split manifest, recorded data fingerprint, predictor order, class supports, and search budget. The seed controls model randomness, tuning-subset sampling, candidate draws, and outer CV shuffling. Each tuned model underwent a new search. Thus the variation includes both model-fitting and model-selection variability. The seed-42 repeat is a separate bundle from the original report run. For example, its CatBoost macro-F1 was 0.8904 with the same selected hyperparameters as the original (0.8873). The bundle metadata leaves the cause of this difference unresolved. [Seed 41](../results/cicids2017_seed41/metrics.json) · [Seed 42](../results/cicids2017_seed42/metrics.json) · [Seed 43](../results/cicids2017_seed43/metrics.json) · [Seed 44](../results/cicids2017_seed44/metrics.json) · [Seed 45](../results/cicids2017_seed45/metrics.json)

| Model | Seed 41 | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Macro-F1 (9), mean ± SD | Macro-F1 (7), mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | **0.8961** | 0.8774 | **0.8788** | **0.8930** | **0.8770** | **0.8844 ± 0.0093** | **0.8637 ± 0.0018** |
| CatBoost | 0.8767 | **0.8904** | 0.8670 | 0.8907 | 0.8404 | 0.8731 ± 0.0208 | 0.8516 ± 0.0162 |
| XGBoost | 0.8746 | 0.8773 | 0.8530 | 0.8817 | 0.8668 | 0.8707 ± 0.0112 | 0.8510 ± 0.0023 |
| Random Forest | 0.8395 | 0.8404 | 0.8394 | 0.8392 | 0.8407 | 0.8398 ± 0.0007 | 0.8371 ± 0.0009 |
| Stacking | 0.7239 | 0.6811 | 0.7054 | 0.6852 | 0.6700 | 0.6931 ± 0.0215 | 0.7302 ± 0.0340 |
| Logistic Regression | 0.5666 | 0.5574 | 0.6065 | 0.5574 | 0.5628 | 0.5701 ± 0.0207 | 0.6362 ± 0.0034 |
| MLP | 0.5322 | 0.5369 | 0.6451 | 0.5295 | 0.5297 | 0.5547 ± 0.0506 | 0.6805 ± 0.0147 |

| Model | Binary attack recall (%), mean ± SD | Binary FPR (%), mean ± SD |
|---|---:|---:|
| LightGBM | 95.1609 ± 0.1502 | **0.0226 ± 0.0010** |
| CatBoost | **97.8176 ± 0.9645** | 0.0722 ± 0.0210 |
| XGBoost | 95.4679 ± 0.3405 | 0.0403 ± 0.0032 |
| Random Forest | 92.6159 ± 0.2810 | 0.5484 ± 0.0451 |
| Stacking | 95.3311 ± 2.4307 | 6.4652 ± 6.9439 |
| Logistic Regression | 97.3257 ± 0.3555 | 17.8975 ± 2.5960 |
| MLP | 87.7398 ± 2.0928 | 6.5230 ± 1.9312 |

Means and sample standard deviations use the five unrounded scores per model (`n−1` denominator). They describe training sensitivity conditional on one test set. LightGBM led nine-class macro-F1 in four of five runs and had the lowest mean binary FPR. CatBoost led binary recall in four of five and had the highest mean binary recall. Across all 35 model-by-seed results, exact Bot-family recall ranged from 15.04% to 16.24%.

The original bundle skipped the label-shuffle check. The seed bundles recorded a training-only negative control in which labels were shuffled on a capped training subset, then a baseline pipeline was fitted and scored using an internal stratified 75/25 split. Macro-F1 ranged from 0.0519 to 0.1168 across the 35 checks. This control checks whether learnable signal persists after breaking the feature-label association. Shared capture conditions and related flows can still make the chronological test easier than evaluation on an independent network. [Negative-control implementation](../train.py#L1758)

## 5. Explainability and interpretation

The report's stratified TreeSHAP analysis used a separate CatBoost refit with the original selected hyperparameters. The refit recorded macro-F1 0.8858 and binary FPR 0.0626%. It explained 1,415 labeled test flows, sampled without replacement with up to 200 per class, including all four Heartbleed and all 11 Infiltration flows. The leading mean absolute attributions were Destination Port (2.751), initial forward and backward TCP window bytes (1.512 and 1.455), minimum forward segment size (0.766), and Flow Bytes/s (0.705). These rankings describe feature reliance for that model under the stratified sample. Destination Port and related transport features may reflect services or conditions specific to the captures. [SHAP run metrics](../results/cicids2017_temporal_v1_shap/metrics.json) · [Attributions and sample counts](../results/cicids2017_temporal_v1_shap/shap_per200/catboost/top_features.json) · [Global attribution figure](../output/cicids2017-report/latex/images/fig_shap_main_bar.png) · [TreeSHAP paper](https://www.nature.com/articles/s42256-019-0138-9)

## 6. Limitations to carry into the manuscript

- **Same-capture evaluation.** Different class cutoffs can overlap in capture time. The row-order audit found 459,937 training rows (26.3% of training) after the first test row in their respective files. The benchmark addresses classification within one laboratory corpus, with shared hosts, services, and capture conditions. Network-level, source-held-out, and global time-forward generalization require their own evidence. [Capture overlap audit](../results/split_audit/cicids2017/row_order_audit.json)
- **Subtype coverage.** Family aggregation hides uneven subtype coverage. All 2,745 test Brute Force flows are SSH-Patator. The test Web Attack family contains 622 XSS and 21 SQL-injection flows, and all 1,470 web brute-force flows occur in training. Family-level scores apply to the observed test mixture. [Subtype audit](../results/split_audit/cicids2017/subtype_composition.csv)
- **Rare labels and dependence.** Heartbleed and Infiltration account for only 15 test flows in total. Nearby flows may be correlated, and exact deduplication of predictor-plus-label rows leaves possible near duplicates and identical predictors with discordant labels. The five seeds reuse test rows, so their SDs describe training variability and cannot support confidence intervals for population performance or claims of statistical superiority.
- **Benchmark and deployment assumptions.** Published work documents flow-construction, feature-extraction, and labeling issues in the original CICIDS2017 release. This study uses the original flow extraction and labels, with labels grouped into attack families. False alerts and CPU batch timings describe this test distribution and measurement setup. [Engelen, Rimmer, and Joosen, 2021](https://intrusion-detection.distrinet-research.be/WTMC2021/)

## 7. Reproducibility and paper figures

The original and seed bundles record Windows 11, Python 3.13.5, six physical and 12 logical CPU cores, and 31.23 GiB RAM. XGBoost and CatBoost used GPU training. Stacking used GPU for its XGBoost learner and CPU for the other components. Its latency was measured with XGBoost switched to CPU, consistent with the CPU prediction benchmark for all models. The saved run metrics do not identify the exact GPU model, driver, or a complete package-version lockfile. Include those details in the final manuscript if the original machine records are available. [Hardware metadata](../results/cicids2017_temporal_v1/metrics.json) · [Dependencies](../requirements.txt)

With the eight original CSVs under `data/raw/`, the following PowerShell commands reproduce the split and five-seed protocol under new run names. Reruns may differ numerically with GPU execution and changes in the software environment.

```powershell
python main.py --stage preprocess --refresh-cache
python main.py --stage audit --split-manifest configs/splits/cicids2017_temporal_70_30.json --verify-data
foreach ($seed in 41..45) {
    python main.py --stage train --model all --preset 32gb --accelerator gpu `
        --split-manifest configs/splits/cicids2017_temporal_70_30.json `
        --seed $seed --run-name "paper_cicids2017_seed$seed"
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
```

The original report's seven confusion-matrix figures are in the `cicids2017_temporal_v1` bundle. A results figure can pair the CatBoost matrix with five-seed macro-F1 points for all seven models and display SD as a measure of seed variation. Use the stratified SHAP figure with a caption identifying the CatBoost refit. [Original bundle manifest](../results/cicids2017_temporal_v1/bundle_manifest.json) · [Original artifact verification](report_updates/cicids2017_main_run/artifact_verification.json) · [Model references](references_7_models.md)

### Separate experiments

The archived CICIDS2017 ↔ CSE-CIC-IDS2018 transfer study used harmonized features, seven shared labels, two split modes, and approximately 300,000 sampled flows per dataset. Its within-corpus and transfer scores answer a different question from this nine-class benchmark. Cite each protocol with its own results if the manuscript covers those experiments. [Cross-dataset study](experiments/crossdataset/round6_split_70_30/report/paper_summary_pack.md)
