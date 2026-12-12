# Evaluation of Seven Network-Flow Classifiers

We report two experiments. Study A compares seven classifiers on the full nine-class CICIDS2017 corpus. Study B measures zero-shot transfer between CICIDS2017 and CSE-CIC-IDS2018 on 300,000 flows per corpus and seven shared labels. The studies differ in class vocabulary, data selection, tuning, and weighting, so each result is interpreted under its own protocol.

## Methodology

### Study A — CICIDS2017 nine-class benchmark

#### Dataset and preprocessing

The unit of analysis was a labeled bidirectional flow in the eight `MachineLearningCVE` CSV files from CICIDS2017. The dataset creators collected benign and scripted attack traffic over five days in July 2017. The CSV variant used here contains 79 columns including `Label` and has no `Timestamp` column. The data audit counted 2,830,743 raw records. The cleaned corpus retained 2,497,980 records and 77 numeric predictors.

1. Read each CSV using Latin-1. Trim column-name whitespace, canonicalize packet-rate column aliases, and record the original zero-based CSV row position before filtering.
2. Remove the repeated `Fwd Header Length.1` column. Exclude direct flow identifiers, IP addresses, source port, timestamps, and the schema-only `Protocol` field if present. Retain `Destination Port` and the flow statistics. Keep source-file and row-position metadata outside the predictor matrix.
3. Normalize labels into nine families. Merge FTP-Patator and SSH-Patator into Brute Force, the four DoS subtypes into DoS, and the web brute-force, XSS, and SQL-injection labels into Web Attack. Standardize the spelling of Infiltration. Drop malformed header rows and unmapped labels.
4. Convert predictors to numeric `float32` and remove flows with non-finite or missing predictor values. Concatenate the cleaned captures and remove exact duplicates on the predictor columns plus the normalized label, keeping the first occurrence. Save the cleaned corpus as Parquet.
5. Encode the fixed class vocabulary as integer targets. The implementation builds the label-to-integer mapping from the union of partition labels. All nine classes occur in training. Each estimator pipeline fits median imputation and standardization on its fit data, including each outer training fold during CV. The imputer also handles missing inputs at inference time.

#### Capture-order split and class supports

Within each `(capture file, normalized class)` group, sort the cleaned records by their original CSV row positions. Assign the earliest `floor(0.70 × group size)` rows to training and the remainder to testing, retaining at least one row on each side for groups with two or more rows. A singleton goes to training. The split is deterministic and uses the full cleaned corpus. The configuration requires at least three test examples per class and specifies an empty calibration partition. All classifiers use their native multiclass predictions.

CSV position is a proxy for capture chronology. The training-time check agreed with the published schedule for the single comparable pair of merged attack labels. A separate raw-label audit agreed for all seven comparable subtype pairs and reproduced the manifest counts. The cutoff applies within each group. For example, some Wednesday training flows appear later in the file than the earliest Wednesday test flow from a different class. Each attack family occurs in a single capture file, so a whole-file holdout would remove that family from training. The benchmark measures later flows within known capture/class groups.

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

Use class weighting for model fitting and preserve the observed test distribution. The weighting scheme increases the relative contribution of minority classes across model families. Random Forest uses `balanced_subsample` with weights computed within each bootstrap sample. Logistic Regression and LightGBM use `class_weight="balanced"`. XGBoost and the MLP compute balanced per-row weights from the labels passed to each fit. CatBoost uses `auto_class_weights="Balanced"`. The stacking base learners and logistic meta-model use their respective balanced weighting mechanisms, with `class_weight="balanced"` for the stacking forest. No oversampling or undersampling was used for the full training fit.

#### Hyperparameter selection

For each of the six tunable models, use `RandomizedSearchCV` with 20 draws from a discrete grid of 144 candidates (13.9%), five shuffled stratified folds, and mean macro-F1 as the selection criterion. Search uses approximately 200,000 training rows. The subset retains all members of classes with at most 200 training examples and samples the other classes proportionally without replacement. The chosen configuration is then fitted on all 1,748,579 training flows. A separate five-fold training-only diagnostic fits the configured baseline pipelines without applying the search winners. Its fold scores describe internal validation and are distinct from the performance of the selected configurations on the locked test.

Stacking uses fixed LightGBM (300 trees, 63 leaves, learning rate 0.05, feature and bagging fractions of 0.9, and bagging frequency 5), XGBoost (200 trees, depth 8, learning rate 0.1, row and feature fractions of 0.9, histogram trees, and multiclass probabilistic output), and Random Forest (200 trees, default depth and split settings) base learners. A balanced L-BFGS logistic regression (`C=1`, `max_iter=1000`) learns from their five-fold out-of-fold class probabilities, with raw-feature passthrough disabled. The shared preprocessing is fit on the outer training data before stacking's internal folds.

| Model | Discrete search space | Selected values, original run (seed 42) |
|---|---|---|
| Random Forest | `n_estimators` {200, 300, 400, 500}, `max_depth` {None, 20, 30, 40}, `min_samples_split` {2, 5, 10}, `min_samples_leaf` {1, 2, 4} | `n_estimators=300`, `max_depth=30`, `min_samples_split=2`, `min_samples_leaf=1` |
| XGBoost | `n_estimators` {200, 400, 600, 800}, `max_depth` {6, 8, 10}, `learning_rate` {0.03, 0.05, 0.10, 0.15}, `subsample` {0.8, 0.9, 1.0} | `n_estimators=800`, `max_depth=10`, `learning_rate=0.05`, `subsample=0.8` |
| LightGBM | `n_estimators` {400, 600, 800, 1000}, `num_leaves` {63, 127, 255}, `learning_rate` {0.03, 0.05, 0.10, 0.15}, `min_child_samples` {1, 2, 5} | `n_estimators=1000`, `num_leaves=127`, `learning_rate=0.10`, `min_child_samples=1` |
| CatBoost | `iterations` {300, 400, 500, 600}, `depth` {6, 8, 10}, `learning_rate` {0.03, 0.05, 0.10, 0.15}, `l2_leaf_reg` {1, 3, 5} | `iterations=500`, `depth=6`, `learning_rate=0.15`, `l2_leaf_reg=1` |
| MLP | `hidden_layer_sizes` {(128, 64), (256, 128, 64), (256, 128, 64, 32), (512, 256, 128)}, `alpha` {0.00001, 0.0001, 0.001}, `learning_rate_init` {0.0005, 0.001, 0.003, 0.005}, `batch_size` {256, 512, 1024} | `hidden_layer_sizes=(256, 128, 64, 32)`, `alpha=0.0001`, `learning_rate_init=0.0005`, `batch_size=256` |
| Logistic Regression | `C` {0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500}, `tol` {0.0001, 0.0005, 0.001}, `fit_intercept` {true, false} | `C=300`, `tol=0.0001`, `fit_intercept=true` |
| Stacking | Fixed comparator | Three base learners and a logistic meta-model as described above |

Fixed settings included histogram trees, `colsample_bytree=0.9`, and the `multi:softprob` objective for XGBoost. Standalone LightGBM used full row and feature fractions with bagging disabled. The MLP used ReLU, Adam, up to 500 iterations, and early stopping with a 10% internal validation fraction and patience of 20 iterations. Standalone Logistic Regression used L-BFGS with up to 2,000 iterations. The original selected values and the individual winners from each repeat are recorded as `best_params` in the per-model metrics.

#### Hyperparameters selected in the five repeat runs

Each column lists the selected values in the order shown at left. The original seed-42 run is documented separately above. Stacking used the same fixed configuration in every repeat.

| Model | Parameter order | Seed 41 | Seed 42 repeat | Seed 43 | Seed 44 | Seed 45 |
|---|---|---|---|---|---|---|
| Logistic Regression | `C`, `tol`, `fit_intercept` | `100 / 0.0001 / true` | `300 / 0.0001 / true` | `2 / 0.0001 / true` | `300 / 0.0001 / true` | `10 / 0.0001 / true` |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf` | `500 / 30 / 2 / 1` | `300 / 30 / 2 / 1` | `400 / None / 2 / 1` | `500 / None / 2 / 1` | `500 / None / 2 / 1` |
| XGBoost | `n_estimators`, `max_depth`, `learning_rate`, `subsample` | `400 / 6 / 0.1 / 0.8` | `800 / 10 / 0.05 / 0.8` | `800 / 8 / 0.1 / 0.8` | `400 / 8 / 0.05 / 0.9` | `800 / 6 / 0.1 / 0.8` |
| LightGBM | `n_estimators`, `num_leaves`, `learning_rate`, `min_child_samples` | `1000 / 63 / 0.05 / 1` | `1000 / 127 / 0.1 / 1` | `800 / 63 / 0.05 / 2` | `400 / 63 / 0.05 / 2` | `400 / 63 / 0.1 / 5` |
| CatBoost | `iterations`, `depth`, `learning_rate`, `l2_leaf_reg` | `600 / 6 / 0.15 / 1` | `500 / 6 / 0.15 / 1` | `500 / 8 / 0.15 / 5` | `600 / 6 / 0.15 / 5` | `300 / 6 / 0.15 / 1` |
| MLP | `hidden_layer_sizes`, `alpha`, `learning_rate_init`, `batch_size` | `(256, 128, 64) / 0.0001 / 0.001 / 1024` | `(256, 128, 64, 32) / 0.0001 / 0.0005 / 256` | `(128, 64) / 0.001 / 0.001 / 512` | `(256, 128, 64) / 0.0001 / 0.0005 / 256` | `(256, 128, 64) / 0.00001 / 0.0005 / 256` |

#### Evaluation measures

- **Classification.** Macro-F1 averages the F1 of all nine labels and is the primary multiclass outcome. Also report accuracy, support-weighted F1, macro recall (balanced accuracy here), MCC, and class-level precision, recall, F1, and support. The supplementary seven-class mean averages the existing classwise F1 values for the seven labels with at least 30 test cases. It uses predictions from the same nine-class task.
- **Attack detection and alert burden.** Collapse actual and predicted labels to attack versus BENIGN. Binary recall is the fraction of attack flows predicted as any attack. Binary FPR is benign flows predicted as attack divided by all benign flows. A wrong attack-family prediction is a multiclass error and counts as a binary detection. Report absolute false alerts and attacks missed alongside rates. Infiltration one-vs-rest FPR uses all non-Infiltration flows as the denominator.
- **Computational efficiency.** Measure CPU batch latency after one warm-up using 30 batches of 1,000 flows drawn from random test offsets. Report p50, p95, throughput as 1,000 divided by median batch time, and serialized pipeline size in MiB. Fit times are per-model final fits on the device shown and exclude tuning and validation.

### Study B — Seven-class cross-dataset transfer

#### Objective and design

We evaluate whether a network-flow classifier trained on one intrusion-detection dataset transfers to another without target-domain adaptation or joint training. Both directions are tested: CICIDS2017 → CSE-CIC-IDS2018 and CSE-CIC-IDS2018 → CICIDS2017. Each direction uses stratified random and capture-order splits.

#### Datasets and preprocessing

CICIDS2017 was taken from the MachineLearningCVE CSV release. After cleaning, it contained 2,497,980 flows. CSE-CIC-IDS2018 was read from ten daily files and reduced from 16,232,943 to 11,445,955 flows by the same procedure.

The pipeline normalized column names and known aliases, removed direct identifiers and non-predictive fields, converted predictors to numeric values, removed malformed or non-finite rows, and deduplicated exact predictor-label matches. Features were harmonized by CICFlowMeter meaning rather than by column name; 50 of the 77 nominally shared columns had different names between releases. Feature relationships, scales, and data types were checked during harmonization.

Labels were mapped to seven shared classes: **Benign**, **DoS**, **DDoS**, **Brute Force**, **Bot**, **Web Attack**, and **Infiltration**. CICIDS2017 PortScan and Heartbleed were excluded because CSE-CIC-IDS2018 has no corresponding classes. Harmonization and label mapping preceded shared cleaning and sampling. After removing unmatched classes, 2,407,275 CICIDS2017 flows remained. Shared-label deduplication removed 13 additional CSE-CIC-IDS2018 flows, leaving 11,445,942 before sampling. The shared schema had 77 flow features, including Destination Port, with ordering metadata excluded from the predictors.

#### Audit of fitted features

Both protocol v2 and v3 log 20 preprocessor fits each (two split modes × two training corpora × five seeds). Every fit kept the same 69 columns and removed the same eight columns under its constant-or-all-missing training-data filter:

| Feature group | Columns removed |
|---|---|
| Backward bulk statistics | Bwd Avg Bulk Rate, Bwd Avg Bytes/Bulk, Bwd Avg Packets/Bulk |
| Backward TCP flags | Bwd PSH Flags, Bwd URG Flags |
| Forward bulk statistics | Fwd Avg Bulk Rate, Fwd Avg Bytes/Bulk, Fwd Avg Packets/Bulk |

The log records the combined filter, so it does not distinguish the reason for each column. The runner fits exactly one source preprocessor per split/seed/source combination, before its model loop. That preprocessor learns medians and standardization statistics from source training rows, supplies the same 69-column input to all seven estimators, and transforms both test corpora. Each archive contains 280 unique evaluations, covering both within-corpus references and both transfer directions. The 60 representative features in the adversarial-validation audit and the SHAP attribution tables follow a separate duplicate-group reduction.

#### Sampling and splitting

Each dataset was sampled once to 300,000 records using seed 42. Classes with fewer than 10,000 records were retained in full; larger classes were sampled proportionally. The same sample was reused across all models and seeds.

| Class | CICIDS2017 | CSE-CIC-IDS2018 |
|---|---:|---:|
| Benign | 248,188 | 263,858 |
| DoS | 23,203 | 5,132 |
| DDoS | 15,332 | 20,272 |
| Brute Force | 9,150 | 2,459 |
| Web Attack | 2,143 | 859 |
| Bot | 1,948 | 3,778 |
| Infiltration | 36 | 3,642 |
| **Total** | **300,000** | **300,000** |

Protocol v3 uses a 70% training and 30% test split with no calibration partition. For the random protocol, records are stratified by class and shuffled with the run seed. For the capture-order protocol, records are sorted within each (capture group, class) group and approximately 70% are assigned to training using the rounded group size. Singleton groups go to training.

For CICIDS2017, which has no Timestamp column in this release, the capture group is the original CSV file and the ordering key is the original CSV row position. This is a row-order proxy for chronology, not a global timestamp split. The ordering was checked against the published attack schedule, and the cutoff was applied separately within every file/class group. For CSE-CIC-IDS2018, the capture group is the recording day and the ordering key is Timestamp. Capture-order membership is deterministic across seeds. Under that split, CICIDS2017 has 210,000 training and 90,000 test flows, and CSE-CIC-IDS2018 has 210,003 training and 89,997 test flows.

#### Models and training

Seven models were trained from scratch: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, a Multilayer Perceptron, and a stacking ensemble. The stacking ensemble uses LightGBM, XGBoost, and Random Forest base learners with a logistic-regression meta-model trained on out-of-fold probabilities.

#### Fixed hyperparameters

The archived runner uses a fixed model configuration in both directions. The weighting switch defaults to `none` and the runner leaves it at that setting. The following table records the explicitly configured training parameters, excluding logging and thread settings. Unlisted parameters use estimator defaults. The run seed is applied to each estimator and the nested estimators in Stacking.

| Model | Fixed hyperparameters in protocol v3 |
|---|---|
| Logistic Regression | L-BFGS, `C=1.0`, `max_iter=1000` |
| Random Forest | `n_estimators=300`, `max_depth=30`, `min_samples_split=5`, `min_samples_leaf=2`, `max_features="sqrt"` |
| XGBoost | `n_estimators=400`, `max_depth=8`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `tree_method="hist"`, `eval_metric="mlogloss"` |
| LightGBM | `n_estimators=400`, `num_leaves=63`, `max_depth=-1`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`. The builder leaves `subsample_freq` at zero, so row bagging is disabled. |
| CatBoost | `iterations=400`, `depth=8`, `learning_rate=0.1`, `loss_function="MultiClass"` |
| MLP | `hidden_layer_sizes=(128, 64)`, ReLU, Adam, `alpha=0.0001`, `batch_size=512`, `learning_rate_init=0.001`, `max_iter=60`, early stopping with a 10% validation fraction and patience of 8 iterations |
| Stacking | Random Forest (150 trees, depth 20), LightGBM (200 trees), and XGBoost (200 trees, depth 6), with remaining base parameters inherited from their standalone rows. The L-BFGS logistic meta-model uses `C=1.0`, `max_iter=500`, three-fold out-of-fold probabilities, and no passthrough. |

Five seeds (42–46) were used for each split protocol. Each of the 140 model fits (2 split modes × 2 source corpora × 7 models × 5 seeds) was scored on both test corpora, yielding 280 evaluations. Source training data were used for fitting and preprocessing. The target partition supplied evaluation rows for zero-shot transfer.

#### Metrics and controls

The primary outcome is seven-class macro-F1, reported as mean ± standard deviation across seeds. Accuracy is secondary because Benign represents approximately 83–88% of each sample.

The Benign-only **floor** is macro-F1 0.1294 on CICIDS2017 and 0.1337 on CSE-CIC-IDS2018. The **ceiling** is the score obtained when the same model family is trained and tested within the target dataset under the same split protocol. Transfer recovery is:

\[
\mathrm{Recovery}=\frac{F1_{transfer}-F1_{floor}}{F1_{ceiling}-F1_{floor}}\times100.
\]

For each split mode, direction, and model, the analysis first averages transfer macro-F1, within-target macro-F1, and the target Benign-only baseline separately across the five seeds. It then applies the formula to those means and rounds Recovery to one decimal place. The inputs are the per-seed scores stored in the CSV, and the calculation uses their means before display rounding. For example, v3 random-split Logistic Regression (2018 → 2017) uses means 0.25564, 0.62434, and 0.12940, giving 25.5%. Averaging five separate per-seed percentages would give 25.4% for that cell. Recalculation from the saved seed rows reproduced all 28 recorded Recovery values per protocol.

Recovery complements raw macro-F1. Adversarial validation yielded origin-classification AUCs of 0.9994–1.0000 in its main audit, while label-shuffled controls in a separate rerun yielded mean AUCs of 0.4928–0.5055. The SHAP audit used 2,000 same-size random feature sets and Bonferroni correction within model. The 13-feature consensus set received no corrected support in the primary transfer direction or in the within-target control. The class-specific shift analysis gave partial support that varied by model.

#### Protocol configuration and software provenance

| Record | Protocol v2 | Protocol v3 |
|---|---|---|
| Partition shares | 60% training, 10% held aside for calibration, 30% test. The training and evaluation runner never used the calibration rows. | 70% training, 30% test |
| Archived inputs and split evidence | `corpora.json` records the feature counts, source sizes, ordering keys, cleaning and class counts. The split ratios and actual partition sizes are recorded in `run.log`. | `corpora.json` records the corresponding data metadata, `split.json` records the ratios and split modes, and `run.log` records partition sizes. |
| Repository history | `b8fdf8a` records the archived v2 results and 60/10/30 split implementation. | `e8447b9` changes the split to 70/30. `70ca05f` records the v3 run. |
| Effective configuration | The runner arguments are defined in `scripts/run_crossdataset.py`. Split constants are in `src/crossdataset/splits.py`; training constants in `src/ids2018/config.py`; model construction and weighting in `src/ids2018/models.py`; and feature preparation in `src/ids2018/preprocessing.py`. | Same configuration entry points. The archived logs show that both versions requested GPU and retained Destination Port. |

The v2 and v3 artifacts contain no run-specific software manifest or dependency lockfile. Repository `requirements.txt` records minimum versions, including pandas ≥2.0, NumPy ≥1.26, scikit-learn ≥1.3, PyArrow ≥13.0, XGBoost ≥2.0, LightGBM ≥4.1, CatBoost ≥1.2, and SHAP ≥0.43. The transferred archive includes a Windows virtual environment with the following installed package versions. Its files do not tie this snapshot to either historical run, so these versions are reference information.

| Component | Version in the archived virtual environment |
|---|---|
| Python | 3.13.5 |
| NumPy | 2.4.6 |
| pandas | 3.0.3 |
| SciPy | 1.17.1 |
| scikit-learn | 1.8.0 |
| PyArrow | 24.0.0 |
| XGBoost | 3.2.0 |
| LightGBM | 4.6.0 |
| CatBoost | 1.2.10 |
| SHAP | 0.52.0 |

## Experimental Results

### Study A — CICIDS2017 nine-class benchmark

#### Original locked-test results

The tables below use `cicids2017_temporal_v1`, the original seed-42 bundle used in the project report. The constant BENIGN baseline achieves 0.8296 accuracy and 0.1008 nine-class macro-F1, with zero attack recall.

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

CatBoost led the original run on nine-class macro-F1 and binary attack recall. Its 404 false alerts correspond to about 6.5 per 10,000 benign flows, and its median batch throughput was approximately 132,000 flows/s under the CPU measurement. LightGBM raised 268 fewer false alerts but missed 4,171 more attack flows. The stored project policy selected CatBoost for each of its three rankings. Overall maximizes macro-F1. Security maximizes macro recall subject to binary FPR ≤1% and positive recall in every class. Deployment minimizes CPU p95 among models within 0.02 macro-F1 of the best. The separately stored promotion rule selects by macro-F1 subject to Infiltration one-vs-rest FPR ≤2%. These are retrospective rankings of the evaluated models.

#### CatBoost class-level results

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

CatBoost got 94 of 585 Bot flows right and labeled the other 491 BENIGN. All seven models had Bot recall between 0.1504 and 0.1607 in this run. CatBoost correctly classified 4 of 4 Heartbleed and 11 of 11 Infiltration test flows, with one Infiltration false positive. One additional miss would change observed recall by 25.0 percentage points for Heartbleed and 9.1 points for Infiltration.

#### Sensitivity to training seed

Five separate bundles used seeds 41–45 with the same split manifest, recorded data fingerprint, predictor order, class supports, and search budget. The seed controls model randomness, tuning-subset sampling, candidate draws, and outer CV shuffling. Each tuned model underwent a new search. Thus the variation includes both model-fitting and model-selection variability. The seed-42 repeat is a separate bundle from the original report run. For example, its CatBoost macro-F1 was 0.8904 with the same selected hyperparameters as the original (0.8873). The bundle metadata leaves the cause of this difference unresolved.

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

The original bundle skipped the label-shuffle check. The seed bundles recorded a training-only negative control in which labels were shuffled on a capped training subset, then a baseline pipeline was fitted and scored using an internal stratified 75/25 split. Macro-F1 ranged from 0.0519 to 0.1168 across the 35 checks. This control checks whether learnable signal persists after breaking the feature-label association. Shared capture conditions and related flows can still make the chronological test easier than evaluation on an independent network.

### Study B — Seven-class cross-dataset transfer

Each table cell is raw macro-F1 (mean ± SD) / recovery / within-target ceiling.

#### Random split

| Model | CICIDS2017 → CSE-CIC-IDS2018 | CSE-CIC-IDS2018 → CICIDS2017 |
|---|---|---|
| LightGBM | **0.2850 ± 0.0181** / 20.6% / 0.8696 | 0.2860 ± 0.0524 / 18.4% / 0.9795 |
| XGBoost | 0.2727 ± 0.0633 / 18.9% / 0.8676 | 0.2446 ± 0.0179 / 13.7% / 0.9715 |
| CatBoost | 0.1692 ± 0.0073 / 4.9% / 0.8547 | 0.2195 ± 0.0176 / 10.7% / 0.9686 |
| Random Forest | 0.1743 ± 0.0086 / 5.6% / 0.8625 | 0.1492 ± 0.0024 / 2.4% / 0.9612 |
| Stacking | 0.2836 ± 0.0094 / 21.3% / 0.8383 | **0.3187 ± 0.0296** / 22.4% / 0.9727 |
| MLP | 0.1489 ± 0.0068 / 2.2% / 0.8326 | 0.2256 ± 0.0173 / 13.0% / 0.8679 |
| Logistic Regression | 0.1381 ± 0.0007 / 0.7% / 0.7811 | 0.2556 ± 0.0271 / 25.5% / 0.6243 |
| **Mean recovery** | **10.6%** | **15.2%** |

#### Capture-order split

| Model | CICIDS2017 → CSE-CIC-IDS2018 | CSE-CIC-IDS2018 → CICIDS2017 |
|---|---|---|
| LightGBM | 0.3132 ± 0.0569 / 24.5% / 0.8675 | **0.4435 ± 0.0041** / 42.0% / 0.8767 |
| XGBoost | **0.3368 ± 0.0599** / 28.0% / 0.8589 | 0.3524 ± 0.0187 / 30.4% / 0.8617 |
| CatBoost | 0.1735 ± 0.0017 / 5.5% / 0.8516 | 0.2176 ± 0.0042 / 11.9% / 0.8711 |
| Random Forest | 0.1717 ± 0.0001 / 5.3% / 0.8466 | 0.1631 ± 0.0056 / 4.6% / 0.8550 |
| Stacking | 0.3322 ± 0.0600 / 28.6% / 0.8272 | 0.3567 ± 0.0217 / 30.9% / 0.8648 |
| MLP | 0.1753 ± 0.0015 / 6.1% / 0.8145 | 0.3005 ± 0.0219 / 27.5% / 0.7511 |
| Logistic Regression | 0.1496 ± 0.0000 / 2.6% / 0.7534 | 0.3506 ± 0.0000 / 50.1% / 0.5706 |
| **Mean recovery** | **14.4%** | **28.2%** |

The best raw capture-order transfer was XGBoost from CICIDS2017 to CSE-CIC-IDS2018 (macro-F1 0.3368) and LightGBM in the reverse direction (0.4435). Under random splitting, LightGBM was best in the forward direction (0.2850) and Stacking in the reverse direction (0.3187). All transfer scores were below their within-dataset ceilings.

#### Directional asymmetry and split sensitivity

Capture-order mean recovery was 14.4% for CICIDS2017 → CSE-CIC-IDS2018 versus 28.2% in the reverse direction, a 13.8-point difference. The reverse direction was better for six of seven models. Under random splitting, the corresponding values were 10.6% and 15.2%, a 4.6-point difference.

The average CICIDS2017 ceiling was 0.9065 under random splitting and 0.8073 under capture-order splitting. For CSE-CIC-IDS2018, the values were 0.8438 and 0.8314. Random splitting therefore gives CICIDS2017 a much higher within-dataset ceiling.

#### Per-class results

The table reports the highest mean class-level F1 among the seven models under capture-order splitting. The ceiling columns show the within-corpus mean across models.

| Class | CICIDS2017 → CSE-CIC-IDS2018 | CSE-CIC-IDS2018 → CICIDS2017 | Ceiling, CICIDS2017 | Ceiling, CSE-CIC-IDS2018 |
|---|---:|---:|---:|---:|
| Brute Force | 0.929 | 0.970 | 0.990 | 0.999 |
| DoS | 0.279 | 0.590 | 0.910 | 0.939 |
| DDoS | 0.011 | 0.518 | 0.993 | 0.991 |
| Bot | 0.358 | 0.869 | 0.208 | 0.998 |
| Web Attack | 0.002 | 0.018 | 0.803 | 0.782 |
| Benign | 0.942 | 0.954 | 0.987 | 0.991 |
| Infiltration | 0.000 | 0.000 | 0.760 | 0.120 |

Brute Force transferred well for selected models, while Web Attack did not despite a high within-dataset ceiling. DDoS transfer from CICIDS2017 to CSE-CIC-IDS2018 reached at most 0.011 despite a ceiling near 0.99. Infiltration is too rare in CICIDS2017 for a stable estimate: only 36 sampled records exist, including 11 test records under capture-order splitting.

#### Effect of increasing the source training fraction

CICIDS2017 Brute Force consists of consecutive FTP-Patator and SSH-Patator activity. The 60% training cut contained 5,490 FTP-Patator records and no SSH-Patator records. The 70% cut contained 5,931 FTP-Patator and 474 SSH-Patator records. The CICIDS2017 Brute Force test partition contained 2,745 SSH-Patator records under both protocols. Protocol v2 allocated the remaining 10% to a calibration partition that the runner did not use. Protocol v3 moved that share into training.

| Model | Brute Force F1, 60% → 70% | Macro-F1, 60% → 70% |
|---|---|---|
| LightGBM | 0.000 → 0.773 | 0.2058 → 0.3132 |
| XGBoost | 0.000 → 0.790 | 0.1712 → 0.3368 |
| Stacking | 0.000 → 0.929 | 0.1715 → 0.3322 |
| CatBoost / Random Forest / MLP | 0.000 → 0.000 | approximately 0.17 → approximately 0.17 |
| Logistic Regression | 0.002 → 0.000 | 0.1508 → 0.1496 |

The average CICIDS2017 ceiling rose from 0.649 to 0.807, and capture-order asymmetry fell from 33.6 to 13.8 percentage points. The random-split asymmetry changed only from 4.3 to 4.6 points. Bot changes were seed-unstable rather than evidence that newly added records were systematically more similar to target Bot flows.

## Discussion

### Study A — CICIDS2017 nine-class benchmark

#### Explainability and interpretation

The report's stratified TreeSHAP analysis used a separate CatBoost refit with the original selected hyperparameters. The refit recorded macro-F1 0.8858 and binary FPR 0.0626%. It explained 1,415 labeled test flows, sampled without replacement with up to 200 per class, including all four Heartbleed and all 11 Infiltration flows. The leading mean absolute attributions were Destination Port (2.751), initial forward and backward TCP window bytes (1.512 and 1.455), minimum forward segment size (0.766), and Flow Bytes/s (0.705). These rankings describe feature reliance for that model under the stratified sample. Destination Port and related transport features may reflect services or conditions specific to the captures.

#### Limitations of the nine-class benchmark

- **Same-capture evaluation.** Different class cutoffs can overlap in capture time. The row-order audit found 459,937 training rows (26.3% of training) after the first test row in their respective files. The benchmark addresses classification within one laboratory corpus, with shared hosts, services, and capture conditions. Network-level, source-held-out, and global time-forward generalization require their own evidence.
- **Subtype coverage.** Family aggregation hides uneven subtype coverage. All 2,745 test Brute Force flows are SSH-Patator. The test Web Attack family contains 622 XSS and 21 SQL-injection flows, and all 1,470 web brute-force flows occur in training. Family-level scores apply to the observed test mixture.
- **Rare labels and dependence.** Heartbleed and Infiltration account for only 15 test flows in total. Nearby flows may be correlated, and exact deduplication of predictor-plus-label rows leaves possible near duplicates and identical predictors with discordant labels. The five seeds reuse test rows, so their SDs describe training variability and cannot support confidence intervals for population performance or claims of statistical superiority.
- **Benchmark and deployment assumptions.** Published work documents flow-construction, feature-extraction, and labeling issues in the original CICIDS2017 release. This study uses the original flow extraction and labels, with labels grouped into attack families. False alerts and CPU batch timings describe this test distribution and measurement setup.

### Study B — Seven-class cross-dataset transfer

#### Principal findings

Strong within-dataset classification did not imply strong cross-dataset transfer. Several models achieved within-dataset macro-F1 above 0.85, yet the best transfer score was 0.4435 and some attack families had near-zero transfer F1. This pattern occurred across model families, directions, and split protocols.

The preferred model depends on the question. CatBoost led nine-class macro-F1 in the original run and mean binary attack recall across repeats. LightGBM led mean nine-class macro-F1 across repeats. The highest capture-order transfer macro-F1 belonged to XGBoost in the 2017 → 2018 direction and LightGBM in the reverse direction. No model should be described as a universal IDS champion from within-dataset results alone.

#### Interpretation of asymmetry

The reverse direction recovered more of its within-target reference score. Potential contributors include differences in class prevalence, capture procedure, attack execution, feature distributions, and subtype coverage. The AUC of 0.999–1.000 confirms a strong dataset fingerprint but does not identify which collection artifact causes the asymmetry.

The recovery difference between directions was larger under capture-order splitting. Random mixing can place related flows from one capture on both sides of a split and can yield a more optimistic within-dataset ceiling, especially for CICIDS2017.

#### Interpretation of Brute Force and split sensitivity

The 60%/70% comparison shows that the nominal split ratio is not enough to describe this benchmark. The 70% cut introduced SSH-Patator into CICIDS2017 training, while the 60% cut did not. Because the source test and target data contained SSH-based brute-force traffic, several models improved sharply. Subtype coverage is a plausible explanation. The comparison changed the cutoff and the size of the training partition together, so estimating the effect of SSH-Patator coverage alone would require a separate controlled comparison.

#### Raw performance versus recovery

Recovery normalizes transfer by a target-domain ceiling but can mislead when ceilings differ. Logistic Regression reached 50.1% recovery in the reverse capture-order direction, yet its raw macro-F1 was 0.3506, below LightGBM's 0.4435; its high recovery was partly caused by a low within-dataset ceiling of 0.5706. Raw macro-F1 and class-level results are therefore required alongside recovery.

#### Practical implications

The results do not justify deploying a model trained on one dataset as a general detector for another environment without independent validation. A model can recognize Benign flows while failing on DDoS or Web Attack, and a model that transfers well in one direction may fail in the reverse direction. Future evaluation should use network-level or source-held-out data from an independent campaign and report attack-family recall, false-alert burden, and latency in addition to macro-F1.

#### Limitations

1. The datasets differ in collection date, laboratory configuration, traffic generation, flow extraction, and labeling, so these effects cannot be separated here.
2. Flows from the same capture may be correlated. Capture-order runs reuse the same test partition across seeds, so their standard deviations characterize fit variability on that partition. Random-split standard deviations also reflect variation in partition membership. Both summaries are descriptive, with no population confidence intervals.
3. CICIDS2017 row order is a validated chronology proxy, not a recorded timestamp or a single global temporal boundary.
4. Family labels hide uneven subtype coverage; Brute Force contains a particularly important tool-order effect.
5. CICIDS2017 Infiltration has only 36 sampled records, so its transfer estimate is not stable.
6. The experiment measures zero-shot transfer only; it does not evaluate calibration, few-shot adaptation, unsupervised adaptation, or joint training.
7. CICIDS-style datasets are controlled benchmarks and may not represent modern production traffic. Absolute values should not be interpreted as field performance estimates.

#### Conclusion

This study demonstrates a substantial gap between within-dataset classification and zero-shot cross-dataset transfer. Under capture-order splitting, the strongest transfer results were 0.3368 from CICIDS2017 to CSE-CIC-IDS2018 and 0.4435 in the reverse direction, while DDoS and Web Attack transfer remained poor in important cases despite high within-dataset ceilings. Dataset choice, split construction, subtype composition, and metric selection can materially change the apparent model ranking. Independent-dataset transfer should therefore be treated as essential evidence for network intrusion-detection claims.

#### Experiment records

Study A uses the original `cicids2017_temporal_v1` results, the five separate `cicids2017_seed41` through `cicids2017_seed45` runs, the split audit, and the separate `cicids2017_temporal_v1_shap` refit. Study B uses `protocol_v3` with `protocol_v2` as the split-sensitivity comparator and the separate dataset-discrimination audit. The transfer hyperparameters are documented from the run-era runner and estimator configuration. UNSW-NB15 is outside the two experiments reported here.
