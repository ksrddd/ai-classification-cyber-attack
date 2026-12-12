# Cross-dataset explanation drift and performance pilot

## Inputs and models

Use the existing CICIDS2017 and CSE-CIC-IDS2018 Parquet caches, the shared seven-class vocabulary, and the 77-column mapping with Destination Port. Draw 300,000 flows per corpus using the existing cross-dataset protocol, then split by capture order 70/30 within each capture and class. Fit one CPU LightGBM per corpus, with preprocessing fitted on that corpus's training partition. Use the repository random state and the existing cross-dataset LightGBM parameters.

## 3.2 Classwise explanation drift

Explain up to 500 randomly drawn held-out flows of each true class per corpus using that corpus's fitted model and TreeSHAP in path-dependent mode. Rank features by mean absolute attribution for the class output under study. Align the attribution profiles to the 77 shared features, assigning zero to columns dropped by the model's source preprocessor. Report Spearman rank correlation and Jaccard overlap of the ten largest nonzero features. For a constant profile, both comparisons are undefined. Compare the drift measures to the recall of each transferred model on the destination test split, and report that split's within-corpus recall and class support. Report descriptive correlations by direction, including a sensitivity comparison for classes with at least 30 destination flows.

## 3.1 Unlabeled traffic pilot

Use the same seven-class source models. Treat attack probability as one minus the Benign probability and classify as attack at 0.5. Divide every destination capture into four contiguous, equal-flow windows ordered by its original row index for 2017 or timestamp for 2018. For 2018, restrict timestamps to the capture dates listed in its Parquet sidecar before creating windows. Record excluded rows in the run manifest. Uniformly sample up to 2,000 rows per window from metadata alone. Include all attack families present in the destination cache, including those outside the seven-class source vocabulary. The windows cover the whole destination capture. The 70/30 split is used for the source fit and source reference data.

Freeze the source model and preprocessing for each direction. Within each pilot direction, compute all signals before projecting the destination Label column for scoring. The combined experiment also uses each corpus's labels to fit its separate source model and to score the classwise analysis. Signals include mean binary confidence, ATC using a source validation threshold learned from source binary accuracy, biased RBF MMD² with median positive pooled squared-distance bandwidth, held-out dataset-origin ROC AUC, and two distances between profiles of mean absolute SHAP for the frozen model's Benign output. MMD² and origin AUC use up to 512 rows from each side. SHAP uses up to 500. Compute a direct Macro-F1 estimate using expected confusion counts from the model's uncalibrated probabilities. Compare its MAE with the constant source validation Macro-F1 baseline.

After computing the signals, open destination labels and measure binary Macro-F1 with a fixed two-label universe. Report per-direction and pooled Spearman correlations, and report a sensitivity analysis on windows containing both labels. Single-label windows are retained in the all-window analysis, with zero F1 for a class with no true or predicted positives. Windows share their parent captures and only two corpora are represented. The pilot estimates descriptive associations and errors. Confirmatory validation on an independent held-out corpus requires additional data.

## Reproduce

From the repository root, use the cross-dataset Python environment.

```bash
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=2 .venv-crossdataset/bin/python \
  scripts/run_explanation_drift.py \
  --output results/crossdataset/explanation_drift_pilot_v1
```

## 3.2 Results

Recall percentages are measured on the destination's chronological holdout. Each SHAP similarity compares two independently fitted models once per class, so it applies to both transfer directions.

| Class | SHAP rank ρ | Top-10 Jaccard | Recall 2017 → 2018 | Recall 2018 → 2017 |
|---|---:|---:|---:|---:|
| Benign | 0.552 | 0.250 | 99.937% | 99.546% |
| Bot | 0.466 | 0.111 | 99.559% | 76.541% |
| Brute Force | 0.508 | 0.250 | 54.472% | 98.142% |
| DDoS | 0.626 | 0.176 | 0.000% | 0.043% |
| DoS | 0.684 | 0.176 | 15.789% | 22.468% |
| Infiltration | 0.528 | 0.111 | 0.000% | 0.000% |
| Web Attack | 0.690 | 0.333 | 0.000% | 0.156% |

The models shared two to five features among their respective top ten. Web Attack had the highest rank similarity and top-ten overlap, with recall under 0.2% in each direction. Bot had the lowest rank similarity and recall above 76% in both directions. Across seven classes, Spearman ρ between SHAP rank similarity and transfer recall was −0.519 for 2017 → 2018 and −0.321 for 2018 → 2017. The corresponding Jaccard-to-recall correlations were +0.038 and +0.385. The second Jaccard correlation dropped to +0.118 after excluding Infiltration, whose 2017 holdout contained 11 flows. These are descriptive results for one model, one seed and one dataset pair. They provide no evidence that closer attribution ranks generally imply higher transfer recall.

The output includes class support, within-corpus recall, per-feature mean absolute SHAP, and the highest-ranked features for each class. Closely related or duplicate features can occupy separate ranks.

The rank, overlap and recall exports matched exactly across the initial run and the rerun. Per-feature mean absolute SHAP differed by at most 0.000442 across runs.

## 3.1 Results

The pilot sampled 144,000 flows in 72 windows across 18 capture groups. Of these, 53 windows contained both labels. The 2018 Parquet contained 14 timestamps outside the documented capture dates, all in 1970. Those rows were excluded from the pilot's window construction. The source fit and classwise experiments retained their existing protocol.

| Direction | Windows | Source validation F1 MAE | Probability-based F1 MAE | Constant 0.5 MAE |
|---|---:|---:|---:|---:|
| 2017 → 2018 | 40 | 0.442 | 0.240 | 0.119 |
| 2018 → 2017 | 32 | 0.465 | 0.236 | 0.112 |
| Pooled | 72 | 0.452 | 0.238 | 0.116 |
| Pooled, both labels present | 53 | 0.445 | 0.229 | 0.157 |

The constant 0.5 was added as a post hoc reference and beat the probability-based estimate in both directions. Single-label windows can yield Macro-F1 of 0.5 under the fixed two-class scoring rule, but the constant also had lower error in the mixed-label sensitivity analysis. Raw probabilities provided some ranking information at the window level, with pooled Spearman ρ of +0.288 for all windows and +0.412 for mixed-label windows. The absolute errors and the constant reference comparison limit their use for forecasting scores.

| Signal | 2017 → 2018 ρ | 2018 → 2017 ρ | Pooled ρ |
|---|---:|---:|---:|
| Mean confidence | −0.237 | +0.567 | +0.007 |
| ATC | −0.428 | +0.485 | −0.134 |
| RBF MMD² | −0.300 | −0.283 | −0.296 |
| Origin ROC AUC | −0.283 | −0.044 | −0.123 |
| SHAP rank distance | −0.177 | −0.333 | −0.245 |
| SHAP top-ten distance | −0.572 | −0.220 | −0.267 |
| Probability-based F1 | +0.289 | +0.423 | +0.288 |

Origin ROC AUC ranged from 0.987 to 1.000 while observed Macro-F1 ranged from 0.000 to 0.997. SHAP top-ten distance had a negative association with Macro-F1 in both directions, strongest for 2017 → 2018. Confidence and ATC changed correlation signs with direction. These signals are candidates for further evaluation on independent corpora. The capture-window correlations are descriptive because windows share recording conditions and models. No meta-regressor was fit.

## 3.1 External holdout protocol

Use the full CIC-UNSW-NB15 `CICFlowMeter_out.csv` export as the external target. Before scoring, record file provenance and audit the feature definitions, units, timestamps and capture groups. Only proceed with the original input schema if the features retained by both source preprocessors can be supplied with matching definitions. If a retained feature cannot be harmonized, document a revised shared feature set and refit and recheck the pilot on the development datasets before scoring the external labels.

Refit both source models and preprocessors using the recorded pilot recipe and the original development datasets. Keep the fixed 0.5 threshold for Attack versus Benign, the same six shift signals, the two baselines, and the probability-based Macro-F1 estimator. Define up to four equal-flow windows per documented external capture and sample up to 2,000 flows per window using timestamp and capture membership. If timestamps cannot support that ordering, resolve the window definition before scoring any labels. Preserve the observed traffic mix and project external labels only after all window predictions and shift signals are computed.

For each source, the primary check compares the MAE of probability-based Macro-F1 with the source validation Macro-F1 and constant 0.5 baselines. Report absolute errors and Spearman correlations by source, using mixed-label windows as a sensitivity analysis. Windows from the same capture share recording conditions. A single independent external target checks transfer to UNSW and provides one instance of external validation.

## 3.2 Model seed and top-k sensitivity

Retain the same sampled flows, chronological split, preprocessing and rows selected for SHAP. Compare the original model seed 42 with seeds 43 and 44. For each seed, compare all-feature SHAP rank similarity and top-5, top-10 and top-20 Jaccard overlap against transfer recall. The table shows Spearman correlation ranges over seeds for the seven classes.

| Similarity measure | 2017 → 2018 ρ | 2018 → 2017 ρ |
|---|---:|---:|
| All-feature rank similarity | −0.519 to +0.158 | −0.321 to −0.143 |
| Top-5 Jaccard | +0.118 to +0.330 | +0.239 to +0.454 |
| Top-10 Jaccard | +0.038 to +0.196 | −0.059 to +0.385 |
| Top-20 Jaccard | −0.062 to −0.040 | −0.309 to +0.145 |

Top-5 Jaccard had a positive association in every run. The association was weaker after excluding the 2017 Infiltration class with 11 target flows, with ρ from +0.062 to +0.239 in the 2018 → 2017 direction. The association shifted in strength or sign under other feature cutoffs. DDoS recall stayed between 0% and 0.043% in both directions for all three seeds. Bot recall in the 2017 → 2018 direction spanned 0% to 99.56%, illustrating that the single-seed Bot example is seed-sensitive. Together, the results support using SHAP similarity to describe feature use and treating its relationship with transfer recall as exploratory on this dataset pair.

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 .venv-crossdataset/bin/python \
  scripts/run_class_drift_sensitivity.py \
  --base-run results/crossdataset/explanation_drift_pilot_v1 \
  --output results/crossdataset/class_drift_sensitivity_v1
```

### CIC-UNSW-NB15 input audit

The supplied `CICFlowMeter_out.csv` has 3,540,241 data rows and 84 columns, consistent with the full CICFlowMeter export published by the Canadian Institute for Cybersecurity. Its 77 required predictors map one-to-one to the development schema. Of these, 20 require a name alias. The destination port is included. Flow IDs, IP addresses, source port, protocol, timestamps and labels are excluded from model input. Using microseconds for flow duration, recomputed packet rate matched on all 3,540,241 rows with positive duration and counts. The byte rate check matched on all 2,051,301 rows with positive duration and bytes and finite rate.

All timestamps parse. The records span two recording sessions separated by nearly 26 days. January 22 contains 1,765,922 flows. The February recording begins on February 17 at 20:23:27, continues without a gap across midnight, and ends February 18 at 08:29:24. It contains 1,774,319 flows. Sessions were formed after sorting by timestamp, with breaks at gaps of at least 24 hours. Four equal-flow windows per session and 2,000 sampled flows per window yield eight unique windows and 16,000 flows. Both source models are evaluated on the same sampled flows. The runner writes its unlabeled signals for both sources before projecting the target labels.

The dataset's labeling rules match captured flows against the original UNSW ground truth. The dataset authors assigned remaining unmatched flows to the Benign class. CICFlowMeter feature names and units were harmonized for this study. Exporter version and flow-construction differences can still contribute to observed shift.

Sources include the [CIC-UNSW-NB15 dataset documentation](https://www.unb.ca/cic/datasets/cic-unsw-nb15.html) and the [CICFlowMeter feature reference](https://github.com/ahlashkari/CICFlowMeter/blob/master/ReadMe.txt).

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 .venv-crossdataset/bin/python \
  scripts/run_unsw_holdout.py \
  --input /home/psrct/Downloads/CICFlowMeter_out.csv \
  --output results/crossdataset/unsw_holdout_v1
```

### CIC-UNSW-NB15 holdout results

| Source | Windows | Source validation F1 MAE | Probability-based F1 MAE | Constant 0.5 MAE |
|---|---:|---:|---:|---:|
| CICIDS2017 | 8 | 0.4811 | 0.0062 | 0.0063 |
| CSE-CIC-IDS2018 | 8 | 0.4792 | 0.3042 | 0.0138 |
| CICIDS2017, mixed-label windows | 5 | 0.4849 | 0.0096 | 0.0101 |
| CSE-CIC-IDS2018, mixed-label windows | 5 | 0.4792 | 0.3058 | 0.0138 |

The eight windows contained 397 attack flows out of 16,000. Three windows contained only Benign flows. In the CICIDS2017 direction, observed Macro-F1 ranged from 0.489 to 0.500 and equaled the score of an all-Benign classifier in each window. The probability-based estimates stayed close to 0.4995, so the low MAE gives little evidence of useful discrimination between windows. In the CSE-CIC-IDS2018 direction, estimated Macro-F1 ranged from 0.761 to 0.809 while observed scores ranged from 0.478 to 0.500. That overestimation persisted on the five mixed-label windows. ROC AUC of the origin classifier exceeded 0.99 in all comparisons. SHAP top-ten distance was constant within each direction, so its per-direction Spearman correlations were undefined.

The external results show that the uncalibrated probability-based estimator does not reliably forecast Macro-F1 across both development sources. They also reinforce the need to report the constant reference and the effect of single-label windows. The eight windows come from two acquisition sessions from one external dataset, and each source is evaluated on the same windows. Per-direction results therefore carry the primary interpretation. This is an external holdout test of the fixed pilot methods, with no meta-regressor trained or evaluated under leave-one-dataset-out.

Artifacts in `results/crossdataset/unsw_holdout_v1/` include `mae.csv`, `windows.csv`, `unlabeled_signals.csv` and `run.json`. The input SHA-256 and canonical mapping are recorded in the manifest.

## 3.1 Source calibration and exploratory dataset holdout

The follow-up kept the source classifiers' original Attack decisions at a threshold of 0.5. It compared three estimates of the resulting binary Macro-F1. The original expected-count estimate uses raw probabilities. Sigmoid calibration fits a logistic regression on clipped logits using labeled within-source validation flows, then uses the calibrated probabilities for expected counts. BBSE uses the observed unlabeled target predicted-attack rate and source validation true- and false-positive rates to estimate target prevalence. The BBSE estimate assumes source conditional error rates transfer. Development and UNSW targets use the existing timestamp windows. No destination labels are used when computing these estimates.

| Source → target | Constant 0.5 MAE | Raw probabilities MAE | Sigmoid MAE | BBSE MAE |
|---|---:|---:|---:|---:|
| 2017 → 2018 | 0.1185 | 0.2404 | 0.0886 | 0.2759 |
| 2018 → 2017 | 0.1121 | 0.2362 | 0.1992 | 0.3643 |
| 2017 → UNSW | 0.0063 | 0.0062 | 0.0340 | 0.0063 |
| 2018 → UNSW | 0.0138 | 0.3042 | 0.2965 | 0.4730 |

A second analysis added UNSW as a source, with 300,000 sampled flows excluding the 16,000 reserved UNSW target flows. This model fits binary LightGBM on a chronological 70/30 split within session and class. The two original source models retain their seven-class training with binary scores obtained by summing attack probabilities. This source-model difference limits comparison across directions. For each holdout, a fixed Ridge α=1 with standardization was fitted on the two directions between the remaining corpora. Input features were the raw, sigmoid and BBSE estimates and predicted-attack rate. All rows involving the held dataset as either source or target were excluded from fitting. The two directions into the held dataset were scored, with predictions clipped to [0, 1].

| Held-out dataset | Source | Fit windows | Test windows | Ridge MAE | Constant 0.5 MAE |
|---|---|---:|---:|---:|---:|
| UNSW | 2017 | 72 | 8 | 0.1128 | 0.0063 |
| UNSW | 2018 | 72 | 8 | 0.1414 | 0.0138 |
| 2017 | UNSW | 48 | 32 | 0.1257 | 0.1036 |
| 2017 | 2018 | 48 | 32 | 0.1044 | 0.1121 |
| 2018 | UNSW | 40 | 40 | 0.0639 | 0.0861 |
| 2018 | 2017 | 40 | 40 | 0.2186 | 0.1185 |

Ridge beat the constant reference in two of six directions and in neither direction into UNSW. The same two directions beat the constant in the mixed-label sensitivity comparison. The exercise is exploratory and was designed after the original pilot and external holdout. Each training fold contains only two independent corpora and windows from the same acquisition are related. An additional prospective held-out network would strengthen an assessment of repeatability.

Source for the conditional label-shift estimator [Lipton et al., 2018](https://proceedings.mlr.press/v80/lipton18a.html). Outputs are in `results/crossdataset/f1_estimator_comparison_v1/` and `results/crossdataset/f1_dataset_holdout_v1/`. The runners are `scripts/run_f1_estimator_comparison.py` and `scripts/run_f1_dataset_holdout.py`.

## 3.2 Seven-model, five-seed extension

The extension uses Random Forest, XGBoost, LightGBM, CatBoost, MLP, Logistic Regression and Stacking at seeds 42–46, with a fixed 300,000-flow cohort per corpus and the original chronological split. The seed changes model random states, including the nested stacking learners. Fixed model settings come from the existing cross-dataset builders. CatBoost uses CUDA after a full-cohort CUDA acceptance fit, and the other families fit on CPU. Recall uses the full destination holdout. Explanation sampling is fixed across models and capped at 32 held-out flows of each true class per corpus. The earlier LightGBM-specific experiment used up to 500 flows per class.

TreeSHAP explains LightGBM, XGBoost, CatBoost and Random Forest. CatBoost uses its native implementation. Logistic Regression uses Linear SHAP and a fixed training background of 256 flows. MLP and the complete Stacking estimator use Permutation SHAP on output probabilities, with two background flows from training and a budget of three permutation cycles. These methods explain the same output type within each model family across the two corpora. Raw margins and probabilities have different units across families. Interpret rank similarity and Jaccard within each family, and treat MLP and Stacking attributions as approximate under the stated budget. See [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) and [SHAP PermutationExplainer](https://shap.readthedocs.io/en/stable/generated/shap.PermutationExplainer.html).

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 .venv-crossdataset/bin/python \
  scripts/run_class_drift_all_models.py \
  --cache results/crossdataset/_drift_seed_cache \
  --output results/crossdataset/class_drift_all_models_v1 \
  --catboost-accelerator gpu
```

### Seven-model results

All 35 model-seed pairs completed. The exports contain 490 directed class recall records, 37,730 per-feature mean absolute SHAP records, and 560 correlation records. The table reports the median and observed min–max of the Spearman correlation between all-feature SHAP rank similarity and transferred class recall across the five seeds. It uses all seven classes. The ranges describe seed sensitivity and do not represent confidence intervals.

| Model | 2017 → 2018 median [min, max] | 2018 → 2017 median [min, max] |
|---|---:|---:|
| Random Forest | −0.490 [−0.490, −0.490] | −0.162 [−0.324, −0.036] |
| XGBoost | +0.197 [+0.037, +0.493] | +0.487 [−0.126, +0.523] |
| LightGBM | +0.020 [−0.519, +0.158] | −0.286 [−0.360, −0.036] |
| CatBoost | +0.356 [+0.178, +0.757] | +0.288 [+0.036, +0.541] |
| MLP | +0.490 [+0.433, +0.788] | +0.270 [+0.180, +0.523] |
| Logistic Regression | −0.074 [−0.074, −0.074] | −0.036 [−0.036, −0.036] |
| Stacking | −0.158 [−0.335, +0.059] | +0.162 [−0.252, +0.342] |

CatBoost and MLP showed positive associations in every seed and both directions. Random Forest showed negative associations throughout. Stacking changed sign across seeds in both directions. The association therefore depends on model family and direction for this dataset pair. Attribution budgets and output definitions should be considered when interpreting differences across families. The five Logistic Regression runs produced identical reported correlations under the deterministic LBFGS setup.

DDoS transfer shows why the larger model cohort matters. Across all seven models, recall from 2017 to 2018 stayed below 1% for every seed. In the reverse direction Logistic Regression reached 39.826% in all five seeds, and Stacking ranged from 0.457% to 53.326%. The earlier near-zero LightGBM recall is specific to that model.

The combined results are in `results/crossdataset/class_drift_all_models_v1/`. Use `class_drift.csv` and `correlations.csv` for individual seeds, `recall_across_seeds.csv` and `correlations_across_seeds.csv` for summaries, and `rank_recall_by_model.png` for a plot of the table above.
