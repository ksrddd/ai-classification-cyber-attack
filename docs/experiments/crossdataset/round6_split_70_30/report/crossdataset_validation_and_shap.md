# Cross-dataset reliability and SHAP failure analysis

This supplement describes dataset-origin classification and the 70/30 SHAP analysis of missed attack flows in CICIDS2017 and CSE-CIC-IDS2018.

## Adversarial validation

### Methodology

Within each shared traffic class, the audit drew equal numbers of flows from both harmonized samples without replacement and labeled them by dataset origin. It retained one representative per exact-duplicate feature group, leaving 60 columns. The main audit allowed up to 20,000 rows per origin and required at least 500. Six classes qualified. CICIDS2017 supplied 36 Infiltration flows. Each of seeds 42–46 controlled the sample, stratified 70/30 split, and classifier. LightGBM predicted dataset origin from raw features using 300 trees, 63 leaves, learning rate 0.1, column fraction 0.8, and L2 regularization 1.0. Evaluation used held-out ROC AUC. Permutation importance measured the change in AUC over five shuffles per feature.

The reliability rerun capped each side at 8,000 rows and compared a decision stump, a depth-three tree, Logistic Regression with standard scaling, Logistic Regression with a rank-based quantile transformation, and LightGBM. Both Logistic Regression transformations were fitted on training data. The label-shuffle control permuted the origin labels on the pooled flows before splitting. The random-halves control assigned artificial labels to two random halves of one corpus. Separate matched-size controls compared capture groups or time intervals within a corpus. The duplicate audit counted exact train/test overlap and flagged test flows whose nearest training neighbor lay below the 0.1st percentile of training-to-training nearest-neighbor distances.

### Results

| Class | Main rows per side | Main LightGBM AUC | Audit rows per side | Audit LightGBM AUC | Audit stump AUC | Audit near duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| Benign | 20000 | 0.9994 ± 0.00014 | 8000 | 0.9990 ± 0.00016 | 0.7089 | 0.10% |
| DDoS | 15332 | 1.0000 ± 0.00000 | 8000 | 1.0000 ± 0.00000 | 0.9917 | 6.82% |
| DoS | 5132 | 1.0000 ± 0.00000 | 5132 | 1.0000 ± 0.00000 | 0.9370 | 0.16% |
| Brute Force | 2459 | 1.0000 ± 0.00002 | 2459 | 1.0000 ± 0.00004 | 0.9950 | 0.20% |
| Bot | 1948 | 1.0000 ± 0.00000 | 1948 | 1.0000 ± 0.00000 | 0.9959 | 0.17% |
| Web Attack | 859 | 1.0000 ± 0.00001 | 859 | 1.0000 ± 0.00000 | 0.9992 | 2.75% |

LightGBM AUC is mean ± SD across seeds. Stump AUC and near-duplicate percentages are seed means. Zero exact duplicates crossed the split in all 30 class-by-seed audit splits. Label-shuffle AUC means across seeds ranged from 0.4928 to 0.5055 across class/model cells. Random-halves AUC means ranged from 0.4915 to 0.5273.

| Class | Matched rows per side | LightGBM cross-dataset AUC | Best within-dataset LightGBM AUC | Within-dataset range across seven models |
|---|---:|---:|---:|---:|
| Benign | 8,000 | 0.9990 | 0.8058 | 0.6580–0.8112 |
| Brute Force | 1,229 | 1.0000 | 0.8960 | 0.8606–0.8993 |
| Bot | 974 | 1.0000 | 0.9327 | 0.7584–0.9365 |
| Web Attack | 338 | 1.0000 | 0.8404 | 0.7095–0.8404 |
| DoS | 1,341 | 0.9999 | 1.0000 | 0.9952–1.0000 |
| DDoS | 5,271 | 1.0000 | 1.0000 | 0.9997–1.0000 |

The strongest within-corpus splits for DoS and DDoS also separated different attack-tool mixtures. Supplementary capture-day controls gave AUCs of 0.8340 for Benign and 0.7460 for Infiltration with traffic type held fixed. The AUC results are descriptive across repeated draws and negative controls. The archived analysis reports no formal ROC AUC hypothesis-test p-values or confidence intervals. The high origin-classification AUC shows dataset separability under the sampled conditions, with the cause of the transfer gap still open.

## SHAP-based failure analysis

### Methodology and statistical testing

The analysis used capture-order 70/30 partitions, seeds 42–46, and separate transfer fits of LightGBM, Random Forest, XGBoost, and CatBoost. Tree-path-dependent TreeSHAP explained the Benign output. Each class/group/seed contributed up to 1,000 held-out flows. The source preprocessor fed each fitted model. Attribution values for equivalent features were summed into 60 representative slots before retaining positive Benign attributions. Rows with zero total positive Benign attribution were excluded from share calculations.

The share for a feature set is its summed positive Benign attribution divided by the row's total positive Benign attribution. G is the mean over five seeds of the difference in mean share between groups. A miss is an attack flow predicted as Benign, and a catch has the correct attack-family prediction. Rounds 2–3 compared target misses to source-corpus catches of the same family. The primary 13-feature set was the intersection of the feature groups flagged by permutation importance and SHAP in the origin analysis. The 18-feature permutation and 26-feature SHAP sets were sensitivity checks. The within-target control used catches from the same target corpus and class. It decomposed the original contrast as G_old = G_within + G_dataset, where G_dataset compares target and source catches.

Round 4 selected 13 representatives per class using the largest feature shifts between training partitions. It capped the sample at 20,000 rows per class and side using seed 2026. The shift score was Wasserstein-1 distance on pooled empirical ranks, with the Kolmogorov–Smirnov statistic breaking ties. KS and Spearman statistics were descriptive. The reverse direction and sets of size 5 and 26 were supplementary analyses.

A cell was eligible if every seed had at least 100 target misses, at least 30 applicable catches, and a defined G. The one-sided Monte Carlo reference used 2,000 random feature sets of the tested size from 60 representatives. Sampling used RNG seed 2026, without replacement within each set. The raw p-value was (1 + count of random sets with G_null ≥ G_observed) / 2,001. Support required G > 0 and p < 0.05/m. For rounds 2–4, m counts eligible classes for that model in the primary 2017 → 2018 direction. For the within-target control, m counts eligible class/direction cells for that model. Round 4 required a majority of eligible classes for model-level support and at least three of four supporting models overall. The null is conditional on the fitted models and evaluation rows. Reused flows and dependence between features limit population inference.

### Results for the 13-feature consensus set, rounds 2–3

| Model | Direction | Class | G | Null 95th percentile | Raw p |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 2017 → 2018 | DDoS | -0.0120 | 0.1694 | 0.5612 |
| LightGBM | 2017 → 2018 | DoS | 0.0221 | 0.2114 | 0.4573 |
| LightGBM | 2017 → 2018 | Brute Force | -0.0966 | 0.1808 | 0.8321 |
| LightGBM | 2017 → 2018 | Web Attack | 0.0307 | 0.2283 | 0.5162 |
| LightGBM | 2018 → 2017 | DDoS | 0.0713 | 0.2239 | 0.2639 |
| LightGBM | 2018 → 2017 | DoS | -0.0477 | 0.2210 | 0.6662 |
| LightGBM | 2018 → 2017 | Bot | 0.3203 | 0.2735 | 0.0235 |
| LightGBM | 2018 → 2017 | Web Attack | 0.3305 | 0.2984 | 0.0305 |
| Random Forest | 2017 → 2018 | DDoS | -0.1936 | 0.2057 | 0.9370 |
| Random Forest | 2017 → 2018 | DoS | -0.1796 | 0.1946 | 0.9075 |
| Random Forest | 2017 → 2018 | Brute Force | 0.0042 | 0.3021 | 0.5882 |
| Random Forest | 2017 → 2018 | Bot | -0.3140 | 0.2399 | 0.9560 |
| Random Forest | 2017 → 2018 | Web Attack | -0.2331 | 0.2517 | 0.7911 |
| Random Forest | 2018 → 2017 | DDoS | -0.1264 | 0.1641 | 0.8451 |
| Random Forest | 2018 → 2017 | DoS | -0.0574 | 0.2495 | 0.6412 |
| Random Forest | 2018 → 2017 | Brute Force | -0.1259 | 0.2899 | 0.7436 |
| Random Forest | 2018 → 2017 | Bot | -0.2151 | 0.3497 | 0.7821 |
| Random Forest | 2018 → 2017 | Web Attack | -0.3070 | 0.1797 | 0.9340 |
| XGBoost | 2017 → 2018 | DDoS | -0.0777 | 0.1907 | 0.8101 |
| XGBoost | 2017 → 2018 | DoS | 0.1253 | 0.1388 | 0.0645 |
| XGBoost | 2017 → 2018 | Web Attack | -0.0996 | 0.2339 | 0.7321 |
| XGBoost | 2018 → 2017 | DDoS | 0.1590 | 0.1658 | 0.0610 |
| XGBoost | 2018 → 2017 | DoS | 0.0147 | 0.1643 | 0.4483 |
| XGBoost | 2018 → 2017 | Bot | 0.1200 | 0.2531 | 0.2009 |
| XGBoost | 2018 → 2017 | Web Attack | 0.1598 | 0.1683 | 0.0590 |
| CatBoost | 2017 → 2018 | DDoS | 0.0752 | 0.1537 | 0.2179 |
| CatBoost | 2017 → 2018 | DoS | 0.1879 | 0.1988 | 0.0630 |
| CatBoost | 2017 → 2018 | Brute Force | -0.2300 | 0.1581 | 0.9570 |
| CatBoost | 2017 → 2018 | Bot | -0.0649 | 0.1105 | 0.7671 |
| CatBoost | 2017 → 2018 | Web Attack | -0.1204 | 0.2116 | 0.7701 |
| CatBoost | 2018 → 2017 | DDoS | -0.1042 | 0.1398 | 0.8516 |
| CatBoost | 2018 → 2017 | DoS | -0.0335 | 0.1724 | 0.6347 |
| CatBoost | 2018 → 2017 | Brute Force | -0.0818 | 0.1641 | 0.7481 |
| CatBoost | 2018 → 2017 | Bot | -0.1567 | 0.2459 | 0.8106 |
| CatBoost | 2018 → 2017 | Web Attack | -0.0640 | 0.1282 | 0.7856 |

No eligible case passed the corrected threshold in the primary direction. In the descriptive reverse direction, LightGBM Bot and Web Attack had raw p < 0.05, with both p-values above 0.0125. The consensus set did not provide a consistent explanation across models.

### Results for the within-target control

| Model | Direction | Class | G within | G old | G dataset | Null 95th percentile | Raw p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 2017 → 2018 | DoS | -0.2024 | 0.0221 | 0.2245 | 0.1613 | 0.9625 |
| LightGBM | 2017 → 2018 | Brute Force | 0.0104 | -0.0966 | -0.1070 | 0.0433 | 0.2489 |
| LightGBM | 2018 → 2017 | DoS | -0.0605 | -0.0477 | 0.0128 | 0.1571 | 0.7766 |
| LightGBM | 2018 → 2017 | Bot | -0.0344 | 0.3203 | 0.3547 | 0.0793 | 0.7446 |
| XGBoost | 2017 → 2018 | DoS | -0.0705 | 0.1253 | 0.1958 | 0.1005 | 0.8306 |
| XGBoost | 2018 → 2017 | DDoS | -0.1345 | 0.1590 | 0.2935 | 0.1250 | 0.9545 |
| XGBoost | 2018 → 2017 | DoS | -0.0396 | 0.0147 | 0.0544 | 0.0417 | 0.8961 |
| CatBoost | 2017 → 2018 | DoS | -0.2562 | 0.1879 | 0.4441 | 0.1162 | 0.9970 |
| CatBoost | 2018 → 2017 | DoS | 0.0651 | -0.0335 | -0.0986 | 0.1122 | 0.1739 |
| Random Forest | 2017 → 2018 | DoS | -0.4845 | -0.1796 | 0.3049 | 0.2167 | 0.9995 |
| Random Forest | 2018 → 2017 | DoS | -0.2592 | -0.0574 | 0.2018 | 0.1527 | 0.9025 |

The thresholds were 0.0125 for LightGBM, 0.0167 for XGBoost, and 0.025 for CatBoost and Random Forest. No case passed. G_within was negative in 9 of 11 eligible cases. For forward DoS, all four models had negative within-target gaps, while three had positive gaps in the original source-versus-target comparison.

### Results for class-specific shifts, round 4

| Model | Direction | Class | G | Null 95th percentile | Raw p |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 2017 → 2018 | DDoS | 0.1340 | 0.1694 | 0.1000 |
| LightGBM | 2017 → 2018 | DoS | 0.3040 | 0.2114 | 0.0050 |
| LightGBM | 2017 → 2018 | Brute Force | -0.3196 | 0.1808 | 0.9990 |
| LightGBM | 2017 → 2018 | Web Attack | 0.3478 | 0.2283 | 0.0010 |
| LightGBM | 2018 → 2017 | DDoS | 0.2009 | 0.2239 | 0.0720 |
| LightGBM | 2018 → 2017 | DoS | 0.3319 | 0.2210 | 0.0020 |
| LightGBM | 2018 → 2017 | Bot | 0.0063 | 0.2735 | 0.5382 |
| LightGBM | 2018 → 2017 | Web Attack | 0.2861 | 0.2984 | 0.0610 |
| Random Forest | 2017 → 2018 | DDoS | 0.2266 | 0.2057 | 0.0375 |
| Random Forest | 2017 → 2018 | DoS | 0.3711 | 0.1946 | 0.0005 |
| Random Forest | 2017 → 2018 | Brute Force | 0.4332 | 0.3021 | 0.0035 |
| Random Forest | 2017 → 2018 | Bot | 0.4459 | 0.2399 | 0.0010 |
| Random Forest | 2017 → 2018 | Web Attack | 0.2331 | 0.2517 | 0.0725 |
| Random Forest | 2018 → 2017 | DDoS | 0.3524 | 0.1641 | 0.0005 |
| Random Forest | 2018 → 2017 | DoS | 0.0321 | 0.2495 | 0.4448 |
| Random Forest | 2018 → 2017 | Brute Force | 0.1035 | 0.2899 | 0.3873 |
| Random Forest | 2018 → 2017 | Bot | 0.3901 | 0.3497 | 0.0300 |
| Random Forest | 2018 → 2017 | Web Attack | -0.0677 | 0.1797 | 0.7611 |
| XGBoost | 2017 → 2018 | DDoS | 0.0954 | 0.1790 | 0.1879 |
| XGBoost | 2017 → 2018 | DoS | 0.1854 | 0.1508 | 0.0215 |
| XGBoost | 2017 → 2018 | Web Attack | 0.0468 | 0.2358 | 0.4078 |
| XGBoost | 2018 → 2017 | DDoS | 0.3124 | 0.1493 | 0.0005 |
| XGBoost | 2018 → 2017 | DoS | 0.1333 | 0.1141 | 0.0285 |
| XGBoost | 2018 → 2017 | Bot | 0.0589 | 0.2703 | 0.3273 |
| XGBoost | 2018 → 2017 | Web Attack | 0.1884 | 0.1683 | 0.0370 |
| CatBoost | 2017 → 2018 | DDoS | 0.2929 | 0.1537 | 0.0005 |
| CatBoost | 2017 → 2018 | DoS | 0.3452 | 0.1988 | 0.0025 |
| CatBoost | 2017 → 2018 | Brute Force | -0.3280 | 0.1581 | 0.9870 |
| CatBoost | 2017 → 2018 | Bot | 0.1057 | 0.1105 | 0.0675 |
| CatBoost | 2017 → 2018 | Web Attack | 0.2809 | 0.2116 | 0.0065 |
| CatBoost | 2018 → 2017 | DDoS | 0.2641 | 0.1398 | 0.0005 |
| CatBoost | 2018 → 2017 | DoS | 0.0359 | 0.1724 | 0.3673 |
| CatBoost | 2018 → 2017 | Brute Force | 0.0548 | 0.1641 | 0.4058 |
| CatBoost | 2018 → 2017 | Bot | 0.1751 | 0.2459 | 0.1449 |
| CatBoost | 2018 → 2017 | Web Attack | -0.0743 | 0.1282 | 0.7916 |

In the primary direction, 2/4 eligible classes passed for LightGBM, 3/5 for Random Forest, 0/3 for XGBoost, and 3/5 for CatBoost. The overall result was partial at both 70% and 60% training. Class-specific shifts were associated with missed-flow attributions for some models and classes. These associations vary and do not establish cause. The tables report eligible cells.

## Experiment records

The origin AUC results come from the findings and diagnostics exports under `results/crossdataset/adversarial_validation/`. The SHAP statistical tables use `shap_evidence/null_position.csv`, `shap_within_target/null_test.csv`, and `shap_round4/null_test.csv` under `results/crossdataset/importance_comparison/`. Relevant implementations under `scripts/` are `adversarial_validation.py`, `diagnose_av.py`, `within_dataset_control.py`, `shap_round2.py`, `shap_round3.py`, `shap_within_target.py`, and `shap_round4.py`.
