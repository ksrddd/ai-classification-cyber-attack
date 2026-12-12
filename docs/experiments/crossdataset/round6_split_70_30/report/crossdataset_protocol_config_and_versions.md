# Cross-dataset protocol configuration and software versions

This appendix documents the archived seven-class CICIDS2017 ↔ CSE-CIC-IDS2018 runs. Both protocols used 300,000 sampled flows per dataset with sampling seed 42, two split modes (stratified random and capture-order), and model seeds 42–46. Each protocol included seven classifiers.

## Configuration records and software provenance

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

## Model settings

The model configuration, builder, and preprocessing files are unchanged between the archived repository revisions cited above. The explicitly configured training settings below apply to both protocols.

The archived runner uses a fixed model configuration in both directions. The weighting switch defaults to `none` and the runner leaves it at that setting. The following table records the explicitly configured training parameters, excluding logging and thread settings. Unlisted parameters use estimator defaults. The run seed is applied to each estimator and the nested estimators in Stacking.

| Model | Fixed hyperparameters in protocols v2 and v3 |
|---|---|
| Logistic Regression | L-BFGS, `C=1.0`, `max_iter=1000` |
| Random Forest | `n_estimators=300`, `max_depth=30`, `min_samples_split=5`, `min_samples_leaf=2`, `max_features="sqrt"` |
| XGBoost | `n_estimators=400`, `max_depth=8`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `tree_method="hist"`, `eval_metric="mlogloss"` |
| LightGBM | `n_estimators=400`, `num_leaves=63`, `max_depth=-1`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`. The builder leaves `subsample_freq` at zero, so row bagging is disabled. |
| CatBoost | `iterations=400`, `depth=8`, `learning_rate=0.1`, `loss_function="MultiClass"` |
| MLP | `hidden_layer_sizes=(128, 64)`, ReLU, Adam, `alpha=0.0001`, `batch_size=512`, `learning_rate_init=0.001`, `max_iter=60`, early stopping with a 10% validation fraction and patience of 8 iterations |
| Stacking | Random Forest (150 trees, depth 20), LightGBM (200 trees), and XGBoost (200 trees, depth 6), with remaining base parameters inherited from their standalone rows. The L-BFGS logistic meta-model uses `C=1.0`, `max_iter=500`, three-fold out-of-fold probabilities, and no passthrough. |
