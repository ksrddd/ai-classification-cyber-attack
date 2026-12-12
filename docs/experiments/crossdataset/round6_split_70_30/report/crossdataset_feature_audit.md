# Cross-dataset feature audit

This appendix covers the seven-class transfer experiments between CICIDS2017 and CSE-CIC-IDS2018. Both archives start from the same harmonized 77-column feature schema, including Destination Port. Capture identifiers and ordering metadata are excluded from the predictor matrix.

## Coverage and results

Both protocol v2 and v3 log 20 preprocessor fits each (two split modes × two training corpora × five seeds). Every fit kept the same 69 columns and removed the same eight columns under its constant-or-all-missing training-data filter:

| Feature group | Columns removed |
|---|---|
| Backward bulk statistics | Bwd Avg Bulk Rate, Bwd Avg Bytes/Bulk, Bwd Avg Packets/Bulk |
| Backward TCP flags | Bwd PSH Flags, Bwd URG Flags |
| Forward bulk statistics | Fwd Avg Bulk Rate, Fwd Avg Bytes/Bulk, Fwd Avg Packets/Bulk |

The log records the combined filter, so it does not distinguish the reason for each column. The runner fits exactly one source preprocessor per split/seed/source combination, before its model loop. That preprocessor learns medians and standardization statistics from source training rows, supplies the same 69-column input to all seven estimators, and transforms both test corpora. Each archive contains 280 unique evaluations, covering both within-corpus references and both transfer directions. The 60 representative features in the adversarial-validation audit and the SHAP attribution tables follow a separate duplicate-group reduction.

## Records checked

- `results/crossdataset/protocol_v2/` and `results/crossdataset/protocol_v3/` contain the `corpora.json`, `run.log`, and `results.csv` files for each protocol.
- `scripts/run_crossdataset.py` defines where the preprocessor is fitted and shared. `src/ids2018/preprocessing.py` implements the training-only filter and scaling.
