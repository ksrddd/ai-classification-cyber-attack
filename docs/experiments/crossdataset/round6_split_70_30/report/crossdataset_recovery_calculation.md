# Cross-dataset Recovery calculation

Recovery measures how much of the gap between the Benign-only baseline and the same model's within-target macro-F1 is recovered by zero-shot transfer. Both protocols use a ratio of seed means.

## Definition and worked example

The primary outcome is seven-class macro-F1, reported as mean ± standard deviation across seeds. Accuracy is secondary because Benign represents approximately 83–88% of each sample.

The Benign-only **floor** is macro-F1 0.1294 on CICIDS2017 and 0.1337 on CSE-CIC-IDS2018. The **ceiling** is the score obtained when the same model family is trained and tested within the target dataset under the same split protocol. Transfer recovery is:

\[
\mathrm{Recovery}=\frac{F1_{transfer}-F1_{floor}}{F1_{ceiling}-F1_{floor}}\times100.
\]

For each split mode, direction, and model, the analysis first averages transfer macro-F1, within-target macro-F1, and the target Benign-only baseline separately across the five seeds. It then applies the formula to those means and rounds Recovery to one decimal place. The inputs are the per-seed scores stored in the CSV, and the calculation uses their means before display rounding. For example, v3 random-split Logistic Regression (2018 → 2017) uses means 0.25564, 0.62434, and 0.12940, giving 25.5%. Averaging five separate per-seed percentages would give 25.4% for that cell. Recalculation from the saved seed rows reproduced all 28 recorded Recovery values per protocol.

A Recovery of 0% matches the Benign-only baseline, and 100% matches the within-target reference. Since that reference varies by model, the experiment reports Recovery together with raw transfer macro-F1.

## Records checked

The calculation is implemented in `gap_table` in `scripts/analyze_crossdataset.py`. Verification used `results.csv` and `summary_gap.csv` from each protocol.
