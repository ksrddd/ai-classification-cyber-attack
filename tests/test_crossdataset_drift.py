"""Regression checks for the explanation drift and label-free pilot."""

from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import Table
from pyarrow.parquet import ParquetFile, write_table

from scripts.run_explanation_drift import capture_windows, rank_drift, read_selected, soft_macro_f1


def test_windows_sort_within_capture_and_never_need_labels() -> None:
    metadata = pd.DataFrame({"capture": ["A", "B", "A", "A", "B", "A"],
                             "order": [4, 3, 1, 3, 1, 2]})
    windows = capture_windows(metadata, window_count=2, sample_size=10)

    assert windows == {
        ("A", 1): [2, 5], ("A", 2): [0, 3],
        ("B", 1): [4], ("B", 2): [1],
    }


def test_rank_drift_marks_constant_profiles_as_undefined() -> None:
    assert rank_drift(np.array([0., 0., 0.]), np.array([1., 3., 2.]), 2) == (None, None)
    assert rank_drift(np.array([1., 2., 3.]), np.array([3., 2., 1.]), 2) == (-1.0, 1 / 3)


def test_soft_macro_f1_uses_expected_confusion_counts() -> None:
    probabilities = np.array([0.9, 0.6, 0.2, 0.3])
    # From the predicted attack rows, E[TP] = 1.5 and E[FP] = 0.5.
    # From the predicted benign rows, E[FN] = 0.5 and E[TN] = 1.5.
    assert soft_macro_f1(probabilities) == 0.75


def test_parquet_projection_keeps_features_and_labels_in_the_same_row_order(tmp_path: Path) -> None:
    path = tmp_path / "flows.parquet"
    write_table(Table.from_pydict({"feature": [10, 20, 30, 40], "Label": ["a", "b", "c", "d"]}),
                path, row_group_size=2)
    file = ParquetFile(path)
    positions = np.array([0, 3])

    assert read_selected(file, positions, ["feature"]).to_dict("list") == {"feature": [10, 40]}
    assert read_selected(file, positions, ["Label"]).to_dict("list") == {"Label": ["a", "d"]}


def test_capture_date_filter_preserves_original_parquet_positions() -> None:
    from scripts.run_explanation_drift import metadata_for_capture_dates

    timestamps = pd.Series(["14/02/2018 08:00:00", "05/01/1970 03:01:17", "15/02/2018 08:00:00"])
    metadata = metadata_for_capture_dates(timestamps, ["02-14-2018.csv", "02-15-2018.csv"])

    assert metadata.index.tolist() == [0, 2]
    assert metadata.capture.tolist() == ["2018-02-14", "2018-02-15"]


def test_domain_auc_is_undefined_without_two_sized_origin_partitions() -> None:
    from scripts.run_explanation_drift import domain_auc

    assert domain_auc(np.zeros((1, 2)), np.ones((1, 2))) is None


def test_unsw_capture_sessions_keep_an_overnight_run_together() -> None:
    from scripts.run_unsw_holdout import capture_metadata

    times = pd.Series(["18/02/2015 12:00:00 AM", "22/01/2015 08:00:00 AM",
                       "17/02/2015 11:59:59 PM"])
    metadata = capture_metadata(times)
    assert metadata.capture.tolist() == ["2015-02-17", "2015-01-22", "2015-02-17"]


def test_unsw_csv_projects_selected_rows_without_the_label_column(tmp_path: Path) -> None:
    from scripts.run_unsw_holdout import read_csv_positions

    path = tmp_path / "flows.csv"
    path.write_text("Feature,Label\n10,benign\n20,attack\n30,attack\n40,benign\n")
    positions = np.array([1, 3])
    assert read_csv_positions(path, positions, ["Feature"], chunksize=2).to_dict("list") == {
        "Feature": [20, 40],
    }
    assert read_csv_positions(path, positions, ["Label"], chunksize=2).to_dict("list") == {
        "Label": ["attack", "benign"],
    }


def test_label_shift_estimate_reconstructs_known_binary_confusion() -> None:
    from scripts.run_f1_estimator_comparison import label_shift_estimate

    prevalence, score = label_shift_estimate(0.26, 0.90, 0.10)
    np.testing.assert_allclose(prevalence, 0.20)
    np.testing.assert_allclose(score, 0.18 / 0.46 + 0.72 / 1.54)
    assert label_shift_estimate(0.26, 0.10, 0.10) == (None, None)


def test_dataset_holdout_excludes_both_endpoints_from_meta_training() -> None:
    from scripts.run_f1_dataset_holdout import dataset_fold

    frame = pd.DataFrame({"source": ["a", "b", "c", "a"], "target": ["b", "c", "a", "c"]})
    training, testing = dataset_fold(frame, "c")
    assert training.index.tolist() == [0]
    assert testing.index.tolist() == [1, 3]
