"""End-to-end checks for the DGX entry points on a tiny synthetic dataset (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dgx import train_dataset
from dgx.common import DgxError
from dgx.datasets_spec import load_dataset, load_spec


def _write_dataset(folder: Path, n: int = 1200, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    labels = rng.choice(["Normal", "DoS", "Exploits", ""], size=n, p=[0.5, 0.2, 0.2, 0.1])
    df = pd.DataFrame({
        "id": np.arange(n),
        "srcip": [f"10.0.0.{i % 250}" for i in range(n)],   # text, not declared
        "proto": rng.choice(["tcp", "udp", "icmp"], size=n),
        "dur": rng.exponential(1.0, size=n),
        "sbytes": rng.integers(0, 10_000, size=n),
        "rate": rng.normal(size=n),
        "const": 1.0,
        "attack_cat": labels,
        "label": (labels != "Normal").astype(int),
    })
    # A signal the models can learn.
    df.loc[df["attack_cat"] == "DoS", "rate"] += 4
    df.loc[df["attack_cat"] == "Exploits", "dur"] += 5
    df["rate"] = df["rate"].astype(object)
    df.loc[3, "rate"] = "inf"
    rare = df.iloc[:3].copy()
    rare["attack_cat"] = "Worms"                      # below min_class_rows
    half = n // 2
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat([df.iloc[:half], rare]).to_csv(folder / "part1.csv", index=False)
    # Second file: leading spaces in the header, like CIC exports.
    second = df.iloc[half:].rename(columns=lambda c: f" {c}")
    second.to_csv(folder / "part2.csv", index=False)


def _write_spec(path: Path, data_dir: Path, **extra) -> Path:
    import yaml

    spec = {
        "name": "toy",
        "data_dir": str(data_dir),
        "files": ["part*.csv"],
        "label_col": "attack_cat",
        "label_fillna": "Normal",
        "drop_cols": ["id", "label"],
        "categorical_cols": ["proto"],
        "min_class_rows": 10,
        **extra,
    }
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


@pytest.fixture()
def toy(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    _write_dataset(data_dir)
    spec = _write_spec(tmp_path / "toy.yaml", data_dir)
    monkeypatch.setattr(train_dataset, "CACHE_DIR", tmp_path / "cache")
    return tmp_path, spec


def test_load_dataset_cleans_as_specified(toy):
    _, spec_path = toy
    data, report = load_dataset(load_spec(spec_path))
    assert set(data["attack_cat"]) == {"Normal", "DoS", "Exploits"}  # blanks filled, Worms dropped
    assert report["classes_dropped_too_rare"] == {"Worms": 3}
    assert "id" not in data.columns and "label" not in data.columns
    assert "proto" in data.columns


def test_train_runs_and_writes_artifacts(toy):
    tmp, spec = toy
    out, mdl = tmp / "out", tmp / "models"
    code = train_dataset.main([
        "--spec", str(spec), "--models", "logistic_regression", "lightgbm", "xgboost",
        "--output-dir", str(out), "--models-dir", str(mdl),
    ])
    assert code == 0
    for name in ("logistic_regression", "lightgbm", "xgboost"):
        assert (out / name / "metrics.json").is_file()
        assert (mdl / f"{name}.joblib").is_file()
    meta = json.loads((mdl / "metadata.json").read_text(encoding="utf-8"))
    assert meta["classes"] == ["DoS", "Exploits", "Normal"]
    assert "srcip" in meta["dropped_columns"]                # undeclared text column
    assert "const" in meta["dropped_columns"]                # constant on train
    status = json.loads((out / "run_status.json").read_text(encoding="utf-8"))
    assert status["state"] == "finished"
    assert "toy" in (out / "model_comparison.md").read_text(encoding="utf-8").splitlines()[0]

    # --resume skips finished models and still exits cleanly.
    code = train_dataset.main([
        "--spec", str(spec), "--models", "logistic_regression", "--resume",
        "--output-dir", str(out), "--models-dir", str(mdl),
    ])
    assert code == 0


def test_saved_preprocessor_scores_new_rows(toy):
    import joblib

    tmp, spec = toy
    mdl = tmp / "models"
    assert train_dataset.main([
        "--spec", str(spec), "--models", "lightgbm",
        "--output-dir", str(tmp / "out"), "--models-dir", str(mdl),
    ]) == 0
    pre = joblib.load(mdl / "preprocessor.joblib")
    model = joblib.load(mdl / "lightgbm.joblib")
    new = pd.DataFrame({"srcip": ["1.2.3.4"], "proto": ["sctp"], "dur": [0.1],
                        "sbytes": [10], "rate": [0.0], "const": [1.0]})
    pred = model.predict(pre.transform(new))                  # unseen 'sctp' -> -1, no crash
    assert pred.shape == (1,)


def test_dry_run_stops_before_training(toy):
    tmp, spec = toy
    out = tmp / "out"
    assert train_dataset.main(["--spec", str(spec), "--dry-run", "--output-dir", str(out),
                               "--models-dir", str(tmp / "m")]) == 0
    assert not (out / "lightgbm").exists()
    assert json.loads((out / "run_status.json").read_text())["state"] == "dry_run_ok"


@pytest.mark.parametrize("extra, message", [
    ({"drop_col": ["x"]}, "unknown key"),
    ({"files": ["nothing*.csv"]}, "no file matches"),
    ({"label_col": "missing"}, "label column"),
    ({"categorical_cols": ["nope"]}, "categorical_cols not in the data"),
    ({"min_class_rows": 1}, "min_class_rows"),
])
def test_bad_specs_fail_with_a_clear_message(tmp_path, extra, message):
    data_dir = tmp_path / "data"
    _write_dataset(data_dir, n=200)
    spec = _write_spec(tmp_path / "bad.yaml", data_dir, **extra)
    with pytest.raises(DgxError, match=message):
        load_dataset(load_spec(spec))


def test_bad_spec_exits_2(tmp_path, monkeypatch):
    monkeypatch.setattr(train_dataset, "CACHE_DIR", tmp_path / "cache")
    spec = _write_spec(tmp_path / "bad.yaml", tmp_path / "does_not_exist")
    assert train_dataset.main(["--spec", str(spec), "--output-dir", str(tmp_path / "o")]) == 2


def test_empty_label_without_fillna_is_refused(tmp_path):
    data_dir = tmp_path / "data"
    _write_dataset(data_dir, n=200)
    spec = _write_spec(tmp_path / "s.yaml", data_dir, label_fillna=None)
    with pytest.raises(DgxError, match="empty label"):
        load_dataset(load_spec(spec))


def test_ids2018_full_wrapper_rejects_owned_flags():
    from dgx import train_ids2018_full

    with pytest.raises(SystemExit):
        train_ids2018_full.main(["--raw-dir", ".", "--sample-size", "5"])


def test_models_flag_is_passed_through_not_read_as_models_dir():
    """Laptop test: argparse took --models as an abbreviation of --models-dir,
    so the job saved into a folder named 'xgboost' and then failed."""
    from dgx.train_ids2018_full import parse_args

    args, rest = parse_args(
        ["--raw-dir", ".", "--models-dir", "m", "--models", "xgboost", "lightgbm"]
    )
    assert args.models_dir == Path("m")
    assert rest == ["--models", "xgboost", "lightgbm"]


def test_passthrough_parsing():
    from dgx.train_ids2018_full import _passthrough_values

    argv = ["--split=temporal", "--models", "xgboost", "lightgbm", "--tune"]
    assert _passthrough_values(argv, "--split") == ["temporal"]
    assert _passthrough_values(argv, "--models") == ["xgboost", "lightgbm"]
    assert _passthrough_values(argv, "--tune") == []
    assert _passthrough_values(argv, "--seed") is None


# ----------------------------------------------------------------------
# Label rules, BOM headers, ${IDS_DATA}, columns skipped at read time
# ----------------------------------------------------------------------
def test_attempted_rule_maps_to_benign_and_is_counted(tmp_path):
    data_dir = tmp_path / "d"
    data_dir.mkdir()
    rows = (["BENIGN"] * 30 + ["DoS Hulk"] * 20 + ["DoS Hulk - Attempted"] * 7
            + ["Web Attack – XSS - Attempted"] * 4 + ["Infiltration"] * 12)
    pd.DataFrame({"x": np.arange(len(rows)), "Attempted Category": -1,
                  "Label": rows}).to_csv(data_dir / "day.csv", index=False)
    spec = _write_spec(
        tmp_path / "s.yaml", data_dir, files=["*.csv"], label_col="Label",
        label_fillna=None, drop_cols=["Attempted Category"], categorical_cols=[],
        label_rules=[{"match": r".*-\s*attempted\s*", "to": "BENIGN"}],
    )
    data, report = load_dataset(load_spec(spec))
    assert data["Label"].value_counts().to_dict() == {
        "BENIGN": 41, "DoS Hulk": 20, "Infiltration": 12}
    assert sum(report["label_rule_changes"].values()) == 11
    assert "Attempted Category" not in data.columns


@pytest.mark.parametrize("rule, message", [
    ({"match": "x"}, "exactly the keys"),
    ({"match": "(", "to": "B"}, "not a valid regex"),
])
def test_bad_label_rules_are_refused(tmp_path, rule, message):
    data_dir = tmp_path / "data"
    _write_dataset(data_dir, n=200)
    spec = _write_spec(tmp_path / "s.yaml", data_dir, label_rules=[rule])
    with pytest.raises(DgxError, match=message):
        load_spec(spec)


def test_bom_header_does_not_hide_a_dropped_column(tmp_path):
    data_dir = tmp_path / "d"
    data_dir.mkdir()
    frame = pd.DataFrame({"id": range(40), "v": np.arange(40.0),
                          "cls": ["a"] * 20 + ["b"] * 20})
    (data_dir / "f.csv").write_bytes(b"\xef\xbb\xbf" + frame.to_csv(index=False).encode())
    spec = _write_spec(tmp_path / "s.yaml", data_dir, files=["f.csv"], label_col="cls",
                       label_fillna=None, drop_cols=["id"], categorical_cols=[])
    data, report = load_dataset(load_spec(spec))
    assert list(data.columns) == ["v", "cls"]
    assert report["dropped_columns"] == ["id"]


def test_ids_data_variable_and_recursive_glob(tmp_path, monkeypatch):
    nested = tmp_path / "root" / "nf" / "hash123" / "data"
    nested.mkdir(parents=True)
    pd.DataFrame({"v": range(30), "Attack": ["Benign"] * 15 + ["DoS"] * 15}).to_csv(
        nested / "NF-X-v3.csv", index=False)
    monkeypatch.setenv("IDS_DATA", str(tmp_path / "root"))
    spec = _write_spec(tmp_path / "s.yaml", "${IDS_DATA}/nf", files=["**/NF-X-v3.csv"],
                       label_col="Attack", label_fillna=None, drop_cols=[],
                       categorical_cols=[])
    data, _ = load_dataset(load_spec(spec))
    assert len(data) == 30


def test_unset_variable_in_data_dir_is_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    spec = _write_spec(tmp_path / "s.yaml", "${NOT_SET_ANYWHERE}/x")
    with pytest.raises(DgxError, match="NOT_SET_ANYWHERE"):
        load_spec(spec)


def test_label_in_drop_cols_is_refused(tmp_path):
    data_dir = tmp_path / "data"
    _write_dataset(data_dir, n=200)
    spec = _write_spec(tmp_path / "s.yaml", data_dir, drop_cols=["attack_cat"])
    with pytest.raises(DgxError, match="label column"):
        load_dataset(load_spec(spec))


def test_every_shipped_spec_parses(monkeypatch, tmp_path):
    monkeypatch.setenv("IDS_DATA", str(tmp_path))
    specs = sorted(Path("dgx/datasets").glob("*.yaml"))
    assert len(specs) >= 13
    for path in specs:
        spec = load_spec(path)
        assert spec.label_col not in spec.drop_cols, path.name
        assert not set(spec.categorical_cols) & set(spec.drop_cols), path.name


# The 34 labels seen in CICIoT2023 Merged01.csv (checked 2026-12-09).
_CICIOT_34 = [
    "DDOS-ICMP_FLOOD", "DDOS-UDP_FLOOD", "DDOS-TCP_FLOOD", "DDOS-PSHACK_FLOOD",
    "DDOS-RSTFINFLOOD", "DDOS-SYN_FLOOD", "DDOS-SYNONYMOUSIP_FLOOD", "DOS-UDP_FLOOD",
    "DOS-TCP_FLOOD", "DOS-SYN_FLOOD", "BENIGN", "MIRAI-GREETH_FLOOD", "MIRAI-UDPPLAIN",
    "MIRAI-GREIP_FLOOD", "DDOS-ICMP_FRAGMENTATION", "VULNERABILITYSCAN",
    "MITM-ARPSPOOFING", "DDOS-ACK_FRAGMENTATION", "DDOS-UDP_FRAGMENTATION",
    "DNS_SPOOFING", "RECON-HOSTDISCOVERY", "RECON-OSSCAN", "RECON-PORTSCAN",
    "DOS-HTTP_FLOOD", "DDOS-HTTP_FLOOD", "DDOS-SLOWLORIS", "DICTIONARYBRUTEFORCE",
    "BROWSERHIJACKING", "SQLINJECTION", "COMMANDINJECTION", "XSS", "BACKDOOR_MALWARE",
    "RECON-PINGSWEEP", "UPLOADING_ATTACK",
]


def test_ciciot2023_8class_groups_every_label(monkeypatch, tmp_path):
    from dgx.datasets_spec import clean_labels

    monkeypatch.setenv("IDS_DATA", str(tmp_path))
    spec = load_spec(Path("dgx/datasets/ciciot2023_8class.yaml"))
    grouped, _ = clean_labels(pd.Series(_CICIOT_34), spec)
    mapping = dict(zip(_CICIOT_34, grouped))
    assert set(grouped) == {"BENIGN", "DDoS", "DoS", "Mirai", "Recon", "Spoofing",
                            "Web", "BruteForce"}
    assert mapping["DDOS-SYN_FLOOD"] == "DDoS"
    assert mapping["DOS-SYN_FLOOD"] == "DoS"
    assert mapping["VULNERABILITYSCAN"] == "Recon"
    assert mapping["DNS_SPOOFING"] == "Spoofing"
    assert mapping["BACKDOOR_MALWARE"] == "Web"


# ----------------------------------------------------------------------
# Zip extraction
# ----------------------------------------------------------------------
def _make_zip(path: Path, members: dict[str, bytes]) -> None:
    import zipfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def test_extract_flattens_skips_junk_and_is_idempotent(tmp_path, monkeypatch):
    from dgx import extract_datasets as ex

    src, dest = tmp_path / "Dataset", tmp_path / "out"
    _make_zip(src / "03_CIC-DDoS2019" / "CIC-DDoS2019_CSV-03-11.zip", {
        "03-11/Portmap.csv": b"a,Label\n1,BENIGN\n",
        "03-11/.~lock.UDPLag.csv#": b"lock",
    })
    args = ["--src", str(src), "--dest", str(dest), "--only", "cicddos2019_0311"]
    assert ex.main(args) == 0
    out = dest / "cicddos2019" / "03-11"
    assert (out / "Portmap.csv").is_file()
    assert not (out / ".~lock.UDPLag.csv#").exists()
    assert (out / ex.MARKER).is_file()
    assert not list(dest.rglob(".partial_*"))

    # Second run: already done, nothing is touched.
    stamp = (out / "Portmap.csv").stat().st_mtime_ns
    assert ex.main(args) == 0
    assert (out / "Portmap.csv").stat().st_mtime_ns == stamp


def test_extract_refuses_path_traversal(tmp_path):
    from dgx import extract_datasets as ex

    src, dest = tmp_path / "Dataset", tmp_path / "out"
    _make_zip(src / "07_ToN_IoT" / "ToN_IoT_Train_Test_datasets_and_ReadMe.zip",
              {"../../evil.csv": b"x"})
    assert ex.main(["--src", str(src), "--dest", str(dest), "--only", "ton_iot"]) == 1
    assert not (tmp_path / "evil.csv").exists()
    assert not (dest / "ton_iot").exists()


def test_extract_missing_source_with_only_is_a_setup_error(tmp_path):
    from dgx import extract_datasets as ex

    (tmp_path / "Dataset").mkdir()
    assert ex.main(["--src", str(tmp_path / "Dataset"), "--dest", str(tmp_path / "o"),
                    "--only", "ciciot2023"]) == 2


def test_extract_verifies_bagit_sha1(tmp_path):
    import hashlib

    from dgx import extract_datasets as ex

    payload = b"FLOW,Label,Attack\n1,0,Benign\n"
    good = hashlib.sha1(payload).hexdigest()
    src, dest = tmp_path / "Dataset", tmp_path / "out"
    zip_path = src / "05_UQ_NetFlow_v3" / "NF-BoT-IoT-v3.zip"
    _make_zip(zip_path, {"bag/data/NF-BoT-IoT-v3.csv": payload,
                         "bag/manifest-sha1.txt": f"{good}  data/NF-BoT-IoT-v3.csv\n".encode()})
    args = ["--src", str(src), "--dest", str(dest), "--only", "nf_bot_iot_v3", "--verify"]
    assert ex.main(args) == 0

    zip_path.unlink()
    _make_zip(zip_path, {"bag/data/NF-BoT-IoT-v3.csv": payload + b"tampered",
                         "bag/manifest-sha1.txt": f"{good}  data/NF-BoT-IoT-v3.csv\n".encode()})
    assert ex.main(args + ["--force"]) == 1


def test_bagit_manifest_cannot_point_outside_its_bag(tmp_path):
    from dgx import extract_datasets as ex

    bag = tmp_path / "bag"
    bag.mkdir()
    (tmp_path / "outside.txt").write_bytes(b"not part of the bag")
    (bag / "manifest-sha1.txt").write_text("0" * 40 + "  ../outside.txt\n", encoding="utf-8")
    with pytest.raises(DgxError, match="outside the bag"):
        ex.verify_bagit(tmp_path)


def test_safe_target_refuses_sibling_folder_with_same_prefix(tmp_path):
    from dgx import extract_datasets as ex

    base = tmp_path / "tmp"
    base.mkdir()
    (tmp_path / "tmp2").mkdir()
    assert ex._safe_target(base, "a/b.csv", "") == (base / "a" / "b.csv").resolve()
    for bad in ["../tmp2/x.csv", "/etc/x", "C:/x.csv", "a/../../tmp2/x.csv"]:
        with pytest.raises(DgxError, match="unsafe path"):
            ex._safe_target(base, bad, "")


# ----------------------------------------------------------------------
# Fixes from the 2026-12-01 recheck
# ----------------------------------------------------------------------
def test_mixed_number_blank_column_becomes_float_and_caches(tmp_path, monkeypatch):
    """UNSW-NB15's ct_ftp_cmd holds '0', '1' and ' ': Parquet refused it."""
    data_dir = tmp_path / "d"
    data_dir.mkdir()
    n = 60
    lines = ["v,ct_ftp_cmd,name,cls"]
    for i in range(n):
        cmd = " " if i % 3 else str(i % 2)
        lines.append(f"{i},{cmd},host{i % 7},{'a' if i < n // 2 else 'b'}")
    (data_dir / "f.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    spec_path = _write_spec(tmp_path / "s.yaml", data_dir, files=["f.csv"], label_col="cls",
                            label_fillna=None, drop_cols=[], categorical_cols=[])
    monkeypatch.setattr(train_dataset, "CACHE_DIR", tmp_path / "cache")
    data, report = train_dataset.load_cached(load_spec(spec_path), rebuild=False)
    assert data["ct_ftp_cmd"].dtype == np.float32
    assert data["ct_ftp_cmd"].isna().sum() == sum(1 for i in range(n) if i % 3)
    assert report["coerced_to_numeric"] == ["ct_ftp_cmd"]
    assert pd.api.types.is_string_dtype(data["name"])          # real text stays text
    assert (tmp_path / "cache" / "toy_clean.parquet").is_file()  # the cache was written
    again, _ = train_dataset.load_cached(load_spec(spec_path), rebuild=False)
    pd.testing.assert_frame_equal(data, again, check_dtype=False)


def test_categorical_with_missing_values_does_not_crash():
    from dgx.generic_preprocessor import MISSING, GenericPreprocessor

    X = pd.DataFrame({"proto": ["tcp", None, "udp", "tcp", np.nan, "udp"] * 5,
                      "x": np.arange(30, dtype=float)})
    pre = GenericPreprocessor(categorical_cols=["proto"]).fit(X)
    assert MISSING in pre.category_maps["proto"]
    out = pre.transform(pd.DataFrame({"proto": [None, "icmp"], "x": [1.0, 2.0]}))
    assert out.shape == (2, 2) and np.isfinite(out).all()


def test_numeric_share_ignores_blanks_and_dashes():
    from dgx.datasets_spec import numeric_share

    assert numeric_share(pd.Series([" ", " ", "-", "3", "4"])) == 1.0
    assert numeric_share(pd.Series(["10.0.0.1", "10.0.0.2", "5"])) < 0.5
    assert numeric_share(pd.Series(["", "-", None])) == 1.0


def test_visible_gpu_ids_keeps_real_ids(monkeypatch):
    from dgx.common import visible_gpu_ids

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert visible_gpu_ids() == ["3", "5"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,-1,4")
    assert visible_gpu_ids() == ["2"]          # CUDA stops at the first invalid id
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert visible_gpu_ids() == []


def test_preflight_tests_each_gpu_in_its_own_process(monkeypatch):
    import subprocess

    from dgx import preflight

    seen = []

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        seen.append(env["CUDA_VISIBLE_DEVICES"])
        payload = {"checks": {"xgboost_cuda_fit": {"passed": True, "detail": "ok"},
                              "catboost_gpu_fit": {"passed": True, "detail": "ok"}}}
        return subprocess.CompletedProcess(cmd, 0, "RESULT " + json.dumps(payload), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    checks = preflight.check_gpu_fit(["4", "7"])
    assert seen == ["4", "7"]
    assert [c.name for c in checks] == ["gpu4:xgboost_cuda_fit", "gpu4:catboost_gpu_fit",
                                        "gpu7:xgboost_cuda_fit", "gpu7:catboost_gpu_fit"]
    assert all(c.status == "PASS" for c in checks)


def test_sigterm_becomes_keyboard_interrupt_and_status_says_interrupted(tmp_path):
    import signal

    from dgx.common import install_sigterm_handler, run_status

    previous = signal.getsignal(signal.SIGTERM)
    try:
        install_sigterm_handler()
        status_file = tmp_path / "run_status.json"
        with pytest.raises(KeyboardInterrupt):
            with run_status(status_file):
                signal.raise_signal(signal.SIGTERM)
        assert json.loads(status_file.read_text(encoding="utf-8"))["state"] == "interrupted"
    finally:
        signal.signal(signal.SIGTERM, previous)
