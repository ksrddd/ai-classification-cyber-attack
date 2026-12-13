"""Write the Thai v4 verification report from the verified CSVs."""
from __future__ import annotations

import json
import platform

import matplotlib
import numpy as np
import pandas as pd
import scipy

from analyze_v4_verify import FIGURES, LABELS, METHODS, METRICS, OUTPUT, SHORT, TABLES, table

PANELS = ["chronological", "mixed", "row_order_sensitivity", "all_panels"]
PANEL_LABELS = ["Chronological", "Mixed", "Row order (CIC17)", "รวมทุกแผง"]
METRIC_LABELS = {"attack_recall": "Recall", "fpr": "FPR", "balanced_accuracy": "BA"}

FEATURES = [
    ("Ridge และ Ridge + drift", "raw_attack_recall / raw_fpr",
     "ใช้ p = 1 − P(Benign) เป็นความน่าจะเป็น Attack ใน soft confusion counts แล้วคำนวณ Recall หรือ FPR",
     "run_testbed_loto_v4.py:108–118, 124–130, 154"),
    ("Ridge และ Ridge + drift", "sigmoid_attack_recall / sigmoid_fpr",
     "ใช้ p หลังปรับด้วย LogisticRegression บน logit(p) ที่ fit บน source validation ใช้ hard decision ชุดเดิม",
     "run_testbed_loto_v4.py:124–136, 154"),
    ("Ridge และ Ridge + drift", "bbse_attack_recall / bbse_fpr",
     "ใช้ source TPR/FPR และ prevalence จาก BBSE คำนวณ rates ถ้า denominator เป็นศูนย์ให้ N/A",
     "run_testbed_loto_v4.py:108–112, 150–155"),
    ("Ridge และ Ridge + drift", "pred_attack_rate",
     "สัดส่วน hard decisions ที่ p ≥ 0.5",
     "run_testbed_loto_v4.py:124–130, 150–160"),
    ("Ridge + drift", "domain_auc",
     "ROC AUC ของตัวจำแนก source/target จากข้อมูลตัวอย่างขนาดเท่ากันและแยกประเมิน origin label",
     "run_explanation_drift.py:261–276"),
    ("Ridge + drift", "mmd2",
     "MMD² แบบ biased ใช้ RBF kernel และ median ของระยะกำลังสองที่เป็นบวกจากตัวอย่างรวม",
     "run_explanation_drift.py:248–258"),
    ("Ridge + drift", "mean_conf", "ค่าเฉลี่ย max(p, 1 − p) ในหน้าต่าง",
     "run_testbed_loto_v4.py:159–162"),
    ("Ridge + drift", "atc",
     "สัดส่วน confidence ที่ถึง threshold ซึ่งใช้ quantile ระดับ 1 − accuracy ของ source validation",
     "run_testbed_loto_v4.py:136, 159–162"),
    ("Ridge + drift", "shap_rank_dist",
     "1 − Spearman ของโปรไฟล์ค่าเฉลี่ย |SHAP| ที่ฝั่งต้นทางและฝั่งหน้าต่าง",
     "run_testbed_loto_v4.py:139–164; run_explanation_drift.py:84–93"),
    ("Ridge + drift", "shap_top10_dist",
     "1 − Jaccard ระหว่างชุดฟีเจอร์ SHAP ที่มีค่าเฉลี่ยเป็นบวกและติดอันดับสูงสุดไม่เกิน 10 ตัว",
     "run_testbed_loto_v4.py:139–164; run_explanation_drift.py:84–100"),
]


def load(name: str) -> pd.DataFrame:
    """Load a generated table with missing numeric values left undefined."""
    return pd.read_csv(TABLES / f"{name}.csv")


def f(value: float, digits: int = 4) -> str:
    """Format a numeric result or an undefined value."""
    return "N/A" if pd.isna(value) else f"{value:.{digits}f}"


def md(columns: list, rows: list) -> str:
    """Build a Markdown table."""
    output = [columns, ["---"] * len(columns), *rows]
    assert all(len(row) == len(columns) for row in output)
    return "\n".join("| " + " | ".join(str(cell).replace("|", "&#124;") for cell in row) + " |" for row in output)


def pooled(name: str) -> pd.DataFrame:
    """Return one row per reported pooled grouping and its values."""
    return load(name).query("scope == 'pooled'")


def chart_index() -> str:
    """Link each panel's figures at both requested levels."""
    rows = []
    for panel, label in zip(PANELS[:3], PANEL_LABELS[:3]):
        for scope in ("direction", "testbed"):
            specs = [("boxplot", "attack_recall", "Recall"), ("boxplot", "fpr", "FPR"),
                     ("scatter", "attack_recall", "Recall"), ("scatter", "fpr", "FPR"),
                     ("attack_fraction", "attack_fraction", "Actual vs predicted")]
            links = []
            for kind, metric, title in specs:
                name = f"{kind}_{panel}_{scope}_{metric}.png"
                assert (FIGURES / name).is_file(), name
                links.append(f"[{title}](figures/{name})")
            rows.append([label, scope, *links])
    return md(["แผง", "ระดับ", "Boxplot Recall", "Boxplot FPR", "Scatter Recall",
               "Scatter FPR", "Attack fraction"], rows)


def main() -> None:
    """Create the report, its feature table and exact verification commands."""
    table("ridge_features", pd.DataFrame(FEATURES, columns=["variant", "feature", "definition_th", "original_code"]))
    integrity = load("integrity")
    checksums = integrity.query("check == 'original_manifest'")
    checksum_count = int(checksums.status.eq("OK").sum())
    failed = integrity[integrity.status.ne("OK")]
    config_status = ("แฮชของ config ตรงทั้งไฟล์ `config.sha256` และ config ใน commit ต้นทาง"
                     if failed[failed.check.ne("original_manifest")].empty else
                     "พบหลักฐานแฮชของ config ที่ไม่ตรง ดูแถว FAIL ใน CSV ผลตรวจ")
    source_manifest = OUTPUT / "submission" / "SHA256SUMS_submission.txt"
    package_count = len(source_manifest.read_text().splitlines())
    config = json.loads((OUTPUT / "submission/config.json").read_text())
    width = config["window_size"]
    sel = load("window_selection")
    chosen = load("ordered_membership_check")
    mixed = load("mixed_membership_check")
    overlap = chosen.query("panel == 'chronological' and n_before_latest_train > 0")
    sel_table = md(["ชุดข้อมูล", "Capture", "แถว test", "บล็อกเต็ม", "ใช้", "เว้นตามระยะ", "แถวเศษ"],
                   [[SHORT[r.dataset], r.n_captures, r.test_rows, r.eligible, r.used, r.skipped,
                     r.remainder_rows] for r in sel.itertuples()])
    near = pooled("near_all_benign_counts").set_index("panel")
    near_table = md(["แผง", "ทั้งหมด", "ทาย Attack <1%", "เหลือ"],
                    [[label, near.loc[p].n_windows, near.loc[p].n_low, near.loc[p].n_remaining]
                     for p, label in zip(PANELS, PANEL_LABELS)])
    dist = pooled("distribution").query("panel == 'chronological'")
    dist_table = md(["มาตรวัด", "ชุดค่า", "n", "Min", "Median", "Max"],
                    [[METRIC_LABELS[r.metric], "ค่าจริง" if r.series == "actual" else "Ridge",
                      r.n, f(r.min), f(r.median), f(r.max)] for r in dist.itertuples()])
    pair = pooled("ridge_paired").query("panel == 'chronological' and scenario == 'predicted_attack_ge_1pct'")
    pair_table = md(["มาตรวัด", "เทียบกับ", "n คู่", "MAE Ridge", "MAE ฐาน", "Δ MAE"],
                    [[METRIC_LABELS[r.metric], LABELS[r.comparison], r.n_paired, f(r.ridge_mae),
                      f(r.comparison_mae), f(r.delta_mae)] for r in pair.itertuples()])
    metrics = pooled("metrics").set_index(["panel", "method", "metric"])
    metric_rows = []
    for p, label in zip(PANELS, PANEL_LABELS):
        for method in METHODS:
            fields = []
            for metric in METRICS:
                row = metrics.loc[p, method, metric]
                fields.extend([row.n_paired, f(row.mae), f(row.spearman)])
            metric_rows.append([label, LABELS[method], *fields])
    metrics_table = md(["แผง", "วิธี", "Recall n", "MAE", "ρ", "FPR n", "MAE", "ρ"], metric_rows)
    bbse = pooled("bbse_coverage").set_index("panel")
    bbse_table = md(["แผง", "ทั้งหมด", "ได้ prevalence", "ได้ Recall", "ได้ FPR", "ได้ทั้งคู่",
                     "ต่ำกว่า 0¹", "สูงกว่า 1¹", "p ที่บันทึก = 0", "ใกล้ขอบ¹", "Singular", "Fallback"],
                    [[label, r.n_windows, r.prevalence_defined, r.recall_defined, r.fpr_defined, r.both_defined,
                      r.outside_below, r.outside_above, r.boundary_0, r.near_boundary,
                      r.singular_or_near_singular, r.fallback]
                     for label, r in zip(PANEL_LABELS, (bbse.loc[p] for p in PANELS))])
    example_a, example_b = list(load("bbse_examples").itertuples())
    clip = load("ridge_clip_bounds").groupby(["panel", "estimator", "metric"], as_index=False)[
        ["n_windows", "n_at_zero", "n_at_one", "clip_count_upper_bound"]].sum()
    clip = clip[clip.metric.isin(METRICS)]
    clip_table = md(["แผง", "วิธี", "มาตรวัด", "N", "จบที่ 0", "จบที่ 1", "จำนวน clip ที่เป็นไปได้"],
                    [[r.panel, "Ridge" if r.estimator == "ridge_no_drift" else "Ridge + drift",
                      METRIC_LABELS[r.metric], r.n_windows, r.n_at_zero, r.n_at_one,
                      f"0–{r.clip_count_upper_bound}" if r.clip_count_upper_bound else "0"]
                     for r in clip.itertuples()])
    support = load("support_sensitivity")
    support_rows = []
    for label, filt in (("Chronological รวม", "scope == 'pooled'"),
                        ("Chronological NF-BoT", "scope == 'heldout_testbed' and heldout_testbed == 'NF-BoT'")):
        block = support.query("panel == 'chronological'").query(filt)
        for (threshold, metric), subset in block.groupby(["minimum_class_support", "metric"]):
            row = subset.set_index("method").loc[METHODS]
            support_rows.append([label, threshold, METRIC_LABELS[metric], row.n_windows.iloc[0],
                                 *[f(x) for x in row.mae]])
    support_table = md(["ขอบเขต", "ขั้นต่ำต่อคลาส", "มาตรวัด", "เหลือ",
                        *[LABELS[m] for m in METHODS]], support_rows)
    bot = load("nf_bot_window_support").query("panel == 'chronological'")
    bot_by_window = bot.groupby(["window_id", "n_attack", "n_benign"], as_index=False).agg(
        n_directions=("source", "size"), n_pred_attack_lt_1pct=("low_pred_attack", "sum"),
    )
    table("nf_bot_chronological_by_window", bot_by_window)
    bot_table = md(["Window ID", "Attack", "Benign", "จำนวนทิศทางที่ทาย Attack <1%"],
                   [[r.window_id, r.n_attack, r.n_benign, r.n_pred_attack_lt_1pct]
                    for r in bot_by_window.itertuples()])
    bot_fpr = support.query(
        "scope == 'heldout_testbed' and heldout_testbed == 'NF-BoT' and panel == 'chronological' "
        "and minimum_class_support == 0 and metric == 'fpr'"
    ).set_index("method")
    intervals = load("original_ridge_intervals").query("panel == 'chronological'")
    interval_table = md(["มาตรวัด", "เทียบกับ", "Testbeds", "Δ MAE แบบให้น้ำหนักแต่ละ testbed เท่ากัน", "95% CI เดิม"],
                        [[METRIC_LABELS[r.metric], LABELS[r.comparison], r.n_clusters, f(r.delta_cluster_mean),
                          f"[{f(r.ci_low)}, {f(r.ci_high)}]"] for r in intervals.itertuples()])

    report = f"""# ตรวจสอบผล Cross-dataset IDS v4

ตรวจ commit `{(OUTPUT / "submission/source_commit.txt").read_text().strip()}` โดยอ่านผลเดิมและสร้างหน้าต่างจาก metadata ซ้ำเพื่อยืนยันสมาชิก การคำนวณ MAE และ sensitivity ใช้ค่าทำนายที่บันทึกไว้ ไม่มีการ fit หรือเลือก hyperparameter ใหม่

## 1. ชุดไฟล์สำหรับอาจารย์และ SHA-256

ไฟล์เดิมตรงกับ SHA-256 **{checksum_count}/{len(checksums)}** รายการ {config_status} ชุดส่งตรวจมี **{package_count} ไฟล์ที่ลงแฮช** พร้อม manifest สำหรับตรวจในโฟลเดอร์ชุดส่ง

- [ชุดไฟล์สำหรับอาจารย์](submission/) และ [SHA-256 ของชุดส่ง](submission/SHA256SUMS_submission.txt) แฮชครอบคลุมไฟล์เนื้อหาทั้งหมด ไฟล์ manifest ใช้ตรวจไฟล์เหล่านั้น
- [ผลตรวจแฮชรายไฟล์](tables/integrity.csv) และ [ผลตรวจตาราง Recall/FPR เดิม](tables/published_metrics_check.csv) คำนวณจำนวนคู่และ MAE ซ้ำจากค่าทำนายเดิมตรงครบ {len(load("published_metrics_check"))} แถว
- โค้ดใน `submission/configs/` และ `submission/scripts/` ดึงจาก Git object ของ commit ข้างต้นและมีไฟล์พึ่งพาหลักใน `submission/src/` สำหรับอ้างบรรทัด ข้อมูลดิบและ dependency ที่การทดลองเดิมต้องใช้ระบุใน [reproducibility.md เดิม](submission/reproducibility.md)
- `config.sha256` และ `SHA256SUMS.txt` เดิมอ้าง path จาก root ของ repo คำสั่งในชุดส่งใช้ `SHA256SUMS_submission.txt` ซึ่งอ้างตำแหน่งภายใน `submission/`

## 2. วิธีเลือกหน้าต่าง chronological

สร้างบล็อกเต็มจาก test pool ที่เรียงภายใน capture เลือกได้ครบ 8 หน้าต่างต่อชุดจาก {sel.eligible.min()}–{sel.eligible.max()} บล็อกที่เข้าเงื่อนไข ยืนยันสมาชิกและลำดับครบ **{len(chosen)} หน้าต่าง / {len(chosen) * width:,} membership rows** ซึ่งรวม 8 หน้าต่าง row-order ของ CIC17 ตรวจสมาชิกหน้าต่าง mixed เพิ่มอีก **{len(mixed)} หน้าต่าง / {mixed.n.sum():,} membership rows**

1. สร้าง cohort 300,000 แถวต่อชุดด้วย seed 42 โดย CIC17/18 สุ่มตามคลาสและเก็บคลาสหายากตามโควตา CIC-UNSW สุ่มหลังกัน 16,000 ตำแหน่งตามทะเบียนเดิม ส่วน NetFlow สุ่มตำแหน่งจาก CSV โดยไม่คืนแถว สำหรับ CIC18 ใช้เฉพาะวันใน capture sidecar ซึ่งตัดออก 14 แถว ส่วน CIC17 ใช้ shared-seven และตัด 90,705 แถวที่ map ไม่ได้ ตัวกรองเหล่านี้เกิดก่อนสร้างหน้าต่าง [audit_testbed_loto_v4.py:96–131, 141–174](submission/scripts/audit_testbed_loto_v4.py#L96) · [sampling.py:80–106](submission/src/crossdataset/sampling.py#L80)
2. แบ่งราว 70/30 ภายใน `capture × class` ตามเวลา ใช้ช่วงท้ายเป็น test pool กลุ่มที่มีแถวเดียวใช้เป็น train ในกรณีเวลาเท่ากัน split ใช้ stable sort ตามลำดับ cohort ส่วนขั้นสร้างหน้าต่างใช้ `row_id` เป็นตัวตัดสินเมื่อเวลาเท่ากัน ตัว split รับ seed ไว้บันทึกและไม่มีการสุ่ม [splits.py:73–121](submission/src/crossdataset/splits.py#L73) · [audit_testbed_loto_v4.py:205–226](submission/scripts/audit_testbed_loto_v4.py#L205)
3. เรียงชื่อ capture ก่อน แล้วเรียงแถว test ในแต่ละ capture ด้วย `(order, row_id)` CIC18 ใช้ `Timestamp` และวันที่จาก sidecar ส่วน CIC-UNSW แยก session เมื่อ timestamp ห่างอย่างน้อยหนึ่งวัน ทั้งสองเก็บ order หน่วย ns ส่วน NetFlow ใช้ `FLOW_START_MILLISECONDS` หน่วย ms และให้แต่ละชุดเป็นหนึ่ง capture [run_explanation_drift.py:152–160](submission/scripts/run_explanation_drift.py#L152) · [run_unsw_holdout.py:41,70–76](submission/scripts/run_unsw_holdout.py#L70) · [run_netflow_v3.py:27](submission/scripts/run_netflow_v3.py#L27) · [audit_testbed_loto_v4.py:101–108,125–128,173](submission/scripts/audit_testbed_loto_v4.py#L101)
4. เริ่มที่แถว test แรกของแต่ละ capture เดินทีละ 2,000 แถวเป็นบล็อกเต็มและทิ้งเศษท้าย capture จากนั้นรวมบล็อกเข้าลิสต์ตามลำดับ ใช้ `k = min(N, 8)` และเลือก index ฐานศูนย์ `floor((i + 0.5) × N / k)` สำหรับ `i = 0,…,k−1` บล็อกที่เหลือถูกเว้นตามตำแหน่งโดยไม่มีเกณฑ์ Attack prevalence หรือ RNG ในขั้นนี้ [audit_testbed_loto_v4.py:177–188](submission/scripts/audit_testbed_loto_v4.py#L177)
5. **CICIDS2017** ไม่มี timestamp ใน parquet ที่ใช้งาน จึงแบ่งตาม `source_file` แล้วเรียงด้วย `_row_index` จากตำแหน่ง CSV เดิม หน้าต่างอยู่ใน `row_order_sensitivity` ซึ่งเป็นตัวแทนลำดับการส่งออก กรณีนี้ใช้โมเดล meta ที่ fit จาก chronological ของ testbed อื่น [audit_testbed_loto_v4.py:116–131, 187](submission/scripts/audit_testbed_loto_v4.py#L116) · [run_testbed_loto_v4.py:49–82](submission/scripts/run_testbed_loto_v4.py#L49)

{sel_table}

จำนวนบล็อกในตารางนับจาก test pool ของ cohort ที่ตรึงไว้ หน้าต่าง mixed ใช้ seed เดิมสุ่มตามสัดส่วน Attack ที่กำหนด และ NF-BoT เสริม Benign จากแถวท้ายตามลำดับเวลาที่อยู่หลัง Benign ตัวสุดท้ายของ train ตามสูตร v4 ผลตรวจตรงทั้งสมาชิก ลำดับ จำนวนคลาส และแถวเสริม [audit_testbed_loto_v4.py:191–249](submission/scripts/audit_testbed_loto_v4.py#L191) · [ผลตรวจสมาชิก mixed](tables/mixed_membership_check.csv)

รายละเอียด [ต่อ capture](tables/window_selection_by_capture.csv) · [บล็อกเต็มทุกบล็อกพร้อมเหตุผล](tables/window_candidates.csv) · [ผลจับคู่สมาชิกตามลำดับเวลาและลำดับแถว](tables/ordered_membership_check.csv) · [CSV ตารางด้านบน](tables/window_selection.csv)

## 3. Distribution และหน้าต่างที่ทายเกือบทั้งหมดเป็น Benign

ในแผง chronological ตัวจำแนกทาย Attack ต่ำกว่า 1% ใน **{near.loc['chronological'].n_low}/{near.loc['chronological'].n_windows} direction-windows** เมื่อกรองออก Ridge ยังมี pooled MAE ต่ำกว่าฐานทั้งห้าบนคู่ที่เทียบได้ทั้ง Recall และ FPR ในแผง chronological, mixed และผลรวมทุกแผง ส่วน Recall ของ CIC17 row-order ให้ fold median และ constant-0 ต่ำกว่า Ridge หลังกรอง

นับ direction-window เป็นหนึ่งผลการทำนายต่อ `source × target × panel × window_id` เพราะหน้าต่าง target เดียวกันมีได้หลายโมเดลต้นทาง ค่าจริงของ Recall คือ TP/(TP+FN) และ FPR คือ FP/(FP+TN) แสดง N/A หากขาดคลาสที่เป็นตัวหาร ค่าจริงและค่า Ridge ใน boxplot ใช้ทุกค่าที่นิยามได้ของชุดนั้น จึงอาจมี n ต่างกัน

{dist_table}

สัดส่วนที่ทายเป็น Attack คือ `(TP+FP)/n_flows` ตรงกับ `pred_attack_rate` ที่บันทึกไว้ สัดส่วนจริงคือ `(TP+FN)/n_flows` ใช้เกณฑ์ต่ำกว่า 1% แบบ strict กับสัดส่วนทำนาย

{near_table}

ผล chronological หลังกรอง โดยเทียบ Ridge กับฐานบนคู่เดียวกัน ค่า Δ ติดลบหมายถึง Ridge มี error ต่ำกว่า

{pair_table}

- [Min/median/max ทุก direction และ testbed](tables/distribution.csv) · [สัดส่วนจริงและทำนายทุกหน้าต่าง](tables/predicted_attack_fraction.csv) · [รายชื่อหน้าต่างต่ำกว่า 1%](tables/near_all_benign.csv) · [จำนวนแยกตามกลุ่ม](tables/near_all_benign_counts.csv)
- [MAE/Spearman หลังกรองทุกกลุ่ม](tables/metrics_without_near_benign.csv) · [ผลจับคู่ก่อนและหลังกรอง](tables/ridge_paired.csv)

![สัดส่วน Attack จริงเทียบกับที่ทาย แผง chronological แยกตาม testbed](figures/attack_fraction_chronological_testbed_attack_fraction.png)

![การกระจาย Recall จริงและค่าของ Ridge แผง chronological แยกตาม testbed](figures/boxplot_chronological_testbed_attack_recall.png)

## 4. Baseline คงที่ 0 และ 1

ในแผง chronological Ridge มี pooled MAE **{f(metrics.loc['chronological', 'ridge_no_drift', 'attack_recall'].mae)} สำหรับ Recall** และ **{f(metrics.loc['chronological', 'ridge_no_drift', 'fpr'].mae)} สำหรับ FPR** ต่ำกว่าทั้ง constant-0 และ constant-1 เมื่อรวมตามหน้าต่าง อย่างไรก็ตาม Ridge ให้ FPR MAE สูงกว่าฐานคงที่ 0 ใน NF-BoT และแผง row-order ให้ Recall MAE ต่ำสุดร่วมกันที่ fold median กับ constant-0

คำนวณ MAE และ Spearman ρ จากคู่จริง–ทำนายที่นิยามได้ ผล pooled ถ่วงน้ำหนักเท่ากันทุก direction-window และผลรวมข้ามแผงเป็นตัวเลขเชิงพรรณนาที่แผง mixed มีจำนวนมากที่สุด กรณีค่าจริงหรือค่าทำนายเป็นค่าคงที่ หรือมีคู่ไม่พอ ให้ ρ เป็น N/A สำหรับ BBSE ใช้ source rate เป็นอันดับแทนเฉพาะคู่ที่ BBSE มีค่า เพื่อให้ผลที่เท่ากันเชิงพีชคณิตได้อันดับเสมอกัน ความต่างจากการปัดทศนิยมจึงไม่สร้างสัญญาณลวง ส่วน MAE ใช้ค่าที่บันทึกจริง

{metrics_table}

[ตาราง MAE และ Spearman ทุก direction และ testbed](tables/metrics.csv) มีทั้งตัวหารตามข้อมูลที่แต่ละวิธีมี (`n_paired`) และผลแบบทุกวิธีมีค่าบนแถวเดียวกัน (`n_common`) ตั้งแต่ CIC17 ใน chronological ที่ไม่มีหน้าต่างไปจนถึง testbed ที่มี coverage ครบ

{chart_index()}

![ค่าจริงเทียบกับค่าทำนาย Recall แผง chronological แยกตาม testbed](figures/scatter_chronological_testbed_attack_recall.png)

## 5. ตรวจ BBSE และ estimation coverage

ทุกค่า Recall/FPR ที่ BBSE นิยามได้ตรงกับ source baseline ภายใน tolerance 10⁻¹² ตามการตัดทอนในสูตรของ v4 เมื่อ prevalence เป็น 0 ตัวหาร Recall เป็นศูนย์ ทำให้ Recall ขาด **{bbse.loc['all_panels'].recall_undefined} จาก {bbse.loc['all_panels'].n_windows}** direction-windows ส่วน FPR นิยามได้ทั้งหมด ไม่มี fallback ในเส้นทางนี้

1. ใช้ hard threshold 0.5 เดียวกันบน source validation และ target ให้ `t = TPR_source`, `f = FPR_source` และ `q = สัดส่วนที่ทาย Attack ใน target` สำหรับ label shift ใช้ nuisance rates สองค่านี้คงเดิม จึงได้ `q = t × p + f × (1−p)`
2. แก้ `p_raw = (q−f)/(t−f)` แล้ว clip ลง [0,1] ถ้า `|t−f| ≤ 10⁻⁶` จะได้ N/A สำหรับ prevalence และทั้งสอง rates กรณี prevalence นอกช่วงเป็นการ clip โดยตรง
3. สร้างสัดส่วน soft counts `TP = p×t`, `FN = p×(1−t)`, `FP = (1−p)×f`, `TN = (1−p)×(1−f)` ดังนั้น Recall = t เมื่อ p > 0 และ FPR = f เมื่อ p < 1 ทั้งสองนิยามพร้อมกันเมื่อ 0 < p < 1 ความเท่ากันเป็นผลจากโครงสร้าง BBSE ในโค้ดนี้ ยืนยันได้จาก [run_testbed_loto_v4.py:108–118,124–133,150–155](submission/scripts/run_testbed_loto_v4.py#L150) และ [ค่า EPSILON](submission/scripts/run_f1_estimator_comparison.py#L33)

**คำนวณมือจาก CIC17 → CIC18** ใช้ source TPR = {f(example_a.source_tpr, 9)} และ FPR = {f(example_a.source_fpr, 9)}

- **{example_a.window_id}** ใช้ q = {int(round(example_a.q * example_a.n_flows))}/{example_a.n_flows} = {f(example_a.q)} ได้ `p = ({f(example_a.q)} − {f(example_a.source_fpr, 9)}) / ({f(example_a.source_tpr, 9)} − {f(example_a.source_fpr, 9)}) ≈ {f(example_a.prevalence_archived, 9)}` ให้ TP ≈ {f(example_a.expected_tp, 9)}, FN ≈ {f(example_a.expected_fn, 9)}, FP ≈ {f(example_a.expected_fp, 9)} และ TN ≈ {f(example_a.expected_tn, 9)} เมื่อหาร TP/(TP+FN) ได้ {f(example_a.bbse_recall, 9)} และ FP/(FP+TN) ได้ {f(example_a.bbse_fpr, 9)}
- **{example_b.window_id}** ใช้ q = {int(round(example_b.q * example_b.n_flows))}/{example_b.n_flows} = {f(example_b.q)} ได้ `p_raw ≈ {f(example_b.prevalence_unclipped, 9)}` แล้ว clip เป็น 0 ได้ TP = FN = 0 ขณะที่ FP ≈ {f(example_b.expected_fp, 9)} และ TN ≈ {f(example_b.expected_tn, 9)} Recall จึงเป็น N/A แม้ค่าจริงวัดได้ ส่วน FPR ≈ {f(example_b.bbse_fpr, 9)} ตรง source baseline

{bbse_table}

¹ คำนวณจากค่าที่มีใน CSV โดยนับนอกช่วงเมื่อห่างขอบเกิน 10⁻¹² และนับใกล้ขอบเมื่อห่างไม่เกิน tolerance นี้ ใช้ prevalence ที่บันทึกไว้บอกกรณีที่ v4 ตัดสินเป็น 0 หรือ 1 โดยตรง

[Coverage แยก direction และ testbed](tables/bbse_coverage.csv) · [ผลคำนวณทุกหน้าต่าง](tables/bbse_windows.csv) · [ตัวเลขเต็มของสองตัวอย่าง](tables/bbse_examples.csv)

## 6. รายละเอียด Ridge

Ridge หลักใช้สัญญาณระดับหน้าต่าง 4 ตัวต่อ endpoint ตั้ง alpha = 1.0 แบบตายตัวและ fit median imputer กับ scaler ใน train fold เท่านั้น การตรวจ manifest และจำนวน fit rows ตรงกับผลเดิมทุก fold ที่มีผลให้คะแนน จำนวน strict clip ยังระบุได้เป็นช่วงในกลุ่มที่มีค่าค้างที่ขอบ

{md(["โมเดล", "Input", "วิธีคำนวณ", "โค้ด v4"], [list(row) for row in FEATURES])}

- `raw` และ `sigmoid` รวมค่าคาดหมายของ TP/FP/FN/TN จาก probability ภายใต้ hard decision ชุดเดียวกัน Ridge ใช้ endpoint-specific rates พร้อม `pred_attack_rate` เท่านั้น Ridge + drift เพิ่ม 6 ตัวตามตาราง ตาราง `fitted_features.csv` เดิมบันทึก **ฟีเจอร์ระดับ flow สำหรับ LightGBM** หลัง preprocessing จึงใช้ตรวจ classifier ต้นทาง ส่วนรายชื่อ input จริงของ Ridge อยู่ใน config และ `fit_predict` [config.json](submission/config.json) · [evaluate_testbed_loto_v4.py:26–38](submission/scripts/evaluate_testbed_loto_v4.py#L26) · [run_testbed_loto_v4.py:86–105](submission/scripts/run_testbed_loto_v4.py#L86) · [ฟีเจอร์ IDS ที่บันทึกไว้](tables/ids_fitted_features.csv)
- สร้าง pipeline แยกตาม panel, held-out testbed และ metric ตัด train rows ที่ขาดค่าจริงของ endpoint แล้ว fit `SimpleImputer(strategy="median", keep_empty_features=True)` → `StandardScaler()` → `Ridge(alpha=1.0)` ทั้งชุดใช้ train inputs และ train outcomes ส่วน test inputs มาจาก blind table ค่าจริงปลายทางถูกแนบในขั้น scoring [evaluate_testbed_loto_v4.py:26–72](submission/scripts/evaluate_testbed_loto_v4.py#L26)
- โค้ดไม่มี inner validation หรือ alpha search ใน v4 จึงไม่มีการใช้ held-out testbed เลือก alpha ภายใน LOTO จาก manifest CSV/JSON ยืนยันว่า train directions ไม่มีทั้ง source และ target ที่อยู่ใน held-out testbed ตรวจ `n_fit` และคำนวณ fold median ตรงกับ archive จาก selectors เดิม ตารางผลระบุ fold chronological ของ CIC17 ซึ่งมี test 0 ตาม manifest [run_testbed_loto_v4.py:43–83](submission/scripts/run_testbed_loto_v4.py#L43) · [ผลตรวจ fold](tables/ridge_fold_checks.csv)
- โค้ดใช้ `np.clip(model.predict(...),0,1)` ที่บรรทัด 38 ก่อนบันทึก ไม่พบผล pre-clip หรือ Ridge checkpoint ใน artefacts v4 ที่เก็บไว้ จึงแยกค่าที่เท่าขอบตั้งแต่แรกออกจากค่าที่ถูก clip ไม่ได้ หากไม่มีค่าที่ขอบ จำนวน clip เป็น 0 แน่นอน หากมี จำนวนจริงอยู่ระหว่าง 0 ถึงจำนวนค่าที่ขอบ การตรวจนี้คงเงื่อนไขไม่ fit ใหม่ [evaluate_testbed_loto_v4.py:33–42](submission/scripts/evaluate_testbed_loto_v4.py#L33) · [ขอบเขตจำนวน clip ตาม fold รวม BA](tables/ridge_clip_bounds.csv) · [CSV นิยามฟีเจอร์](tables/ridge_features.csv)

{clip_table}

## 7. จำนวน Attack/Benign และ class-support sensitivity

ทุกหน้าต่าง chronological ที่ปลายทางเป็น NF-BoT มี Benign เพียง **0 หรือ 1 flow** เกณฑ์ขั้นต่ำ 10 ต่อคลาสจึงตัดออกทั้ง 24 direction-windows ขณะที่ภาพรวม chronological ยังเหลือ 67 หน้าต่างและ Ridge มี MAE ต่ำสุดในหกวิธีที่ตรวจทั้ง Recall และ FPR ที่เกณฑ์ 10, 50 และ 100

{bot_table}

ตาราง NF-BoT ด้านบนรวมจำนวนจริงของ target window เดียวกันที่ใช้กับสามทิศทาง (NF-2018, NF-ToN และ NF-UNSW เป็น source) เมื่อมี Benign เพียง 1 flow FPR จริงจะเป็น 0 หรือ 1 ตาม decision ของ flow เดียว เมื่อ Benign = 0 FPR เป็น N/A ที่ baseline support 0 ค่า MAE ของ constant-0 สำหรับ FPR ของ NF-BoT คือ {f(bot_fpr.loc['constant_0', 'mae'])} ขณะที่ Ridge ให้ {f(bot_fpr.loc['ridge_no_drift', 'mae'])} โดยคำนวณจาก {int(bot_fpr.loc['ridge_no_drift', 'n_paired'])} คู่ที่มี FPR จริง ค่าประกอบสำหรับ Attack support ต่ำใช้หลักเดียวกันกับ Recall

กำหนดว่า `n_attack ≥ cutoff` และ `n_benign ≥ cutoff` ต้องจริงพร้อมกัน เกณฑ์ 0 ไม่ตัดหน้าต่างตาม support แต่ metric ที่ไม่มีตัวหารยังเป็น N/A และไม่นับใน MAE ตารางนี้แสดง MAE แบบ available-case ส่วน CSV มีจำนวนคู่ของ BBSE และ MAE บนชุดร่วมครบทุก baseline

{support_table}

- [Attack/Benign ทุก direction, testbed และ window พร้อมธง <10/<50/<100 แยกตามคลาส](tables/window_class_support.csv) · [NF-BoT ทุกแผง](tables/nf_bot_window_support.csv) · [CSV ของตาราง NF-BoT ด้านบน](tables/nf_bot_chronological_by_window.csv)
- [จำนวนหน้าต่างต่ำกว่าเกณฑ์ทั้งสองคลาส](tables/support_threshold_counts.csv) · [MAE sensitivity ทุกวิธีและทุกกลุ่ม](tables/support_sensitivity.csv)

![MAE และจำนวนหน้าต่าง chronological ที่เหลือเมื่อเพิ่ม minimum class support](figures/support_sensitivity_chronological.png)

## ปัญหาที่พบ

1. **ความหมายของ chronological split** เวลาของ train และ test เรียงกันภายใน capture และคลาส ในแผง timestamp จริงพบ **{len(overlap)} จาก {sum(chosen.panel.eq('chronological'))} หน้าต่างปลายทาง** มี flow ที่เวลาอยู่ก่อนเวลาล่าสุดใน train ของ capture เดียวกัน รวม {overlap.n_before_latest_train.sum():,} จาก {sum(chosen.panel.eq('chronological')) * width:,} membership rows เมื่อเช็กจาก split ของชุดข้อมูลนั้นโดยไม่แบ่งคลาส การตรวจยืนยันว่า train/test row IDs ไม่ซ้ำและ Ridge แยก held-out testbed ตาม manifest การเลือกแถวเข้า test pool อาศัย label ของปลายทางตั้งแต่ขั้น split แม้การเลือกบล็อกและการทำนาย Ridge จะใช้ข้อมูลตามลำดับและฟีเจอร์ที่กำหนด จึงควรอธิบายผลเป็นการประเมินบน test pool ของ v4 [หลักฐานระดับหน้าต่าง](tables/ordered_membership_check.csv) · [โค้ด split ตามคลาส](submission/src/crossdataset/splits.py#L73)
2. **BBSE Recall ขาดแบบสัมพันธ์กับผลทำนาย** BBSE ไม่คืน Recall เมื่อ estimated prevalence เป็น 0 แม้บางหน้าต่างจะมี Attack จริง การเทียบ MAE คนละชุดอาจชวนให้ตีความผิด ให้รายงาน n และเปรียบเทียบบนคู่ร่วม ส่วน Spearman ควรรวมค่า BBSE ที่เท่ากันเชิงพีชคณิตเป็น tie [Coverage](tables/bbse_coverage.csv) · [MAE บนคู่เดียวกัน](tables/ridge_paired.csv)
3. **FPR ของ NF-BoT และค่า clip ที่สูญหาย** แผง chronological ของ NF-BoT มี Benign ไม่พอสำหรับข้อสรุป FPR ที่เสถียร และข้อมูลที่บันทึกไว้ยังยืนยันจำนวน strict clips ไม่ได้ในกลุ่มที่มีค่าอยู่ที่ขอบ ควรระบุข้อจำกัดของ support ในรายงาน และบันทึกค่า pre-clip หรือ flag ต่อแถวในรอบที่ได้รับอนุญาต [NF-BoT](tables/nf_bot_window_support.csv) · [จำนวนค่าที่ขอบ](tables/ridge_clip_bounds.csv)

## สรุปความน่าเชื่อถือของ v4

**เชื่อถือได้สำหรับการรายงานผลเชิงพรรณนาของหน้าต่าง v4 ชุดนี้** แฮชและสมาชิกหน้าต่างตรงกับหลักฐานต้นทาง ค่า Recall/FPR และ MAE ที่เผยแพร่คำนวณซ้ำได้ และไม่พบ held-out testbed ใน selectors ที่ใช้ fit Ridge ข้อได้เปรียบ pooled MAE ใน chronological ยังคงอยู่หลังกรองหน้าต่างที่โมเดลทาย Attack ต่ำกว่า 1% และหลังกรอง minimum class support

**หลักฐานเดิมของ Recall แข็งแรงกว่า FPR** ช่วงความเชื่อมั่นแบบ bootstrap ทั้ง testbed ใน v4 ของผลต่าง Recall กับสอง baseline เดิมต่ำกว่าศูนย์ ส่วน FPR คร่อมศูนย์ทั้งสองคู่ ผล sensitivity รอบนี้เป็นการเทียบ point estimates จากหน้าต่างเดิม การอ้างผลสำหรับ NF-BoT FPR หรือสำหรับการทดสอบตามเวลาแบบ train จบก่อน test ทุกคลาสต้องใช้ข้อจำกัดเรื่อง support และ split ข้างต้น

{interval_table}

[CSV ช่วงความเชื่อมั่นเดิม](tables/original_ridge_intervals.csv) · [คำสั่งและสคริปต์สำหรับทำซ้ำ](verify_commands.md)
"""
    (OUTPUT / "report.md").write_text(report, encoding="utf-8")
    (OUTPUT / "verify_commands.md").write_text(f"""# ทำซ้ำการตรวจสอบ v4

รันจาก root ของ repo ที่มี artefacts v4 และ checkout ที่มี Git object อ้างใน `source_commit.txt` สคริปต์แรกอ่านไฟล์ดิบจาก path เดิมเพื่อสร้างสมาชิกหน้าต่างทั้งสามแผงและตรวจ SHA-256 ของไฟล์ดิบทั้ง 7 ชุด รวมถึงใช้ capture sidecar และรายการ reserved rows เดิม ส่วนอีกสองสคริปต์ใช้ไฟล์ผลเดิม ตารางผลตรวจ และ Git snapshot สำหรับจัดชุดส่ง

- `scripts/windows_v4_verify.py` ตรวจและสร้างตาราง cohort/หน้าต่างจาก metadata
- `scripts/analyze_v4_verify.py` ตรวจแฮช จัดชุดส่ง คำนวณตาราง และวาดกราฟ
- `scripts/report_v4_verify.py` สร้างรายงานภาษาไทยจากตารางผล

ใช้ Python {platform.python_version()} พร้อม numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__} และ matplotlib {matplotlib.__version__} ใน environment เดิมของ v4

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
sha256sum -c results/crossdataset/testbed_loto_v4/SHA256SUMS.txt
sha256sum -c results/crossdataset/testbed_loto_v4/config.sha256
.venv-crossdataset/bin/python scripts/windows_v4_verify.py
.venv-crossdataset/bin/python scripts/analyze_v4_verify.py
.venv-crossdataset/bin/python scripts/report_v4_verify.py
(cd results/crossdataset/testbed_loto_v4_verification/submission && sha256sum -c SHA256SUMS_submission.txt)
```

ใช้คำสั่งสุดท้ายเพื่อตรวจ checksum ภายในโฟลเดอร์ `submission/` ไฟล์ `submission/tests.log` เป็นบันทึกชุดทดสอบของการทดลอง v4 ส่วนคำสั่งด้านบนใช้ตรวจผลจาก artefacts เดิม
""", encoding="utf-8")


if __name__ == "__main__":
    main()
