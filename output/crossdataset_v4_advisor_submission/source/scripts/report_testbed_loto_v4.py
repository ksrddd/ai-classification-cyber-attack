"""Write the Thai summary and verify all delivered endpoint and cohort tables."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_testbed_loto_v4 import CFG, KEY, OUT, WORK, guard


def fmt(value: object) -> str:
    """Keep missing estimates distinct from zero."""
    if pd.isna(value):
        return "—"
    if isinstance(value,float):
        return f"{value:.5f}"
    return str(value)


def table(frame: pd.DataFrame) -> str:
    """Format a paper-facing summary table."""
    totals=["| "+" | ".join(frame.columns)+" |","| "+" | ".join("---" for _ in frame)+" |"]
    return "\n".join(totals+["| "+" | ".join(fmt(v) for v in row)+" |" for row in frame.itertuples(index=False,name=None)])


def verify() -> None:
    """Check windows, fit manifest exclusion, output coverage, and BA formula."""
    guard()
    manifest=pd.read_csv(OUT/"split_manifest.csv")
    fit=manifest.query("role=='train'")
    assert fit.source_testbed.ne(fit.heldout_testbed).all() and fit.target_testbed.ne(fit.heldout_testbed).all()
    obs=manifest.query("role=='test'").groupby("panel").n_windows.sum().to_dict()
    assert obs=={"chronological":128,"mixed":720,"row_order_sensitivity":16}
    raw=pd.read_csv(OUT/"raw_window_predictions.csv")
    assert raw.groupby("panel").size().to_dict()=={name:n*28 for name,n in obs.items()}
    blind=pd.read_csv(OUT/"window_blind.csv")
    assert not any("true_" in col or col in {"label","attack","n_attack","n_benign","actual"} for col in blind.columns)
    assert blind.groupby("panel").size().to_dict()==obs
    truth=pd.read_csv(OUT/"window_truth.csv")
    x=blind.merge(truth,on=KEY,validate="one_to_one")
    assert x[["tp","fp","tn","fn"]].sum(axis=1).eq(CFG["window_size"]).all()
    paired=x[x.true_attack_recall.notna()&x.true_fpr.notna()]
    np.testing.assert_allclose(paired.true_balanced_accuracy,(1+paired.true_attack_recall-paired.true_fpr)/2,atol=1e-14)
    assert not x.loc[x.tp+x.fn==0,"true_attack_recall"].notna().any()
    assert not x.loc[x.fp+x.tn==0,"true_fpr"].notna().any()
    derived=raw.query("metric=='balanced_accuracy' and variant=='derived'")
    rates=raw.query("metric!='balanced_accuracy'").pivot(
        index=[*KEY,"heldout_testbed","estimator"],columns="metric",values="prediction")
    merged=derived.join(rates,on=[*KEY,"heldout_testbed","estimator"],validate="one_to_one")
    np.testing.assert_allclose(merged.prediction,(1+merged.attack_recall-merged.fpr)/2,atol=1e-14)
    for path in ("step4_paired_baselines.csv","step5_ba_paired.csv","step6_drift_ablation.csv"):
        p=pd.read_csv(OUT/path)
        assert p.loc[p.n_clusters.le(1),["ci_low","ci_high"]].isna().all().all()
        assert p.loc[p.scope.eq("pooled"),"cluster_unit"].eq("heldout_testbed").all()
        assert p.loc[p.scope.eq("heldout_testbed"),"cluster_unit"].eq("direction").all()
        assert (p.n_windows>=p.n_paired).all()
    assert not raw.prediction.dropna().lt(0).any() and not raw.prediction.dropna().gt(1).any()


def report() -> None:
    """Summarize all estimators while keeping the full directional tables in CSV."""
    recall=pd.read_csv(OUT/"step3_recall_fpr_summary.csv")
    s4=pd.read_csv(OUT/"step4_paired_baselines.csv")
    ba=pd.read_csv(OUT/"step5_ba_summary.csv")
    s5=pd.read_csv(OUT/"step5_ba_paired.csv")
    ablation=pd.read_csv(OUT/"step6_drift_ablation.csv")
    paired_columns=["panel","metric","estimator","comparison","n_paired","n_clusters","delta_cluster_mean","ci_low","ci_high"]
    cluster_cols=["panel","metric","estimator","variant","n_paired","n_clusters","delta_cluster_mean","ci_low","ci_high"]
    summary=recall.query("scope=='pooled'")[["panel","metric","estimator","n_paired","mae"]]
    directions=recall.query("scope=='direction'").groupby("panel").apply(
        lambda p:p[["source","target"]].drop_duplicates().shape[0],include_groups=False)
    cover=recall.query("scope=='heldout_testbed' and estimator=='source_validation'")[
        ["panel","heldout_testbed","metric","n_windows","n_truth_defined"]]
    rendered=f"""# Cross-dataset IDS v4 · Attack Recall และ FPR

ใช้ LightGBM สูตรเดิมหลังแก้ feature leakage และ estimator เดิมในกรอบ leave-one-testbed-out ผลจาก IDS และตัวประมาณทุกแบบอยู่ใน [raw_window_predictions.csv](raw_window_predictions.csv) รอบนี้ไม่มีการจัดอันดับหรือปรับตัวประมาณตาม Macro-F1

## ขั้น 1–2 · Audit และ split

อ่าน [audit_report.md](audit_report.md) และ [split_manifest.csv](split_manifest.csv) สำหรับรายการคอลัมน์ หน่วย label เงื่อนไขหน้าต่าง และบทบาทของทุก direction แยก 5 testbeds โดยกัน CIC18/NF-2018 และ CIC-UNSW/NF-UNSW พร้อมกัน ห้ามทุกทิศทางที่แตะ held-out testbed เข้า fit ของ meta-estimator

แผงหลัก chronological มี {directions.get('chronological',0)} ทิศทางและ 128 ผลจาก timestamp จริง แผงรอง mixed มี {directions.get('mixed',0)} ทิศทางและ 720 ผล CIC17 ไม่มี timestamp ในไฟล์ท้องถิ่น จึงมี 16 ผลใน row-order sensitivity (2 ทิศทางเข้า CIC17) นอกแผงหลัก ช่อง CIC17 ของ chronological มี 0 ผล แผง sensitivity ใช้ estimator ที่ fit จาก timestamp จริงของ testbeds อื่น

## ขั้น 3 · MAE และจำนวนผลที่นิยามได้

ตารางเต็ม [step3_recall_fpr_summary.csv](step3_recall_fpr_summary.csv) ให้ผลแยก direction, held-out testbed และรวม ตัวเลขต่อไปนี้คือ pooled MAE ระดับหน้าต่างเพื่อให้เห็นทุก estimator พร้อม coverage ค่า Recall ของหน้าต่างที่ไม่มี Attack และ FPR ของหน้าต่างที่ไม่มี Benign เป็น NA

{table(summary)}

จำนวน windows และจำนวนที่ label support เพียงพอของแต่ละ held-out testbed

{table(cover)}

## ขั้น 4 · Paired MAE difference กับสอง baseline

[step4_paired_baselines.csv](step4_paired_baselines.csv) มีผลครบทุก panel, direction และ fold ค่า source_validation คือ TPR/FPR ที่วัดจาก source validation ของ classifier ต้นทาง ส่วน fold median ใช้มัธยฐานของเป้าหมายจริงจากหน้าต่างใน fold ฝึกเท่านั้น

ส่วนต่างมีเครื่องหมายลบเมื่อ estimator คลาดเคลื่อนน้อยกว่า baseline จับคู่ด้วย window เดียวกันที่ทั้งสองวิธีให้ผลได้ ค่า `delta_cluster_mean` ให้น้ำหนักเท่ากันต่อ cluster ค่า `delta_window_mean` เป็นผลแบบให้น้ำหนักเท่ากันต่อ window รายงานทั้งสองใน CSV ช่วง 95% ใช้การสุ่มพร้อมคืน 10,000 รอบ ระดับ testbed ในผลรวมและระดับ direction ในผลราย fold ผลรายทิศทางไม่มี cluster อิสระหลายตัวจึงให้ CI เป็น NA เมื่อเหลือหนึ่ง cluster ใน contrast ใดก็ไม่รายงาน CI เช่นกัน จำนวน cluster น้อยทำให้ช่วงเหล่านี้ควรอ่านเชิงพรรณนา

{table(s4.query("scope=='pooled'")[paired_columns])}

## ขั้น 5 · Balanced Accuracy โดยตรงเทียบกับแบบคำนวณ

ใช้ BA = (Recall + 1 − FPR) / 2 แบบ derived ใช้ค่าพยากรณ์ Recall และ FPR แยกกัน แบบ direct ของ Ridge fit จาก BA จริง แบบ direct ของ raw, sigmoid และ BBSE ใช้สูตรเดียวกันจาก expected confusion จึงควรตรงกับ derived ในแถวที่นิยามได้ คะแนนคู่จับคู่บนหน้าต่างที่มี BA จริงและทั้งสองวิธีให้ผล

- [step5_ba_summary.csv](step5_ba_summary.csv) แสดง MAE และจำนวนผลต่อวิธี แยก direct/derived
- [step5_ba_paired.csv](step5_ba_paired.csv) แสดง paired difference **derived − direct** พร้อม CI แบบเดียวกับขั้น 4

{table(s5.query("scope=='pooled'")[paired_columns])}

## ขั้น 6 · Ablation ของ drift indicators

[step6_drift_ablation.csv](step6_drift_ablation.csv) ใช้ Ridge α = 1 เดียวกันบน fold เดียวกัน กลุ่มไม่มี drift ใช้ raw/sigmoid/BBSE ของเป้าหมายและสัดส่วนที่ทำนายว่า Attack กลุ่มมี drift เพิ่ม domain AUC, MMD², confidence, ATC, SHAP rank และ top-10 distance ให้ผลต่าง **มี drift − ไม่มี drift** ตัวเลขบวกคือการเพิ่ม error สัญญาณเหล่านี้คำนวณก่อนเปิด label ของ target

{table(ablation.query("scope=='pooled'")[cluster_cols])}

## การทำซ้ำ

[config.json](config.json) และ [config.sha256](config.sha256) ระบุเงื่อนไขที่ตรึงไว้ อ่าน [reproducibility.md](reproducibility.md) สำหรับ source commit และคำสั่งเต็ม
"""
    (OUT/"summary.md").write_text(rendered,encoding="utf-8")


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--verify-only",action="store_true")
    opt=arg.parse_args()
    verify()
    if not opt.verify_only:
        report()
