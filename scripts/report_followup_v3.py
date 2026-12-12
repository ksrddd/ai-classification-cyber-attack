"""Render the two Thai v3 supplements and the checklist against both prompts."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.report_crossdataset_v3 import CSS, NAMES, STATUS, d, n, page, table
from scripts.run_netflow_followup_v3 import OUT, WORK

UPDATES={
 "1.2":("ทำบางส่วน","คำนวณคะแนนจริงและตัวประมาณรายวัน NetFlow ทั้ง 12 ทิศทางจาก test เดิม พร้อมคะแนนจริงรายวันจากช่วง CIC เดิม","CIC ครอบคลุมแถวสุ่มในช่วงเดิม"),
 "1.3":("ทำแล้วใน NetFlow","คำนวณคะแนนตาม /24 ที่มีอย่างน้อย 2,000 แถว แสดงเฉพาะรหัสกลุ่ม","ไม่ได้แบ่ง subnet ใน CIC"),
 "2.1":("ทำแล้ว","เพิ่ม sigmoid OVR จาก source validation สำหรับ 7 คลาส บน 40 ช่วงต่อทิศทางเดิม","ไม่มีการอ้างว่า MAE multiclass เทียบกับ binary ตรง ๆ"),
 "4.1":("ทำแล้ว","เพิ่มผลจริง NF-BoT 120 แถวและตรวจแถวซ้ำในช่วง","แยกแผงเสริมจาก v3 เดิม"),
 "5.1":("ทำแล้วบนแผงเสริม","เติม 3 ทิศทางขาเข้า NF-BoT ทำให้ชุด mixed เทียบครบ 18 ทิศทาง","เพิ่ม Benign นอก sample เดิม"),
 "5.2":("ทำแล้ว","ประเมิน NetFlow และ combined ซ้ำบน 720 ผล และเพิ่ม sensitivity กัน lineage UNSW ด้วย","แยกผล lineage sensitivity"),
 "6.1":("วัดได้แต่หลักฐานจำกัด","เกณฑ์เดิมวัด pooled AUROC ได้หลังเติม NF-BoT และรายงานเกณฑ์รองแยกกัน","มีผลลบเพียงหนึ่งแถว และไม่มี cutoff ใน fold ที่มีทั้งสองคลาส"),
 "7.1":("ทำแล้ว","มี AUC ของช่วงผสม NF-BoT อีก 3 ทิศทาง","AUC นี้ใช้แยกโดเมน"),
 "7.2":("ทำแล้ว","เติม Spearman ของ confidence/ATC ในช่วงผสมขาเข้า NF-BoT","รายงานทั้งสองขาในผลเสริม"),
 "8.1":("ไม่เข้าเกณฑ์","ตรวจคลาสร่วมครบตามนิยามเดิม","ไม่มีคู่ NetFlow ที่มีคลาสโจมตีร่วมอย่างน้อย 3"),
 "8.2":("ทำแล้ว","เปรียบเทียบ 32 กับ 128 ของ LightGBM และ CatBoost สองทิศทาง 5 seeds","คลาสที่มีแถวไม่พอตัดเหลือตามที่มี"),
 "11.1":("ทำแล้วในสองโมเดล","ทำ predicted-class pilot สองทิศทาง 5 seeds สำหรับ LightGBM และ CatBoost","ข้อสรุปจำกัดในโมเดลที่ทดสอบ"),
 "12.1":("ทำแล้ว","อธิบายการใช้ SHAP distance ใน Ridge เดิมและผล pilot แบบ predicted-class","ผล pilot แยกจากตัวเตือน ไม่ใช้ label ปลายทางคัดสัญญาณ"),
}

CRITERIA={"ba_070":"BA < 0.70 เดิม","ba_050":"BA < 0.50 รอง","recall_050":"Recall < 0.50 รอง"}


def write_doc(index: int, sections: list[str]) -> None:
    """Write a separate printable document and leave the v3 PDFs untouched."""
    (WORK/f"appendix_{index}.html").write_text(
        '<!doctype html><html lang="th"><meta charset="utf-8"><title>ภาคเสริม v3</title>'
        f'<style>{CSS}</style><body>'+''.join(sections)+'</body></html>', encoding="utf-8")


def ledger() -> pd.DataFrame:
    """Track all numbered requirements in the long prompt and cross-reference the short one."""
    records=[]
    for code,name,old,old_evidence in STATUS:
        status,evidence,limit=UPDATES.get(code,(old,old_evidence,"ผลเดิม"))
        records.append(dict(item=code,requirement=name,previous=old,current=status,evidence=evidence,limit=limit))
    frame=pd.DataFrame(records)
    frame.to_csv(OUT/"prompt_checklist.csv",index=False)
    mapping=[
        ("1","5.1"),("2","5.4"),("3","7.1, 7.2"),("4","9.2, 10.1, 10.2, 10.3"),
        ("5","1.1, 5.1, 5.2"),("6","6.1"),("7","1.2, 2.1, 9.1, 11.1"),
    ]
    pd.DataFrame(mapping,columns=["short_prompt_item","detailed_prompt_items"]).to_csv(
        OUT/"short_prompt_crosswalk.csv",index=False)
    return frame


def status(index: int, frame: pd.DataFrame) -> str:
    """Put the evidence and remaining gap in the report, rather than linking away."""
    sections=frame[frame.item.str.split(".").str[0].astype(int).le(7)==(index==1)]
    return page(index,"สถานะงานหลังเทียบกับพรอมต์ทั้งสองไฟล์",
        table(["เลขข้อ","รายการ","v3 เดิม","หลังตามเก็บ","ส่วนที่เพิ่มหรือหลักฐาน","ขอบเขต"],
              sections.itertuples(index=False,name=None),"small"))


def first(checklist: pd.DataFrame) -> None:
    """Report new evaluation geometry, model scores, and the warning results."""
    pool=pd.read_csv(OUT/"bot_pool_audit.csv").iloc[0]
    bot=pd.read_csv(OUT/"bot_mixed_results.csv")
    alert=pd.read_csv(OUT/"mixed_alert_metrics.csv")
    scores=pd.read_csv(OUT/"augmented_metrics.csv")
    wins=pd.read_csv(OUT/"mixed_by_direction_vs_05.csv")
    win=wins.query("design=='combined'")
    fit=pd.read_csv(OUT/"augmented_fit_audit.csv")
    pages=[page(1,"ภาคเสริม 3.1 · เติมช่วงผสม NF-BoT",f"""
<p class=note>ได้ 40 ช่วงใหม่ × 3 ทิศทาง = 120 ผล รวมเป็น 720 ผลในแผงเสริม ช่วงละ 2,000 โฟลว์และครบสัดส่วน Attack 5%, 20%, 50%, 80%</p>
<h3>คำถามวิจัย</h3><p>เติมปลายทางที่ขาดจากแผงผสมเดิม และตรวจว่าการเติมทำให้เกณฑ์เตือนเดิมแยกช่วงคุณภาพต่ำออกจากช่วงอื่นได้หรือไม่</p>
<h3>วิธีคงชุดฝึกเดิม</h3><p>ใช้ Attack {int(pool.v3_test_attack):,} โฟลว์และ Benign {int(pool.v3_test_benign):,} โฟลว์จาก test เดิม เสริม Benign {int(pool.extra_benign):,} โฟลว์จากท้าย 30% ของ Benign ในไฟล์เต็ม ทุกแถวใหม่อยู่นอก sample 300,000 เดิมและมี timestamp สูงกว่าแถว Benign สุดท้ายใน train เดิม </p>
<p>เก็บ model checkpoint เดิม สร้างช่วงจาก pool เสริมโดยไม่มีแถวซ้ำภายในช่วงและใช้สมาชิกเดียวกันทั้งสามทิศทางขาเข้า การเปรียบเทียบชุดเสริมกับชุดเดิมจึงเป็นการตรวจความไวต่อกลุ่มปลายทางที่เพิ่มเข้ามา</p>
<h3>สัญญาณและคะแนนจริงของช่วงใหม่</h3>"""+
        table(["ทิศทาง","N","F1 มัธยฐาน","BA ต่ำสุด","BA สูงสุด","Domain AUC","ρ confidence","ρ ATC"],
        [[d(a,"NF-BoT-IoT-v3"),len(b),n(b.true_macro_f1.median()),n(b.true_balanced_accuracy.min()),
          n(b.true_balanced_accuracy.max()),n(b.domain_auc.median()),
          n(b.mean_conf.corr(b.true_macro_f1,method="spearman")),
          n(b.atc.corr(b.true_macro_f1,method="spearman"))] for a,b in bot.groupby("source")],"small"))]

    core=["baseline","fold_median","source_pooled_v1","raw","soft","sigmoid","bbse","ridge_core","ridge_broad"]
    single=["raw_macro_f1","sigmoid_macro_f1","bbse_macro_f1","pred_attack_rate","domain_auc","mmd2",
            "atc","mean_conf","shap_rank_dist","shap_top10_dist"]
    for methods,title,head in (
        (core,"เทียบกับ 0.5 ครบ 18 ทิศทาง",
         ["ทิศทาง","ฐาน","มัธยฐาน","ฐาน v1","Raw","Soft","Sigmoid","BBSE","Ridge","Ridge+"]),
        (["ridge_single_"+m for m in single],"Ridge ตัวแปรเดียวเทียบกับ 0.5",
         ["ทิศทาง","Raw","Sigmoid","BBSE","Pred rate","AUC","MMD²","ATC","Confidence","Rank","Top-10"]),
    ):
        rows=[]
        for (a,b),part in win.groupby(["source","target"]):
            state=part.set_index("estimator").comparison
            rows.append([d(a,b),*[{"win":"ช","loss":"พ","tie":"ส"}.get(state.get(m),"—") for m in methods]])
        pages.append(page(1,title,table(head,rows,"small wide")+
                          "<p>ช = ชนะ · พ = แพ้ · ส = เสมอ เปรียบเทียบ MAE แบบจับคู่กับค่าคงที่ 0.5</p>"))

    summary=alert.query("scope=='pooled' and design=='combined'")
    primary=summary.query("panel=='augmented_mixed' and criterion=='ba_070' and signal=='raw_BA'").iloc[0]
    pages.append(page(1,"เกณฑ์เตือนเดิมและเกณฑ์รอง",
        f"<p class=note>เมื่อใช้ BA จริง &lt; 0.70 ผลเสริมมีคลาสเตือน {int(primary.n_positive)}/{int(primary.n)} ผล ค่า AUROC ของเกณฑ์เดิมเป็น {n(primary.auroc)}</p>"
        "<p>BA &lt; 0.50 วัดต่ำกว่าระดับสมดุลของการเดาสุ่ม ส่วน recall &lt; 0.50 วัดการพลาด Attack เกินครึ่ง ใช้เป็นผลรองแยกจากเกณฑ์เดิม cutoff ของแต่ละสัญญาณได้จาก Youden J บน fold ฝึกเท่านั้น</p>"+
        table(["แผง","เกณฑ์","N","เตือน","มี cutoff","AUROC Raw BA","Precision","Recall"],
              [[r.panel,CRITERIA[r.criterion],r.n,r.n_positive,r.n_threshold_defined,n(r.auroc),n(r.precision),n(r.recall)]
               for r in summary.query("signal=='raw_BA'").itertuples()],"small")+
        f'<img src="{(OUT/"mixed_alert_auroc.png").as_uri()}" style="max-height:78mm">'+
        "<p class=caption>AUROC แบบ pooled เปรียบเทียบคะแนนข้ามทิศทางและ fold ควรอ่านพร้อม AUROC ราย fold ซึ่งต้องมีผลบวกและลบในชุดเดียวกัน</p>"))

    primary_all=summary.query("panel=='augmented_mixed' and criterion=='ba_070'")
    primary_folds=alert.query("scope=='fold' and panel=='augmented_mixed' and criterion=='ba_070' and design=='combined' and signal=='MMD2'")
    positive=bot[bot.true_balanced_accuracy.ge(.70)]
    assert len(positive)==1
    only=positive.iloc[0]
    pages.append(page(1,"เกณฑ์หลัก BA < 0.70 · เหตุใด AUROC ยังไม่พอสำหรับตั้งเกณฑ์ใช้จริง",
        f"<p class=note>ผลที่ไม่เข้าเกณฑ์เตือนมีแถวเดียว คือ {d(only.source,only.target)}, {only.window_id}, BA = {only.true_balanced_accuracy:.6f} ผลรวม 719:1 ทำให้ AUROC ไวต่อคะแนนในแถวนี้มาก</p>"
        "<div class=cols><div><h3>AUROC รวมทุกสัญญาณ</h3>"+
        table(["สัญญาณ","N","เตือน","AUROC","มี cutoff","Prec.","Recall"],
              [[r.signal,r.n,r.n_positive,n(r.auroc),r.n_threshold_defined,n(r.precision),n(r.recall)]
               for r in primary_all.itertuples()],"small")+
        "</div><div><h3>MMD² แยก fold</h3>"+
        table(["กันออก","N","เตือน","AUROC","มี cutoff","Prec.","Recall"],
              [[NAMES.get(r.held,r.held),r.n,r.n_positive,n(r.auroc),r.n_threshold_defined,n(r.precision),n(r.recall)]
               for r in primary_folds.itertuples()],"small")+
        "<p>fold ที่มีผลบวกและลบใน test ไม่เหลือผลลบใน fit จึงไม่มี cutoff ที่ประเมินทั้งสองคลาสได้ "
        "Precision รวมจึงมาจากผลที่ cutoff นิยามได้ ซึ่งมีเฉพาะช่วงที่ควรเตือน</p></div></div>"))
    for criterion in ("ba_050","recall_050"):
        selected=summary.query("panel=='augmented_mixed' and criterion==@criterion")
        folds=alert.query("scope=='fold' and panel=='augmented_mixed' and criterion==@criterion and design=='combined' and signal=='raw_BA'")
        pages.append(page(1,"เกณฑ์รอง · "+CRITERIA[criterion],"<div class=cols><div>"+
            table(["สัญญาณ","N","เตือน","มี cutoff","AUROC","Prec.","Recall"],
                  [[r.signal,r.n,r.n_positive,r.n_threshold_defined,n(r.auroc),n(r.precision),n(r.recall)]
                   for r in selected.itertuples()],"small")+"</div><div>"+
            table(["กันชุดออก","N","เตือน","มี cutoff","AUROC Raw BA","Prec.","Recall"],
                  [[NAMES.get(r.held,r.held),r.n,r.n_positive,r.n_threshold_defined,n(r.auroc),n(r.precision),n(r.recall)]
                   for r in folds.itertuples()],"small")+
            "<p>ค่า — หมายถึงไม่มีทั้งสองคลาสสำหรับ AUROC หรือ fold ฝึกไม่ให้ cutoff ที่นิยามได้</p></div></div>"))

    selected=scores.query("scope=='fold' and metric=='macro_f1' and estimator in ['const05','raw','sigmoid','ridge_core','ridge_broad']")
    groups=pd.read_csv(OUT/"netflow_groups.csv")
    cal=pd.read_csv(OUT/"shared_class_calibrated_metrics.csv")
    for design in ("netflow","combined","combined_both_lineages"):
        rows=[]
        for held,part in selected.query("design==@design").groupby("held"):
            vals=part.set_index("estimator").mae
            train=fit.query("design==@design and held==@held").n.sum()
            rows.append([NAMES.get(held,held),train,int(part.n_total.max()),
                         *[n(vals.get(m)) for m in ("const05","raw","sigmoid","ridge_core","ridge_broad")]])
        pages.append(page(1,"Leave-one-dataset-out · "+design,
            table(["กันชุดออก","Fit","Test","0.5","Raw","Sigmoid","Ridge","Ridge+"],rows,"small")+
            "<p>ตัวเลขคือ MAE ของ Macro-F1 แบบทดสอบกันทั้งชุด แบบ combined กันสองเวอร์ชันของ CICIDS2018 ร่วมกัน ส่วน combined_both_lineages กัน UNSW ทั้งสองชุดเพิ่มเพื่อทดสอบความไว</p>"))

    day=groups.query("kind=='day'")
    subnet=groups.query("kind=='subnet'")
    compact=[]
    for (a,b),part in day.groupby(["source","target"]):
        sub=subnet.query("source==@a and target==@b")
        compact.append([d(a,b),len(part),n(part.true_macro_f1.min()),n(part.true_macro_f1.max()),
                        len(sub),n(sub.true_macro_f1.min()),n(sub.true_macro_f1.max())])
    pages.append(page(1,"ผลรายวัน ราย subnet และคลาสร่วม",
        table(["ทิศทาง","วัน","F1 ต่ำ","F1 สูง","กลุ่ม /24","F1 ต่ำ","F1 สูง"],compact,"small")+
        table(["คลาสร่วม CIC","วิธี","N","MAE","Spearman"],
              [[d(r.source,r.target),r.method,r.n,n(r.mae),n(r.spearman)] for r in cal.itertuples()],"small")+
        "<p>รายวันและ subnet ใช้ NetFlow test เดิม ฟีเจอร์โมเดลไม่รวม IP กลุ่ม subnet ใช้เฉพาะกลุ่มที่มีอย่างน้อย 2,000 โฟลว์ สรุป CIC รายวันจากสมาชิกช่วงเดิมแยกใน CSV</p>"))
    pages.append(status(1,checklist))
    write_doc(1,pages)


def second(checklist: pd.DataFrame) -> None:
    """Show sample-size and predicted-class SHAP results by model and seed."""
    scores=pd.read_csv(OUT/"shap_model_followup.csv")
    rows=pd.read_csv(OUT/"shap_class_followup.csv")
    summary=[]
    for keys,part in scores.groupby(["model","source","target","mode","cap"]):
        a,b,c,m,cap=keys
        matched=rows.query("model==@a and source==@b and target==@c and mode==@m and cap==@cap")
        summary.append([a,d(b,c),m,cap,len(part),n(part.spearman_rank.median()),n(part.spearman_rank.min()),
                        n(part.spearman_rank.max()),int(matched.target_shap_rows.eq(cap).sum()),len(matched)])
    pages=[page(2,"ภาคเสริม 3.2 · SHAP รายคลาสเมื่อเพิ่มตัวอย่าง",
       "<p>LightGBM และ CatBoost จาก v3 ครบ seed 42–46 สุ่ม test แบบ nested โดย 32 แถวเป็นส่วนต้นของชุดสูงสุด 128 ของคลาสเดียวกัน โมเดลและแถวที่ใช้วัด recall คงเดิม</p>"+
       table(["โมเดล","ทิศทาง","กลุ่มเป้าหมาย","เพดาน","Seeds","ρ มัธยฐาน","ต่ำ","สูง","ได้เต็มเพดาน","ทั้งหมด"],
             summary,"small")+
       "<p>โหมด predicted_class ใช้คลาสที่โมเดลต้นทางทำนายและเปิด label ปลายทางตอนคำนวณ recall กลุ่มที่ไม่มีผลทำนายจะไม่มี SHAP similarity ค่า ρ ใกล้ 1 เมื่อมีเพียงไม่กี่คลาสจึงควรอ่านพร้อมจำนวนคลาสในตารางราย seed</p>")]
    for name,part in scores.groupby("model"):
        wide=part.pivot(index=["source","target","seed"],columns=["mode","cap"],values=["spearman_rank","n_classes"])
        pages.append(page(2,f"ผลแยก seed · {name}",
            table(["ทิศทาง","Seed","ρ 32 จริง","ρ 128 จริง","ρ predicted 32","คลาสที่ใช้ได้ใน predicted"],
                  [[d(a,b),seed,n(row["spearman_rank","true_class_nested",32]),
                    n(row["spearman_rank","true_class_nested",128]),
                    n(row["spearman_rank","predicted_class",32]),
                    int(row["n_classes","predicted_class",32])]
                   for (a,b,seed),row in wide.iterrows()],"small")+
            "<p>ผลนี้แยกจากทดสอบ permutation/ bootstrap ของ 7 โมเดลใน v3 ใช้เปรียบเทียบความไวต่อจำนวนแถวและการสร้างกลุ่มเท่านั้น</p>"))
    pages.append(page(2,"ข้อจำกัดและการเชื่อมกับข้อ 1",
        "<p>เกณฑ์คลาสโจมตีร่วมอย่างน้อยสามคลาสของ v3 ยังมีผลเหมือนเดิม เนื่องจากไม่มีคู่ NetFlow ผ่านเกณฑ์ การเพิ่มขนาด SHAP จึงใช้สองชุด CIC ที่มีคลาสร่วมทั้งเจ็ด</p>"
        "<p>SHAP distance ที่ใช้ใน Ridge คือความต่างระดับหน้าต่างจากฟีเจอร์และโมเดลต้นทาง ส่วน predicted-class pilot แสดงความสัมพันธ์รายคลาสในสองโมเดลและยังไม่ได้เพิ่มเป็นตัวแปรในตัวเตือน</p>"))
    pages.append(status(2,checklist))
    write_doc(2,pages)


if __name__=="__main__":
    check=ledger()
    first(check)
    second(check)
