"""Build two Thai research reports from the verified v3 analysis tables."""
from html import escape
from pathlib import Path
import math
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_netflow_v3 import BASE, OUT

AUDIT=BASE/"archive_audit_v3"
PILOT=BASE/"class_drift_pilot_v3"
PRINT=Path("tmp/netflow-v3/pdf")
NAMES={"ids2017":"CIC17","ids2018":"CIC18","cic_unsw_nb15":"CIC-UNSW",
       "NF-BoT-IoT-v3":"NF-BoT","NF-CSE-CIC-IDS2018-v3":"NF-2018",
       "NF-ToN-IoT-v3":"NF-ToN","NF-UNSW-NB15-v3":"NF-UNSW","CICIDS2018 lineage":"CIC18 + NF-2018"}
STATUS=[
 ("1.1","NetFlow เพิ่ม 12 ทิศทาง","ทำแล้ว","คิดคะแนนตามเวลาได้ครบ 12 ทิศทาง"),
 ("1.2","ปลายทางแยกรายวัน","ทำบางส่วน","รายงานองค์ประกอบตามวันจาก NetFlow test pool และช่วงที่มีใน CIC audit"),
 ("1.3","ปลายทางแยก subnet","ไม่ได้ทำ","งานเสริม เก็บขอบเขตการทดลองที่หน้าต่างตามเวลาและช่วงผสม"),
 ("2.1","ตัวประมาณแบบคลาสร่วม CIC","ทำบางส่วน","เทียบ raw และค่าฐานบนสมาชิกช่วงเดิมทั้งสองทิศทาง"),
 ("4.1","Macro-F1 จริงและตรวจหน้าต่าง","ทำแล้ว","สรุป prevalence และช่วงคลาสเดียวทุกทิศทาง"),
 ("5.1","ผลเทียบค่าคงที่รายทิศทาง","ทำบางส่วน","ช่วงตามเวลาครบ 18 ช่วงผสม 15 ทิศทาง ขาดขาเข้า NF-BoT"),
 ("5.2","กัน dataset ออกจาก fit","ทำแล้ว","NetFlow และรวมสองกลุ่ม พร้อมกัน lineage ปี 2018"),
 ("5.3","ค่าฐานมัธยฐานจาก fold ฝึก","ทำแล้ว","รายงานทุกเป้าหมาย"),
 ("5.4","ตรวจตัวเลข Ridge v2","ทำแล้ว","ทำซ้ำบนแถวและตัวประมาณเดิม"),
 ("5.5","กราฟ MAE และ Spearman","ทำแล้ว","ใส่ 0.5 และระบุว่า Spearman นิยามไม่ได้"),
 ("6.1","เกณฑ์เตือนให้ทบทวนการเทรน","ทำแล้ว","เกณฑ์ BA 0.70 และ cutoff จาก fit เท่านั้น"),
 ("7.1","AUC แยกแหล่งข้อมูลทุกทิศทาง","ทำแล้ว","แสดง min, median, max"),
 ("7.2","ความมั่นใจและ ATC เมื่อกลับทิศ","ทำแล้ว","แสดง Spearman ทั้งสองขา"),
 ("8.1","SHAP รายคลาส NetFlow","ทำบางส่วน","สำรวจคลาสร่วมครบ ไม่มีคู่ผ่านเกณฑ์ร่วม ≥3 คลาสโจมตี"),
 ("8.2","เพิ่มตัวอย่าง SHAP เป็น 128","ไม่ได้ทำ","งานเสริม ใช้ขนาดเดิม 32 ต่อคลาส"),
 ("9.1","Kendall tau-b สองขั้น","ทำแล้ว","อันดับฟีเจอร์และความสัมพันธ์กับ recall"),
 ("9.2","Jaccard top-5/10/20 และ inference","ทำแล้ว","10,000 permutation และ bootstrap"),
 ("10.1","คลาสที่ถูกตัด","ทำแล้ว","มีตารางคลาสและจำนวนรอบที่เข้าเกณฑ์"),
 ("10.2","จำนวน bootstrap ที่นิยามได้","ทำแล้ว","รายงานทั้งแบบรวมและรายโมเดล"),
 ("10.3","ตรวจ seed ของ Logistic Regression","ทำแล้ว","checkpoint L-BFGS และสัมประสิทธิ์"),
 ("11.1","SHAP แบบไม่ใช้ label ปลายทาง","ทำบางส่วน","pilot LightGBM สองทิศทาง CIC ที่ seed 42"),
 ("12.1","เชื่อมสัญญาณ SHAP เข้าข้อ 1","ทำแล้ว","Ridge broad ใช้ SHAP distance ผล pilot แยกรายงาน"),
]
CSS="""@page{size:A4 landscape;margin:11mm 12mm 10mm}*{box-sizing:border-box}
body{font:10pt/1.41 'Noto Sans Thai',sans-serif;color:#162c37;margin:0}
section{break-after:page}section:last-child{break-after:auto}
header{font-size:8pt;font-weight:700;color:#176a76;border-top:1.3pt solid #176a76;padding-top:2mm;margin-bottom:3mm}
h1{font-size:24pt;line-height:1.16;margin:0 0 3mm}h2{font-size:16pt;line-height:1.22;margin:0 0 2.2mm}h3{font-size:10.5pt;margin:2.2mm 0 1mm;color:#176a76}
p{margin:0 0 2mm}.note{padding:2.5mm 3mm;background:#e9f4f3;border-left:2pt solid #278391}
table{width:100%;border-collapse:collapse;font-size:8.2pt;margin:1.5mm 0 2.5mm;font-variant-numeric:tabular-nums}
td,th{padding:1mm 1.35mm;text-align:left;vertical-align:top;border-bottom:.35pt solid #d9e4e7;line-height:1.24}
thead th{background:#225d68;color:white;vertical-align:bottom}tbody tr:nth-child(even){background:#f1f6f7}tr{break-inside:avoid}
.small th,.small td{font-size:8pt;padding:.8mm 1.1mm}.dense th,.dense td{font-size:7.2pt;padding:.60mm 1.05mm}.wide th:not(:first-child),.wide td:not(:first-child){text-align:center}
.caption{font-size:8pt;color:#46616c}.cols{display:grid;grid-template-columns:1fr 1fr;gap:5mm}
img{width:100%;max-height:108mm;object-fit:contain}.good{color:#146048}.bad{color:#9b352a}
footer{font-size:8pt;color:#50676e;margin-top:2.5mm;border-top:.45pt solid #afc4cb;padding-top:1mm}
"""


def n(value: object, digits: int=3) -> str:
    """Format numbers consistently and keep undefined states explicit."""
    if pd.isna(value):
        return "—"
    if isinstance(value,str):
        return value
    return f"{float(value):.{digits}f}"


def d(source: str, target: str) -> str:
    """Abbreviate a direction for compact report tables."""
    return f"{NAMES[source]} → {NAMES[target]}"


def table(headers: list, rows: list, style: str="") -> str:
    """Create an accessible print table."""
    def cell(value: object,tag: str) -> str:
        return f"<{tag}>{escape(str(value))}</{tag}>"
    body="".join("<tr>"+"".join(cell(v,"td") for v in row)+"</tr>" for row in rows)
    return f'<table class="{style}"><thead><tr>'+''.join(cell(h,"th") for h in headers)+f'</tr></thead><tbody>{body}</tbody></table>'


def page(index: int, headline: str, content: str) -> str:
    """Add a numbered print page."""
    return (f"<section><header>CROSS-DATASET IDS / v3 · ข้อ {index}</header><h2>{headline}</h2>"
            f"{content}<footer>ผลการทดลองเมื่อ 10 ธันวาคม 2569 · ข้อ {index}</footer></section>")


def doc(index: int, pages: list[str]) -> None:
    """Write the HTML input used for local PDF rendering."""
    PRINT.mkdir(parents=True,exist_ok=True)
    (PRINT/f"section_{index}.html").write_text(
        f'<!doctype html><html lang="th"><meta charset="utf-8"><title>ข้อ {index} · Cross-dataset IDS v3</title>'
        f'<style>{CSS}</style><body>'+''.join(pages)+'</body></html>',encoding="utf-8")


def status(index: int) -> str:
    """Use a shared status ledger so both reports show all requested items."""
    return page(index,"สถานะเทียบกับข้อเสนอ",
                table(["เลขข้อ","รายการ","สถานะ","ขอบเขตหรือเหตุผล"],STATUS,"small"))


def part_one() -> None:
    """Describe scope, baselines, scores, folds, and alert results for section 3.1."""
    split=pd.read_csv(OUT/"splits.csv")
    inv=pd.read_csv(BASE/"dataset_inventory_v3/netflow_v3_inventory.csv")
    wins=pd.read_csv(OUT/"by_direction_vs_05.csv")
    sig=pd.read_csv(OUT/"direction_signals.csv")
    metrics=pd.read_csv(OUT/"holdout_metrics.csv")
    folds=pd.read_csv(OUT/"fold_audit.csv")
    alerts=pd.read_csv(OUT/"alert_metrics.csv")
    alert_scores=pd.read_csv(OUT/"alert_predictions.csv")
    audit=pd.read_csv(OUT/"window_audit.csv")
    direct=pd.read_csv(OUT/"direct_metrics_all_windows.csv")
    comp=metrics.query("design=='combined' and scope=='pooled' and metric=='macro_f1'")
    pages=[]
    lead="""<p class=note>ผลหลัก · NetFlow ครบ 12 ทิศทางตามเวลา ช่วงผสมทำได้ 9 ทิศทาง เมื่อนำมารวมกับ CIC เกณฑ์ BA &lt; 0.70 เข้าเกณฑ์เตือนทุกช่วงผสมทั้ง 600 ผล จึงประเมินการแยกสองกลุ่มบนช่วงผสมไม่ได้</p><h3>คำถามวิจัย</h3><p>ก่อนติดตั้ง IDS บนเครือข่ายใหม่ เราประมาณ binary Macro-F1 จากโฟลว์ที่ยังไม่มีป้ายกำกับและใช้สัญญาณเตือนให้ทบทวนการเทรนได้หรือไม่</p>
<h3>ทำไมยังเปิดอยู่</h3><p>ผล v2 แสดงว่าค่าคงที่ 0.5 คลาดเคลื่อนน้อยแม้ตัดช่วงคลาสเดียวออก การเพิ่มครอบครัวสคีมาและกันชุดข้อมูลออกทั้งชุดช่วยทดสอบว่าผลเดิมขึ้นกับคู่ที่เลือกเพียงใด</p>
<h3>วิธีทำ · ขั้นที่ 1 จับคู่ตามชุดฟีเจอร์</h3><p>ผลครอบคลุม 18 ทิศทาง ภายใน CICFlowMeter 6 และ NetFlow v3 อีก 12 ใช้ 46 คอลัมน์ผู้สมัครของ NetFlow ก่อนกรองจากชุดฝึก สุ่มชุดละ 300,000 และแบ่งตามลำดับเวลาในแต่ละคลาส 70/30</p>"""
    prep=split.merge(inv,left_on="dataset",right_on="dataset")
    lead+=table(["ชุด NetFlow","แถวไฟล์ดิบ","Train","Test","Attack ใน test","Benign ใน test","ฟีเจอร์หลังกรอง"],
                [[NAMES[r.dataset],f"{r.flow_rows:,}",f"{r.train_rows:,}",f"{r.test_rows:,}",f"{r.test_attack:,}",
                  f"{r.test_rows-r.test_attack:,}",r.fitted_features] for r in prep.itertuples()])
    lead+="""<h3>ขั้นที่ 2 และ 3 · ปรับ label และสร้างสัญญาณ</h3><p>ใช้ Benign/Attack กับ LightGBM seed 42 และ threshold 0.5 คำนวณ AUC ตัวแยกโดเมน, MMD², confidence, ATC และ SHAP distance จากฟีเจอร์และผลของโมเดล ตัวประมาณรวม raw, sigmoid, BBSE และ Ridge</p>
<h3>ขั้นที่ 4 · เปิดป้ายกำกับเพื่อวัดคะแนนจริง</h3><p>ให้คะแนน Macro-F1, attack recall, FPR และ balanced accuracy ช่วงละ 2,000 โฟลว์ NF-BoT มี Benign เพียง 270 โฟลว์ใน test จึงสร้างช่วงผสมตามแผนไม่ได้แม้ที่ Attack 80% ซึ่งต้องใช้ Benign 400 โฟลว์ ขาเข้า NF-BoT ทั้งสามยังอยู่ในผลช่วงตามเวลา</p>"""
    pages.append(page(1,"3.1 พยากรณ์ผล IDS ก่อนติดตั้งข้ามชุดข้อมูล",lead))

    multi=pd.read_csv(AUDIT/"shared_class_metrics.csv")
    pages.append(page(1,"ขั้นที่ 2 · ผลแบบคลาสร่วม CIC",
        "<p>เทียบทั้งสองทิศทางบนช่วงผสมเดิมทิศละ 40 ช่วง Binary ใช้เป้าหมายสองคลาส ส่วน multiclass ให้คะแนนบนป้ายกำกับร่วมเจ็ดคลาสคงที่ ค่าคลาดเคลื่อนทั้งสองแบบจึงเป็นคนละเป้าหมาย</p>"+
        table(["ทิศทาง","เป้าหมาย / ตัวประมาณ","N","MAE","Spearman"],
              [[d(r.source,r.target),r.metric,r.n,n(r.mae),n(r.spearman)] for r in multi.itertuples()])+
        "<p>Multiclass raw ใช้ expected confusion จากความน่าจะเป็นครบเจ็ดคลาส และกำหนด hard prediction ด้วย argmax ค่าอ้างอิง multiclass ใช้คะแนน test ต้นทาง ไม่ใช้ 0.5 เป็นค่าฐานหลายคลาส</p>"))

    precision=pd.read_csv(AUDIT/"ridge_precision_audit.csv")
    pages.append(page(1,"ขั้นที่ 5 · ตรวจข้อสังเกตจาก v2",
        table(["การคำนวณ","จำนวนผล","MAE 6 ตำแหน่ง"],[
            [name,r.n,n(r.mae,6)] for name,r in zip(
                ["v1 fit บนทุกช่วงแล้วคัดช่วงสองคลาส","ใช้ข้อมูล v1 แต่ fit ใหม่เฉพาะช่วงสองคลาส",
                 "v2 Ridge พื้นฐาน ช่วงเดิมสองคลาส","v2 Ridge เพิ่มสัญญาณ ช่วงเดิมสองคลาส",
                 "v2 Ridge เพิ่มสัญญาณ ช่วงผสมใหม่"],precision.itertuples(),strict=True)])+
        "<p>ค่า Ridge เพิ่มสัญญาณต่างกันที่ทศนิยมตัวที่สี่ ส่วนความต่างของ Ridge พื้นฐานส่วนใหญ่เกิดจากแถวคลาสเดียวที่เข้า fit ใน v1 การใช้ข้อมูล v2 แทน v1 หลังปรับประชากร fit แล้วเปลี่ยน MAE อีกประมาณ 0.000019</p>"+
        table(["ช่วง v2","ทิศทาง","0.5","Raw","Sigmoid","BBSE","Ridge พื้นฐาน","Ridge เพิ่มสัญญาณ"],
              [[lab,d(a,b),*[n(part.set_index("estimator").loc[k,"mae"]) for k in
                  ("const05","raw","sigmoid","bbse","ridge_core","ridge_broad")]]
               for lab,file in (("สองคลาสเดิม","legacy"),("ผสม","mixed"))
               for (a,b),part in pd.read_csv(AUDIT/f"cic_{file}_vs_05.csv").groupby(["source","target"])],"small")+
        "<p class=caption>MAE ต่ำกว่าคอลัมน์ 0.5 หมายถึงชนะค่าคงที่ในทิศทางนั้น</p>"))

    core=["baseline","fold_median","source_pooled_v1","raw","soft","sigmoid","bbse","ridge_core","ridge_broad"]
    single=[("raw_macro_f1","Raw"),("sigmoid_macro_f1","Sig"),("bbse_macro_f1","BBSE"),
            ("pred_attack_rate","Pred"),("domain_auc","AUC"),("mmd2","MMD²"),("atc","ATC"),
            ("mean_conf","Conf"),("shap_rank_dist","Rank"),("shap_top10_dist","Top10")]
    def result(part: pd.DataFrame, method: str) -> str:
        hit=part.loc[part.estimator.eq(method),"comparison"]
        return {"win":"ช","loss":"พ","tie":"ส"}.get(hit.iloc[0],"—") if len(hit) else "—"

    for family, label in (("legacy","ช่วงตามเวลาเฉพาะสองคลาส"),("mixed","ช่วงผสมที่กำหนดสัดส่วน")):
        data=wins.query("design=='combined' and family==@family")
        all_dirs=sig.query("family=='legacy'")[["source","target"]].drop_duplicates()
        keys=list(all_dirs.itertuples(index=False,name=None))
        pages.append(page(1,f"ขั้นที่ 5 · ผลเทียบ 0.5 รายทิศทาง / {label}",table(
            ["ทิศทาง","N","MAE 0.5","ฐานต้นทาง","มัธยฐาน","ฐาน v1","Raw","Soft","Sig","BBSE","Ridge","Ridge+"],
            [[d(a,b),part.n.max() if len(part) else "—",n(part.loc[part.estimator.eq("const05"),"mae"].iloc[0])
              if len(part) else "—",*[result(part,m) for m in core]]
             for a,b in keys for part in [data.query("source==@a and target==@b")]],"small wide")+
             "<p>ช = ชนะ · พ = แพ้ · ส = เสมอ · — = ไม่มีผล · Ridge+ = เพิ่มสัญญาณ</p>"))
        pages.append(page(1,f"ขั้นที่ 5 · Ridge ตัวแปรเดียว / {label}",table(
            ["ทิศทาง",*[col for _,col in single]],
            [[d(a,b),*[result(data.query("source==@a and target==@b"),"ridge_single_"+m) for m,_ in single]]
             for a,b in keys],"small wide")+
             "<p>ใช้ median imputation และ StandardScaler เฉพาะแถว fit ตามด้วย Ridge α = 1.0 และ clip [0,1] เทียบค่าคงที่ 0.5 บนแถว test เดียวกัน</p>"))
    unf=direct.query("scope=='all' and family=='legacy' and metric=='macro_f1'")
    unf=unf.pivot(index=["source","target"],columns="estimator",values="mae")
    net=unf.loc[[str(i[0]).startswith("NF-") for i in unf.index]]
    pages.append(page(1,"ขั้นที่ 4 · ผล NetFlow ช่วงตามเวลาทั้งหมด",
        table(["ทิศทาง","จำนวนช่วง","คลาสเดียว","Attack <5%","Attack >95%","0.5","Raw","Sigmoid","BBSE"],
              [[d(a,b),p.n,p.one_class,p.low,p.high,n(r.const05),n(r.raw),n(r.sigmoid),n(r.bbse)]
               for (a,b),r in net.iterrows()
               for p in audit.query("family=='legacy' and source==@a and target==@b").itertuples()],"small")+
        "<p>ค่าท้ายตารางเป็น MAE ของ Macro-F1 การประเมิน Ridge และตัวเตือนใช้เฉพาะช่วงที่มีทั้งสองคลาส</p>"))

    grouped=folds.groupby(["design","family","held","role"]).n.sum().unstack(fill_value=0)
    for design in ("netflow","combined"):
        view=metrics.query("scope=='fold' and design==@design and metric=='macro_f1'")
        display=["const05","fold_median","raw","sigmoid","bbse","ridge_core","ridge_broad"]
        aux=metrics.query("scope=='fold' and design==@design and estimator=='ridge_broad' and metric!='macro_f1'")
        rows=[]
        for (family,held),p in view.groupby(["family","held"]):
            counts=grouped.loc[(design,family,held)]
            values=p.set_index("estimator").mae
            others=aux.query("family==@family and held==@held").set_index("metric").mae
            rows.append([family,NAMES.get(held,held),int(counts.fit),int(counts.test),
                         *[n(values[k]) for k in display],*[n(others[k]) for k in ("attack_recall","fpr","balanced_accuracy")]])
        pages.append(page(1,"ขั้นที่ 5 · Leave-one-dataset-out / "+design,table(
                        ["ช่วง","กันออก","Fit","Test","0.5","มัธยฐาน","Raw","Sig","BBSE","Ridge","Ridge+","R+ recall","R+ FPR","R+ BA"],
                        rows,"small wide")+
            "<p>MAE จำแนกตาม fold ข้อมูล CIC18 กับ NF-2018 อยู่ใน fold lineage เดียวกันในการวิเคราะห์ combined และไม่มีผลช่วงผสมขาเข้า NF-BoT</p>"))

    for family in ("legacy","mixed"):
        part=sig.query("family==@family")
        pairs=part.merge(part,left_on=["source","target"],right_on=["target","source"])
        pairs=pairs[pairs.source_x<pairs.target_x]
        flips={}
        for metric in ("conf_rho","atc_rho"):
            both=pairs[[metric+"_x",metric+"_y"]].dropna()
            flips[metric]=(int((both.iloc[:,0]*both.iloc[:,1]<0).sum()),len(both))
        observation=(f"<p>มัธยฐาน AUC รายทิศทางอยู่ระหว่าง {part.auc_median.min():.3f}–{part.auc_median.max():.3f} "
                     f"กลับเครื่องหมายเมื่อสลับทิศสำหรับ confidence {flips['conf_rho'][0]}/{flips['conf_rho'][1]} คู่ "
                     f"และ ATC {flips['atc_rho'][0]}/{flips['atc_rho'][1]} คู่ที่มีค่า ρ ทั้งสองทิศ</p>")
        pages.append(page(1,f"สมมติฐานที่จะทดสอบ · การแยกโดเมน / {family}",
            table(["ทิศทาง","N","AUC ต่ำสุด","AUC มัธยฐาน","AUC สูงสุด","ρ confidence","ρ ATC"],
                  [[d(r.source,r.target),r.n,*[n(getattr(r,k)) for k in
                    ("auc_min","auc_median","auc_max","conf_rho","atc_rho")]] for r in part.itertuples()],"small")+
            "<p>Spearman วัดกับ Macro-F1 แยกทิศทาง ค่า — หมายถึงคำนวณไม่ได้</p>"+observation))

    for family in ("legacy","mixed"):
        subset=alerts.query("scope=='pooled' and family==@family")
        view=alerts.query("scope=='fold' and family==@family and signal=='raw_BA'")
        cut=alert_scores.query("family==@family and signal=='raw_BA'").groupby(["design","held"]).cutoff.first()
        combined=subset.query("design=='combined' and signal=='sigmoid_F1'").iloc[0]
        if combined.n==combined.n_positive:
            note=f"<p>ช่วงผสมเข้าเกณฑ์ทั้งหมด {combined.n:,}/{combined.n:,} ผล จึงคำนวณ AUROC และเลือก cutoff จาก fold ฝึกไม่ได้</p>"
        else:
            note=(f"<p>ใน combined มีช่วงคุณภาพต่ำ {combined.n_positive}/{combined.n} ผล "
                  f"ใช้ sigmoid F1 ได้ AUROC {combined.auroc:.3f}, precision {combined.precision:.3f} "
                  f"และ recall {combined.recall:.3f} ค่าฐานเตือนทุกช่วงมี precision {combined.n_positive/combined.n:.3f}</p>")
        pages.append(page(1,f"สิ่งที่จะได้ · เกณฑ์แจ้งเตือน / {family}",
            "<p class=note>กำหนดคลาสบวกเมื่อ balanced accuracy จริงต่ำกว่า 0.70 ใช้ cutoff ที่ maximize Youden J บนชุด fit ของแต่ละ fold แล้วประเมินบนชุด held-out</p>"+note+
            "<div class=cols><div><h3>ภาพรวมทุกสัญญาณ</h3>"+
            table(["แบบ","สัญญาณ","N","AUROC","Prec.","Recall"],
                  [[r.design,r.signal,r.n,n(r.auroc),n(r.precision),n(r.recall)] for r in subset.itertuples()],"dense")+
            "</div><div><h3>แยก fold · ใช้ raw balanced accuracy</h3>"+
            table(["แบบ","กันออก","N","บวก","cutoff BA","AUROC","Prec.","Recall"],
                  [[r.design,NAMES.get(r.held,r.held),r.n,r.n_positive,n(-cut.loc[(r.design,r.held)]),
                    n(r.auroc),n(r.precision),n(r.recall)]
                   for r in view.itertuples()],"small")+
             "<p>เมื่อ BA ที่ประมาณได้ ≤ cutoff จึงแจ้งเตือน เกณฑ์นี้วัดการตรวจพบคุณภาพต่ำก่อนเทรนใหม่</p></div></div>"))

    resources = pd.read_csv(OUT/"resources.csv")
    daily=pd.read_csv(OUT/"daily_test.csv")
    total=daily.groupby("dataset").agg(days=("day","size"),flows=("n_flows","sum"),attack=("n_attack","sum"),
                                        min_daily=("attack_prevalence","min"),max_daily=("attack_prevalence","max"))
    pages.append(page(1,"ความเสี่ยงและต้นทุนการทดลอง",
        "<p>จาก 6 เป็น 18 ทิศทาง โดยยังมีความซ้ำระหว่างทิศทางจากชุดเดียวกันและระหว่างช่วงผสมที่ใช้โฟลว์ร่วมกัน แยกกลุ่มฟีเจอร์ และตรวจการกัน lineage ปี 2018 จากชุด fit สองเวอร์ชัน UNSW มีวันบันทึกทับซ้อนกัน และยังไม่ได้เทียบ lineage ระดับโฟลว์</p><div class=cols><div><h3>ค่าใช้จ่ายเทียบรายทิศทาง</h3>"+
        table(["ทิศทาง","เวลา","Peak RSS MiB"],
              [[d(*r.task.split("__")),r.elapsed,n(r.peak_rss_kib/1024,0)] for r in resources.itertuples()
               if "__" in r.task],"small")+"</div><div><h3>องค์ประกอบ test pool รายวัน UTC</h3>"+
        table(["ชุด","วัน","โฟลว์","Attack","ช่วง prevalence"],
              [[NAMES[name],int(r.days),int(r.flows),int(r.attack),f"{r.min_daily:.2%}–{r.max_daily:.2%}"]
               for name,r in total.iterrows()],"small")+
        "<p>รายงานรายวันใช้ test pool ตัวอย่าง 30% NetFlow ตารางนี้แสดงการกระจายของวัน ส่วน performance หลักวัดจากหน้าต่างตามเวลาและช่วงผสม</p></div></div>"))
    cic_daily=pd.read_csv(AUDIT/"cic_daily_audit.csv")
    pages.append(page(1,"ขั้นที่ 1 · โฟลว์และสัดส่วน Attack รายวัน",
        "<p>NetFlow สรุปจาก test pool ตามวัน UTC ส่วน CIC ใช้หน้าต่างเดิมแล้วตัดการนับซ้ำจากสองทิศทางขาเข้า สำหรับ CIC17 ระบุวันตามไฟล์ capture</p><div class=cols><div>"+
        table(["NetFlow","วัน UTC","โฟลว์","Attack"],
              [[NAMES[r.dataset],r.day,f"{r.n_flows:,}",f"{r.attack_prevalence:.2%}"] for r in daily.itertuples()],"small")+
        "</div><div>"+table(["CIC","วัน","โฟลว์","Attack"],
              [[NAMES[r.target],r.day,f"{r.n:,}",f"{r.prevalence:.2%}"] for r in cic_daily.itertuples()],"small")+
        "</div></div>"))
    pages.append(page(1,"ภาพรวม Macro-F1 จาก combined holdout",
        table(["ช่วง","0.5","ฐานต้นทาง","มัธยฐาน fit","Raw","Sigmoid","BBSE","Ridge","Ridge+","Ridge เฉพาะ Sigmoid"],
              [[fam,*[n(p.set_index("estimator").loc[k,"mae"]) for k in
                      ("const05","baseline","fold_median","raw","sigmoid","bbse","ridge_core","ridge_broad","ridge_single_sigmoid_macro_f1")]]
               for fam,p in comp.groupby("family")])+
        '<div class=cols>'+''.join(f'<img src="{(OUT/f"pooled_f1_{metric}.png").as_uri()}">'
                                    for metric in ("mae","spearman"))+'</div>'+
        "<p>ρ ในภาพรวมคำนวณข้ามทิศทาง ค่าคงที่ 0.5 ไม่มีความแปรปรวนจึงไม่มี ρ</p>"))
    pages.append(status(1))
    doc(1,pages)


def part_two() -> None:
    """Report inference on all archived class profiles and the label-free pilot."""
    stats=pd.read_csv(AUDIT/"class_inference.csv")
    picked=stats.query("signal=='shap_spearman' and model!='pooled'")
    pooled=stats.query("model=='pooled'")
    filtered=pd.read_csv(AUDIT/"filtered_classes.csv")
    tau=pd.read_csv(AUDIT/"kendall_by_seed.csv").groupby(["model","source","target"]).tau_b.median()
    overlap=pd.read_csv(OUT/"class_overlap.csv").query("source<target")
    pilot=pd.read_csv(PILOT/"predicted_class_shap.csv")
    psummary=pd.read_csv(PILOT/"pilot_correlations.csv")
    pages=[page(2,"3.2 วัด explanation drift รายคลาส", """
<h3>คำถามวิจัย</h3><p>เมื่อโอน IDS ข้ามชุดข้อมูล การพึ่งฟีเจอร์คล้ายกันสำหรับคลาสเดียวกันสัมพันธ์กับ recall ของคลาสนั้นหรือไม่</p>
<h3>งานที่เกี่ยวข้อง</h3><p>ข้อเสนอเดิมแยกการอธิบายย้อนหลังจากการใช้ข้อมูลคำอธิบายเป็นตัวพยากรณ์ ในรอบนี้ประเมินทั้งการจัดกลุ่มด้วยป้ายกำกับจริงและ pilot ที่จัดกลุ่มด้วยผลทำนาย</p>
<h3>วิธีทำ · ขั้นที่ 1 เทรนโมเดลแยกและคำนวณ SHAP รายคลาส</h3><p>ใช้ผลเดิม 7 โมเดล · 5 seeds · 7 คลาส · 2 ทิศทาง CIC รวม 490 แถว คำนวณจากโปรไฟล์ mean absolute SHAP ที่เก็บไว้ สูงสุด 32 โฟลว์ต่อคลาส</p>
<h3>ขั้นที่ 2 เทียบอันดับฟีเจอร์และ Jaccard</h3><p>คำนวณ Spearman, Kendall tau-b และ Jaccard เมื่อ k เป็น 5, 10 และ 20 ค่า p ใช้ permutation ระดับคลาส 10,000 ครั้ง ช่วงความเชื่อมั่นใช้ class-cluster bootstrap 10,000 ครั้ง</p>"""+
        table(["ขอบเขต","สัญญาณ","แถว","คลาส","ρ","p","95% CI","Bootstrap ใช้ได้"],
              [[r.scope,r.signal,r.n_rows,r.n_classes,n(r.rho),n(r.p,4),f"[{n(r.ci_low)}, {n(r.ci_high)}]",r.n_bootstrap_defined]
               for r in pooled.itertuples()],"small")+
        "<p>Jaccard top-5 บนชุดเต็มให้ความสัมพันธ์บวก (ρ = 0.238, p = 0.0469) ส่วน top-10, top-20 และ Spearman อันดับทั้งหมดอยู่ใกล้ศูนย์ ผล top-5 หลังกรองมี CI คร่อมศูนย์ ค่า p เป็นแบบไม่ปรับหลายการทดสอบ ผลจึงขึ้นกับการเลือก k และการกรอง</p>")]
    merged=picked.query("scope=='full'").merge(picked.query("scope!='full'"),on=["model","source","target"],suffixes=("_a","_b"))
    pages.append(page(2,"ขั้นที่ 3 · ผลแยกโมเดลและทิศทาง",
        table(["โมเดล","ทิศทาง","ρ เต็ม","p","CI 95%","Bootstrap","ρ หลังกรอง","p","CI 95%","Bootstrap","τ-b มัธยฐาน"],
              [[r.model,d(r.source,r.target),n(r.rho_a),n(r.p_a),f"[{n(r.ci_low_a)},{n(r.ci_high_a)}]",r.n_bootstrap_defined_a,
                n(r.rho_b),n(r.p_b),f"[{n(r.ci_low_b)},{n(r.ci_high_b)}]",r.n_bootstrap_defined_b,
                n(tau.loc[(r.model,r.source,r.target)])] for r in merged.itertuples()],"small")+
        "<p>Bootstrap คือจำนวนรอบที่ ρ นิยามได้จาก 10,000 รอบ ค่า τ-b วัดความสัมพันธ์กับ recall ราย seed แล้วสรุปมัธยฐาน</p>"))
    cuts=filtered.groupby(["model","class"]).removed_directions.sum().unstack(fill_value=0)
    pages.append(page(2,"ขั้นที่ 1 และ 3 · คลาสร่วมและแถวที่ถูกกรอง",
        table(["โมเดล",*cuts.columns],[[k,*v] for k,v in zip(cuts.index,cuts.to_numpy(),strict=True)],"small")+
        "<p>จำนวนแถวตัดรวม 134 จาก 490 ใช้เงื่อนไข recall เป็นศูนย์ทั้งสองทิศทางใน model × seed × class</p>"+
        table(["คู่ NetFlow","คลาสโจมตีร่วม","ชื่อคลาสหลัง normalize"],
              [[d(r.source,r.target),r.n_shared,"—" if pd.isna(r.classes) else r.classes] for r in overlap.itertuples()],"small")+
        "<p>ไม่มีคู่ NetFlow ผ่านเกณฑ์ ≥3 คลาสโจมตีร่วมตามแผน ตาราง checkpoint ยืนยันว่า Logistic Regression ได้ seed 42–46 ทุกชุด แต่สัมประสิทธิ์/จุดตัดเท่ากันทั้งหมดภายใต้ solver L-BFGS</p>"))
    pages.append(page(2,"สิ่งที่จะได้ · ทดลองใช้คลาสที่โมเดลทำนาย",
        "<p>ใช้ LightGBM seed 42 จัดกลุ่มปลายทางด้วย predicted class จากโมเดลต้นทาง อธิบายฝั่งต้นทางและฝั่งปลายทางด้วยโมเดลเดียวกัน เปิด label ปลายทางตอนคำนวณ recall</p>"+
        table(["ทิศทาง","คลาส","SHAP ต้นทาง","SHAP ปลายทาง","Pred support","Rank similarity","Top-10 Jaccard","Recall"],
              [[d(r.source,r.target),r.label,r.n_source_shap,r.n_target_shap,r.target_predicted_support,
                n(r.rank_similarity),n(r.top10_jaccard),n(r.transfer_recall)] for r in pilot.itertuples()],"small")+
        table(["ทิศทาง","คลาสที่ใช้ได้","ρ","τ-b"],
              [[d(r.source,r.target),r.n_classes,n(r.rho),n(r.tau_b)] for r in psummary.itertuples()],"small")))
    pages.append(page(2,"ความเสี่ยงและการใช้ผลในข้อ 1",
        "<p>Ridge เพิ่มสัญญาณในข้อ 1 รับ SHAP rank distance และ top-10 distance แบบไม่ใช้ label ปลายทางจากการรวมทั่วหน้าต่าง ส่วน pilot แบบแยก predicted class ข้างต้นตรวจความเป็นไปได้อีกวิธีและเก็บผลแยกจาก Ridge</p>"+
        "<p>หลายโมเดลใช้คลาสและการแบ่งข้อมูลเดียวกัน และบางคลาสมี recall เป็นศูนย์ มีทั้ง model direction ที่เป็นบวกและลบ การวิเคราะห์หลักแบบรวมยังไม่พบความสัมพันธ์ที่เสถียรพอใช้จัดอันดับความเสี่ยงจากคลาสเพียงอย่างเดียว</p>"+
        f'<img src="{(PILOT/"predicted_class_shap.png").as_uri()}">'))
    pages.append(status(2))
    doc(2,pages)

if __name__=="__main__":
    part_one()
    part_two()
