from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path.cwd()))
from scripts.audit_testbed_loto_v4 import OUT, WORK, CIC, NF

def table(df):
    header='| '+' | '.join(map(str,df.columns))+' |'
    rule='| '+' | '.join('---' for _ in df.columns)+' |'
    body=['| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in r)+' |' for r in df.itertuples(index=False,name=None)]
    return '\n'.join([header,rule,*body])

data=pd.read_csv(OUT/'source_inputs.csv')
geo=pd.read_csv(OUT/'window_geometry.csv')
labels=pd.read_csv(OUT/'attack_label_mapping.csv')
cols=pd.read_csv(OUT/'feature_harmonization.csv')
shap=pd.read_csv(OUT/'shap_3_2_audit.csv')
label_observed=labels[labels.evidence.eq('observed local file')]
nf18=label_observed.query("dataset=='NF-CSE-CIC-IDS2018-v3'")
assert set(nf18.audit_family)>= {'DoS','DDoS'}
assert (nf18.groupby('audit_family')['count'].sum().loc[['DoS','DDoS']]>0).all()
assert len(shap)==7
checks=[]
for name in CIC:
    x,*_=joblib.load(WORK/f'{name}.cohort.joblib',mmap_mode='r')
    duration=x['Flow Duration'].to_numpy()
    packets=x['Total Fwd Packets'].to_numpy()+x['Total Backward Packets'].to_numpy()
    rate=x['Flow Packets/s'].to_numpy()
    selected=(duration>0)&(packets>0)&np.isfinite(rate)
    implied=packets[selected]*1e6/duration[selected]
    ratio=np.isclose(implied,rate[selected],rtol=1e-3,atol=1e-6).mean()
    checks.append(dict(dataset=name,n=len(implied),fraction_agree=f'{ratio:.3%}'))
    assert ratio>.9
g=geo.groupby(['dataset','panel']).agg(windows=('n','size'),min_attack=('n_attack','min'),
                                       max_attack=('n_attack','max'),min_extra=('extra','min'),max_extra=('extra','max')).reset_index()
assert geo.n.eq(2000).all()
for _,p in geo.query("panel=='mixed'").groupby('dataset'):
    assert p.n_attack.value_counts().sort_index().to_dict()=={100:10,400:10,1000:10,1600:10}
report=f"""# Audit ก่อนประเมิน cross-dataset IDS v4

ตรวจและตรึงข้อมูลก่อนสร้าง Leave-One-Testbed-Out manifest และก่อน fit ตัวประมาณหรือรันการทำนาย v4

## 1.1 Feature harmonization

จับคู่เฉพาะภายใน exporter เดียวกัน CICFlowMeter กับ NetFlow ไม่ส่งฟีเจอร์ข้ามกลุ่ม แต่รวมสัญญาณระดับหน้าต่างใน estimator เดิม ชื่อ canonical ของ CIC อิง CIC17 และ map alias ของ CIC18/CIC-UNSW ส่วน NetFlow ใช้ชื่อใน CSV ตรงกันทั้งสี่ชุด โดยใช้รายการฟีเจอร์เดียวกันภายในกลุ่ม

| การวัด | CICFlowMeter | NetFlow | ผลตรวจ |
|---|---|---|---|
| Flow duration | Flow Duration, μs | FLOW_DURATION_MILLISECONDS, ms | คงหน่วยเดิมภายในสคีมา ไม่จับคู่ข้าม exporter |
| Inter-arrival time | Flow/Fwd/Bwd IAT, μs | SRC_TO_DST_IAT_* / DST_TO_SRC_IAT_* | พจนานุกรม NetFlow ที่แนบไม่ระบุหน่วย IAT อย่างชัดเจน จึงตัดแปดคอลัมน์ใน NetFlow ทุกชุด |
| Active/Idle | CICFlowMeter เวลาสัมพัทธ์จาก implementation | ใช้ DURATION_IN/OUT, ms ใน NetFlow กับความหมาย native | ไม่ถือว่าฟีเจอร์เทียบกันข้ามสคีมา |
| อัตราและขนาด | bytes/s, packets/s, bytes ตามคอลัมน์ | bytes/s หรือ bits/s ตามคอลัมน์ | คงหน่วยและนิยามของแต่ละ exporter |
| identifiers และ labels | ตัด Destination Port, Src Port, IP, Flow ID, Timestamp และ Label | ตัดสอง IP, สอง port, สอง timestamp, DNS_QUERY_ID, L7_PROTO, Label และ Attack | L7_PROTO เป็นตัวแทน protocol/บริการที่อาจสัมพันธ์กับ port จึงตัดแบบอนุรักษ์นิยม |

ตรวจ duration ของตัวอย่าง train CIC โดยคำนวณ packets/s ย้อนจากจำนวน packets และ duration หน่วย μs (% ที่สอดคล้อง ใช้ relative tolerance 0.001)

{table(pd.DataFrame(checks))}

จำนวนฟีเจอร์ก่อน train-only preprocessing และขนาดชุดข้อมูล

{table(data.drop(columns=['sha256','file']))}

[feature_harmonization.csv](feature_harmonization.csv) มีทุกคอลัมน์ดิบต่อ dataset พร้อม canonical name, หน่วยที่ทราบ, การ map และสถานะใช้ ค่าสถิติเครื่องมือ export อาจยังต่างกันแม้ใช้ชื่อและหน่วยเดียวกัน หลักฐานผู้พัฒนาและผู้เผยแพร่ [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter/blob/master/ReadMe.txt), [การคำนวณใน BasicFlow](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java), [CIC-UNSW-NB15](https://www.unb.ca/cic/datasets/cic-unsw-nb15.html) และพจนานุกรม CSV จากผู้เผยแพร่ NetFlow ในชุดข้อมูลที่ระบุใน [source_inputs.csv](source_inputs.csv)

## 1.2 Attack label mapping

อ่าน label จากไฟล์เต็มทั้งเจ็ดชุด NetFlow ตรวจทุกคู่ (Attack, Label) ว่าสอดคล้องกับ binary benign/attack โดยแยก DoS และ DDoS ชั้น audit แม้เทียบทั้งคู่เป็น Attack ในตัวประมาณ Recall/FPR CIC17 ตอนนี้มีไฟล์ parquet ที่รวม label แล้ว จึงแจกแจงทุกค่าที่สังเกตได้ใน parquet และเพิ่มทุกคีย์ normalized จาก mapping ท้องถิ่นแยกสถานะหลักฐาน ไม่ใส่จำนวนดิบต่อ variant ที่ไม่มีไฟล์ต้นฉบับให้ตรวจ

{table(label_observed.groupby('dataset').agg(observed_values=('raw_value','size'),flows=('count','sum')).reset_index())}

NF-2018 ยืนยันทั้ง DoS และ DDoS จาก label ดิบจริง โดยสรุปแยก variant ดังนี้ ชื่อไฟล์ในเครื่องคือ NF-CICIDS2018-v3.csv อ้างอิง [ทะเบียนผู้เผยแพร่ University of Queensland](https://researchdata.edu.au/nf-cse-cic-ids2018-v3/3485181)

{table(nf18[['raw_value','count','audit_family','binary_class']])}

ตารางเต็ม [attack_label_mapping.csv](attack_label_mapping.csv) แยกชื่อดิบ, family เพื่อ audit, binary target และ mapping ที่ใช้ฝึกจริง CIC17/CIC18 คงโมเดล LightGBM เจ็ดคลาสเดิม จึงไม่รวม Heartbleed/PortScan ใน cohort CIC17 ของรอบนี้ ไม่ตีความผล Recall นอกเจ็ดคลาสที่ครอบคลุม ส่วน CIC-UNSW และ NetFlow ใช้ LightGBM แบบ binary ตามเดิม

## 1.3 Window construction

- v3 เดิมของ CIC สุ่มแถวภายใน time intervals และไฟล์ CIC17 ที่มีในเครื่องไม่มี timestamp ใช้ลำดับการส่งออกที่ผ่าน chronology audit ของ repo ได้เพียง proxy จึงแยก CIC17 เป็น **row-order sensitivity** ไม่มีผล timestamp-verified ใน fold ที่มี CIC17 เป็นปลายทาง ส่วน CIC17 ยังใช้เป็นต้นทางในแผงหลัก และมีผลตามปกติในแผง mixed
- แผง chronological ใหม่ใช้แถวติดกัน 2,000 แถวจาก test pool ที่เรียง timestamp จริงภายใน capture/วัน ไม่สุ่มสมาชิก ใช้ row ID เมื่อ timestamp ซ้ำ คัด block ตามตำแหน่งที่กำหนดไว้ ไม่ใช้ Attack prevalence คัดแผงนี้ แยก NS สำหรับ CIC กับ ms สำหรับ NetFlow กรอง 14 records ของ CIC18 นอกวัน capture ที่ระบุใน sidecar
- ตรวจว่า split 70/30 ภายในกลุ่ม capture × class ไม่มีแถวซ้ำข้ามฝั่งและเวลาสูงสุดของ train ≤ เวลาต่ำสุดของ test ค่าเดียวกันที่ขอบเป็น timestamp collision และตัดสินลำดับด้วย row id ตารางด้านบนบันทึกจำนวน boundary เหล่านี้
- Mixed สุ่ม seed 42 ครบสัดส่วน 5/20/50/80% อย่างละ 10 ช่วง ตรวจไม่ซ้ำภายในช่วง อนุญาตใช้แถวซ้ำข้ามช่วง NF-BoT เสริมเฉพาะ Benign นอกตัวอย่างเดิมจาก 30% ท้ายตามเวลาของ Benign ทั้งไฟล์ และหลังแถว Benign ฝึกสุดท้ายอย่างเคร่งครัด ผลเสริมนี้ใช้เฉพาะ mixed ความขึ้นต่อกันของหน้าต่างจัดการด้วย cluster bootstrap

{table(g)}

รายละเอียดเวลา สมาชิก และ prevalence อยู่ใน [window_membership.csv.gz](window_membership.csv.gz) และ [window_geometry.csv](window_geometry.csv)

## 1.4 Target-label leakage

พบว่า preprocessor และ checkpoint เก่าของ CIC ทั้งสามชุดยังรับ Destination Port จึงแก้แบบเดียวกันทั้งสามชุดและ fit **LightGBM สูตรเดิม** หลังตัดฟีเจอร์ ไม่ reuse checkpoint ที่ใช้คอลัมน์ต้องห้าม สำหรับ NetFlow ใช้สูตรเดิมเพื่อให้การตัด L7/IAT มีผลทั้งฝั่งฝึกและทดสอบ ไม่เพิ่มตระกูล classifier หรือเปลี่ยน hyperparameter เพื่อไล่ผล

ป้ายกำกับปลายทางใช้เฉพาะตรวจ cohort, สร้าง mixed windows และให้คะแนนจริงภายหลัง การทำนายรับเฉพาะ predictor matrix และดัชนีสมาชิก โดย source calibration, rates, median และ scale ใช้ข้อมูลตามขอบเขตฝึกของแต่ละชั้นเท่านั้น Split manifest ต้องยืนยันว่าไม่มีทิศทางที่แตะ testbed ซึ่งกันออกจากชุด fit meta-estimator ทั้ง source และ target การสร้าง mixed แบบกำหนด prevalence เป็น controlled evaluation จึงรายงานแยกจาก chronological ปกติ

## 1.5 ตรวจ SHAP 3.2 จากหลักฐานเดิม

ตรวจ protocol, โค้ด และ n_shap ใน attributions ที่เก็บไว้ รวม cohort seed 42, model seeds 42–46, target คือคลาสจริงใน test ของ v1 ต่อโมเดลและชุดข้อมูล ส่วนภาคเสริม v3 มี LightGBM/CatBoost ขนาด nested 32/128 และ predicted-label อีกการทดลองแยก งานนี้ไม่รันหรือขยาย 3.2

{table(shap)}

SHAP ที่ใช้เป็น drift indicator ใน 3.1 ใช้โพรไฟล์ mean absolute TreeSHAP 500 แถวจาก source validation และ 500 แถวจากหน้าต่างโดยไม่ใช้ target label ประกอบการเทียบอันดับและ top-10

## มติแก้ไขก่อนเปิดขั้น 2

schema ใหม่ตัด identifiers และคอลัมน์ที่ยังยืนยันการเทียบหน่วยไม่ได้ สร้างหน้าต่าง chronological ใหม่แบบ contiguous และแยก CIC17 proxy เมื่อไม่มี timestamp เก็บแผน estimator/baseline/CI ไว้ใน config ที่มี SHA-256 และยังไม่คำนวณผลประสิทธิภาพ ณ เวลาสรุป audit นี้
"""
(OUT/'audit_report.md').write_text(report,encoding='utf-8')
