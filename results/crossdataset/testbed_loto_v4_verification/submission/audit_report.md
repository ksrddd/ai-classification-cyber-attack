# Audit ก่อนประเมิน cross-dataset IDS v4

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

| dataset | n | fraction_agree |
| --- | --- | --- |
| ids2017 | 209993 | 100.000% |
| ids2018 | 210000 | 100.000% |
| cic_unsw_nb15 | 209999 | 100.000% |

จำนวนฟีเจอร์ก่อน train-only preprocessing และขนาดชุดข้อมูล

| dataset | n_train | n_source_validation | n_mixed_pool | n_features | same_time_boundaries |
| --- | --- | --- | --- | --- | --- |
| ids2017 | 210000 | 90000 | 90000 | 76 | 0 |
| ids2018 | 210000 | 90000 | 90000 | 76 | 11 |
| cic_unsw_nb15 | 209999 | 90001 | 90001 | 76 | 1 |
| NF-BoT-IoT-v3 | 210000 | 90000 | 104653 | 37 | 0 |
| NF-CSE-CIC-IDS2018-v3 | 210000 | 90000 | 90000 | 37 | 0 |
| NF-ToN-IoT-v3 | 210000 | 90000 | 90000 | 37 | 0 |
| NF-UNSW-NB15-v3 | 210000 | 90000 | 90000 | 37 | 0 |

[feature_harmonization.csv](feature_harmonization.csv) มีทุกคอลัมน์ดิบต่อ dataset พร้อม canonical name, หน่วยที่ทราบ, การ map และสถานะใช้ ค่าสถิติเครื่องมือ export อาจยังต่างกันแม้ใช้ชื่อและหน่วยเดียวกัน หลักฐานผู้พัฒนาและผู้เผยแพร่ [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter/blob/master/ReadMe.txt), [การคำนวณใน BasicFlow](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java), [CIC-UNSW-NB15](https://www.unb.ca/cic/datasets/cic-unsw-nb15.html) และพจนานุกรม CSV จากผู้เผยแพร่ NetFlow ในชุดข้อมูลที่ระบุใน [source_inputs.csv](source_inputs.csv)

## 1.2 Attack label mapping

อ่าน label จากไฟล์เต็มทั้งเจ็ดชุด NetFlow ตรวจทุกคู่ (Attack, Label) ว่าสอดคล้องกับ binary benign/attack โดยแยก DoS และ DDoS ชั้น audit แม้เทียบทั้งคู่เป็น Attack ในตัวประมาณ Recall/FPR CIC17 ตอนนี้มีไฟล์ parquet ที่รวม label แล้ว จึงแจกแจงทุกค่าที่สังเกตได้ใน parquet และเพิ่มทุกคีย์ normalized จาก mapping ท้องถิ่นแยกสถานะหลักฐาน ไม่ใส่จำนวนดิบต่อ variant ที่ไม่มีไฟล์ต้นฉบับให้ตรวจ

| dataset | observed_values | flows |
| --- | --- | --- |
| NF-BoT-IoT-v3 | 5 | 16933808.0 |
| NF-CSE-CIC-IDS2018-v3 | 15 | 20115529.0 |
| NF-ToN-IoT-v3 | 10 | 27520260.0 |
| NF-UNSW-NB15-v3 | 10 | 2365424.0 |
| cic_unsw_nb15 | 10 | 3540241.0 |
| ids2017 | 9 | 2497980.0 |
| ids2018 | 15 | 11445955.0 |

NF-2018 ยืนยันทั้ง DoS และ DDoS จาก label ดิบจริง โดยสรุปแยก variant ดังนี้ ชื่อไฟล์ในเครื่องคือ NF-CICIDS2018-v3.csv อ้างอิง [ทะเบียนผู้เผยแพร่ University of Queensland](https://researchdata.edu.au/nf-cse-cic-ids2018-v3/3485181)

| raw_value | count | audit_family | binary_class |
| --- | --- | --- | --- |
| Benign | 17514626.0 | Benign | Benign |
| FTP-BruteForce | 386720.0 | FTP-BruteForce | Attack |
| SSH-Bruteforce | 188474.0 | SSH-Bruteforce | Attack |
| DoS_attacks-GoldenEye | 61300.0 | DoS | Attack |
| DoS_attacks-Slowloris | 36040.0 | DoS | Attack |
| DoS_attacks-SlowHTTPTest | 105550.0 | DoS | Attack |
| DoS_attacks-Hulk | 100076.0 | DoS | Attack |
| DDoS_attacks-LOIC-HTTP | 288589.0 | DDoS | Attack |
| DDOS_attack-LOIC-UDP | 3450.0 | DDoS | Attack |
| DDOS_attack-HOIC | 1032311.0 | DDoS | Attack |
| Brute_Force_-Web | 1618.0 | Brute_Force_-Web | Attack |
| Brute_Force_-XSS | 480.0 | Brute_Force_-XSS | Attack |
| SQL_Injection | 440.0 | SQL_Injection | Attack |
| Infilteration | 188152.0 | Infiltration | Attack |
| Bot | 207703.0 | Bot | Attack |

ตารางเต็ม [attack_label_mapping.csv](attack_label_mapping.csv) แยกชื่อดิบ, family เพื่อ audit, binary target และ mapping ที่ใช้ฝึกจริง CIC17/CIC18 คงโมเดล LightGBM เจ็ดคลาสเดิม จึงไม่รวม Heartbleed/PortScan ใน cohort CIC17 ของรอบนี้ ไม่ตีความผล Recall นอกเจ็ดคลาสที่ครอบคลุม ส่วน CIC-UNSW และ NetFlow ใช้ LightGBM แบบ binary ตามเดิม

## 1.3 Window construction

- v3 เดิมของ CIC สุ่มแถวภายใน time intervals และไฟล์ CIC17 ที่มีในเครื่องไม่มี timestamp ใช้ลำดับการส่งออกที่ผ่าน chronology audit ของ repo ได้เพียง proxy จึงแยก CIC17 เป็น **row-order sensitivity** ไม่มีผล timestamp-verified ใน fold ที่มี CIC17 เป็นปลายทาง ส่วน CIC17 ยังใช้เป็นต้นทางในแผงหลัก และมีผลตามปกติในแผง mixed
- แผง chronological ใหม่ใช้แถวติดกัน 2,000 แถวจาก test pool ที่เรียง timestamp จริงภายใน capture/วัน ไม่สุ่มสมาชิก ใช้ row ID เมื่อ timestamp ซ้ำ คัด block ตามตำแหน่งที่กำหนดไว้ ไม่ใช้ Attack prevalence คัดแผงนี้ แยก NS สำหรับ CIC กับ ms สำหรับ NetFlow กรอง 14 records ของ CIC18 นอกวัน capture ที่ระบุใน sidecar
- ตรวจว่า split 70/30 ภายในกลุ่ม capture × class ไม่มีแถวซ้ำข้ามฝั่งและเวลาสูงสุดของ train ≤ เวลาต่ำสุดของ test ค่าเดียวกันที่ขอบเป็น timestamp collision และตัดสินลำดับด้วย row id ตารางด้านบนบันทึกจำนวน boundary เหล่านี้
- Mixed สุ่ม seed 42 ครบสัดส่วน 5/20/50/80% อย่างละ 10 ช่วง ตรวจไม่ซ้ำภายในช่วง อนุญาตใช้แถวซ้ำข้ามช่วง NF-BoT เสริมเฉพาะ Benign นอกตัวอย่างเดิมจาก 30% ท้ายตามเวลาของ Benign ทั้งไฟล์ และหลังแถว Benign ฝึกสุดท้ายอย่างเคร่งครัด ผลเสริมนี้ใช้เฉพาะ mixed ความขึ้นต่อกันของหน้าต่างจัดการด้วย cluster bootstrap

| dataset | panel | windows | min_attack | max_attack | min_extra | max_extra |
| --- | --- | --- | --- | --- | --- | --- |
| NF-BoT-IoT-v3 | chronological | 8 | 1999 | 2000 | 0 | 0 |
| NF-BoT-IoT-v3 | mixed | 40 | 100 | 1600 | 389 | 1875 |
| NF-CSE-CIC-IDS2018-v3 | chronological | 8 | 28 | 1824 | 0 | 0 |
| NF-CSE-CIC-IDS2018-v3 | mixed | 40 | 100 | 1600 | 0 | 0 |
| NF-ToN-IoT-v3 | chronological | 8 | 0 | 1897 | 0 | 0 |
| NF-ToN-IoT-v3 | mixed | 40 | 100 | 1600 | 0 | 0 |
| NF-UNSW-NB15-v3 | chronological | 8 | 0 | 228 | 0 | 0 |
| NF-UNSW-NB15-v3 | mixed | 40 | 100 | 1600 | 0 | 0 |
| cic_unsw_nb15 | chronological | 8 | 0 | 91 | 0 | 0 |
| cic_unsw_nb15 | mixed | 40 | 100 | 1600 | 0 | 0 |
| ids2017 | mixed | 40 | 100 | 1600 | 0 | 0 |
| ids2017 | row_order_sensitivity | 8 | 0 | 2000 | 0 | 0 |
| ids2018 | chronological | 8 | 0 | 437 | 0 | 0 |
| ids2018 | mixed | 40 | 100 | 1600 | 0 | 0 |

รายละเอียดเวลา สมาชิก และ prevalence อยู่ใน [window_membership.csv.gz](window_membership.csv.gz) และ [window_geometry.csv](window_geometry.csv)

## 1.4 Target-label leakage

พบว่า preprocessor และ checkpoint เก่าของ CIC ทั้งสามชุดยังรับ Destination Port จึงแก้แบบเดียวกันทั้งสามชุดและ fit **LightGBM สูตรเดิม** หลังตัดฟีเจอร์ ไม่ reuse checkpoint ที่ใช้คอลัมน์ต้องห้าม สำหรับ NetFlow ใช้สูตรเดิมเพื่อให้การตัด L7/IAT มีผลทั้งฝั่งฝึกและทดสอบ ไม่เพิ่มตระกูล classifier หรือเปลี่ยน hyperparameter เพื่อไล่ผล

ป้ายกำกับปลายทางใช้เฉพาะตรวจ cohort, สร้าง mixed windows และให้คะแนนจริงภายหลัง การทำนายรับเฉพาะ predictor matrix และดัชนีสมาชิก โดย source calibration, rates, median และ scale ใช้ข้อมูลตามขอบเขตฝึกของแต่ละชั้นเท่านั้น Split manifest ต้องยืนยันว่าไม่มีทิศทางที่แตะ testbed ซึ่งกันออกจากชุด fit meta-estimator ทั้ง source และ target การสร้าง mixed แบบกำหนด prevalence เป็น controlled evaluation จึงรายงานแยกจาก chronological ปกติ

## 1.5 ตรวจ SHAP 3.2 จากหลักฐานเดิม

ตรวจ protocol, โค้ด และ n_shap ใน attributions ที่เก็บไว้ รวม cohort seed 42, model seeds 42–46, target คือคลาสจริงใน test ของ v1 ต่อโมเดลและชุดข้อมูล ส่วนภาคเสริม v3 มี LightGBM/CatBoost ขนาด nested 32/128 และ predicted-label อีกการทดลองแยก งานนี้ไม่รันหรือขยาย 3.2

| model | actual_min | actual_max | explainer | background |
| --- | --- | --- | --- | --- |
| catboost | 11 | 32 | Native TreeSHAP (raw margin) | native path statistics, no explicit background |
| lightgbm | 11 | 32 | TreeSHAP (raw margin) | tree_path_dependent, no explicit background |
| logistic_regression | 11 | 32 | Linear SHAP (raw score) | 256 train-only; independent |
| mlp | 11 | 32 | Permutation SHAP (probability) | 2 train-only; independent; 3 permutation cycles |
| random_forest | 11 | 32 | TreeSHAP (probability) | tree_path_dependent, no explicit background |
| stacking | 11 | 32 | Permutation SHAP (probability) | 2 train-only; independent; 3 permutation cycles |
| xgboost | 11 | 32 | TreeSHAP (raw margin) | tree_path_dependent, no explicit background |

SHAP ที่ใช้เป็น drift indicator ใน 3.1 ใช้โพรไฟล์ mean absolute TreeSHAP 500 แถวจาก source validation และ 500 แถวจากหน้าต่างโดยไม่ใช้ target label ประกอบการเทียบอันดับและ top-10

## มติแก้ไขก่อนเปิดขั้น 2

schema ใหม่ตัด identifiers และคอลัมน์ที่ยังยืนยันการเทียบหน่วยไม่ได้ สร้างหน้าต่าง chronological ใหม่แบบ contiguous และแยก CIC17 proxy เมื่อไม่มี timestamp เก็บแผน estimator/baseline/CI ไว้ใน config ที่มี SHA-256 และยังไม่คำนวณผลประสิทธิภาพ ณ เวลาสรุป audit นี้
