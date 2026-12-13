# Cross-dataset IDS v5 — ผลการทดลอง LightGBM

**13 ธันวาคม 2026 · เวลาไทย**

สัดส่วนที่ LightGBM ทำนายเป็น Attack ให้ MAE ต่ำกว่า Ridge core สำหรับทั้ง Attack Recall และ FPR ในแผง chronological ทั้งสี่เงื่อนไขและทุกระดับ minimum class support ที่ทดลอง ภายใต้ strict temporal ภายใน capture ค่า MAE ของวิธีนี้คือ **0.0616 สำหรับ Recall และ 0.0418 สำหรับ FPR** เทียบกับ **0.1306 และ 0.0647** ของ Ridge core บนหน้าต่างร่วม 364 และ 354 คู่ตามลำดับ Ridge core ยังชนะ Source และ training-fold Median เมื่อรวมหน้าต่าง strict แต่แพ้ Median ด้าน Recall ใน 7 จาก 14 ทิศทาง [ผลจับคู่](paired_ridge_comparisons.csv)

## 1. Freeze และทำซ้ำผล v4

ตรวจ SHA-256 ตาม manifest ผลเดิม 27 ไฟล์และชุดส่งตรวจ 57 ไฟล์ ตรงครบ 84 รายการ Snapshot ก่อน–หลังรวม 169 ไฟล์ ครอบคลุมโมเดลและ cohort จาก cache ที่ใช้ทดลอง อินพุตทั้งเจ็ดชุดตรงกับแฮช v4 และ config ตรงกับ source commit 43163033cc0a8fdeea46e50ea6a174b92c3b54d1 [ก่อนรัน](v4_before_sha256.csv) · [หลังรัน](v4_after_sha256.csv) · [อินพุต](v4_input_sha256.csv)

ทำซ้ำ forecast ของ Ridge สองรุ่นจาก blind/truth และ split manifest เดิมได้ **5,184 ค่า** รวม Balanced Accuracy แบบ direct คลาดเคลื่อนสูงสุด **1.11 × 10⁻¹⁶** จากค่าที่จัดเก็บ Recall MAE เดิมคือ 0.0868 เทียบกับ Source 0.6749 และ Median 0.1681 ส่วน FPR ได้ 0.0745, 0.1144 และ 0.2018 ตามลำดับ ช่วงเชื่อมั่น 95% ของผลต่างแบบจับคู่ใน v4 ถ่วงน้ำหนักตาม testbed และอยู่ต่ำกว่าศูนย์สำหรับ Recall แต่คร่อมศูนย์สำหรับ FPR ผลต่าง MAE ใน v5 เป็นค่าเฉลี่ยแบบจับคู่ต่อหน้าต่าง ใช้ตีความเชิงพรรณนา [ผลทำซ้ำ](v4_forecast_reproduction.csv) · [ช่วงเชื่อมั่น v4](../testbed_loto_v4/step4_paired_baselines.csv)

## 2. Coverage ของหน้าต่าง

กู้กฎจากโค้ด v4 และตรวจสมาชิกตรงกับ manifest เดิม เรียงเวลาเริ่มและ row ID ภายใน capture จาก test cohort แล้วใช้บล็อกขนาดและ stride 2,000 flows หน้าต่างท้ายที่ไม่เต็มนับเป็น candidate ที่ตัดออก v4 เดิมเลือกบล็อกแบบเว้นระยะสูงสุด 8 บล็อกต่อชุดข้อมูล ผลที่ตรึง estimator ตรวจย้อนกลับได้ว่าค่าพยากรณ์ในหน้าต่างเดิมตรงกัน [สัญญาณ v4](v4_frozen_source_reproduction.csv) · [หน้าต่างเดิม](frozen_original_window_check.csv)

| แผง chronological | ทิศทาง | Candidate รวมเศษ | เข้าเกณฑ์ | ใช้จริง | Attack = 0 | Benign = 0 |
|---|---:|---:|---:|---:|---:|---:|
| v4 เดิม | 16 | 734 | 710 | 128 | 32 | 12 |
| v4 ทุกหน้าต่าง ตรึง estimator | 16 | 734 | 710 | 710 | 191 | 96 |
| v4 ทุกหน้าต่าง fit estimator ใหม่ | 16 | 734 | 710 | 710 | 191 | 96 |
| Strict temporal ภายใน capture | 14 | 429 | 414 | 414 | 50 | 60 |

หน่วยนับคือคู่ทิศทาง–หน้าต่าง v4 เดิมตัดบล็อกที่ไม่เต็ม 24 และข้ามบล็อกเต็ม 582 ตามเพดาน 8 ส่วน strict ตัดบล็อกประเมินที่ไม่เต็ม 15 แผง mixed เดิมมี 720 คู่ แผง CIC17 row order เดิมมี 16 คู่และเพิ่มเป็น 84 เมื่อใช้ทุกบล็อกเต็ม ทั้งสองแผงแยกจากผลหลัก หน้าต่างที่คลาสหนึ่งหายยังเข้าเกณฑ์สร้างหน้าต่าง และ endpoint ที่ตัวหารเป็นศูนย์จะเป็น N/A [ราย capture](coverage_by_capture.csv) · [รายทิศทางและ testbed](coverage_by_direction.csv) · [สมาชิก](window_membership.csv.gz)

| Held-out testbed | v4 เดิม | v4 ทุกบล็อกเต็ม | Strict ทุกบล็อกเต็ม |
|---|---:|---:|---:|
| CIC18 | 40 | 217 | 115 |
| UNSW | 40 | 223 | 119 |
| NF-BoT | 24 | 135 | 90 |
| NF-ToN | 24 | 135 | 90 |

การขยายเฉพาะ evaluation ทำให้ Ridge MAE เปลี่ยนจาก 0.0868 เป็น 0.0792 สำหรับ Recall และจาก 0.0745 เป็น 0.0642 สำหรับ FPR เมื่อใช้หน้าต่างเต็ม fit Ridge และ Median ด้วย ได้ 0.0710 และ 0.0466 ตามลำดับ การเปลี่ยนนี้คง LightGBM และ source validation ของ v4 [ผลทั้งสี่เงื่อนไข](metrics.csv)

## 3. Strict temporal และขอบเขตที่ยืนยันได้

v4 แบ่ง train/test ภายใน capture × class และใช้ test pool ของแต่ละชุดเป็น source validation เมื่อชุดนั้นเป็นต้นทาง พบ 98,031 แถวใน pool ดังกล่าวที่มี order ก่อน order สูงสุดของ train ใน capture เดียวกัน รวม 12,751 แถวที่วัดด้วย row order ของ CIC17 และพบ row overlap เป็นศูนย์ [audit v4](v4_temporal_audit.csv)

Strict ใช้ rank เวลาเริ่ม 50%, 60%, 80% ภายใน capture เป็นจุดตัดร่วมทุกคลาส ช่วงที่ได้ใช้กับ LightGBM fit, source validation สำหรับ sigmoid/Source/BBSE, หน้าต่าง fit Ridge/Median และหน้าต่างประเมินตามลำดับ แถวที่เริ่มตรงจุดตัดเข้าช่วงถัดไปพร้อมกัน และตัด 3,190 flows ที่คร่อมจุดตัดจาก cohort 1.8 ล้าน flows สำหรับ CIC18 เปลี่ยนเป็นการสุ่มจากแถวในวันที่ sidecar ยืนยันก่อนอ่าน label ทุก fold ของ Ridge กัน direction ที่แตะ held-out testbed ทั้งสองฝั่งตาม LOTO [row split](strict_row_split_manifest.csv.gz) · [fold split](split_manifest.csv) · [สถานะโมเดลต้นทาง](strict_source_model_status.csv)

- **ภายใน capture:** ตรวจครบ 96 คู่ของช่วงใน 16 captures เวลาจบสูงสุดของช่วงก่อนน้อยกว่าเวลาเริ่มต่ำสุดของช่วงหลัง และ row overlap เป็นศูนย์ ตรวจสมาชิกทุกแถวในหน้าต่าง Ridge-fit และ evaluation เทียบกับ partition และ cutoff แล้ว
- **เวลา flow:** NetFlow ใช้ FLOW_START_MILLISECONDS และ FLOW_END_MILLISECONDS ตาม feature dictionary หน่วย ms ส่วน CIC18 และ CIC-UNSW ใช้ local timestamp ในหน่วย ns บวก Flow Duration ในหน่วย µs และเผื่อความละเอียดหนึ่งวินาทีเป็นค่าเวลาจบโดยประมาณ ใน implementation ของ CICFlowMeter ที่ใช้อ้างอิง Timestamp มาจากเวลาเริ่ม flow และ duration คือเวลาที่พบ packet ล่าสุดลบด้วยเวลาเริ่ม แผง strict จึงยืนยันได้ตามเวลาจบที่ผู้ส่งออกบันทึกไว้หรือค่าประมาณดังกล่าว
- **ทั้ง dataset และข้าม testbeds:** โมเดลที่รวมหลาย capture ของ CIC18 และ CIC-UNSW มีข้อมูล fit จาก capture หลังเมื่อเทียบกับ evaluation ของ capture แรกตามปฏิทินที่บันทึก การยืนยันเวลาข้าม testbed ต้องอาศัยหลักฐาน time origin หรือการซิงก์นาฬิกา และเวลา export, ingestion หรือ label delivery ที่ตรวจร่วมกันได้ CIC17 ไม่มี timestamp จึงกันออกทั้งในฐานะ source และ target ของ strict

[ช่วงข้อมูล LightGBM และ source validation](strict_temporal_audit.csv) · [คู่ช่วงเวลา](strict_temporal_role_pairs.csv) · [ตรวจสมาชิกหน้าต่าง](strict_window_temporal_checks.csv) · [เวลาที่บันทึกทั้ง dataset](strict_dataset_recorded_time_comparison.csv) · [ขอบเขต Ridge ตาม fold และทิศทาง](strict_claim_scope_by_direction.csv)

บน 14 ทิศทางร่วม ค่า Ridge MAE ของ v4 fit ใหม่และ strict คือ 0.0752 กับ 0.1306 สำหรับ Recall และ 0.0503 กับ 0.0647 สำหรับ FPR โดยใช้หน้าต่างของแต่ละ protocol เมื่อจับคู่เฉพาะสมาชิกที่ตรงกันครบ 2,000 flows พบ **19 หน้าต่างปลายทาง** (NF-ToN 18 และ NF-UNSW 1) รวม 57 คู่ทิศทาง–หน้าต่าง สำหรับกลุ่มนี้ Ridge ได้ Recall MAE 0.0494 กับ 0.0544 บน 48 คู่ และ FPR 0.0575 กับ 0.0699 บน 57 คู่ ค่าที่เปลี่ยนรวมผลของ LightGBM, calibration และข้อมูล fit Ridge ภายใต้ protocol ใหม่ [ทิศทางร่วม](common_direction_protocol_metrics.csv) · [row overlap](membership_overlap.csv) · [หน้าต่างที่ตรงกัน](exact_membership_windows.csv) · [ผลบนสมาชิกเดียวกัน](exact_membership_metrics.csv)

## 4. Baseline และ ablation

ตารางแสดง pooled MAE ของคู่ที่นิยามในแผง chronological โดยให้แต่ละคู่ทิศทาง–หน้าต่างน้ำหนักเท่ากัน การตัดสินว่า Ridge ชนะหรือแพ้ใช้ชุดร่วมของ estimator คู่นั้น

| Estimator | Recall v4 เดิม | Recall ตรึง | Recall fit ใหม่ | Recall strict | FPR v4 เดิม | FPR ตรึง | FPR fit ใหม่ | FPR strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ridge core | 0.0868 | 0.0792 | 0.0710 | 0.1306 | 0.0745 | 0.0642 | 0.0466 | 0.0647 |
| Predicted attack fraction | **0.0640** | **0.0578** | **0.0578** | **0.0616** | **0.0307** | **0.0205** | **0.0205** | **0.0418** |
| Ridge attack-rate-only | 0.0753 | 0.0691 | 0.0647 | 0.0668 | 0.0500 | 0.0415 | 0.0336 | 0.0616 |
| Ridge raw-only | 0.1785 | 0.1496 | 0.1471 | 0.1625 | 0.1952 | 0.1940 | 0.1812 | 0.1959 |
| Ridge sigmoid-only | 0.1058 | 0.1014 | 0.1009 | 0.1133 | 0.0806 | 0.0747 | 0.0757 | 0.3376 |
| Ridge without-BBSE | 0.0778 | 0.0734 | 0.0682 | 0.0730 | 0.0748 | 0.0646 | 0.0459 | 0.0732 |
| Raw | 0.2839 | 0.2502 | 0.2502 | 0.2717 | 0.1821 | 0.1853 | 0.1853 | 0.1975 |
| Sigmoid | 0.1649 | 0.1602 | 0.1602 | 0.1694 | 0.0917 | 0.0900 | 0.0900 | 0.2065 |
| BBSE | 0.5837 | 0.6051 | 0.6051 | 0.6534 | 0.1144 | 0.1111 | 0.1111 | 0.2446 |
| Source | 0.6749 | 0.6875 | 0.6875 | 0.5824 | 0.1144 | 0.1111 | 0.1111 | 0.2321 |
| Training-fold Median | 0.1681 | 0.1549 | 0.1545 | 0.1616 | 0.2018 | 0.2060 | 0.2011 | 0.2559 |
| Constant 0 | 0.1672 | 0.1535 | 0.1535 | 0.1558 | 0.2028 | 0.2073 | 0.2073 | 0.2327 |
| Constant 1 | 0.8328 | 0.8465 | 0.8465 | 0.8442 | 0.7972 | 0.7927 | 0.7927 | 0.7673 |

BBSE มี Recall ที่เทียบได้ 58, 304, 304, 189 คู่ และ FPR 116, 614, 614, 284 คู่ ตามลำดับ วิธีอื่นในตารางมี Recall 96, 519, 519, 364 คู่ และ FPR 116, 614, 614, 354 คู่ BBSE direct ใช้ N/A เมื่อ source TPR/FPR แยกไม่ได้ตาม epsilon หรือ prevalence หลัง clip ทำให้ตัวหารของ endpoint เป็นศูนย์ Ridge ใช้ median ของ training fold แทนค่าที่ขาด หรือ 0 หากคอลัมน์นั้นขาดทั้ง fold [BBSE coverage](bbse_coverage.csv) · [Ridge missingness](ridge_feature_missingness.csv) · [ผลจับคู่](paired_ridge_comparisons.csv)

Ridge core ใช้ raw_attack_recall, sigmoid_attack_recall, bbse_attack_recall และ pred_attack_rate สำหรับ Recall ส่วน FPR ใช้ raw_fpr, sigmoid_fpr, bbse_fpr และ pred_attack_rate รุ่น attack-rate-only ใช้ pred_attack_rate ตัวเดียว รุ่น raw-only และ sigmoid-only ใช้คอลัมน์ที่มี prefix ตรงชื่อและ suffix ตรง endpoint รุ่น without-BBSE ตัดคอลัมน์ bbse ของ endpoint ออก Core เดิมใช้คอลัมน์ bbse ของ endpoint โดยไม่มี bbse_prevalence ทุก Ridge ใช้ median imputation, StandardScaler และ alpha 1 จาก fold ฝึกเดียวกัน Baseline predicted attack fraction ใช้ pred_attack_rate ตรง ๆ ที่ threshold 0.5

Ridge without-BBSE ลด strict Recall MAE จาก 0.1306 เป็น 0.0730 และเพิ่ม FPR MAE จาก 0.0647 เป็น 0.0732 สัดส่วนที่โมเดลทายเป็น Attack เท่ากับ prevalence × Recall + (1 − prevalence) × FPR เมื่อทั้งสองอัตรานิยาม จึงใกล้ Recall ในหน้าต่างที่เกือบทั้งหมดเป็น Attack และใกล้ FPR ในหน้าต่างที่เกือบทั้งหมดเป็น Benign

## 5. Recall ภายในทิศทาง

ตาราง strict เทียบ Ridge กับสัดส่วนที่โมเดลทายเป็น Attack บนหน้าต่างที่ Recall นิยาม ค่า ρ คำนวณภายในแต่ละทิศทาง CSV รวมทั้งสอง endpoint ในทุกแผง ทุก estimator และเหตุผลของ N/A [ผลรายทิศทาง](metrics.csv)

| ต้นทาง → ปลายทาง | คู่ | MAE Ridge | ρ Ridge | MAE สัดส่วน Attack |
|---|---:|---:|---:|---:|
| NF-BoT → NF-CIC18 | 28 | 0.3740 | 0.511 | 0.3638 |
| NF-BoT → NF-ToN | 26 | 0.1352 | 0.930 | 0.0599 |
| NF-BoT → NF-UNSW | 30 | 0.1303 | 0.103 | 0.0904 |
| NF-CIC18 → NF-BoT | 30 | 0.0052 | -0.284 | 0.0002 |
| NF-CIC18 → NF-ToN | 26 | 0.0217 | N/A | 0.0012 |
| NF-CIC18 → NF-UNSW | 30 | 0.0891 | N/A | 0.1295 |
| NF-ToN → NF-BoT | 30 | 0.0096 | 0.719 | 0.0000 |
| NF-ToN → NF-CIC18 | 28 | 0.1171 | 0.338 | 0.0980 |
| NF-ToN → NF-UNSW | 30 | 0.2002 | -0.131 | 0.0214 |
| NF-UNSW → NF-BoT | 30 | 0.0048 | N/A | 0.0000 |
| NF-UNSW → NF-CIC18 | 28 | 0.0093 | N/A | 0.0006 |
| NF-UNSW → NF-ToN | 26 | 0.0000 | N/A | 0.0004 |
| CIC-UNSW → CIC18 | 7 | 0.1816 | 0.852 | 0.0694 |
| CIC18 → CIC-UNSW | 15 | 0.9994 | N/A | 0.0089 |

ใน strict มี ρ นิยาม 8 ทิศทาง เป็นบวก 6 และติดลบ 2 ทิศทาง NF-BoT → NF-ToN และ CIC-UNSW → CIC18 มี ρ สูงถึง 0.930 และ 0.852 ขณะที่ NF-CIC18 → NF-BoT ได้ ρ −0.284 แม้ MAE ต่ำ และ CIC18 → CIC-UNSW มี MAE เกือบ 1 จาก 15 คู่กับ prediction คงที่ ผล MAE รวมจึงบอกความสามารถจัดลำดับ Recall ภายในทิศทางได้จำกัด Ridge ชนะสัดส่วน Attack ด้าน Recall 2 จาก 14 ทิศทาง และด้าน FPR 1 จาก 14 ทิศทาง [ผลจับคู่รายทิศทาง](paired_ridge_comparisons.csv)

| ช่วง Actual Recall | คู่ strict | MAE | ค่าเฉลี่ย prediction − actual |
|---|---:|---:|---:|
| [0, 0.25) | 287 | 0.1190 | +0.1145 |
| [0.25, 0.50) | 10 | 0.2464 | +0.0446 |
| [0.50, 0.75) | 35 | 0.1145 | −0.0989 |
| [0.75, 1] | 32 | 0.2156 | −0.2146 |

Ridge strict ประเมิน Recall ต่ำเกินจริงมากที่สุดในช่วง [0.75, 1] และสูงเกินจริงมากที่สุดในช่วง [0, 0.25) ตารางรวมถ่วงน้ำหนักเท่ากันต่อคู่ทิศทาง–หน้าต่าง CSV ใช้ bin เดียวกันรายทิศทาง รวมช่องที่ไม่มีคู่ [Recall bins](recall_bins.csv)

## 6. Minimum class support

ใช้ Attack ขั้นต่ำสำหรับ Recall และ Benign ขั้นต่ำสำหรับ FPR เกณฑ์ 0 คงทุกหน้าต่าง ส่วน metric ที่ไม่มีตัวหารเป็น N/A ใช้ค่าพยากรณ์เดิมทุกเกณฑ์ ตาราง strict ด้านล่างรวม Ridge core จาก 414 หน้าต่างก่อนกรองในแต่ละ endpoint ค่า ρ แบบ pooled ประกอบผลรายทิศทาง

| Support | Recall หลังกรอง / มีคู่ | Recall MAE | Recall ρ | FPR หลังกรอง / มีคู่ | FPR MAE | FPR ρ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 414 / 364 | 0.1306 | 0.5584 | 414 / 354 | 0.0647 | 0.7974 |
| 10 | 346 / 346 | 0.1359 | 0.5507 | 327 / 327 | 0.0439 | 0.9095 |
| 50 | 313 / 313 | 0.1232 | 0.5282 | 324 / 324 | 0.0430 | 0.9121 |
| 100 | 296 / 296 | 0.0900 | 0.5964 | 315 / 315 | 0.0410 | 0.9125 |

ผล pooled chronological ให้ฝั่งชนะเดิมทุกเกณฑ์ สำหรับ strict ที่ support 100 ส่วนต่าง Recall MAE ของ Ridge เทียบกับสัดส่วน Attack ลดจาก +0.0690 เป็น +0.0407 และส่วนต่าง FPR เปลี่ยนจาก +0.0228 เป็น +0.0249 รายทิศทาง NF-BoT → NF-CIC18 กลับฝั่งมาเป็น Ridge ชนะด้าน Recall เมื่อกำหนด Attack ขั้นต่ำ 50 ส่วน strict FPR ของ NF-BoT ปลายทางไม่มีคู่เหลือเมื่อกำหนด Benign ขั้นต่ำ 50 การกรอง near-all-Benign ตามนิยามเดิม (ทาย Attack <1%) ให้ strict MAE Ridge 0.1800/0.0511 เทียบกับสัดส่วน Attack 0.1127/0.0276 บน 198/228 คู่ของ Recall/FPR [Support ทุกเกณฑ์](class_support_sensitivity.csv) · [รายการผลเปลี่ยน](support_conclusion_changes.csv) · [near-all-Benign](near_all_benign_sensitivity.csv)

## 7. Clipping

เก็บค่าจริงก่อนและหลัง clip พร้อมสถานะ below_zero, above_one, in_range หรือ undefined ค่าเท่ากับ 0 หรือ 1 อยู่ในช่วง ตัวหารคือจำนวน pre-clip ที่นิยาม ซึ่งอาจรวมหน้าต่างที่ actual เป็น N/A

| แผง chronological | Ridge Recall | Ridge FPR |
|---|---:|---:|
| v4 เดิม ทำซ้ำ | 33/128 (25.8%) | 1/128 (0.8%) |
| v4 ทุกหน้าต่าง ตรึง | 192/710 (27.0%) | 4/710 (0.6%) |
| v4 ทุกหน้าต่าง fit ใหม่ | 244/710 (34.4%) | 4/710 (0.6%) |
| Strict temporal | 109/414 (26.3%) | 30/414 (7.2%) |

Strict Recall มี 80 ค่าต่ำกว่า 0 และ 29 ค่าสูงกว่า 1 ส่วน FPR มี 30 ค่าต่ำกว่า 0 สำหรับ BBSE เก็บ pre-clip ของ prevalence แยกจาก endpoint ที่คำนวณหลัง clip ใน strict มี prevalence นิยาม 324 จาก 414 หน้าต่าง และ 30 ค่าต่ำกว่า 0 [ค่ารายหน้าต่าง](clipping_predictions.csv) · [จำนวนและสัดส่วนรายทิศทาง](clipping_summary.csv)

## สถานะงานและหลักฐาน

| ข้อ | สถานะ | หลักฐานหรือขอบเขต |
|---:|---|---|
| 1 | ตรวจครบ | [SHA-256 ก่อน](v4_before_sha256.csv), [หลัง](v4_after_sha256.csv), [ผลทำซ้ำ](v4_forecast_reproduction.csv) |
| 2 | ใช้ทุกบล็อกเต็ม | [Coverage](coverage_by_direction.csv), [สมาชิก](window_membership.csv.gz), [หน้าต่างเดิมบน Ridge ตรึง](frozen_original_window_check.csv) |
| 3 | ยืนยันระดับ capture | [Audit เวลา](strict_temporal_role_pairs.csv), [ขอบเขตตามทิศทาง](strict_claim_scope_by_direction.csv), [ผลบนสมาชิกตรงกัน](exact_membership_metrics.csv) ข้ออ้างข้าม testbeds ต้องมีหลักฐานนาฬิกาและเวลาได้ข้อมูลร่วมกัน ส่วน CIC17 ต้องมี timestamp เพื่อเข้าผล strict |
| 4 | ครบ baseline และ ablation | [Forecasts](predictions.csv), [Fit missingness](ridge_feature_missingness.csv), [ผลจับคู่](paired_ridge_comparisons.csv) |
| 5 | ครบตาม protocol, testbed และ direction | [MAE และ ρ](metrics.csv), [Recall bins](recall_bins.csv) |
| 6 | ครบ 4 เกณฑ์ต่อ endpoint | [Support sensitivity](class_support_sensitivity.csv), [รายการผลเปลี่ยน](support_conclusion_changes.csv) |
| 7 | เก็บ pre-clip และ flag | [ค่ารายหน้าต่าง](clipping_predictions.csv), [สรุป](clipping_summary.csv) |

[แผนที่ตรึงก่อนวัดผล](../../../PLAN_v5.md) · [คำสั่งและเวอร์ชันรันซ้ำ](reproducibility.md) · [ผลทดสอบ 426 รายการ](tests.log)

งานรอบถัดไปให้ทดสอบ classifiers ภายใต้ขอบเขต temporal ที่ยืนยันก่อน จากนั้นวัดความไวต่อ random seeds แล้วจึงประเมินใน independent testbeds เมื่อมีหลักฐานเวลาที่รองรับข้ออ้างของแต่ละชุด
