# ตรวจสอบผล Cross-dataset IDS v4

ตรวจ commit `43163033cc0a8fdeea46e50ea6a174b92c3b54d1` โดยอ่านผลเดิมและสร้างหน้าต่างจาก metadata ซ้ำเพื่อยืนยันสมาชิก การคำนวณ MAE และ sensitivity ใช้ค่าทำนายที่บันทึกไว้ ไม่มีการ fit หรือเลือก hyperparameter ใหม่

## 1. ชุดไฟล์สำหรับอาจารย์และ SHA-256

ไฟล์เดิมตรงกับ SHA-256 **27/27** รายการ แฮชของ config ตรงทั้งไฟล์ `config.sha256` และ config ใน commit ต้นทาง ชุดส่งตรวจมี **57 ไฟล์ที่ลงแฮช** พร้อม manifest สำหรับตรวจในโฟลเดอร์ชุดส่ง

- [ชุดไฟล์สำหรับอาจารย์](submission/) และ [SHA-256 ของชุดส่ง](submission/SHA256SUMS_submission.txt) แฮชครอบคลุมไฟล์เนื้อหาทั้งหมด ไฟล์ manifest ใช้ตรวจไฟล์เหล่านั้น
- [ผลตรวจแฮชรายไฟล์](tables/integrity.csv) และ [ผลตรวจตาราง Recall/FPR เดิม](tables/published_metrics_check.csv) คำนวณจำนวนคู่และ MAE ซ้ำจากค่าทำนายเดิมตรงครบ 700 แถว
- โค้ดใน `submission/configs/` และ `submission/scripts/` ดึงจาก Git object ของ commit ข้างต้นและมีไฟล์พึ่งพาหลักใน `submission/src/` สำหรับอ้างบรรทัด ข้อมูลดิบและ dependency ที่การทดลองเดิมต้องใช้ระบุใน [reproducibility.md เดิม](submission/reproducibility.md)
- `config.sha256` และ `SHA256SUMS.txt` เดิมอ้าง path จาก root ของ repo คำสั่งในชุดส่งใช้ `SHA256SUMS_submission.txt` ซึ่งอ้างตำแหน่งภายใน `submission/`

## 2. วิธีเลือกหน้าต่าง chronological

สร้างบล็อกเต็มจาก test pool ที่เรียงภายใน capture เลือกได้ครบ 8 หน้าต่างต่อชุดจาก 41–45 บล็อกที่เข้าเงื่อนไข ยืนยันสมาชิกและลำดับครบ **56 หน้าต่าง / 112,000 membership rows** ซึ่งรวม 8 หน้าต่าง row-order ของ CIC17 ตรวจสมาชิกหน้าต่าง mixed เพิ่มอีก **280 หน้าต่าง / 560,000 membership rows**

1. สร้าง cohort 300,000 แถวต่อชุดด้วย seed 42 โดย CIC17/18 สุ่มตามคลาสและเก็บคลาสหายากตามโควตา CIC-UNSW สุ่มหลังกัน 16,000 ตำแหน่งตามทะเบียนเดิม ส่วน NetFlow สุ่มตำแหน่งจาก CSV โดยไม่คืนแถว สำหรับ CIC18 ใช้เฉพาะวันใน capture sidecar ซึ่งตัดออก 14 แถว ส่วน CIC17 ใช้ shared-seven และตัด 90,705 แถวที่ map ไม่ได้ ตัวกรองเหล่านี้เกิดก่อนสร้างหน้าต่าง [audit_testbed_loto_v4.py:96–131, 141–174](submission/scripts/audit_testbed_loto_v4.py#L96) · [sampling.py:80–106](submission/src/crossdataset/sampling.py#L80)
2. แบ่งราว 70/30 ภายใน `capture × class` ตามเวลา ใช้ช่วงท้ายเป็น test pool กลุ่มที่มีแถวเดียวใช้เป็น train ในกรณีเวลาเท่ากัน split ใช้ stable sort ตามลำดับ cohort ส่วนขั้นสร้างหน้าต่างใช้ `row_id` เป็นตัวตัดสินเมื่อเวลาเท่ากัน ตัว split รับ seed ไว้บันทึกและไม่มีการสุ่ม [splits.py:73–121](submission/src/crossdataset/splits.py#L73) · [audit_testbed_loto_v4.py:205–226](submission/scripts/audit_testbed_loto_v4.py#L205)
3. เรียงชื่อ capture ก่อน แล้วเรียงแถว test ในแต่ละ capture ด้วย `(order, row_id)` CIC18 ใช้ `Timestamp` และวันที่จาก sidecar ส่วน CIC-UNSW แยก session เมื่อ timestamp ห่างอย่างน้อยหนึ่งวัน ทั้งสองเก็บ order หน่วย ns ส่วน NetFlow ใช้ `FLOW_START_MILLISECONDS` หน่วย ms และให้แต่ละชุดเป็นหนึ่ง capture [run_explanation_drift.py:152–160](submission/scripts/run_explanation_drift.py#L152) · [run_unsw_holdout.py:41,70–76](submission/scripts/run_unsw_holdout.py#L70) · [run_netflow_v3.py:27](submission/scripts/run_netflow_v3.py#L27) · [audit_testbed_loto_v4.py:101–108,125–128,173](submission/scripts/audit_testbed_loto_v4.py#L101)
4. เริ่มที่แถว test แรกของแต่ละ capture เดินทีละ 2,000 แถวเป็นบล็อกเต็มและทิ้งเศษท้าย capture จากนั้นรวมบล็อกเข้าลิสต์ตามลำดับ ใช้ `k = min(N, 8)` และเลือก index ฐานศูนย์ `floor((i + 0.5) × N / k)` สำหรับ `i = 0,…,k−1` บล็อกที่เหลือถูกเว้นตามตำแหน่งโดยไม่มีเกณฑ์ Attack prevalence หรือ RNG ในขั้นนี้ [audit_testbed_loto_v4.py:177–188](submission/scripts/audit_testbed_loto_v4.py#L177)
5. **CICIDS2017** ไม่มี timestamp ใน parquet ที่ใช้งาน จึงแบ่งตาม `source_file` แล้วเรียงด้วย `_row_index` จากตำแหน่ง CSV เดิม หน้าต่างอยู่ใน `row_order_sensitivity` ซึ่งเป็นตัวแทนลำดับการส่งออก กรณีนี้ใช้โมเดล meta ที่ fit จาก chronological ของ testbed อื่น [audit_testbed_loto_v4.py:116–131, 187](submission/scripts/audit_testbed_loto_v4.py#L116) · [run_testbed_loto_v4.py:49–82](submission/scripts/run_testbed_loto_v4.py#L49)

| ชุดข้อมูล | Capture | แถว test | บล็อกเต็ม | ใช้ | เว้นตามระยะ | แถวเศษ |
| --- | --- | --- | --- | --- | --- | --- |
| CIC17 | 8 | 90000 | 42 | 8 | 34 | 6000 |
| CIC18 | 10 | 90000 | 41 | 8 | 33 | 8000 |
| CIC-UNSW | 2 | 90001 | 44 | 8 | 36 | 2001 |
| NF-BoT | 1 | 90000 | 45 | 8 | 37 | 0 |
| NF-2018 | 1 | 90000 | 45 | 8 | 37 | 0 |
| NF-ToN | 1 | 90000 | 45 | 8 | 37 | 0 |
| NF-UNSW | 1 | 90000 | 45 | 8 | 37 | 0 |

จำนวนบล็อกในตารางนับจาก test pool ของ cohort ที่ตรึงไว้ หน้าต่าง mixed ใช้ seed เดิมสุ่มตามสัดส่วน Attack ที่กำหนด และ NF-BoT เสริม Benign จากแถวท้ายตามลำดับเวลาที่อยู่หลัง Benign ตัวสุดท้ายของ train ตามสูตร v4 ผลตรวจตรงทั้งสมาชิก ลำดับ จำนวนคลาส และแถวเสริม [audit_testbed_loto_v4.py:191–249](submission/scripts/audit_testbed_loto_v4.py#L191) · [ผลตรวจสมาชิก mixed](tables/mixed_membership_check.csv)

รายละเอียด [ต่อ capture](tables/window_selection_by_capture.csv) · [บล็อกเต็มทุกบล็อกพร้อมเหตุผล](tables/window_candidates.csv) · [ผลจับคู่สมาชิกตามลำดับเวลาและลำดับแถว](tables/ordered_membership_check.csv) · [CSV ตารางด้านบน](tables/window_selection.csv)

## 3. Distribution และหน้าต่างที่ทายเกือบทั้งหมดเป็น Benign

ในแผง chronological ตัวจำแนกทาย Attack ต่ำกว่า 1% ใน **66/128 direction-windows** เมื่อกรองออก Ridge ยังมี pooled MAE ต่ำกว่าฐานทั้งห้าบนคู่ที่เทียบได้ทั้ง Recall และ FPR ในแผง chronological, mixed และผลรวมทุกแผง ส่วน Recall ของ CIC17 row-order ให้ fold median และ constant-0 ต่ำกว่า Ridge หลังกรอง

นับ direction-window เป็นหนึ่งผลการทำนายต่อ `source × target × panel × window_id` เพราะหน้าต่าง target เดียวกันมีได้หลายโมเดลต้นทาง ค่าจริงของ Recall คือ TP/(TP+FN) และ FPR คือ FP/(FP+TN) แสดง N/A หากขาดคลาสที่เป็นตัวหาร ค่าจริงและค่า Ridge ใน boxplot ใช้ทุกค่าที่นิยามได้ของชุดนั้น จึงอาจมี n ต่างกัน

| มาตรวัด | ชุดค่า | n | Min | Median | Max |
| --- | --- | --- | --- | --- | --- |
| Recall | ค่าจริง | 96 | 0.0000 | 0.0000 | 1.0000 |
| Recall | Ridge | 128 | 0.0000 | 0.0455 | 0.8857 |
| FPR | ค่าจริง | 116 | 0.0000 | 0.0113 | 1.0000 |
| FPR | Ridge | 128 | 0.0009 | 0.0503 | 1.0000 |

สัดส่วนที่ทายเป็น Attack คือ `(TP+FP)/n_flows` ตรงกับ `pred_attack_rate` ที่บันทึกไว้ สัดส่วนจริงคือ `(TP+FN)/n_flows` ใช้เกณฑ์ต่ำกว่า 1% แบบ strict กับสัดส่วนทำนาย

| แผง | ทั้งหมด | ทาย Attack <1% | เหลือ |
| --- | --- | --- | --- |
| Chronological | 128 | 66 | 62 |
| Mixed | 720 | 285 | 435 |
| Row order (CIC17) | 16 | 7 | 9 |
| รวมทุกแผง | 864 | 358 | 506 |

ผล chronological หลังกรอง โดยเทียบ Ridge กับฐานบนคู่เดียวกัน ค่า Δ ติดลบหมายถึง Ridge มี error ต่ำกว่า

| มาตรวัด | เทียบกับ | n คู่ | MAE Ridge | MAE ฐาน | Δ MAE |
| --- | --- | --- | --- | --- | --- |
| Recall | Source | 47 | 0.1611 | 0.5318 | -0.3707 |
| Recall | Fold median | 47 | 0.1611 | 0.3328 | -0.1716 |
| Recall | BBSE | 46 | 0.1630 | 0.5254 | -0.3624 |
| Recall | Constant 0 | 47 | 0.1611 | 0.3332 | -0.1720 |
| Recall | Constant 1 | 47 | 0.1611 | 0.6668 | -0.5057 |
| FPR | Source | 62 | 0.1004 | 0.1802 | -0.0799 |
| FPR | Fold median | 62 | 0.1004 | 0.3554 | -0.2551 |
| FPR | BBSE | 62 | 0.1004 | 0.1802 | -0.0799 |
| FPR | Constant 0 | 62 | 0.1004 | 0.3625 | -0.2621 |
| FPR | Constant 1 | 62 | 0.1004 | 0.6375 | -0.5372 |

- [Min/median/max ทุก direction และ testbed](tables/distribution.csv) · [สัดส่วนจริงและทำนายทุกหน้าต่าง](tables/predicted_attack_fraction.csv) · [รายชื่อหน้าต่างต่ำกว่า 1%](tables/near_all_benign.csv) · [จำนวนแยกตามกลุ่ม](tables/near_all_benign_counts.csv)
- [MAE/Spearman หลังกรองทุกกลุ่ม](tables/metrics_without_near_benign.csv) · [ผลจับคู่ก่อนและหลังกรอง](tables/ridge_paired.csv)

![สัดส่วน Attack จริงเทียบกับที่ทาย แผง chronological แยกตาม testbed](figures/attack_fraction_chronological_testbed_attack_fraction.png)

![การกระจาย Recall จริงและค่าของ Ridge แผง chronological แยกตาม testbed](figures/boxplot_chronological_testbed_attack_recall.png)

## 4. Baseline คงที่ 0 และ 1

ในแผง chronological Ridge มี pooled MAE **0.0868 สำหรับ Recall** และ **0.0745 สำหรับ FPR** ต่ำกว่าทั้ง constant-0 และ constant-1 เมื่อรวมตามหน้าต่าง อย่างไรก็ตาม Ridge ให้ FPR MAE สูงกว่าฐานคงที่ 0 ใน NF-BoT และแผง row-order ให้ Recall MAE ต่ำสุดร่วมกันที่ fold median กับ constant-0

คำนวณ MAE และ Spearman ρ จากคู่จริง–ทำนายที่นิยามได้ ผล pooled ถ่วงน้ำหนักเท่ากันทุก direction-window และผลรวมข้ามแผงเป็นตัวเลขเชิงพรรณนาที่แผง mixed มีจำนวนมากที่สุด กรณีค่าจริงหรือค่าทำนายเป็นค่าคงที่ หรือมีคู่ไม่พอ ให้ ρ เป็น N/A สำหรับ BBSE ใช้ source rate เป็นอันดับแทนเฉพาะคู่ที่ BBSE มีค่า เพื่อให้ผลที่เท่ากันเชิงพีชคณิตได้อันดับเสมอกัน ความต่างจากการปัดทศนิยมจึงไม่สร้างสัญญาณลวง ส่วน MAE ใช้ค่าที่บันทึกจริง

| แผง | วิธี | Recall n | MAE | ρ | FPR n | MAE | ρ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chronological | Ridge | 96 | 0.0868 | 0.7839 | 116 | 0.0745 | 0.7740 |
| Chronological | Source | 96 | 0.6749 | 0.3326 | 116 | 0.1144 | 0.7196 |
| Chronological | Fold median | 96 | 0.1681 | 0.0160 | 116 | 0.2018 | -0.0850 |
| Chronological | BBSE | 58 | 0.5837 | 0.4229 | 116 | 0.1144 | 0.7196 |
| Chronological | Constant 0 | 96 | 0.1672 | N/A | 116 | 0.2028 | N/A |
| Chronological | Constant 1 | 96 | 0.8328 | N/A | 116 | 0.7972 | N/A |
| Mixed | Ridge | 720 | 0.0403 | 0.7836 | 720 | 0.0361 | 0.9291 |
| Mixed | Source | 720 | 0.6690 | 0.2180 | 720 | 0.0808 | 0.7646 |
| Mixed | Fold median | 720 | 0.1655 | -0.0501 | 720 | 0.1606 | 0.1027 |
| Mixed | BBSE | 621 | 0.6296 | 0.3471 | 720 | 0.0808 | 0.7646 |
| Mixed | Constant 0 | 720 | 0.1650 | N/A | 720 | 0.1698 | N/A |
| Mixed | Constant 1 | 720 | 0.8350 | N/A | 720 | 0.8302 | N/A |
| Row order (CIC17) | Ridge | 10 | 0.0656 | 0.3135 | 14 | 0.0225 | 1.0000 |
| Row order (CIC17) | Source | 10 | 0.7351 | -0.1569 | 14 | 0.0728 | 0.8682 |
| Row order (CIC17) | Fold median | 10 | 0.0636 | N/A | 14 | 0.0711 | N/A |
| Row order (CIC17) | BBSE | 7 | 0.6747 | -0.3944 | 14 | 0.0728 | 0.8682 |
| Row order (CIC17) | Constant 0 | 10 | 0.0636 | N/A | 14 | 0.0755 | N/A |
| Row order (CIC17) | Constant 1 | 10 | 0.9364 | N/A | 14 | 0.9245 | N/A |
| รวมทุกแผง | Ridge | 826 | 0.0460 | 0.7676 | 850 | 0.0411 | 0.8894 |
| รวมทุกแผง | Source | 826 | 0.6705 | 0.2293 | 850 | 0.0853 | 0.7567 |
| รวมทุกแผง | Fold median | 826 | 0.1646 | 0.0161 | 850 | 0.1647 | 0.0902 |
| รวมทุกแผง | BBSE | 686 | 0.6262 | 0.3561 | 850 | 0.0853 | 0.7567 |
| รวมทุกแผง | Constant 0 | 826 | 0.1640 | N/A | 850 | 0.1727 | N/A |
| รวมทุกแผง | Constant 1 | 826 | 0.8360 | N/A | 850 | 0.8273 | N/A |

[ตาราง MAE และ Spearman ทุก direction และ testbed](tables/metrics.csv) มีทั้งตัวหารตามข้อมูลที่แต่ละวิธีมี (`n_paired`) และผลแบบทุกวิธีมีค่าบนแถวเดียวกัน (`n_common`) ตั้งแต่ CIC17 ใน chronological ที่ไม่มีหน้าต่างไปจนถึง testbed ที่มี coverage ครบ

| แผง | ระดับ | Boxplot Recall | Boxplot FPR | Scatter Recall | Scatter FPR | Attack fraction |
| --- | --- | --- | --- | --- | --- | --- |
| Chronological | direction | [Recall](figures/boxplot_chronological_direction_attack_recall.png) | [FPR](figures/boxplot_chronological_direction_fpr.png) | [Recall](figures/scatter_chronological_direction_attack_recall.png) | [FPR](figures/scatter_chronological_direction_fpr.png) | [Actual vs predicted](figures/attack_fraction_chronological_direction_attack_fraction.png) |
| Chronological | testbed | [Recall](figures/boxplot_chronological_testbed_attack_recall.png) | [FPR](figures/boxplot_chronological_testbed_fpr.png) | [Recall](figures/scatter_chronological_testbed_attack_recall.png) | [FPR](figures/scatter_chronological_testbed_fpr.png) | [Actual vs predicted](figures/attack_fraction_chronological_testbed_attack_fraction.png) |
| Mixed | direction | [Recall](figures/boxplot_mixed_direction_attack_recall.png) | [FPR](figures/boxplot_mixed_direction_fpr.png) | [Recall](figures/scatter_mixed_direction_attack_recall.png) | [FPR](figures/scatter_mixed_direction_fpr.png) | [Actual vs predicted](figures/attack_fraction_mixed_direction_attack_fraction.png) |
| Mixed | testbed | [Recall](figures/boxplot_mixed_testbed_attack_recall.png) | [FPR](figures/boxplot_mixed_testbed_fpr.png) | [Recall](figures/scatter_mixed_testbed_attack_recall.png) | [FPR](figures/scatter_mixed_testbed_fpr.png) | [Actual vs predicted](figures/attack_fraction_mixed_testbed_attack_fraction.png) |
| Row order (CIC17) | direction | [Recall](figures/boxplot_row_order_sensitivity_direction_attack_recall.png) | [FPR](figures/boxplot_row_order_sensitivity_direction_fpr.png) | [Recall](figures/scatter_row_order_sensitivity_direction_attack_recall.png) | [FPR](figures/scatter_row_order_sensitivity_direction_fpr.png) | [Actual vs predicted](figures/attack_fraction_row_order_sensitivity_direction_attack_fraction.png) |
| Row order (CIC17) | testbed | [Recall](figures/boxplot_row_order_sensitivity_testbed_attack_recall.png) | [FPR](figures/boxplot_row_order_sensitivity_testbed_fpr.png) | [Recall](figures/scatter_row_order_sensitivity_testbed_attack_recall.png) | [FPR](figures/scatter_row_order_sensitivity_testbed_fpr.png) | [Actual vs predicted](figures/attack_fraction_row_order_sensitivity_testbed_attack_fraction.png) |

![ค่าจริงเทียบกับค่าทำนาย Recall แผง chronological แยกตาม testbed](figures/scatter_chronological_testbed_attack_recall.png)

## 5. ตรวจ BBSE และ estimation coverage

ทุกค่า Recall/FPR ที่ BBSE นิยามได้ตรงกับ source baseline ภายใน tolerance 10⁻¹² ตามการตัดทอนในสูตรของ v4 เมื่อ prevalence เป็น 0 ตัวหาร Recall เป็นศูนย์ ทำให้ Recall ขาด **152 จาก 864** direction-windows ส่วน FPR นิยามได้ทั้งหมด ไม่มี fallback ในเส้นทางนี้

1. ใช้ hard threshold 0.5 เดียวกันบน source validation และ target ให้ `t = TPR_source`, `f = FPR_source` และ `q = สัดส่วนที่ทาย Attack ใน target` สำหรับ label shift ใช้ nuisance rates สองค่านี้คงเดิม จึงได้ `q = t × p + f × (1−p)`
2. แก้ `p_raw = (q−f)/(t−f)` แล้ว clip ลง [0,1] ถ้า `|t−f| ≤ 10⁻⁶` จะได้ N/A สำหรับ prevalence และทั้งสอง rates กรณี prevalence นอกช่วงเป็นการ clip โดยตรง
3. สร้างสัดส่วน soft counts `TP = p×t`, `FN = p×(1−t)`, `FP = (1−p)×f`, `TN = (1−p)×(1−f)` ดังนั้น Recall = t เมื่อ p > 0 และ FPR = f เมื่อ p < 1 ทั้งสองนิยามพร้อมกันเมื่อ 0 < p < 1 ความเท่ากันเป็นผลจากโครงสร้าง BBSE ในโค้ดนี้ ยืนยันได้จาก [run_testbed_loto_v4.py:108–118,124–133,150–155](submission/scripts/run_testbed_loto_v4.py#L150) และ [ค่า EPSILON](submission/scripts/run_f1_estimator_comparison.py#L33)

**คำนวณมือจาก CIC17 → CIC18** ใช้ source TPR = 0.916237777 และ FPR = 0.000967014

- **time#01** ใช้ q = 70/2000 = 0.0350 ได้ `p = (0.0350 − 0.000967014) / (0.916237777 − 0.000967014) ≈ 0.037183517` ให้ TP ≈ 0.034068943, FN ≈ 0.003114574, FP ≈ 0.000931057 และ TN ≈ 0.961885426 เมื่อหาร TP/(TP+FN) ได้ 0.916237777 และ FP/(FP+TN) ได้ 0.000967014
- **time#03** ใช้ q = 1/2000 = 0.0005 ได้ `p_raw ≈ -0.000510247` แล้ว clip เป็น 0 ได้ TP = FN = 0 ขณะที่ FP ≈ 0.000967014 และ TN ≈ 0.999032986 Recall จึงเป็น N/A แม้ค่าจริงวัดได้ ส่วน FPR ≈ 0.000967014 ตรง source baseline

| แผง | ทั้งหมด | ได้ prevalence | ได้ Recall | ได้ FPR | ได้ทั้งคู่ | ต่ำกว่า 0¹ | สูงกว่า 1¹ | p ที่บันทึก = 0 | ใกล้ขอบ¹ | Singular | Fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronological | 128 | 128 | 79 | 128 | 79 | 37 | 0 | 49 | 12 | 0 | 0 |
| Mixed | 720 | 720 | 621 | 720 | 621 | 98 | 0 | 99 | 1 | 0 | 0 |
| Row order (CIC17) | 16 | 16 | 12 | 16 | 12 | 4 | 0 | 4 | 0 | 0 | 0 |
| รวมทุกแผง | 864 | 864 | 712 | 864 | 712 | 139 | 0 | 152 | 13 | 0 | 0 |

¹ คำนวณจากค่าที่มีใน CSV โดยนับนอกช่วงเมื่อห่างขอบเกิน 10⁻¹² และนับใกล้ขอบเมื่อห่างไม่เกิน tolerance นี้ ใช้ prevalence ที่บันทึกไว้บอกกรณีที่ v4 ตัดสินเป็น 0 หรือ 1 โดยตรง

[Coverage แยก direction และ testbed](tables/bbse_coverage.csv) · [ผลคำนวณทุกหน้าต่าง](tables/bbse_windows.csv) · [ตัวเลขเต็มของสองตัวอย่าง](tables/bbse_examples.csv)

## 6. รายละเอียด Ridge

Ridge หลักใช้สัญญาณระดับหน้าต่าง 4 ตัวต่อ endpoint ตั้ง alpha = 1.0 แบบตายตัวและ fit median imputer กับ scaler ใน train fold เท่านั้น การตรวจ manifest และจำนวน fit rows ตรงกับผลเดิมทุก fold ที่มีผลให้คะแนน จำนวน strict clip ยังระบุได้เป็นช่วงในกลุ่มที่มีค่าค้างที่ขอบ

| โมเดล | Input | วิธีคำนวณ | โค้ด v4 |
| --- | --- | --- | --- |
| Ridge และ Ridge + drift | raw_attack_recall / raw_fpr | ใช้ p = 1 − P(Benign) เป็นความน่าจะเป็น Attack ใน soft confusion counts แล้วคำนวณ Recall หรือ FPR | run_testbed_loto_v4.py:108–118, 124–130, 154 |
| Ridge และ Ridge + drift | sigmoid_attack_recall / sigmoid_fpr | ใช้ p หลังปรับด้วย LogisticRegression บน logit(p) ที่ fit บน source validation ใช้ hard decision ชุดเดิม | run_testbed_loto_v4.py:124–136, 154 |
| Ridge และ Ridge + drift | bbse_attack_recall / bbse_fpr | ใช้ source TPR/FPR และ prevalence จาก BBSE คำนวณ rates ถ้า denominator เป็นศูนย์ให้ N/A | run_testbed_loto_v4.py:108–112, 150–155 |
| Ridge และ Ridge + drift | pred_attack_rate | สัดส่วน hard decisions ที่ p ≥ 0.5 | run_testbed_loto_v4.py:124–130, 150–160 |
| Ridge + drift | domain_auc | ROC AUC ของตัวจำแนก source/target จากข้อมูลตัวอย่างขนาดเท่ากันและแยกประเมิน origin label | run_explanation_drift.py:261–276 |
| Ridge + drift | mmd2 | MMD² แบบ biased ใช้ RBF kernel และ median ของระยะกำลังสองที่เป็นบวกจากตัวอย่างรวม | run_explanation_drift.py:248–258 |
| Ridge + drift | mean_conf | ค่าเฉลี่ย max(p, 1 − p) ในหน้าต่าง | run_testbed_loto_v4.py:159–162 |
| Ridge + drift | atc | สัดส่วน confidence ที่ถึง threshold ซึ่งใช้ quantile ระดับ 1 − accuracy ของ source validation | run_testbed_loto_v4.py:136, 159–162 |
| Ridge + drift | shap_rank_dist | 1 − Spearman ของโปรไฟล์ค่าเฉลี่ย &#124;SHAP&#124; ที่ฝั่งต้นทางและฝั่งหน้าต่าง | run_testbed_loto_v4.py:139–164; run_explanation_drift.py:84–93 |
| Ridge + drift | shap_top10_dist | 1 − Jaccard ระหว่างชุดฟีเจอร์ SHAP ที่มีค่าเฉลี่ยเป็นบวกและติดอันดับสูงสุดไม่เกิน 10 ตัว | run_testbed_loto_v4.py:139–164; run_explanation_drift.py:84–100 |

- `raw` และ `sigmoid` รวมค่าคาดหมายของ TP/FP/FN/TN จาก probability ภายใต้ hard decision ชุดเดียวกัน Ridge ใช้ endpoint-specific rates พร้อม `pred_attack_rate` เท่านั้น Ridge + drift เพิ่ม 6 ตัวตามตาราง ตาราง `fitted_features.csv` เดิมบันทึก **ฟีเจอร์ระดับ flow สำหรับ LightGBM** หลัง preprocessing จึงใช้ตรวจ classifier ต้นทาง ส่วนรายชื่อ input จริงของ Ridge อยู่ใน config และ `fit_predict` [config.json](submission/config.json) · [evaluate_testbed_loto_v4.py:26–38](submission/scripts/evaluate_testbed_loto_v4.py#L26) · [run_testbed_loto_v4.py:86–105](submission/scripts/run_testbed_loto_v4.py#L86) · [ฟีเจอร์ IDS ที่บันทึกไว้](tables/ids_fitted_features.csv)
- สร้าง pipeline แยกตาม panel, held-out testbed และ metric ตัด train rows ที่ขาดค่าจริงของ endpoint แล้ว fit `SimpleImputer(strategy="median", keep_empty_features=True)` → `StandardScaler()` → `Ridge(alpha=1.0)` ทั้งชุดใช้ train inputs และ train outcomes ส่วน test inputs มาจาก blind table ค่าจริงปลายทางถูกแนบในขั้น scoring [evaluate_testbed_loto_v4.py:26–72](submission/scripts/evaluate_testbed_loto_v4.py#L26)
- โค้ดไม่มี inner validation หรือ alpha search ใน v4 จึงไม่มีการใช้ held-out testbed เลือก alpha ภายใน LOTO จาก manifest CSV/JSON ยืนยันว่า train directions ไม่มีทั้ง source และ target ที่อยู่ใน held-out testbed ตรวจ `n_fit` และคำนวณ fold median ตรงกับ archive จาก selectors เดิม ตารางผลระบุ fold chronological ของ CIC17 ซึ่งมี test 0 ตาม manifest [run_testbed_loto_v4.py:43–83](submission/scripts/run_testbed_loto_v4.py#L43) · [ผลตรวจ fold](tables/ridge_fold_checks.csv)
- โค้ดใช้ `np.clip(model.predict(...),0,1)` ที่บรรทัด 38 ก่อนบันทึก ไม่พบผล pre-clip หรือ Ridge checkpoint ใน artefacts v4 ที่เก็บไว้ จึงแยกค่าที่เท่าขอบตั้งแต่แรกออกจากค่าที่ถูก clip ไม่ได้ หากไม่มีค่าที่ขอบ จำนวน clip เป็น 0 แน่นอน หากมี จำนวนจริงอยู่ระหว่าง 0 ถึงจำนวนค่าที่ขอบ การตรวจนี้คงเงื่อนไขไม่ fit ใหม่ [evaluate_testbed_loto_v4.py:33–42](submission/scripts/evaluate_testbed_loto_v4.py#L33) · [ขอบเขตจำนวน clip ตาม fold รวม BA](tables/ridge_clip_bounds.csv) · [CSV นิยามฟีเจอร์](tables/ridge_features.csv)

| แผง | วิธี | มาตรวัด | N | จบที่ 0 | จบที่ 1 | จำนวน clip ที่เป็นไปได้ |
| --- | --- | --- | --- | --- | --- | --- |
| chronological | Ridge | Recall | 128 | 33 | 0 | 0–33 |
| chronological | Ridge | FPR | 128 | 0 | 1 | 0–1 |
| chronological | Ridge + drift | Recall | 128 | 47 | 3 | 0–50 |
| chronological | Ridge + drift | FPR | 128 | 17 | 1 | 0–18 |
| mixed | Ridge | Recall | 720 | 253 | 0 | 0–253 |
| mixed | Ridge | FPR | 720 | 30 | 0 | 0–30 |
| mixed | Ridge + drift | Recall | 720 | 114 | 38 | 0–152 |
| mixed | Ridge + drift | FPR | 720 | 28 | 0 | 0–28 |
| row_order_sensitivity | Ridge | Recall | 16 | 6 | 0 | 0–6 |
| row_order_sensitivity | Ridge | FPR | 16 | 0 | 0 | 0 |
| row_order_sensitivity | Ridge + drift | Recall | 16 | 1 | 0 | 0–1 |
| row_order_sensitivity | Ridge + drift | FPR | 16 | 1 | 0 | 0–1 |

## 7. จำนวน Attack/Benign และ class-support sensitivity

ทุกหน้าต่าง chronological ที่ปลายทางเป็น NF-BoT มี Benign เพียง **0 หรือ 1 flow** เกณฑ์ขั้นต่ำ 10 ต่อคลาสจึงตัดออกทั้ง 24 direction-windows ขณะที่ภาพรวม chronological ยังเหลือ 67 หน้าต่างและ Ridge มี MAE ต่ำสุดในหกวิธีที่ตรวจทั้ง Recall และ FPR ที่เกณฑ์ 10, 50 และ 100

| Window ID | Attack | Benign | จำนวนทิศทางที่ทาย Attack <1% |
| --- | --- | --- | --- |
| time#01 | 1999 | 1 | 2 |
| time#02 | 1999 | 1 | 2 |
| time#03 | 1999 | 1 | 3 |
| time#04 | 2000 | 0 | 3 |
| time#05 | 2000 | 0 | 3 |
| time#06 | 1999 | 1 | 3 |
| time#07 | 2000 | 0 | 3 |
| time#08 | 2000 | 0 | 3 |

ตาราง NF-BoT ด้านบนรวมจำนวนจริงของ target window เดียวกันที่ใช้กับสามทิศทาง (NF-2018, NF-ToN และ NF-UNSW เป็น source) เมื่อมี Benign เพียง 1 flow FPR จริงจะเป็น 0 หรือ 1 ตาม decision ของ flow เดียว เมื่อ Benign = 0 FPR เป็น N/A ที่ baseline support 0 ค่า MAE ของ constant-0 สำหรับ FPR ของ NF-BoT คือ 0.0833 ขณะที่ Ridge ให้ 0.1561 โดยคำนวณจาก 12 คู่ที่มี FPR จริง ค่าประกอบสำหรับ Attack support ต่ำใช้หลักเดียวกันกับ Recall

กำหนดว่า `n_attack ≥ cutoff` และ `n_benign ≥ cutoff` ต้องจริงพร้อมกัน เกณฑ์ 0 ไม่ตัดหน้าต่างตาม support แต่ metric ที่ไม่มีตัวหารยังเป็น N/A และไม่นับใน MAE ตารางนี้แสดง MAE แบบ available-case ส่วน CSV มีจำนวนคู่ของ BBSE และ MAE บนชุดร่วมครบทุก baseline

| ขอบเขต | ขั้นต่ำต่อคลาส | มาตรวัด | เหลือ | Ridge | Source | Fold median | BBSE | Constant 0 | Constant 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronological รวม | 0 | Recall | 128 | 0.0868 | 0.6749 | 0.1681 | 0.5837 | 0.1672 | 0.8328 |
| Chronological รวม | 0 | FPR | 128 | 0.0745 | 0.1144 | 0.2018 | 0.1144 | 0.2028 | 0.7972 |
| Chronological รวม | 10 | Recall | 67 | 0.1099 | 0.6545 | 0.2130 | 0.5940 | 0.2117 | 0.7883 |
| Chronological รวม | 10 | FPR | 67 | 0.0622 | 0.1067 | 0.2361 | 0.1067 | 0.2384 | 0.7616 |
| Chronological รวม | 50 | Recall | 58 | 0.0843 | 0.6278 | 0.2273 | 0.5465 | 0.2258 | 0.7742 |
| Chronological รวม | 50 | FPR | 58 | 0.0679 | 0.1093 | 0.2315 | 0.1093 | 0.2341 | 0.7659 |
| Chronological รวม | 100 | Recall | 47 | 0.0803 | 0.5737 | 0.2660 | 0.4933 | 0.2665 | 0.7335 |
| Chronological รวม | 100 | FPR | 47 | 0.0754 | 0.1250 | 0.2643 | 0.1250 | 0.2675 | 0.7325 |
| Chronological NF-BoT | 0 | Recall | 24 | 0.0063 | 0.7450 | 0.0311 | 0.4746 | 0.0311 | 0.9689 |
| Chronological NF-BoT | 0 | FPR | 24 | 0.1561 | 0.1006 | 0.0880 | 0.1006 | 0.0833 | 0.9167 |
| Chronological NF-BoT | 10 | Recall | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Chronological NF-BoT | 10 | FPR | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Chronological NF-BoT | 50 | Recall | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Chronological NF-BoT | 50 | FPR | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Chronological NF-BoT | 100 | Recall | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Chronological NF-BoT | 100 | FPR | 0 | N/A | N/A | N/A | N/A | N/A | N/A |

- [Attack/Benign ทุก direction, testbed และ window พร้อมธง <10/<50/<100 แยกตามคลาส](tables/window_class_support.csv) · [NF-BoT ทุกแผง](tables/nf_bot_window_support.csv) · [CSV ของตาราง NF-BoT ด้านบน](tables/nf_bot_chronological_by_window.csv)
- [จำนวนหน้าต่างต่ำกว่าเกณฑ์ทั้งสองคลาส](tables/support_threshold_counts.csv) · [MAE sensitivity ทุกวิธีและทุกกลุ่ม](tables/support_sensitivity.csv)

![MAE และจำนวนหน้าต่าง chronological ที่เหลือเมื่อเพิ่ม minimum class support](figures/support_sensitivity_chronological.png)

## ปัญหาที่พบ

1. **ความหมายของ chronological split** เวลาของ train และ test เรียงกันภายใน capture และคลาส ในแผง timestamp จริงพบ **10 จาก 48 หน้าต่างปลายทาง** มี flow ที่เวลาอยู่ก่อนเวลาล่าสุดใน train ของ capture เดียวกัน รวม 16,019 จาก 96,000 membership rows เมื่อเช็กจาก split ของชุดข้อมูลนั้นโดยไม่แบ่งคลาส การตรวจยืนยันว่า train/test row IDs ไม่ซ้ำและ Ridge แยก held-out testbed ตาม manifest การเลือกแถวเข้า test pool อาศัย label ของปลายทางตั้งแต่ขั้น split แม้การเลือกบล็อกและการทำนาย Ridge จะใช้ข้อมูลตามลำดับและฟีเจอร์ที่กำหนด จึงควรอธิบายผลเป็นการประเมินบน test pool ของ v4 [หลักฐานระดับหน้าต่าง](tables/ordered_membership_check.csv) · [โค้ด split ตามคลาส](submission/src/crossdataset/splits.py#L73)
2. **BBSE Recall ขาดแบบสัมพันธ์กับผลทำนาย** BBSE ไม่คืน Recall เมื่อ estimated prevalence เป็น 0 แม้บางหน้าต่างจะมี Attack จริง การเทียบ MAE คนละชุดอาจชวนให้ตีความผิด ให้รายงาน n และเปรียบเทียบบนคู่ร่วม ส่วน Spearman ควรรวมค่า BBSE ที่เท่ากันเชิงพีชคณิตเป็น tie [Coverage](tables/bbse_coverage.csv) · [MAE บนคู่เดียวกัน](tables/ridge_paired.csv)
3. **FPR ของ NF-BoT และค่า clip ที่สูญหาย** แผง chronological ของ NF-BoT มี Benign ไม่พอสำหรับข้อสรุป FPR ที่เสถียร และข้อมูลที่บันทึกไว้ยังยืนยันจำนวน strict clips ไม่ได้ในกลุ่มที่มีค่าอยู่ที่ขอบ ควรระบุข้อจำกัดของ support ในรายงาน และบันทึกค่า pre-clip หรือ flag ต่อแถวในรอบที่ได้รับอนุญาต [NF-BoT](tables/nf_bot_window_support.csv) · [จำนวนค่าที่ขอบ](tables/ridge_clip_bounds.csv)

## สรุปความน่าเชื่อถือของ v4

**เชื่อถือได้สำหรับการรายงานผลเชิงพรรณนาของหน้าต่าง v4 ชุดนี้** แฮชและสมาชิกหน้าต่างตรงกับหลักฐานต้นทาง ค่า Recall/FPR และ MAE ที่เผยแพร่คำนวณซ้ำได้ และไม่พบ held-out testbed ใน selectors ที่ใช้ fit Ridge ข้อได้เปรียบ pooled MAE ใน chronological ยังคงอยู่หลังกรองหน้าต่างที่โมเดลทาย Attack ต่ำกว่า 1% และหลังกรอง minimum class support

**หลักฐานเดิมของ Recall แข็งแรงกว่า FPR** ช่วงความเชื่อมั่นแบบ bootstrap ทั้ง testbed ใน v4 ของผลต่าง Recall กับสอง baseline เดิมต่ำกว่าศูนย์ ส่วน FPR คร่อมศูนย์ทั้งสองคู่ ผล sensitivity รอบนี้เป็นการเทียบ point estimates จากหน้าต่างเดิม การอ้างผลสำหรับ NF-BoT FPR หรือสำหรับการทดสอบตามเวลาแบบ train จบก่อน test ทุกคลาสต้องใช้ข้อจำกัดเรื่อง support และ split ข้างต้น

| มาตรวัด | เทียบกับ | Testbeds | Δ MAE แบบให้น้ำหนักแต่ละ testbed เท่ากัน | 95% CI เดิม |
| --- | --- | --- | --- | --- |
| Recall | Source | 4 | -0.5929 | [-0.6918, -0.5290] |
| FPR | Source | 4 | -0.0247 | [-0.0532, 0.0288] |
| Recall | Fold median | 4 | -0.0898 | [-0.1392, -0.0436] |
| FPR | Fold median | 4 | -0.0940 | [-0.1540, 0.0136] |

[CSV ช่วงความเชื่อมั่นเดิม](tables/original_ridge_intervals.csv) · [คำสั่งและสคริปต์สำหรับทำซ้ำ](verify_commands.md)
