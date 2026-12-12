# Cross-dataset IDS v4 · Attack Recall และ FPR

ใช้ LightGBM สูตรเดิมหลังแก้ feature leakage และ estimator เดิมในกรอบ leave-one-testbed-out ผลจาก IDS และตัวประมาณทุกแบบอยู่ใน [raw_window_predictions.csv](raw_window_predictions.csv) รอบนี้ไม่มีการจัดอันดับหรือปรับตัวประมาณตาม Macro-F1

## ขั้น 1–2 · Audit และ split

อ่าน [audit_report.md](audit_report.md) และ [split_manifest.csv](split_manifest.csv) สำหรับรายการคอลัมน์ หน่วย label เงื่อนไขหน้าต่าง และบทบาทของทุก direction แยก 5 testbeds โดยกัน CIC18/NF-2018 และ CIC-UNSW/NF-UNSW พร้อมกัน ห้ามทุกทิศทางที่แตะ held-out testbed เข้า fit ของ meta-estimator

แผงหลัก chronological มี 16 ทิศทางและ 128 ผลจาก timestamp จริง แผงรอง mixed มี 18 ทิศทางและ 720 ผล CIC17 ไม่มี timestamp ในไฟล์ท้องถิ่น จึงมี 16 ผลใน row-order sensitivity (2 ทิศทางเข้า CIC17) นอกแผงหลัก ช่อง CIC17 ของ chronological มี 0 ผล แผง sensitivity ใช้ estimator ที่ fit จาก timestamp จริงของ testbeds อื่น

## ขั้น 3 · MAE และจำนวนผลที่นิยามได้

ตารางเต็ม [step3_recall_fpr_summary.csv](step3_recall_fpr_summary.csv) ให้ผลแยก direction, held-out testbed และรวม ตัวเลขต่อไปนี้คือ pooled MAE ระดับหน้าต่างเพื่อให้เห็นทุก estimator พร้อม coverage ค่า Recall ของหน้าต่างที่ไม่มี Attack และ FPR ของหน้าต่างที่ไม่มี Benign เป็น NA

| panel | metric | estimator | n_paired | mae |
| --- | --- | --- | --- | --- |
| chronological | attack_recall | bbse | 58 | 0.58372 |
| chronological | attack_recall | fold_median | 96 | 0.16812 |
| chronological | attack_recall | raw | 96 | 0.28391 |
| chronological | attack_recall | ridge_no_drift | 96 | 0.08681 |
| chronological | attack_recall | ridge_with_drift | 96 | 0.13951 |
| chronological | attack_recall | sigmoid | 96 | 0.16489 |
| chronological | attack_recall | source_validation | 96 | 0.67491 |
| chronological | fpr | bbse | 116 | 0.11442 |
| chronological | fpr | fold_median | 116 | 0.20183 |
| chronological | fpr | raw | 116 | 0.18209 |
| chronological | fpr | ridge_no_drift | 116 | 0.07448 |
| chronological | fpr | ridge_with_drift | 116 | 0.12363 |
| chronological | fpr | sigmoid | 116 | 0.09174 |
| chronological | fpr | source_validation | 116 | 0.11442 |
| mixed | attack_recall | bbse | 621 | 0.62961 |
| mixed | attack_recall | fold_median | 720 | 0.16549 |
| mixed | attack_recall | raw | 720 | 0.37670 |
| mixed | attack_recall | ridge_no_drift | 720 | 0.04026 |
| mixed | attack_recall | ridge_with_drift | 720 | 0.06926 |
| mixed | attack_recall | sigmoid | 720 | 0.19781 |
| mixed | attack_recall | source_validation | 720 | 0.66902 |
| mixed | fpr | bbse | 720 | 0.08082 |
| mixed | fpr | fold_median | 720 | 0.16058 |
| mixed | fpr | raw | 720 | 0.15141 |
| mixed | fpr | ridge_no_drift | 720 | 0.03611 |
| mixed | fpr | ridge_with_drift | 720 | 0.04479 |
| mixed | fpr | sigmoid | 720 | 0.08330 |
| mixed | fpr | source_validation | 720 | 0.08082 |
| row_order_sensitivity | attack_recall | bbse | 7 | 0.67468 |
| row_order_sensitivity | attack_recall | fold_median | 10 | 0.06359 |
| row_order_sensitivity | attack_recall | raw | 10 | 0.34447 |
| row_order_sensitivity | attack_recall | ridge_no_drift | 10 | 0.06563 |
| row_order_sensitivity | attack_recall | ridge_with_drift | 10 | 0.10842 |
| row_order_sensitivity | attack_recall | sigmoid | 10 | 0.25225 |
| row_order_sensitivity | attack_recall | source_validation | 10 | 0.73508 |
| row_order_sensitivity | fpr | bbse | 14 | 0.07280 |
| row_order_sensitivity | fpr | fold_median | 14 | 0.07110 |
| row_order_sensitivity | fpr | raw | 14 | 0.05829 |
| row_order_sensitivity | fpr | ridge_no_drift | 14 | 0.02246 |
| row_order_sensitivity | fpr | ridge_with_drift | 14 | 0.05102 |
| row_order_sensitivity | fpr | sigmoid | 14 | 0.05346 |
| row_order_sensitivity | fpr | source_validation | 14 | 0.07280 |

จำนวน windows และจำนวนที่ label support เพียงพอของแต่ละ held-out testbed

| panel | heldout_testbed | metric | n_windows | n_truth_defined |
| --- | --- | --- | --- | --- |
| chronological | CIC18 | attack_recall | 40 | 34 |
| chronological | NF-BoT | attack_recall | 24 | 24 |
| chronological | NF-ToN | attack_recall | 24 | 15 |
| chronological | UNSW | attack_recall | 40 | 23 |
| chronological | CIC18 | fpr | 40 | 40 |
| chronological | NF-BoT | fpr | 24 | 12 |
| chronological | NF-ToN | fpr | 24 | 24 |
| chronological | UNSW | fpr | 40 | 40 |
| mixed | CIC17 | attack_recall | 80 | 80 |
| mixed | CIC18 | attack_recall | 200 | 200 |
| mixed | NF-BoT | attack_recall | 120 | 120 |
| mixed | NF-ToN | attack_recall | 120 | 120 |
| mixed | UNSW | attack_recall | 200 | 200 |
| mixed | CIC17 | fpr | 80 | 80 |
| mixed | CIC18 | fpr | 200 | 200 |
| mixed | NF-BoT | fpr | 120 | 120 |
| mixed | NF-ToN | fpr | 120 | 120 |
| mixed | UNSW | fpr | 200 | 200 |
| row_order_sensitivity | CIC17 | attack_recall | 16 | 10 |
| row_order_sensitivity | CIC17 | fpr | 16 | 14 |
| chronological | CIC17 | attack_recall | 0 | 0 |
| chronological | CIC17 | fpr | 0 | 0 |

## ขั้น 4 · Paired MAE difference กับสอง baseline

[step4_paired_baselines.csv](step4_paired_baselines.csv) มีผลครบทุก panel, direction และ fold ค่า source_validation คือ TPR/FPR ที่วัดจาก source validation ของ classifier ต้นทาง ส่วน fold median ใช้มัธยฐานของเป้าหมายจริงจากหน้าต่างใน fold ฝึกเท่านั้น

ส่วนต่างมีเครื่องหมายลบเมื่อ estimator คลาดเคลื่อนน้อยกว่า baseline จับคู่ด้วย window เดียวกันที่ทั้งสองวิธีให้ผลได้ ค่า `delta_cluster_mean` ให้น้ำหนักเท่ากันต่อ cluster ค่า `delta_window_mean` เป็นผลแบบให้น้ำหนักเท่ากันต่อ window รายงานทั้งสองใน CSV ช่วง 95% ใช้การสุ่มพร้อมคืน 10,000 รอบ ระดับ testbed ในผลรวมและระดับ direction ในผลราย fold ผลรายทิศทางไม่มี cluster อิสระหลายตัวจึงให้ CI เป็น NA เมื่อเหลือหนึ่ง cluster ใน contrast ใดก็ไม่รายงาน CI เช่นกัน จำนวน cluster น้อยทำให้ช่วงเหล่านี้ควรอ่านเชิงพรรณนา

| panel | metric | estimator | comparison | n_paired | n_clusters | delta_cluster_mean | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chronological | attack_recall | raw | source_validation | 96 | 4 | -0.41243 | -0.58690 | -0.26827 |
| chronological | fpr | raw | source_validation | 116 | 4 | 0.05593 | 0.02046 | 0.08070 |
| mixed | attack_recall | raw | source_validation | 720 | 5 | -0.30882 | -0.39288 | -0.22564 |
| mixed | fpr | raw | source_validation | 720 | 5 | 0.06165 | 0.01001 | 0.11037 |
| row_order_sensitivity | attack_recall | raw | source_validation | 10 | 1 | -0.39061 | — | — |
| row_order_sensitivity | fpr | raw | source_validation | 14 | 1 | -0.01451 | — | — |
| chronological | attack_recall | raw | fold_median | 96 | 4 | 0.09063 | 0.00204 | 0.17922 |
| chronological | fpr | raw | fold_median | 116 | 4 | -0.01339 | -0.03065 | 0.00739 |
| mixed | attack_recall | raw | fold_median | 720 | 5 | 0.21224 | 0.05806 | 0.37869 |
| mixed | fpr | raw | fold_median | 720 | 5 | -0.01010 | -0.01417 | -0.00559 |
| row_order_sensitivity | attack_recall | raw | fold_median | 10 | 1 | 0.28088 | — | — |
| row_order_sensitivity | fpr | raw | fold_median | 14 | 1 | -0.01281 | — | — |
| chronological | attack_recall | sigmoid | source_validation | 96 | 4 | -0.51724 | -0.65709 | -0.42413 |
| chronological | fpr | sigmoid | source_validation | 116 | 4 | -0.01714 | -0.03365 | 0.00549 |
| mixed | attack_recall | sigmoid | source_validation | 720 | 5 | -0.47765 | -0.52864 | -0.43806 |
| mixed | fpr | sigmoid | source_validation | 720 | 5 | 0.00569 | -0.01857 | 0.04234 |
| row_order_sensitivity | attack_recall | sigmoid | source_validation | 10 | 1 | -0.48283 | — | — |
| row_order_sensitivity | fpr | sigmoid | source_validation | 14 | 1 | -0.01934 | — | — |
| chronological | attack_recall | sigmoid | fold_median | 96 | 4 | -0.01418 | -0.06010 | 0.02336 |
| chronological | fpr | sigmoid | fold_median | 116 | 4 | -0.08646 | -0.12847 | -0.00893 |
| mixed | attack_recall | sigmoid | fold_median | 720 | 5 | 0.04341 | -0.02192 | 0.11646 |
| mixed | fpr | sigmoid | fold_median | 720 | 5 | -0.06606 | -0.10161 | -0.03022 |
| row_order_sensitivity | attack_recall | sigmoid | fold_median | 10 | 1 | 0.18866 | — | — |
| row_order_sensitivity | fpr | sigmoid | fold_median | 14 | 1 | -0.01765 | — | — |
| chronological | attack_recall | bbse | source_validation | 58 | 4 | -0.00000 | -0.00000 | 0.00000 |
| chronological | fpr | bbse | source_validation | 116 | 4 | 0.00000 | 0.00000 | 0.00000 |
| mixed | attack_recall | bbse | source_validation | 621 | 5 | -0.00000 | -0.00000 | 0.00000 |
| mixed | fpr | bbse | source_validation | 720 | 5 | 0.00000 | 0.00000 | 0.00000 |
| row_order_sensitivity | attack_recall | bbse | source_validation | 7 | 1 | 0.00000 | — | — |
| row_order_sensitivity | fpr | bbse | source_validation | 14 | 1 | 0.00000 | — | — |
| chronological | attack_recall | bbse | fold_median | 58 | 4 | 0.24681 | 0.11530 | 0.36091 |
| chronological | fpr | bbse | fold_median | 116 | 4 | -0.06932 | -0.10420 | -0.01590 |
| mixed | attack_recall | bbse | fold_median | 621 | 5 | 0.44263 | 0.33835 | 0.58887 |
| mixed | fpr | bbse | fold_median | 720 | 5 | -0.07175 | -0.12353 | -0.02225 |
| row_order_sensitivity | attack_recall | bbse | fold_median | 7 | 1 | 0.58540 | — | — |
| row_order_sensitivity | fpr | bbse | fold_median | 14 | 1 | 0.00170 | — | — |
| chronological | attack_recall | ridge_no_drift | source_validation | 96 | 4 | -0.59291 | -0.69180 | -0.52900 |
| chronological | fpr | ridge_no_drift | source_validation | 116 | 4 | -0.02471 | -0.05316 | 0.02884 |
| mixed | attack_recall | ridge_no_drift | source_validation | 720 | 5 | -0.63398 | -0.68221 | -0.60287 |
| mixed | fpr | ridge_no_drift | source_validation | 720 | 5 | -0.03632 | -0.06452 | -0.00474 |
| row_order_sensitivity | attack_recall | ridge_no_drift | source_validation | 10 | 1 | -0.66945 | — | — |
| row_order_sensitivity | fpr | ridge_no_drift | source_validation | 14 | 1 | -0.05034 | — | — |
| chronological | attack_recall | ridge_no_drift | fold_median | 96 | 4 | -0.08985 | -0.13925 | -0.04363 |
| chronological | fpr | ridge_no_drift | fold_median | 116 | 4 | -0.09403 | -0.15401 | 0.01365 |
| mixed | attack_recall | ridge_no_drift | fold_median | 720 | 5 | -0.11292 | -0.17347 | -0.04529 |
| mixed | fpr | ridge_no_drift | fold_median | 720 | 5 | -0.10806 | -0.15738 | -0.05667 |
| row_order_sensitivity | attack_recall | ridge_no_drift | fold_median | 10 | 1 | 0.00204 | — | — |
| row_order_sensitivity | fpr | ridge_no_drift | fold_median | 14 | 1 | -0.04864 | — | — |
| chronological | attack_recall | ridge_with_drift | source_validation | 96 | 4 | -0.55130 | -0.68407 | -0.43078 |
| chronological | fpr | ridge_with_drift | source_validation | 116 | 4 | 0.02174 | -0.01248 | 0.06269 |
| mixed | attack_recall | ridge_with_drift | source_validation | 720 | 5 | -0.60646 | -0.66221 | -0.56587 |
| mixed | fpr | ridge_with_drift | source_validation | 720 | 5 | -0.02997 | -0.05446 | -0.00104 |
| row_order_sensitivity | attack_recall | ridge_with_drift | source_validation | 10 | 1 | -0.62666 | — | — |
| row_order_sensitivity | fpr | ridge_with_drift | source_validation | 14 | 1 | -0.02178 | — | — |
| chronological | attack_recall | ridge_with_drift | fold_median | 96 | 4 | -0.04824 | -0.11242 | 0.01857 |
| chronological | fpr | ridge_with_drift | fold_median | 116 | 4 | -0.04758 | -0.11546 | 0.04919 |
| mixed | attack_recall | ridge_with_drift | fold_median | 720 | 5 | -0.08541 | -0.14309 | -0.02772 |
| mixed | fpr | ridge_with_drift | fold_median | 720 | 5 | -0.10172 | -0.14508 | -0.05311 |
| row_order_sensitivity | attack_recall | ridge_with_drift | fold_median | 10 | 1 | 0.04483 | — | — |
| row_order_sensitivity | fpr | ridge_with_drift | fold_median | 14 | 1 | -0.02008 | — | — |

## ขั้น 5 · Balanced Accuracy โดยตรงเทียบกับแบบคำนวณ

ใช้ BA = (Recall + 1 − FPR) / 2 แบบ derived ใช้ค่าพยากรณ์ Recall และ FPR แยกกัน แบบ direct ของ Ridge fit จาก BA จริง แบบ direct ของ raw, sigmoid และ BBSE ใช้สูตรเดียวกันจาก expected confusion จึงควรตรงกับ derived ในแถวที่นิยามได้ คะแนนคู่จับคู่บนหน้าต่างที่มี BA จริงและทั้งสองวิธีให้ผล

- [step5_ba_summary.csv](step5_ba_summary.csv) แสดง MAE และจำนวนผลต่อวิธี แยก direct/derived
- [step5_ba_paired.csv](step5_ba_paired.csv) แสดง paired difference **derived − direct** พร้อม CI แบบเดียวกับขั้น 4

| panel | metric | estimator | comparison | n_paired | n_clusters | delta_cluster_mean | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chronological | balanced_accuracy | raw | raw | 84 | 4 | 0.00000 | 0.00000 | 0.00000 |
| mixed | balanced_accuracy | raw | raw | 720 | 5 | 0.00000 | 0.00000 | 0.00000 |
| row_order_sensitivity | balanced_accuracy | raw | raw | 8 | 1 | 0.00000 | — | — |
| chronological | balanced_accuracy | sigmoid | sigmoid | 84 | 4 | 0.00000 | -0.00000 | 0.00000 |
| mixed | balanced_accuracy | sigmoid | sigmoid | 720 | 5 | 0.00000 | 0.00000 | 0.00000 |
| row_order_sensitivity | balanced_accuracy | sigmoid | sigmoid | 8 | 1 | 0.00000 | — | — |
| chronological | balanced_accuracy | bbse | bbse | 58 | 4 | -0.00000 | -0.00000 | 0.00000 |
| mixed | balanced_accuracy | bbse | bbse | 621 | 5 | -0.00000 | -0.00000 | -0.00000 |
| row_order_sensitivity | balanced_accuracy | bbse | bbse | 6 | 1 | -0.00000 | — | — |
| chronological | balanced_accuracy | source_validation | source_validation | 84 | 4 | -0.00000 | -0.00000 | 0.00000 |
| mixed | balanced_accuracy | source_validation | source_validation | 720 | 5 | -0.00000 | -0.00000 | 0.00000 |
| row_order_sensitivity | balanced_accuracy | source_validation | source_validation | 8 | 1 | -0.00000 | — | — |
| chronological | balanced_accuracy | fold_median | fold_median | 84 | 4 | 0.00108 | 0.00008 | 0.00208 |
| mixed | balanced_accuracy | fold_median | fold_median | 720 | 5 | 0.01277 | 0.00371 | 0.02426 |
| row_order_sensitivity | balanced_accuracy | fold_median | fold_median | 8 | 1 | 0.00753 | — | — |
| chronological | balanced_accuracy | ridge_no_drift | ridge_no_drift | 84 | 4 | -0.01271 | -0.02474 | -0.00341 |
| mixed | balanced_accuracy | ridge_no_drift | ridge_no_drift | 720 | 5 | -0.00290 | -0.01731 | 0.01196 |
| row_order_sensitivity | balanced_accuracy | ridge_no_drift | ridge_no_drift | 8 | 1 | 0.01471 | — | — |
| chronological | balanced_accuracy | ridge_with_drift | ridge_with_drift | 84 | 4 | -0.02670 | -0.03747 | -0.01593 |
| mixed | balanced_accuracy | ridge_with_drift | ridge_with_drift | 720 | 5 | -0.00171 | -0.01380 | 0.01064 |
| row_order_sensitivity | balanced_accuracy | ridge_with_drift | ridge_with_drift | 8 | 1 | -0.09540 | — | — |

## ขั้น 6 · Ablation ของ drift indicators

[step6_drift_ablation.csv](step6_drift_ablation.csv) ใช้ Ridge α = 1 เดียวกันบน fold เดียวกัน กลุ่มไม่มี drift ใช้ raw/sigmoid/BBSE ของเป้าหมายและสัดส่วนที่ทำนายว่า Attack กลุ่มมี drift เพิ่ม domain AUC, MMD², confidence, ATC, SHAP rank และ top-10 distance ให้ผลต่าง **มี drift − ไม่มี drift** ตัวเลขบวกคือการเพิ่ม error สัญญาณเหล่านี้คำนวณก่อนเปิด label ของ target

| panel | metric | estimator | variant | n_paired | n_clusters | delta_cluster_mean | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chronological | attack_recall | ridge_with_drift | direct | 96 | 4 | 0.04161 | 0.00773 | 0.09822 |
| chronological | balanced_accuracy | ridge_with_drift | direct | 84 | 4 | 0.04660 | 0.01126 | 0.09624 |
| chronological | fpr | ridge_with_drift | direct | 116 | 4 | 0.04645 | 0.02633 | 0.06657 |
| mixed | attack_recall | ridge_with_drift | direct | 720 | 5 | 0.02752 | 0.00946 | 0.04803 |
| mixed | balanced_accuracy | ridge_with_drift | direct | 720 | 5 | 0.00922 | -0.00111 | 0.01779 |
| mixed | fpr | ridge_with_drift | direct | 720 | 5 | 0.00634 | -0.00015 | 0.01458 |
| row_order_sensitivity | attack_recall | ridge_with_drift | direct | 10 | 1 | 0.04279 | — | — |
| row_order_sensitivity | balanced_accuracy | ridge_with_drift | direct | 8 | 1 | 0.11132 | — | — |
| row_order_sensitivity | fpr | ridge_with_drift | direct | 14 | 1 | 0.02856 | — | — |
| chronological | balanced_accuracy | ridge_with_drift | derived | 84 | 4 | 0.03261 | 0.01438 | 0.06679 |
| mixed | balanced_accuracy | ridge_with_drift | derived | 720 | 5 | 0.01040 | 0.00683 | 0.01469 |
| row_order_sensitivity | balanced_accuracy | ridge_with_drift | derived | 8 | 1 | 0.00121 | — | — |

## การทำซ้ำ

[config.json](config.json) และ [config.sha256](config.sha256) ระบุเงื่อนไขที่ตรึงไว้ อ่าน [reproducibility.md](reproducibility.md) สำหรับ source commit และคำสั่งเต็ม
