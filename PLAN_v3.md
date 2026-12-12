# แผน Cross-dataset IDS v3

บันทึกก่อนรัน 2026-12-10T19:37:08+07:00 (Asia/Bangkok)  
Git base 7be6f1446154e4deea95770b2b4357457880f96c

## ขอบเขตและการเก็บหลักฐาน
- รักษาไฟล์ในโฟลเดอร์ผล _v1 และ _v2 ตรวจ SHA-256 ก่อนและหลัง งาน audit ที่คำนวณซ้ำจากไฟล์เดิมแยกไว้ใน archive_audit_v3 ผล NetFlow และการประเมินแยกใน netflow_experiment_v3 ใช้ seed จาก constants (42) และชุดเดิม 42–46 สำหรับข้อ 2
- ไม่ปรับพารามิเตอร์จากผล ใช้ hyperparameter จาก build_model("lightgbm") ของ v2 กำหนด n_jobs=4 seed 42 และ threshold Attack ≥0.5 เอกสารนี้เก็บ SHA-256 แยก เวลาและ RSS วัดจาก GNU time ต่อโปรเซส

## NetFlow 3.1
1. ใช้ CSV ที่ตรวจ SHA-1 แล้วใน inventory ทั้งสี่ชุด ตรวจซ้ำตอนเตรียม เลือกแถวแบบ uniform ไม่คืนที่ 300,000 แถวจากแต่ละไฟล์ ใช้ RNG ใหม่ seed 42 ต่อไฟล์ แปลง Label=0/1 เป็นเป้าหมาย ส่วน Attack เก็บเฉพาะสำรวจคลาส คัด 46 ฟีเจอร์โดยตัดสองคอลัมน์ label และ IP ทั้งสอง, port ทั้งสอง, flow start/end และ DNS_QUERY_ID ป้อน preprocessor ที่ fit บน train เท่านั้น
2. ถือ CSV หนึ่งไฟล์เป็นขอบเขต capture ที่ระบุได้ แบ่ง 70/30 ภายในคลาส binary ตาม FLOW_START_MILLISECONDS (เรียงเสมอใช้ตำแหน่งแถวเดิม) เรียงผล test ตาม timestamp เท่ากันคงลำดับแถวเดิม ไม่ใช้ข้อมูล test ตอน fit LightGBM เก็บผล split และสมาชิกช่วงอ้างตำแหน่งแถวต้นฉบับ
3. จาก test 30% แบ่งแบบลำดับเวลาเป็น 4 ช่วงขนาดจำนวนแถวใกล้กันต่อชุด สุ่มช่วงละ 2,000 แบบไม่คืน เป็นหน้าต่างแบบลำดับเวลาของ NetFlow ซึ่งคำนวณใน test pool ต่างจากหน้าต่างเก่าของ CIC ที่เก็บไว้เพื่อเปรียบเทียบ นอกจากนี้สร้างช่วงผสม Attack 5/20/50/80% อย่างละ 10 ช่วง ช่วงละ 2,000 แถว แบบไม่คืนภายในช่วง ซ้ำระหว่างช่วงได้ ทั้งสามทิศทางขาเข้าต่อชุดใช้ช่วงเดียวกัน รายวันสรุป test pool ตามวัน UTC และสัดส่วน Attack 
4. ใช้ WindowScorer v2 ทุกตัว (raw, soft, sigmoid, BBSE, 0.5, baseline ต้นทาง, AUC, MMD², ATC, mean confidence, SHAP rank/top-10) พร้อม access target labels เพื่อสร้างสมาชิกและให้คะแนนเท่านั้น คำนวณ 4 เป้าหมายตาม v2 เก็บถ้อยคำว่า NA เมื่อ rate ไม่มีตัวหาร ใช้ 512 แถวสำหรับ distribution, 500 สำหรับ TreeSHAP
5. สรุป MAE และ Spearman แบบ paired ในทุกทิศทาง ทุกเป้าหมาย และทุก family แสดง wins/losses/ties กับ 0.5 สำหรับ Macro-F1 ตัดช่วงคลาสเดียวจาก Ridge และ endpoint comparisons ตาม v2 แต่รายงานตัวประมาณตรงบนชุด NetFlow ตามลำดับเวลาครบทั้งช่วงด้วย Ridge α=1.0, impute median, StandardScaler, clip [0,1] จาก v2 รวมตัวแปรเดียวและ core/broad เพิ่ม fold median baseline สำหรับทุกเป้าหมาย ค่าพยากรณ์ standalone ใช้สูตร v2
6. Leave-one-dataset-out ภายใน NetFlow และรวมสองกลุ่ม คำนวณเฉพาะทิศทางที่ source และ target ใช้สคีมาเดียวกัน เมื่อ lineage CICIDS2018 เป็นชุดทดสอบให้ตัดทั้ง CIC และ NF ออกจาก fit ทุกทิศทาง ทั้งสองยังรับผลทดสอบเป็นรายปลายทางใน fold lineage เดียวกัน ใช้ target rows ชุดเดียวกันสำหรับเทียบตัวประมาณ
7. เกณฑ์แจ้งเตือนหลัก: balanced accuracy จริง <0.70 ในช่วงสองคลาส คือกรณีควรประเมินการเทรนใหม่ วัด AUROC และ precision/recall ของแต่ละสัญญาณ รวมคะแนนโดย pooled ระบุผลแยก fold ใช้คะแนนมีทิศทางล่วงหน้า (AUC, MMD², SHAP distance มากให้ความเสี่ยงมาก, confidence, ATC และ balanced accuracy ที่ประมาณน้อยให้ความเสี่ยงมาก) threshold เลือกค่า finite ที่ maximize TPR−FPR บนชุด fit ของ fold เท่านั้น เสมอเลือก threshold สูงสุด NA หากไม่มีทั้งสองกรณีใน fit หรือ AUROC ไม่มีสองกรณีใน test ไม่อ้างว่าการเทรนใหม่จะช่วยจริงจากการวัดนี้
8. รายงาน distribution AUC ต่อทิศทางและ Spearman ของ confidence/ATC กับ Macro-F1 เมื่อสลับ source/target แยก family

## Explanation drift 3.2
- การตรวจ CIC จากที่บันทึกใช้ 7 โมเดลและ 5 seeds เท่าเดิม นับคลาสที่ถูกตัดและ bootstrap ที่นิยามได้ ใช้ permutation 10,000 และ class-cluster bootstrap 10,000 เหมือน v2 สำหรับ Jaccard top-5, top-10, top-20 และ full rank เปรียบเทียบ Kendall tau-b ของอันดับทั้งสองชั้น ใช้ LR checkpoint ดู solver/seed/coefficients
- กรองคู่ NetFlow ด้วยคลาสโจมตีร่วมอย่างน้อย 3 คลาสจากคอลัมน์ Attack ที่ทำตัวพิมพ์เล็กและตัดอักขระที่ไม่ใช่ตัวอักษร/ตัวเลข นับจากไฟล์เต็ม ไม่รวมคลาส Benign และไม่เทียบคลาสที่ความหมายไม่เท่ากัน เช่น DoS กับ DDoS หรือ scanning กับ reconnaissance ถ้ามีคู่ผ่าน ให้ใช้โมเดลและ 5 seed เดิม ความจุอธิบาย 32 แถวต่อคลาสจาก test
- ทำ pilot แบบไม่ใช้ป้ายกำกับปลายทางใน 3.2 ด้วย LightGBM CIC checkpoint seed 42 เลือกกลุ่มจริงฝั่งต้นทางและกลุ่ม predicted class ของโมเดลต้นทางฝั่งปลายทางจาก test อธิบายกลุ่มด้วยโมเดลต้นทางเดียวกัน (32 สูงสุดต่อกลุ่ม seed 42) เปิด label ตอนประเมิน recall กลุ่มที่ไม่มีแถวใช้ NA รายงานเชิงสำรวจและไม่เพิ่มใน Ridge โดยปราศจากการทดสอบ
- งานระดับควรทำ/ถ้ามีเวลา แยกรายวันใน NetFlow เป็นตาราง test ส่วนราย subnet, งานเพิ่ม SHAP เป็น 128 โฟลว์ และตัวประมาณ multi-class ปล่อยไว้หากเกินทรัพยากรรอบนี้ ระบุสถานะจริงตามเลขข้อใน PDF

## ตรวจส่งมอบ
ต้องมี 12 ทิศทาง NetFlow และ 18 ทิศทางเมื่อรวม CIC ตรวจขนาดและสมาชิกช่วง ตรวจ held-out lineage ไม่เข้า fit ดูค่า NA, เช็ก version และ SHA-256 ก่อน/หลัง จัดทำ PDF ภาษาไทยสองเล่ม มีตารางตามข้อเสนอ มีตารางสถานะ 1.1–12.1 และ render ตรวจทุกหน้า ถ้าต้องเปลี่ยน implementation ที่กระทบวิธี ให้บันทึกใน deviations แยกจากแผน
