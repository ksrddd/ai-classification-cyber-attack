# การวิเคราะห์เสริม v3 · 2.1

บันทึกก่อนคำนวณ 2026-12-10T19:45:00+07:00

ใช้เฉพาะสองทิศทาง CICIDS2017 ↔ CSE-CIC-IDS2018, โมเดล multiclass LightGBM checkpoint seed 42, test ที่บันทึก และสมาชิกช่วงผสมเดียวกับ v2 (40 ช่วงต่อทิศทาง) ใช้ argmax จาก probability สำหรับ predicted class คำนวณ Macro-F1 แบบตรึงทั้งเจ็ดคลาส zero_division=0 ตัวประมาณ raw ใช้ expected confusion จาก probability เดิมโดยใช้ hard argmax คงที่ ค่าอ้างอิงแบบเทียบคือ Macro-F1 จริงของโมเดลต้นทางจาก test ต้นทางเต็มชุด รายงาน MAE/Spearman แยกทิศและเทียบกับ binary raw ในสมาชิกชุดเดียวกัน โดยเป็นคนละเป้าหมาย ไม่มีการ calibrate แบบหลายคลาส ไม่มี Ridge เพิ่ม ผลนี้ไม่เข้า meta-model หรือเกณฑ์เตือนหลัก
