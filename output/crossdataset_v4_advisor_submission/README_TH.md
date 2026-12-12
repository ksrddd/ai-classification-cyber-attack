# Cross-dataset IDS v4 · ชุดส่งอาจารย์

- รายงานภาษาไทยฉบับตรวจทานอยู่ใน `output/pdf/crossdataset_v4_advisor_th.pdf`
- ผลรายหน้าต่างอยู่ใน `results/crossdataset/testbed_loto_v4/raw_window_predictions.csv` ผลขั้น 3–6 อยู่ใน CSV ที่ขึ้นต้นด้วย `step3_` ถึง `step6_`
- โฟลเดอร์ผล v4 มี split manifest ทั้ง CSV และ JSON, config ที่ใช้จริงพร้อมเวลาและ SHA-256, audit และตารางอ้างอิง
- `source/` เก็บ 14 ไฟล์ที่เพิ่มใน Git commit `43163033cc0a8fdeea46e50ea6a174b92c3b54d1` โฟลเดอร์ผล v4 มี commit hash, patch และคำสั่งทำซ้ำใน `reproducibility.md`
- หากต้องการทำซ้ำ ให้ใช้ repo ที่ checkout ตรง commit ข้างต้น หรือใช้ patch กับ commit ฐาน `7be6f1446154e4deea95770b2b4357457880f96c` จัดเตรียมอินพุตตาม `source_inputs.csv` ชุดนี้มีผลการทดลองและหลักฐานสำหรับตรวจรายงาน ส่วนชุดข้อมูลต้นทางอยู่ตามรายการอินพุต

จากโฟลเดอร์ที่แตกไฟล์ ใช้ `sha256sum -c ZIP_SHA256SUMS.txt` เพื่อตรวจไฟล์ทั้งหมดในชุด
