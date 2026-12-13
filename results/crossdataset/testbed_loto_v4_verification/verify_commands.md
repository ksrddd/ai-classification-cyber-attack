# ทำซ้ำการตรวจสอบ v4

รันจาก root ของ repo ที่มี artefacts v4 และ checkout ที่มี Git object อ้างใน `source_commit.txt` สคริปต์แรกอ่านไฟล์ดิบจาก path เดิมเพื่อสร้างสมาชิกหน้าต่างทั้งสามแผงและตรวจ SHA-256 ของไฟล์ดิบทั้ง 7 ชุด รวมถึงใช้ capture sidecar และรายการ reserved rows เดิม ส่วนอีกสองสคริปต์ใช้ไฟล์ผลเดิม ตารางผลตรวจ และ Git snapshot สำหรับจัดชุดส่ง

- `scripts/windows_v4_verify.py` ตรวจและสร้างตาราง cohort/หน้าต่างจาก metadata
- `scripts/analyze_v4_verify.py` ตรวจแฮช จัดชุดส่ง คำนวณตาราง และวาดกราฟ
- `scripts/report_v4_verify.py` สร้างรายงานภาษาไทยจากตารางผล

ใช้ Python 3.13.18 พร้อม numpy 2.4.6, pandas 3.0.3, scipy 1.17.1 และ matplotlib 3.11.2 ใน environment เดิมของ v4

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
sha256sum -c results/crossdataset/testbed_loto_v4/SHA256SUMS.txt
sha256sum -c results/crossdataset/testbed_loto_v4/config.sha256
.venv-crossdataset/bin/python scripts/windows_v4_verify.py
.venv-crossdataset/bin/python scripts/analyze_v4_verify.py
.venv-crossdataset/bin/python scripts/report_v4_verify.py
(cd results/crossdataset/testbed_loto_v4_verification/submission && sha256sum -c SHA256SUMS_submission.txt)
```

ใช้คำสั่งสุดท้ายเพื่อตรวจ checksum ภายในโฟลเดอร์ `submission/` ไฟล์ `submission/tests.log` เป็นบันทึกชุดทดสอบของการทดลอง v4 ส่วนคำสั่งด้านบนใช้ตรวจผลจาก artefacts เดิม
