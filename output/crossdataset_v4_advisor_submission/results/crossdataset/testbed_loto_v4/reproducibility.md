# ทำซ้ำ Cross-dataset IDS v4

โค้ดที่ใช้จับไว้ในสาขา local `crossdataset-v2` อ่าน full hash จาก [source_commit.txt](source_commit.txt) หรือใช้ [source_code_v4.patch](source_code_v4.patch) บนฐานเดิม `7be6f1446154e4deea95770b2b4357457880f96c` แผนที่ใช้จริงคือ [config.json](config.json) พร้อม [SHA-256](config.sha256) และเวลาที่ตรึงใน `config_frozen_ict.txt`

อินพุตซึ่งไม่รวมใน patch ระบุ fingerprint ใน [source_inputs.csv](source_inputs.csv) ใช้ parquet เดิมของ CIC17/CIC18 และไฟล์ CSV ดิบของ CIC-UNSW และ NetFlow สี่ชุดตามทะเบียน v3 ไฟล์ใน repo ที่ยังต้องมีคือ `dataset_inventory_v3/netflow_v3_inventory.csv`, `unsw_holdout_v1/sampled_positions.csv`, `class_drift_all_models_v1/protocol.json` และ `class_drift_all_models_v1/attributions.csv` สำหรับ audit 3.2 แบบอ่านอย่างเดียว

## คำสั่งจาก repo root

```bash
mkdir -p results/crossdataset/testbed_loto_v4 tmp/testbed_loto_v4
cp configs/crossdataset_testbed_loto_v4.json results/crossdataset/testbed_loto_v4/config.json
sha256sum results/crossdataset/testbed_loto_v4/config.json > results/crossdataset/testbed_loto_v4/config.sha256
TZ=Asia/Bangkok date -Is > results/crossdataset/testbed_loto_v4/config_frozen_ict.txt
bash scripts/dispatch_testbed_audit_v4.sh
OPENBLAS_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/write_testbed_audit_v4.py
OPENBLAS_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/run_testbed_loto_v4.py --split
bash scripts/dispatch_testbed_loto_v4.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-crossdataset/bin/python scripts/evaluate_testbed_loto_v4.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-crossdataset/bin/python scripts/report_testbed_loto_v4.py
sha256sum -c results/crossdataset/testbed_loto_v4/config.sha256
```

คำสั่ง dispatch ที่ใช้จริงเริ่มแบบ detached เพื่อให้การให้คะแนนรายทิศทางเดินต่อได้และเขียน GNU time แยกแต่ละโปรเซส ค่า n_jobs ของขั้น fit กำหนดไว้สำหรับทรัพยากร CPU เท่านั้น คง LightGBM สูตรเดิมและค่า threshold เดิม ใช้ตัวจำแนก domain AUC สูตรเดิมของ v3 ในการสร้าง drift indicator ไม่ใช้เป็น IDS

ผลใหม่อยู่ในโฟลเดอร์ v4 เท่านั้น ตรวจ SHA-256 ของไฟล์ v3 และภาคเสริมก่อนส่งมอบ

Python 3.13.18
lightgbm 4.6.0, scikit-learn 1.8.0, shap 0.52.0, scipy 1.17.1, numpy 2.4.6, pandas 3.0.3, joblib 1.6.0, pyarrow 24.0.0

ชุดทดสอบทั้ง repo ผ่าน 426 รายการ (4 warnings จากกราฟเดิม) ติดตั้ง dependency ของ test ใน prefix ชั่วคราว และรันด้วยคำสั่งต่อไปนี้

```bash
.venv-crossdataset/bin/python -m pip install --prefix /tmp/crossdataset-v4-test-deps --disable-pip-version-check fastapi python-multipart imbalanced-learn httpx
PYTHONPATH=/tmp/crossdataset-v4-test-deps/lib/python3.13/site-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv-crossdataset/bin/python -m pytest -q --no-cov
```

บันทึกเวลารายกระบวนการและ peak RSS ใน [resources.csv](resources.csv) รวม 7 audit, 7 fit และ 18 scoring งาน การรวมผลประเมินอ่านโมเดลจากชุดฝึกที่ตรวจแล้ว ตารางค่าจริงแยกใน `window_truth.csv` จาก `window_blind.csv` และรวมค่าพยากรณ์สุดท้ายทั้งหมดใน `raw_window_predictions.csv`
