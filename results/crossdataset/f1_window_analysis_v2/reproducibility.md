# การทำซ้ำและหลักฐานการรัน v2

- Git base `7be6f1446154e4deea95770b2b4357457880f96c` บน `main` ใช้ working tree ซึ่งมี runner v1 และ artefact ที่ยังไม่ถูก commit การทำซ้ำต้องใช้ไฟล์และ checksum ใน `input_and_code.sha256` ร่วมกับ Git base
- SHA-256 ของ `PLAN_v2.md` ที่ยืนยันก่อนรัน B คือ `666cdeadcf203a1bd25bc9ecad299cf339db37acc128eade65e0912954cb8d4d`
- Python 3.13.18, LightGBM 4.6.0, SHAP 0.52.0, scikit-learn 1.8.0, pandas 3.0.3, NumPy 2.4.6, SciPy 1.17.1, PyArrow 24.0.0
- เครื่องที่ใช้ AMD Ryzen 5 8645HS, 6 cores / 12 logical CPUs, RAM 30 GiB ที่ระบบเห็น เราจำกัด LightGBM ตามค่า CPU_THREADS ของ v1

## คำสั่งหลักจากราก repo

การรัน B รอบแรกแบบกระบวนการเดียวสิ้นสุดด้วยสถานะ 143 ระหว่าง TreeSHAP ก่อนเขียนผลรวม การรันที่ส่งมอบแยกเป็น 6 กระบวนการตามทิศทางและเขียน checkpoint CSV ต่อชุดช่วง ใช้เงื่อนไขทางสถิติและแผน SHA-256 เดิม หลังครบหกทิศทาง ตัวตรวจรอบแรกอ้างชื่อฟิลด์ v2 ผิด แก้ตัวตรวจและรัน collect ซ้ำจากไฟล์ย่อยแล้วผ่าน โดยใช้ผลคำนวณเดิม

```bash
git status --short
git rev-parse HEAD
for p in /home/psrct/Downloads/Works/crossdataset3-{1,2}_results.pdf; do
  pdftotext -layout "$p" -
done
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg .venv-crossdataset/bin/python scripts/audit_crossdataset_v2.py
sha256sum PLAN_v2.md
find results/crossdataset -maxdepth 1 -type d -name '*_v1' -print0 |
  xargs -0 -I{} find {} -type f -print0 |
  sort -z | xargs -0 sha256sum > /tmp/crossdataset_v1_before_v2.sha256
/usr/bin/time -v -o /tmp/crossdataset_windows_v2.time env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg .venv-crossdataset/bin/python scripts/run_crossdataset_windows_v2.py > /tmp/crossdataset_windows_v2.log 2>&1
# รอบกู้ผลที่ส่งมอบ ใช้คำสั่งใน run_directions.sh สำหรับทั้งหกทิศทาง
mkdir -p /tmp/crossdataset-v2-parts
/usr/bin/time -v -o /tmp/crossdataset-v2-parts/prepare.time env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg .venv-crossdataset/bin/python scripts/run_crossdataset_windows_v2.py --parts /tmp/crossdataset-v2-parts --prepare > /tmp/crossdataset-v2-parts/prepare.log 2>&1
cp results/crossdataset/f1_window_analysis_v2/run_directions.sh /tmp/crossdataset-v2-parts/run_directions.sh
setsid bash /tmp/crossdataset-v2-parts/run_directions.sh > /tmp/crossdataset-v2-parts/driver.log 2>&1 < /dev/null &
/usr/bin/time -v -o /tmp/crossdataset_class_stats_v2.time env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg .venv-crossdataset/bin/python scripts/run_crossdataset_class_stats_v2.py > /tmp/crossdataset_class_stats_v2.log 2>&1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg .venv-crossdataset/bin/python scripts/evaluate_crossdataset_windows_v2.py
sha256sum results/crossdataset/class_drift_inference_v2/{spearman_inference,class_filter_audit}.csv > /tmp/crossdataset_class_csv_before_plot.sha256
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg .venv-crossdataset/bin/python scripts/run_crossdataset_class_stats_v2.py
sha256sum -c /tmp/crossdataset_class_csv_before_plot.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg .venv-crossdataset/bin/python scripts/run_crossdataset_windows_v2.py --parts /tmp/crossdataset-v2-parts --collect
OPENBLAS_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/verify_crossdataset_v2.py
sha256sum -c --quiet /tmp/crossdataset_v1_before_v2.sha256
sha256sum PLAN_v2.md
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv-crossdataset/bin/python -m pytest -q --no-cov tests/test_crossdataset_drift.py tests/test_crossdataset_schema.py tests/test_crossdataset_labels.py tests/test_crossdataset_pipeline.py tests/test_crossdataset_scorecard.py tests/test_bundle_registry_crossdataset.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv-crossdataset/bin/python -m pytest -q --no-cov > /tmp/crossdataset_v2_pytest.log 2>&1
.venv-crossdataset/bin/python -m pip install --prefix /tmp/crossdataset-v2-test-deps --disable-pip-version-check fastapi python-multipart imbalanced-learn httpx > /tmp/crossdataset_v2_test_dependencies.log 2>&1
PYTHONPATH=/tmp/crossdataset-v2-test-deps/lib/python3.13/site-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv-crossdataset/bin/python -m pytest -q --no-cov > /tmp/crossdataset_v2_pytest_with_deps.log 2>&1
find /home/psrct/Downloads /home/psrct/Documents /mnt /media /data /srv -type f \( -iname '*.csv' -o -iname '*.parquet' -o -iname '*.arrow' -o -iname '*.feather' -o -iname '*.csv.gz' -o -iname '*.zip' \) -size +10M
```

การทดสอบขอบเขต cross-dataset ผ่าน 94 รายการ รอบแรกของ pytest ทั้ง repo หยุดที่ collection เพราะขาด dependency จากนั้นติดตั้งเฉพาะในไดเรกทอรีชั่วคราวและรัน pytest ทั้ง repo ผ่าน 426 รายการ มี 4 warnings จากกราฟ EDA ตรวจวิธีคำนวณอันดับ bootstrap เพิ่มโดยเปรียบเทียบ 40 ตัวอย่างถ่วงน้ำหนักกับ SciPy คลาดเคลื่อนไม่เกิน 1e−14 และตรวจว่า 140 ค่า Spearman ราย seed ที่ใช้เปรียบเทียบตรงกับตาราง v1

## ไฟล์ตรวจย้อนกลับ

- `mixed_membership.csv` ใช้ดัชนีฐานศูนย์ใน test ของแต่ละ dataset เดิม สำหรับ UNSW ให้สร้าง source ตาม v1 จึงได้ลำดับดัชนีตรงกัน
- `legacy_reproduction.csv` แสดงผลตรวจค่าที่คำนวณซ้ำจากช่วงเดิม
- `dataset_holdout_folds.csv` แสดงจำนวนแถวแยกตาม fit/test/excluded สำหรับแต่ละพับ
- ชุดแฮช v1 ครอบคลุมโฟลเดอร์ลงท้าย `_v1` ทั้งหมดที่พบก่อนเริ่มงาน B รวมทั้ง checkpoint ในโฟลเดอร์นั้น

ทรัพยากรจาก GNU time อยู่ใน `direction_resources.csv` และข้อผิดพลาดครั้งแรกของตัวตรวจอยู่ใน `driver_initial_verification.log` การตรวจความต่างของโมเดล UNSW เพิ่มโดย fit ซ้ำตามชุดข้อมูลและ seed เดิมให้ความต่างสูงสุดของ probability ประมาณ 5.44e−15 ในปลายทาง 2017 ระหว่างสองรอบรัน v2 การตรวจนี้ไม่ยืนยันที่มาของความต่างกับ v1 เพราะไม่มี checkpoint ของ v1 ให้เทียบ
