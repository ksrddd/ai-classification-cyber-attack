# การทำซ้ำ v3

- Git base `7be6f1446154e4deea95770b2b4357457880f96c` บน `main` runner และผลการทดลองบางส่วนอยู่ใน working tree ที่ไม่ได้ commit ใช้ checksum ประกอบกับ Git base
- บันทึก `PLAN_v3.md` เวลา 2026-12-10 19:37:08 ICT ก่อนรัน NetFlow และตรึง SHA-256 ใน `PLAN_v3.sha256` การวิเคราะห์ multiclass เสริมมีพิธีการและ hash แยกใน `archive_audit_v3`
- Python 3.13.18, LightGBM 4.6.0, SHAP 0.52.0, scikit-learn 1.8.0, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.3, joblib 1.6.0, Matplotlib 3.11.2, Pillow 13.0.0
- SHA-1 ของไฟล์ NetFlow ดิบอยู่ใน `dataset_inventory_v3/netflow_v3_inventory.csv` และ runner ตรวจซ้ำก่อนอ่าน CSV ผล Resource ของโปรเซสที่เสร็จครบอยู่ใน `resources.csv` รวม 12 ทิศทางและ 4 preparation
- `v1_v2_before.sha256` และ `v1_v2_after.sha256` ระบุไฟล์ผลเดิม 301 ไฟล์ ชุด hash ตรงกันทุกไฟล์
- การทดลองใช้ข้อมูลออฟไลน์ทั้งหมด และใช้ชุดฟีเจอร์ภายในกลุ่มเดียวกันเมื่อเทรน/ทดสอบโมเดล IDS Combined holdout ใช้สัญญาณสเกลาร์จากทั้งสองกลุ่มและควบคุม lineage 2018 ตามแผน

## คำสั่งจากราก repo

```bash
find results/crossdataset -maxdepth 1 -type d \( -name '*_v1' -o -name '*_v2' \) -print0 |
  xargs -0 -I{} find {} -type f -print0 | sort -z | xargs -0 sha256sum > /tmp/crossdataset_v3_before.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/audit_crossdataset_v3.py
TZ=Asia/Bangkok date -Is
git rev-parse HEAD
sha256sum PLAN_v3.md > PLAN_v3.sha256
sha256sum -c PLAN_v3.sha256
setsid bash scripts/dispatch_netflow_v3.sh > tmp/netflow-v3/driver.log 2>&1 < /dev/null &
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/run_netflow_v3.py tmp/netflow-v3 --collect
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/evaluate_crossdataset_v3.py
/usr/bin/time -v -o tmp/netflow-v3/cic_shap_pilot.stat env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MPLBACKEND=Agg .venv-crossdataset/bin/python scripts/run_cic_shap_pilot_v3.py > tmp/netflow-v3/cic_shap_pilot.log 2>&1
sha256sum results/crossdataset/archive_audit_v3/multiclass_protocol.md > results/crossdataset/archive_audit_v3/multiclass_protocol.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-crossdataset/bin/python scripts/run_cic_multiclass_v3.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/report_crossdataset_v3.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/verify_crossdataset_v3.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv-crossdataset/bin/python -m pytest -q --no-cov tests/test_crossdataset_drift.py tests/test_crossdataset_schema.py tests/test_crossdataset_labels.py tests/test_crossdataset_pipeline.py tests/test_crossdataset_scorecard.py tests/test_bundle_registry_crossdataset.py
for i in 1 2; do
  google-chrome --headless --no-sandbox --disable-gpu --disable-background-networking --no-pdf-header-footer --allow-file-access-from-files --user-data-dir="$PWD/tmp/netflow-v3/pdf/chrome_$i" --print-to-pdf="$PWD/output/pdf/crossdataset_v3_section_${i}_th.pdf" "file://$PWD/tmp/netflow-v3/pdf/section_${i}.html"
  pdfinfo "output/pdf/crossdataset_v3_section_${i}_th.pdf"
  pdftoppm -r 67 -png "output/pdf/crossdataset_v3_section_${i}_th.pdf" "tmp/netflow-v3/pdf/render/s$i"
done
sha256sum -c PLAN_v3.sha256
sha256sum -c --quiet /tmp/crossdataset_v3_before.sha256
git diff --check
```

`dispatch_netflow_v3.sh` เรียก `run_netflow_v3.py --prepare` สี่ชุด และ `--direction SOURCE TARGET` ครบ 12 ทิศทาง ใช้ checkpoint ต่อทิศทางใน tmp การกู้รอบแรกและข้อจำกัด NF-BoT ระบุใน `deviations.md` ทดสอบขอบเขต cross-dataset ผ่าน 94 รายการ และตรวจว่า lineage ที่กันออกไม่อยู่ในตาราง fit

Scope ของ combined fold ยึดกลุ่ม lineage ที่กำหนดในแผน NF-UNSW และ CIC-UNSW มีวันบันทึกทับซ้อนกัน แต่ไม่ได้จับคู่โฟลว์ดิบข้ามสคีมาเพื่อยืนยันทับซ้อนรายโฟลว์ ผล combined จึงอาจยังมีความสัมพันธ์ระหว่างสอง representation นี้

ทดสอบทั้ง repo เพิ่มผ่าน 426 รายการ (4 warnings จากกราฟ EDA) โดยติดตั้ง dependency ของชุดทดสอบใน prefix ชั่วคราว แยกจาก environment สำหรับการทดลอง

```bash
.venv-crossdataset/bin/python -m pip install --prefix /tmp/crossdataset-v3-test-deps --disable-pip-version-check fastapi python-multipart imbalanced-learn httpx
PYTHONPATH=/tmp/crossdataset-v3-test-deps/lib/python3.13/site-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv-crossdataset/bin/python -m pytest -q --no-cov
```

ตรวจ render ของ PDF ข้อ 1 จำนวน 18 หน้า และข้อ 2 จำนวน 6 หน้า เวอร์ชันสุดท้ายไม่มีหน้าคั่นที่มีเพียง footer ใช้ `SHA256SUMS_v3.txt` ตรวจสคริปต์และไฟล์ส่งมอบ
