# หลักฐานการทำซ้ำ · ภาคเสริม v3

Git base `7be6f1446154e4deea95770b2b4357457880f96c` ใช้ source checkpoints และ working tree จาก v3 เดิม Python 3.13.18, LightGBM 4.6.0, CatBoost 1.2.10, SHAP 0.52.0, scikit-learn 1.8.0, pandas 3.0.3, NumPy 2.4.6, SciPy 1.17.1

แผนเสริมตรึงก่อนเริ่มคำนวณใน `PLAN_followup_v3.md` เทียบ checksum ของ v3 เดิม 57 ไฟล์ รวม PDF เดิมจาก manifest v3 แล้วตรงกันกับก่อนรัน ตรวจการกัน lineage, ไม่มีแถวฝึกเข้าในสมาชิกใหม่, ผูกผล 600 แถวจาก v3 โดยไม่เปลี่ยนค่า และตรวจการจัดการ cutoff ใน fold ที่มีคลาสเดียว

## คำสั่งจากราก repo

```bash
sha256sum -c --quiet results/crossdataset/netflow_experiment_v3/SHA256SUMS_v3.txt
sha256sum results/crossdataset/followup_v3/PLAN_followup_v3.md > results/crossdataset/followup_v3/PLAN_followup_v3.sha256
setsid bash scripts/dispatch_netflow_followup_v3.sh > tmp/crossdataset-v3-followup/netflow_driver.log 2>&1 < /dev/null &
setsid bash scripts/dispatch_shap_followup_v3.sh > tmp/crossdataset-v3-followup/shap_driver.log 2>&1 < /dev/null &
# หลังไฟล์ netflow_ended และ shap_ended ปรากฏ จึงรวบรวมและทำรายงาน
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-crossdataset/bin/python scripts/evaluate_followup_v3.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-crossdataset/bin/python scripts/report_followup_v3.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-crossdataset/bin/python scripts/verify_followup_v3.py
for i in 1 2; do
  google-chrome --headless --no-sandbox --disable-gpu --disable-background-networking --no-pdf-header-footer --allow-file-access-from-files --user-data-dir="$PWD/tmp/crossdataset-v3-followup/chrome_$i" --print-to-pdf="$PWD/output/pdf/crossdataset_v3_followup_section_${i}_th.pdf" "file://$PWD/tmp/crossdataset-v3-followup/appendix_${i}.html"
  pdfinfo "output/pdf/crossdataset_v3_followup_section_${i}_th.pdf"
  pdftoppm -r 70 -png "output/pdf/crossdataset_v3_followup_section_${i}_th.pdf" "tmp/crossdataset-v3-followup/render/s$i"
done
PYTHONPATH=/tmp/crossdataset-v3-test-deps/lib/python3.13/site-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv-crossdataset/bin/python -m pytest -q --no-cov
sha256sum -c results/crossdataset/followup_v3/PLAN_followup_v3.sha256
cmp results/crossdataset/followup_v3/v3_original_{before,after}.sha256
git diff --check
```

`resources.csv` รวบรวมเวลาและ peak RSS จาก GNU time สำหรับโหลด metadata 4 ชุด, ให้คะแนน NF-BoT 3 ทิศทาง, รวมรายวัน/subnet และ TreeSHAP 10 งาน ทดสอบทั้ง repo ผ่าน 426 รายการ ตรวจ PDF ภาคเสริม 12 และ 5 หน้าตามลำดับ

วิเคราะห์เกณฑ์ BA 0.50 และ recall 0.50 แยกในแผนเสริมหลังทราบข้อจำกัดเรื่องคลาสเดียวของ v3 เดิม แต่ก่อนคำนวณผลเสริม เกณฑ์หลัก BA 0.70 มีผลลบเพียงหนึ่งแถวในแผงเสริม ค่า precision ที่คำนวณได้มาจาก subset ที่มี cutoff และมีแต่ผลบวก จึงไม่ใช่หลักฐานว่าเกณฑ์ใช้แยกช่วงปกติได้แม่น
