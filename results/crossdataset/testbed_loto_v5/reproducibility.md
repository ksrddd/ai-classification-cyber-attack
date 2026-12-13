# ทำซ้ำ Cross-dataset IDS v5

ใช้จาก root ของสาขา `crossdataset-v2` ฐาน checkout `6631a2e0e6e78cc4f86f57b30217350b8c05ba90` พร้อมสคริปต์ v5 ตามแฮชใน [provenance.json](provenance.json) โค้ด v4 ต้นทางคือ `43163033cc0a8fdeea46e50ea6a174b92c3b54d1` ใช้ [แผน](../../../PLAN_v5.md), [SHA-256 ของแผนและ config](plan.sha256) และ [config](config.json) จากการรันนี้

ไฟล์ที่ต้องมีคือผล v4, Verification Package และสคริปต์ `scripts/windows_v4_verify.py` ของชุดตรวจเดิม, parquet ของ CIC17/CIC18, sidecar ของ CIC18, CSV ของ CIC-UNSW/NetFlow ตามทะเบียน v3 และรายการแถว CIC-UNSW ที่ reserve ไว้ สคริปต์ตรวจ [SHA-256 ของ corpus](v4_input_sha256.csv) กับ v4 ใช้ cache cohort และ LightGBM ของ v4 จาก `tmp/testbed_loto_v4` ในการรันจริง ถ้า cache รุ่นเดิมขาด สคริปต์เตรียมข้อมูลจะสร้างใหม่ใน `tmp/testbed_loto_v5/reproduced_v4` และตรวจ blind signals กับหน้าต่างเดิมก่อนรวมผล เส้นทางสร้าง cache ใหม่เตรียมไว้สำหรับเครื่องที่ขาด cache การรันที่รายงานใช้ cache ที่มีอยู่

ใช้ Python 3.13.18, LightGBM 4.6.0, scikit-learn 1.8.0, SciPy 1.17.1, NumPy 2.4.6, pandas 3.0.3, joblib 1.6.0, PyArrow 24.0.0 และ SHAP 0.52.0 การ import โมดูล v4 ต้องมี SHAP ตัวประเมินที่เพิ่มใน v5 ใช้เฉพาะ signals หลักและอ่าน drift signals จาก v4 ในการตรวจค่าที่เผยแพร่เดิม

คำสั่งที่ใช้รันครบ pipeline จาก root ของ repo

```bash
bash scripts/run_testbed_loto_v5.sh
```

ตัวเรียกทำงานด้วย `.venv-crossdataset/bin/python` โดยปริยาย หรือกำหนด `CROSSDATASET_PYTHON` เพื่อใช้ environment อื่น ผล stdout/stderr อยู่ใน [run.log](run.log), [prepare.log](prepare.log), [fit.log](fit.log), [score.log](score.log), [evaluate.log](evaluate.log) และ [audit.log](audit.log) ใช้ 3 workers ในขั้นเตรียมข้อมูล ฝึก และทำนาย แต่ละ LightGBM ใช้ 3 threads และ BLAS ใช้ 1 thread

ชุดทดสอบทั้ง repo รันด้วยคำสั่งด้านล่าง รายงาน [tests.log](tests.log)

```bash
.venv-crossdataset/bin/python -m pip install --prefix /tmp/crossdataset-v5-test-deps \
  --disable-pip-version-check fastapi python-multipart imbalanced-learn httpx
PYTHONPATH=/tmp/crossdataset-v5-test-deps/lib/python3.13/site-packages \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg \
  .venv-crossdataset/bin/python -m pytest -q --no-cov
```
