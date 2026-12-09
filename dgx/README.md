# รันเทรนบน DGX A100

> รันครั้งแรก: อ่าน [QUICKSTART.md](QUICKSTART.md) หน้าเดียวพอ หน้านี้เป็นคู่มือละเอียด

โฟลเดอร์นี้ใช้รันเทรนบนเครื่อง DGX A100 ของอาจารย์ โดยไม่แก้โค้ดเทรนหลักใน `src/` เลย
ผลลัพธ์ทั้งหมดจะไปอยู่ใน `results/dgx/` และ `models/dgx/` จึงไม่ทับผลเดิมของเพื่อนใน `results/ids2018/`

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| `extract_datasets.py` | แตก zip จากโฟลเดอร์ Dataset ใน Drive ให้อยู่ในโครงสร้างที่ YAML ใช้ |
| `preflight.py` | ตรวจเครื่องก่อนรัน เช่น Python, ไลบรารี, GPU, RAM, ดิสก์ และไฟล์ข้อมูล |
| `train_ids2018_full.py` | เทรน IDS2018 ด้วยข้อมูลทุกแถว (16,232,943 แถว) แทนการสุ่ม 300k/500k |
| `train_dataset.py` | เทรน dataset ใหม่ที่อธิบายไว้ในไฟล์ YAML |
| `datasets/*.yaml` | ไฟล์บอกว่า dataset อยู่ที่ไหน คอลัมน์ไหนเป็น label และต้องตัดคอลัมน์ไหนออก |
| `run_all.sh` | รันหลายงานพร้อมกัน งานละ GPU และแบ่ง CPU core ให้แต่ละงาน |
| `jobs.example.txt` | ตัวอย่างรายการงาน |
| `slurm_job.sbatch` | ใช้เฉพาะเมื่อเครื่องใช้ระบบคิว Slurm |

---

## 1. ติดตั้งครั้งแรก

```bash
git clone <repo> && cd ai-classification-cyber-attack
git switch dgx-a100

conda create -n ids python=3.11 -y
conda activate ids
pip install -r dgx/requirements-dgx.txt
```

ไลบรารี xgboost และ catboost บน Linux มี CUDA มาในตัวแล้ว ขอแค่เครื่องลง NVIDIA driver ไว้ก็พอ

## 2. ย้ายข้อมูลขึ้นเครื่อง แล้วแตก zip

**2.1 คัดลอกโฟลเดอร์ `Dataset` จาก Google Drive ไปไว้บน DGX** เช่นที่ `/data/Dataset`
(ข้างในต้องมีโฟลเดอร์ `01_CICIDS2017`, `02_CSE-CIC-IDS2018`, ... `07_ToN_IoT`)
ไม่ต้องคัดลอก `_drive_export_parts` กับ `_trash_check`

```bash
# ตัวอย่าง: ส่งจากเครื่องที่ซิงก์ Drive อยู่
rsync -avP --exclude '_drive_export_parts' --exclude '_trash_check' \
    "/path/to/Dataset/" user@dgx:/data/Dataset/
```

**2.2 แตก zip ให้อยู่ในโครงสร้างที่ YAML ใช้**

```bash
python -m dgx.extract_datasets --list                                   # ดูว่ามีอะไรบ้าง
python -m dgx.extract_datasets --src /data/Dataset --dest /data/ids --dry-run   # ดูขนาด + พื้นที่ดิสก์
python -m dgx.extract_datasets --src /data/Dataset --dest /data/ids --verify    # แตกจริง
export IDS_DATA=/data/ids        # ใส่ใน ~/.bashrc ด้วย YAML ทุกไฟล์อ่านค่านี้
```

- **ดิสก์:** ถ้าพื้นที่ไม่พอจะหยุดก่อนเริ่มแตก ทุกชุดรวมกันใช้ประมาณ 93 GB
- **รันซ้ำได้:** ชุดที่แตกเสร็จแล้วจะถูกข้าม ชุดที่ค้างกลางทางจะแตกใหม่ตั้งแต่ต้น
- **แตกบางชุดได้:** ใช้ `--only nf_unsw_nb15_v3 ton_iot`
- **ตรวจไฟล์เสีย:** ตรวจ CRC ของทุกไฟล์ใน zip ระหว่างแตกอยู่แล้ว ส่วน `--verify` ตรวจ SHA-1 ของชุด NF-v3 เพิ่มให้ด้วย
- **IDS2018 ต้นฉบับไม่ต้องแตก:** `train_ids2018_full` อ่านจาก `/data/Dataset/02_CSE-CIC-IDS2018/csv_original` ได้ตรง ๆ

### Dataset ที่รองรับ

| YAML | Dataset | label | หมายเหตุ |
|---|---|---|---|
| *(ใช้ `train_ids2018_full`)* | CSE-CIC-IDS2018 ต้นฉบับ | `Label` | ทุกแถว 16.2 ล้าน |
| `cicids2017_full` | CIC-IDS2017 ต้นฉบับ | `Label` | ทุกแถว 2.83 ล้าน |
| `cicids2017_improved` | CIC-IDS2017 CNS2022 | `Label` | `... - Attempted` แปลงเป็น BENIGN |
| `cicids2018_improved` | CSE-CIC-IDS2018 CNS2022 | `Label` | ใหญ่สุด (~36 GB) แปลง Attempted เหมือนกัน |
| `cicddos2019_0112` / `_0311` | CIC-DDoS2019 แยกวัน | `Label` | ~22 GB / ~8.7 GB |
| `ciciot2023_8class` | CICIoT2023 (MERGED) | `Label` | 39 feature ของตัวเอง รวม 34 label เป็น 8 กลุ่ม (ค่าเริ่มต้น) |
| `ciciot2023` | CICIoT2023 (MERGED) | `Label` | ชุดเดียวกัน 34 คลาส |
| `nf_*_v3` (4 ไฟล์) | UQ NetFlow v3 | `Attack` | 53 feature ชุดเดียวกัน ใช้เทียบข้าม dataset ได้ |
| `unsw_nb15` / `unsw_nb15_full` | UNSW-NB15 | `attack_cat` | ชุดแบ่งแล้ว / ไฟล์ดิบ 2.54 ล้านแถว |
| `ton_iot_network` | TON_IoT network | `type` | feature ของ Zeek มีคอลัมน์ข้อความหลายตัว |

หัวคอลัมน์ในทุก YAML คัดมาจากไฟล์จริงใน zip (ตรวจเมื่อ 2026-12-01) ส่วนคอลัมน์ที่ตัดออกจะไม่ถูกโหลดเข้า RAM ตั้งแต่ตอนอ่านไฟล์

## 3. ตรวจเครื่องก่อนรัน (ห้ามข้าม)

```bash
python -m dgx.preflight \
    --ids2018-dir /data/Dataset/02_CSE-CIC-IDS2018/csv_original \
    --dataset dgx/datasets/nf_unsw_nb15_v3.yaml \
    --dataset dgx/datasets/cicids2017_improved.yaml
```

ถ้าบรรทัดสุดท้ายขึ้น `READY` ก็เริ่มรันได้ ถ้ามีบรรทัด `[FAIL]` ให้แก้ตามคำแนะนำที่อยู่ใต้บรรทัดนั้นก่อน

ถ้าบรรทัด `spec:...` ขึ้น FAIL ว่าหา `data_dir` ไม่เจอ ให้เช็กว่ารัน `export IDS_DATA=...` แล้ว
และแตก zip ของชุดนั้นแล้ว (ข้อ 2.2) ถ้าข้อมูลอยู่ที่อื่น ใส่ `--data-dir` ตอนรันได้

## 4. ลองรันชุดเล็กก่อน

```bash
# ไม่เทรน ดูแค่ว่าอ่านข้อมูล แบ่ง 70/30 และ preprocess ผ่านไหม
python -m dgx.train_dataset --spec dgx/datasets/nf_unsw_nb15_v3.yaml --dry-run

# ดูว่า IDS2018 แบบเต็มจะได้กี่แถว และจะรันคำสั่งอะไร
python -m dgx.train_ids2018_full \
    --raw-dir /data/Dataset/02_CSE-CIC-IDS2018/csv_original --plan-only

# เทรนจริงแบบเร็ว: 100k แถว 2 โมเดล บน GPU
python -m dgx.train_dataset --spec dgx/datasets/nf_unsw_nb15_v3.yaml \
    --max-rows 100000 --models xgboost catboost --accelerator gpu
```

## 5. รันจริงหลายงานพร้อมกัน

```bash
cp dgx/jobs.example.txt dgx/jobs.txt      # แก้ path ในไฟล์นี้
nohup bash dgx/run_all.sh dgx/jobs.txt > run_all.out 2>&1 &
```

- ใช้ `nohup` จะได้ปิด SSH ได้โดยงานไม่หยุด
- งานแต่ละบรรทัดจะได้ GPU 1 ใบและ CPU core ส่วนของตัวเอง
- ถ้ามีงานมากกว่าจำนวน GPU งานที่เหลือจะรอคิว
- เลือก GPU เองได้: `GPUS="0,1,2,3" bash dgx/run_all.sh dgx/jobs.txt` (ถ้าอาจารย์ให้ใช้แค่บางใบ)
- ดูความคืบหน้าด้วย `tail -f logs/dgx/<เวลา>/job1_*.log` และ `nvidia-smi`

## 6. อ่านผล

```
results/dgx/<ชื่อรัน>/
  run_status.json          สถานะงาน: finished / partial / failed / interrupted
  model_comparison.md      ตารางเทียบ 7 โมเดล
  <model>/metrics.json, confusion_matrix.csv/.png, per_class_report.csv
  train.log
models/dgx/<ชื่อรัน>/       โมเดลที่บันทึกไว้, preprocessor, metadata.json
```

### ความหมายของ exit code

| Exit | ความหมาย | ต้องทำอะไร |
|---|---|---|
| 0 | ครบทุกโมเดล | ไม่ต้องทำอะไร |
| 3 | บางโมเดลล้ม | ดู log แล้วรันคำสั่งเดิมโดยเติม `--resume` จะรันเฉพาะโมเดลที่ยังไม่เสร็จ |
| 1 | ทุกโมเดลล้ม | ดู log |
| 2 | ตั้งค่าผิด เช่น path ผิด, YAML ผิด หรือ GPU ใช้ไม่ได้ | ข้อความ `SETUP ERROR:` จะบอกว่าต้องแก้อะไร |
| 130 | ถูกหยุดกลางทาง (Ctrl+C) | รันใหม่โดยเติม `--resume` |
| 137 | ถูก kill ซึ่งส่วนใหญ่เป็นเพราะ RAM หมด | ใช้ `free -g` ดูว่ามีงานอื่นแย่ง RAM ไหม |

## 7. เพิ่ม dataset ใหม่

1. คัดลอก `datasets/template.yaml` แล้วเปลี่ยนชื่อ
2. ใส่ข้อมูลในไฟล์: `files`, `label_col`, `drop_cols` (คอลัมน์ IP, port, timestamp และ label แบบ 0/1 ที่ซ้ำกับคำตอบ) และ `categorical_cols` (คอลัมน์ข้อความที่จะเก็บไว้)
   ถ้าต้องแปลง label ตามรูปแบบ ใช้ `label_rules` (regex) ทุกแถวที่ถูกแปลงจะถูกนับและบันทึกไว้ใน `metadata.json`
3. ตรวจด้วย `python -m dgx.preflight --cpu-only --dataset <yaml>`
4. รันด้วย `--dry-run` ก่อน แล้วดู log ว่าตัดคอลัมน์ไหนไปบ้าง และเหลือกี่คลาส

ไม่ต้องเขียนโค้ดเพิ่ม ถ้า YAML เขียนผิด เช่นพิมพ์ชื่อ key ผิด หรือใส่คอลัมน์ที่ไม่มีอยู่จริง โปรแกรมจะหยุดและบอกชื่อที่ผิดทันที

---

## ระบบกันพังที่มีอยู่แล้ว

- **ตรวจ GPU จริง:** ก่อนเทรนจะลอง fit บนการ์ดจริง ถ้าไม่ผ่านจะหยุดทันที ไม่แอบกลับไปใช้ CPU
- **บันทึกทีละโมเดล:** โมเดลหนึ่งล้มก็ไม่ทำให้โมเดลอื่นหยุด และใช้ `--resume` รันต่อจากที่ค้างได้
- **กันไฟล์ cache พัง:** ถ้า 2 งานใช้ dataset เดียวกัน งานที่สองจะรอให้งานแรกสร้าง cache เสร็จก่อน
- **cache อัปเดตเอง:** ถ้าแก้ YAML หรือเปลี่ยนไฟล์ข้อมูล โปรแกรมจะสร้าง cache ใหม่ให้เอง
- **คลาสที่มีข้อมูลน้อยเกินไป:** ถูกตัดออกพร้อมคำเตือน และบันทึกไว้ใน `metadata.json`
- **คอลัมน์ข้อความที่ไม่ได้ประกาศ:** (เช่น IP) ถูกตัดออกพร้อมคำเตือนที่บอกชื่อคอลัมน์
- **label ว่าง:** ถ้าไม่ได้ตั้ง `label_fillna` โปรแกรมจะหยุดแทนการเดาให้

## Protocol ที่ใช้

- แบ่งข้อมูล 70/30 แบบ stratified เหมือนงานหลัก IDS2018 เลือก `--split temporal` ได้เหมือนเดิม
- preprocessing ทุกขั้นเรียนจากชุด train เท่านั้น
- ใช้ 7 โมเดลและ hyperparameter ชุดเดียวกับ `src/ids2018/config.py`
- `--seed` ใช้กำหนดการสุ่มแบ่งข้อมูล ส่วน seed ของโมเดลยังเป็น 42 ตาม config เดิม

## ข้อควรรู้เรื่องความเร็ว

- XGBoost, CatBoost และ XGBoost ที่อยู่ใน Stacking ใช้ GPU
- RF, LightGBM, MLP และ LogReg ใช้ CPU แต่บน DGX มี core เยอะ จึงยังเร็วกว่าโน้ตบุ๊กมาก
- IDS2018 แบบเต็มมีชุด train ประมาณ 11.4 ล้านแถว โมเดลที่น่าจะช้าที่สุดคือ **Stacking** (เทรนโมเดลฐานซ้ำ 4 รอบ) และ **MLP** (sklearn ใช้แค่ CPU)
  แนะนำให้รัน `--models xgboost lightgbm catboost random_forest logistic_regression` ก่อน แล้วค่อยรัน mlp กับ stacking เป็นงานแยก
- `--tune` บนข้อมูลเต็มค้นหาบนชุดย่อยตาม `--tune-rows` แล้วค่อย fit ตัวที่ดีที่สุดบนข้อมูลเต็ม

## ข้อควรรู้เรื่อง RAM (ชุดใหญ่)

ชุดที่ใหญ่ที่สุดคือ IDS2018 improved (ประมาณ 60 ล้านแถว ประมาณจากขนาดไฟล์ โดยวันที่ 22-02 วันเดียวมี 6.07 ล้านแถว), CIC-DDoS2019 วันที่ 01-12 และ CICIoT2023 ทั้งสามชุดต้องโหลดทั้งชุดเข้า RAM และระหว่าง preprocess จะมีสำเนาข้อมูลหลายชุดพร้อมกัน

- **อย่ารันชุดใหญ่พร้อมกันทั้ง 8 งาน** ให้แยกไว้ในไฟล์งานอีกไฟล์ แล้วรันด้วย `MAX_PARALLEL=2 bash dgx/run_all.sh dgx/jobs_big.txt`
- **ดู RAM ระหว่างรัน** ด้วย `free -g` ถ้างานจบด้วย exit 137 แปลว่าโดน kill เพราะ RAM หมด ให้ลดจำนวนงานที่รันพร้อมกัน แล้วรันซ้ำด้วย `--resume`
- **ลองก่อนด้วย `--max-rows 5000000`** จะได้รู้เวลาและ RAM ที่ใช้ แล้วค่อยรันทั้งชุด
- **Random Forest บนข้อมูลหลายสิบล้านแถว** (300 ต้น ลึก 30 ชั้น) ได้ไฟล์โมเดลใหญ่มาก ควรเช็กพื้นที่ดิสก์ใน `models/dgx/` ด้วย

## ถ้าเครื่องใช้ Slurm

แก้จำนวน GPU, CPU, RAM และเวลาใน `slurm_job.sbatch` ให้ตรงกับที่อาจารย์อนุญาต แล้วส่งงานด้วย `sbatch dgx/slurm_job.sbatch`
แต่ละเครื่องตั้งค่าการแบ่ง GPU ของ Slurm ไม่เหมือนกัน ครั้งแรกให้ลองส่งงานเล็กก่อน แล้วเช็กใน log ว่างานได้ GPU ตรงตามที่ขอ
