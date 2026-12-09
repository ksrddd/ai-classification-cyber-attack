# เริ่มรันบน DGX A100 ใน 5 ขั้น

หน้านี้สำหรับรันครั้งแรกให้เร็วที่สุด รายละเอียดทั้งหมดอยู่ใน [README.md](README.md)

## 1. ติดตั้ง (ครั้งเดียว)

```bash
git clone https://github.com/ksrddd/ai-classification-cyber-attack.git
cd ai-classification-cyber-attack
git checkout dgx-v1.0              # เวอร์ชันที่ทดสอบแล้ว

conda create -n ids python=3.11 -y
conda activate ids
pip install -r dgx/requirements-dgx.txt
```

ไม่ต้องใช้ `sudo` และไม่ต้องลง CUDA toolkit แค่มี NVIDIA driver ก็พอ

## 2. เตรียมข้อมูล (ครั้งเดียว)

คัดลอกโฟลเดอร์ `Dataset` จาก Google Drive ขึ้นเครื่อง เช่นไว้ที่ `/data/Dataset` แล้วแตก zip

```bash
python -m dgx.extract_datasets --src /data/Dataset --dest /data/ids --verify
export IDS_DATA=/data/ids                                       # ใส่ใน ~/.bashrc ด้วย
export IDS2018_DIR=/data/Dataset/02_CSE-CIC-IDS2018/csv_original  # ถ้าจะรัน IDS2018 เต็ม
```

## 3. ตรวจเครื่องและลองรัน (ประมาณ 2-5 นาที)

```bash
bash dgx/quickstart.sh check
```

คำสั่งนี้จะตรวจ Python, ไลบรารี, GPU, RAM, ดิสก์ และไฟล์ข้อมูล แล้วลองเทรน XGBoost บน GPU ด้วยข้อมูล 100,000 แถว
ถ้าบรรทัดสุดท้ายขึ้น `READY` ไปขั้นต่อไปได้เลย ถ้ามี `[FAIL]` ให้แก้ตามข้อความใต้บรรทัดนั้น

## 4. รันจริง

```bash
cp dgx/jobs.example.txt dgx/jobs.txt     # ลบบรรทัดที่ไม่ต้องการ แก้ path ถ้าข้อมูลอยู่ที่อื่น
bash dgx/quickstart.sh run dgx/jobs.txt
```

งานจะรันอยู่เบื้องหลัง ปิด SSH ได้ งานละ 1 GPU ถ้ามีงานมากกว่า GPU งานที่เหลือจะรอคิว
ชุดใหญ่ (มีป้าย `[BIG]` ใน jobs.example.txt) ใช้ RAM มาก ควรแยกไปไว้อีกไฟล์และรันด้วย `MAX_PARALLEL=2` (ดู README หัวข้อ RAM)

## 5. ดูผล

```
results/dgx/<ชื่อรัน>/model_comparison.md    ตารางเทียบ 7 โมเดล
results/dgx/<ชื่อรัน>/run_status.json        finished / partial / failed
models/dgx/<ชื่อรัน>/                         โมเดลที่บันทึกไว้
```

ถ้างานไหนหยุดกลางทาง ให้รันคำสั่งเดิมซ้ำ (ทุกบรรทัดใน jobs.example.txt มี `--resume` อยู่แล้ว) งานจะทำต่อเฉพาะโมเดลที่ยังไม่เสร็จ

---

## ค่าเริ่มต้นที่ตั้งไว้ (เปลี่ยนได้)

| เรื่อง | ค่าเริ่มต้น | ถ้าจะเปลี่ยน |
|---|---|---|
| CICIoT2023 | 8 กลุ่มตามเปเปอร์ต้นฉบับ (`ciciot2023_8class.yaml`) | ใช้ `ciciot2023.yaml` ได้ 34 คลาส |
| แบ่งข้อมูล | 70/30 แบบ stratified เหมือนงานหลัก | `--split temporal` (IDS2018) หรือ `--test-size` |
| แถวซ้ำ | ไม่ตัด เพื่อให้เทียบกับงานหลักได้ | ตั้ง `drop_duplicates: true` ใน YAML |
| คอลัมน์ข้อความ (UNSW, TON_IoT) | ordinal encoding เรียนจากชุด train | ยังไม่มี one-hot |
| คลาสที่มีน้อย | ตัดคลาสที่มีน้อยกว่า 10 แถว และบันทึกไว้ใน `metadata.json` | `min_class_rows` ใน YAML |
| Seed | 42 | `--seed` |

**เรื่องที่ควรรู้:** CICIoT2023 มีแถวที่ฟีเจอร์เหมือนกันทุกตัวแต่ label ต่างกันราว 19% (ส่วนใหญ่เป็น DDoS กับ DoS) การรวมเป็น 8 กลุ่มไม่ได้แก้ปัญหานี้ เพราะ DDoS กับ DoS ยังแยกคลาสกันอยู่ ผลของคลาสสองตัวนี้จึงควรอ่านด้วยความระวัง

## ความปลอดภัย

- **ไม่มีรหัสผ่านหรือ token ในโค้ด** และสคริปต์ไม่ดาวน์โหลดอะไรจากอินเทอร์เน็ตเอง ยกเว้นตอน `pip install`
- **`dgx/jobs.txt` คือคำสั่งที่จะถูกรัน** ทุกบรรทัดจะรันเป็น `python -m <module>` ดังนั้นแก้ไฟล์นี้ได้เฉพาะคนที่ไว้ใจ
- **ไฟล์ `.joblib` ใน `models/dgx/` เป็น pickle** ซึ่งรันโค้ดได้ตอนโหลด ให้โหลดเฉพาะไฟล์ที่เทรนเองบนเครื่องนี้ ห้ามโหลดไฟล์ที่ได้มาจากที่อื่น
- **ข้อมูล โมเดล และ log ของ DGX ไม่ถูก commit ขึ้น git** (`data/dgx/`, `data/external/`, `models/`, `logs/dgx/`, `dgx/jobs.txt` อยู่ใน `.gitignore`) ควรแตกข้อมูลไว้นอกโฟลเดอร์ repo เช่น `/data/ids`
- **ก่อนแชร์ `results/dgx/` ให้คนอื่น** ให้ระวังว่า `train.log` และ `metadata.json` มี path ของเครื่องอยู่
