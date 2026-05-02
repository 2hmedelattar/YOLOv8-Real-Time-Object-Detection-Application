# 🚗 Car Detection Dashboard

نظام كشف السيارات الاحترافي باستخدام **YOLOv8** مع لوحة تحكم real-time.

---

## 📂 هيكل المشروع

```
car_detection/
├── app.py            ← Flask web server (لوحة التحكم)
├── detector.py       ← محرك YOLO للكشف
├── run_cli.py        ← تشغيل من command line بدون web
├── requirements.txt  ← المكتبات المطلوبة
├── start.sh          ← Linux/Mac تشغيل بضغطة واحدة
├── start.bat         ← Windows تشغيل بضغطة واحدة
├── templates/
│   └── dashboard.html ← واجهة المستخدم
└── logs/
    ├── detector.log      ← سجل الأحداث
    └── daily_counts.json ← تاريخ الأيام السابقة
```

---

## ⚡ التشغيل السريع

### الطريقة الأولى: بضغطة واحدة

**Linux / Mac:**
```bash
cd car_detection
chmod +x start.sh
./start.sh
```

**Windows:**
```
Double-click start.bat
```

---

### الطريقة الثانية: يدوياً

```bash
# 1. اصنع virtual environment
python -m venv venv

# 2. فعّله
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# 3. ثبّت المكتبات
pip install ultralytics opencv-python flask numpy

# 4. شغّل
python app.py
```

افتح المتصفح: **http://localhost:5000**

---

## 🖥️ الواجهة

| الميزة | الوصف |
|--------|-------|
| 📷 Live Video | بث الكاميرا مباشرة مع صناديق الكشف |
| 🚗 الآن | عدد السيارات في الإطار الحالي |
| 📊 اليوم | إجمالي السيارات منذ منتصف الليل |
| ⚡ FPS | سرعة المعالجة |
| 🕐 هذه الساعة | عدد السيارات في الساعة الحالية |
| 📈 الرسم البياني | تدفق السيارات آخر 20 قراءة |
| 🕐 الساعي | توزيع السيارات على 24 ساعة |

---

## 🎮 الإعدادات

| الإعداد | القيمة |
|---------|--------|
| **مصدر الفيديو** | `0` = كاميرا اللاب, `1` = كاميرا خارجية, أو مسار ملف |
| **دقة الاكتشاف** | 20%-90% (الافتراضي 40%) |

---

## 📡 API Endpoints

```
GET  /              ← لوحة التحكم
GET  /video_feed    ← MJPEG stream
GET  /api/stats     ← الإحصاءات الحالية (JSON)
GET  /api/hourly    ← العدد الساعي اليوم
GET  /api/history   ← تاريخ الأيام السابقة
POST /api/start     ← ابدأ الكشف
POST /api/stop      ← أوقف الكشف
```

### مثال:
```bash
# ابدأ الكشف
curl -X POST http://localhost:5000/api/start \
  -H "Content-Type: application/json" \
  -d '{"source": 0, "confidence": 0.4}'

# اجلب الإحصاءات
curl http://localhost:5000/api/stats
```

---

## 🔧 استخدام ملف فيديو

```bash
# Web dashboard
python app.py
# ثم غير المصدر إلى: /path/to/video.mp4

# أو CLI
python run_cli.py --source /path/to/video.mp4 --conf 0.5
```

---

## 🚗 أنواع المركبات المكتشفة

| COCO ID | النوع |
|---------|-------|
| 2 | car (سيارة) |
| 3 | motorcycle (دراجة) |
| 5 | bus (أوتوبيس) |
| 7 | truck (شاحنة) |

---

## 📊 ملفات السجلات

- `logs/detector.log` — سجل تشغيل يومي
- `logs/daily_counts.json` — إجماليات كل يوم

```json
[
  {"date": "2025-01-15", "total_vehicles": 1247},
  {"date": "2025-01-16", "total_vehicles": 983}
]
```

---

## 🛠️ متطلبات النظام

| المتطلب | الحد الأدنى |
|---------|-------------|
| Python | 3.8+ |
| RAM | 4GB |
| GPU | اختياري (CUDA يسرّع بشكل كبير) |
| Camera | أي USB/built-in camera |

---

## 🐛 حل المشاكل

**الكاميرا لا تفتح:**
```bash
# جرب source 1 أو 2
python run_cli.py --source 1
```

**أداء بطيء:**
```bash
# ثبّت PyTorch مع CUDA (NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**YOLOv8 أبطأ من المطلوب → جرب YOLOv8n (nano) الافتراضي أسرع نموذج**
