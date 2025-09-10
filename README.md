# Vagon Vision - Temir Yo'l Vagonlarini Avtomatik Aniqlash Tizimi

## Loyiha Haqida

Vagon Vision - bu temir yo'l vagonlarini avtomatik aniqlash va ularning raqamlarini tanish uchun mo'ljallangan zamonaviy dastur. Dastur sun'iy intellekt (YOLO) va kompyuter ko'rish texnologiyalaridan foydalanib, real vaqtda vagonlarni kuzatadi va ularning identifikatsiya raqamlarini aniqlab, serverga yuboradi.

## Asosiy Xususiyatlari

### 🎥 Video Oqimi va Kamera Boshqaruvi
- RTSP protokoli orqali IP kameralar bilan ishlash
- Real vaqtda video oqimini ko'rish
- Bir nechta kamerani bir vaqtda boshqarish
- Kamera sozlamalarini moslash imkoniyati

### 🤖 Sun'iy Intellekt Asosida Aniqlash
- YOLO v8 modeli yordamida vagonlarni aniqlash
- Vagon raqamlarini OCR texnologiyasi bilan tanish
- Luhn algoritmi yordamida raqamlarni tekshirish
- Avtomatik xatoliklarni tuzatish

### 📊 Ma'lumotlar Boshqaruvi
- SQLite ma'lumotlar bazasi bilan ishlash
- Aniqlangan vagonlar ma'lumotlarini saqlash
- Serverga avtomatik ma'lumot yuborish
- Tarixiy ma'lumotlarni saqlash

### 🎛️ Foydalanuvchi Interfeysi
- PyQt6 asosida zamonaviy interfeys
- Intuitiv boshqaruv paneli
- Real vaqtda natijalarni ko'rish
- Sozlamalarni oson o'zgartirish

## Texnik Talablar

### Dasturiy Ta'minot
- Python 3.8+
- PyQt6
- OpenCV
- Ultralytics YOLO
- NumPy
- Requests
- SQLite3
- PyAV

### Apparat Ta'minoti
- NVIDIA GPU (tavsiya etiladi)
- Kamida 8GB RAM
- 2GB bo'sh disk maydoni
- IP kamera yoki RTSP manbai

## O'rnatish

### 1. Repozitoriyani Klonlash
```bash
git clone https://github.com/username/Vagon-vision.git
cd Vagon-vision
```

### 2. Virtual Muhit Yaratish
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# yoki
venv\Scripts\activate  # Windows
```

### 3. Bog'liqliklarni O'rnatish
```bash
pip install -r requirements.txt
```

### 4. Modellarni Yuklab Olish
Quyidagi modellarni `models/` papkasiga joylashtiring:
- `wagon_id_v8.pt` - Vagonlarni aniqlash modeli
- `wagon_id_number_v5.pt` - Raqamlarni tanish modeli

## Ishga Tushirish

### Asosiy Dasturni Ishga Tushirish
```bash
python App2.py
```

### Sozlamalar
1. **Kamera Qo'shish**: Yangi RTSP kamera qo'shish
2. **Aniqlash Sozlamalari**: Confidence threshold va boshqa parametrlarni sozlash
3. **Server Sozlamalari**: API endpoint va autentifikatsiya ma'lumotlari

## Foydalanish

### 1. Kamera Qo'shish
- "Kamerani qo'shish" tugmasini bosing
- RTSP URL manzilini kiriting
- Kamera nomini belgilang
- Sozlamalarni saqlang

### 2. Kuzatuvni Boshlash
- Kamerani tanlang
- "Boshlash" tugmasini bosing
- Real vaqtda natijalarni kuzating

### 3. Natijalarni Ko'rish
- Aniqlangan vagonlar ro'yxati
- Vagon raqamlari va turlari
- Yuborilgan ma'lumotlar holati

## Fayl Tuzilishi

```
Vagon-vision/
├── App2.py              # Asosiy dastur fayli
├── utlis.py             # Yordamchi funksiyalar
├── db.py                # Ma'lumotlar bazasi bilan ishlash
├── styles.py            # UI stillari
├── bin_files.py         # Shifrlash funksiyalari
├── models/              # AI modellari
│   ├── wagon_id_v8.pt
│   └── wagon_id_number_v5.pt
├── settings/            # Sozlamalar fayllari
├── img/                 # Rasmlar va ikonkalar
├── success/             # Muvaffaqiyatli aniqlangan rasmlar
└── README.md
```

## Konfiguratsiya

### Ma'lumotlar Bazasi Sozlamalari
```python
# db.py faylida
table_name = "camera"
db_name = "settings/database"
```

### API Sozlamalari
```python
# utlis.py faylida
upload_url = "https://api-vision.das-uty.uz/api/v1/wagon-session"
get_token_url = "https://api-vision.das-uty.uz/api/v1/auth/login"
```

### Model Sozlamalari
```python
# Aniqlash confidence
default_det_conf = 0.60
default_rec_conf = 0.75
```

## Xatoliklarni Bartaraf Etish

### Keng Tarqalgan Muammolar

1. **Kamera Ulanmayapti**
   - RTSP URL to'g'riligini tekshiring
   - Tarmoq ulanishini tekshiring
   - Kamera autentifikatsiya ma'lumotlarini tekshiring

2. **Model Yuklanmayapti**
   - Model fayllari mavjudligini tekshiring
   - GPU xotirasi yetarliligini tekshiring
   - CUDA o'rnatilganligini tekshiring

3. **Ma'lumot Yuborilmayapti**
   - Internet ulanishini tekshiring
   - API kalitlarini tekshiring
   - Server holati

### Log Fayllari
```bash
# Log fayllarini ko'rish
cat log/logs.bin
```

## Hissa Qo'shish

1. Fork qiling
2. Feature branch yarating (`git checkout -b feature/AmazingFeature`)
3. O'zgarishlarni commit qiling (`git commit -m 'Add some AmazingFeature'`)
4. Branch ga push qiling (`git push origin feature/AmazingFeature`)
5. Pull Request oching

## Litsenziya

Bu loyiha MIT litsenziyasi ostida tarqatiladi. Batafsil ma'lumot uchun `LICENSE` faylini ko'ring.

## Muallif va Yordam

- **Muallif**: [Sizning ismingiz]
- **Email**: [sizning@email.com]
- **Telegram**: [@sizning_username]

## Qo'shimcha Ma'lumotlar

### Qo'llab-quvvatlanadigan Vagon Turlari
- 2xxx - Yopiq vagonlar
- 3xxx - Fitingli platformalar  
- 4xxx - Ochiq platformalar
- 5xxx - Gaz tsisternalari
- 6xxx - Yarim vagonlar
- 7xxx - Tsisternalar
- 8xxx - Refrigeratorlar
- 9xxx - Boshqa fitingli platformalar

### Performance Optimizatsiyasi
- GPU ishlatish tavsiya etiladi
- Half precision (FP16) rejimini yoqish
- Batch size ni GPU xotirasiga qarab sozlash
- Buffer size ni tarmoq tezligiga qarab sozlash

### Xavfsizlik
- API kalitlari shifrlangan holda saqlanadi
- Ma'lumotlar bazasi parollari himoyalangan
- HTTPS orqali server bilan aloqa

---

**Eslatma**: Bu dastur professional foydalanish uchun mo'ljallangan. Ishlatishdan oldin barcha sozlamalarni to'g'ri konfiguratsiya qilganingizga ishonch hosil qiling.