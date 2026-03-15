# 🎬 CineMatch — Film Tavsiya Tizimi

Content-Based Filtering yordamida ishlaydigan ML asosidagi film tavsiya tizimi.

---

## 📁 Fayl tuzilishi

```
film_tavsiya/
├── recommender.py     # Asosiy ML model (TF-IDF + Cosine Similarity)
├── app.py             # Streamlit web interfeysi
├── main.py            # Terminal ishga tushirish + demo
├── requirements.txt   # Kutubxonalar
└── README.md          # Qo'llanma
```

---

## ⚙️ O'rnatish

```bash
# 1. Kutubxonalarni o'rnatish
pip install -r requirements.txt

# 2. Terminal demo
python main.py

# 3. Web interfeys
streamlit run app.py
```

---

## 🧠 Algoritm

### 1. TF-IDF Vektorizatsiya
```
TF(t,d)  = (t so'zi d hujjatda necha marta) / (d dagi jami so'zlar)
IDF(t)   = log(jami hujjatlar / t so'zi bor hujjatlar)
TF-IDF   = TF × IDF
```

### 2. Cosine Similarity
```
similarity(A, B) = (A · B) / (|A| × |B|)

Natija: 0 (hech o'xshash emas) → 1 (bir xil)
```

### 3. Jarayon
```
Dataset → Tozalash → TF-IDF Vektor → Cosine Similarity → Top-N Natija
```

---

## 💻 Kod ishlatish

```python
from recommender import FilmTavsiyaTizimi

tizim = FilmTavsiyaTizimi()
tizim.dataset_yuklash()          # yoki dataset_yuklash("mening_dataset.csv")
tizim.ma_lumot_tozalash()
tizim.model_qurish()

# Bitta film asosida
recs = tizim.tavsiya_qilish("Interstellar", n=5)
print(recs)

# Bir necha film asosida
recs = tizim.bir_necha_film_asosida(["Inception", "The Matrix"], n=5)
print(recs)

# Modelni baholash
metriks = tizim.model_baholash()
print(metriks)
```

---

## 📊 O'z Dataset'ingizni ulash

CSV faylida quyidagi ustunlar bo'lishi kerak:

| Ustun        | Tur    | Misol                              |
|--------------|--------|------------------------------------|
| `id`         | int    | 1                                  |
| `title`      | str    | Interstellar                       |
| `year`       | int    | 2014                               |
| `genre`      | str    | Sci-Fi Drama                       |
| `rating`     | float  | 8.7                                |
| `description`| str    | space time wormhole science father |

```python
tizim.dataset_yuklash("mening_filmlarim.csv")
```

---

## 📈 Natijani tahlil qilish

| Metrika            | Ma'nosi                                      |
|--------------------|----------------------------------------------|
| Coverage %         | Necha foiz film uchun tavsiya bor             |
| Avg Similarity %   | O'rtacha o'xshashlik ko'rsatkichi             |
| Janrlar qamrovi    | Necha xil janr tavsiyada uchraydi             |

---

## 🚀 Kengaytirish imkoniyatlari

- **MovieLens Dataset** — 100,000+ baholash bilan real dataset
- **Collaborative Filtering** — foydalanuvchi tarixi asosida
- **Hybrid Model** — Content + Collaborative birlashtirish
- **Matrix Factorization (SVD)** — latent faktorlar
- **Deep Learning** — embedding asosida tavsiya