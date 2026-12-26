# Bab 6 — Machine Learning Klasik

> **Tingkat:** Pemula · **Prasyarat:** Bab 4–5 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** ya

Sebelum masuk ke neural network, pahami dulu ML klasik karena dua alasan:

1. Konsep-konsepnya (training, overfitting, evaluasi) **sama persis** dengan yang dipakai di deep learning.
2. Untuk data tabel (Excel, database), ML klasik seperti **gradient boosting** sering **lebih bagus** dan jauh lebih murah daripada deep learning.

Kita akan memakai **scikit-learn**, pustaka ML paling populer.

## 6.1 Alur kerja ML (workflow)

1. **Rumuskan masalah** → klasifikasi? regresi? clustering?
2. **Kumpulkan data**
3. **Jelajahi data** → lihat, cek nilai kosong, cek distribusi
4. **Siapkan data** → bersihkan, ubah teks jadi angka, standarisasi
5. **Bagi data** → latih / validasi / uji
6. **Pilih & latih model**
7. **Evaluasi**
8. **Perbaiki** → ganti fitur, ganti model, atur hyperparameter
9. **Pakai (deploy) & pantau**

## 6.2 Membagi data: latih, validasi, uji

**Analogi ujian sekolah:**

- **Data latih (train)** = buku pelajaran & latihan soal. Model belajar dari sini.
- **Data validasi (validation)** = ujian coba (try out). Dipakai untuk menentukan strategi belajar terbaik, yaitu memilih model dan hyperparameter.
- **Data uji (test)** = ujian nasional. **Hanya dibuka sekali di akhir.** Jika soal ujian nasional sudah diintip untuk belajar, nilainya tidak lagi mencerminkan kemampuan sebenarnya.

Pembagian umum: 70% / 15% / 15% atau 80% / 10% / 10%.

```python
from sklearn.model_selection import train_test_split
X_sisa, X_uji, y_sisa, y_uji = train_test_split(X, y, test_size=0.15, random_state=42)
X_latih, X_val, y_latih, y_val = train_test_split(X_sisa, y_sisa, test_size=0.15, random_state=42)
```

> **Kesalahan klasik — data leakage (kebocoran data):** informasi dari data uji "bocor" ke proses training. Contoh: melakukan standarisasi memakai rata-rata **seluruh** data sebelum dibagi. Seharusnya rata-rata dihitung dari data latih saja, lalu diterapkan ke data uji.

## 6.3 Model-model penting dan cara kerjanya

### Regresi Linear — menarik garis lurus terbaik
Dipakai untuk menebak angka. Modelnya: `harga = w₁·luas + w₂·kamar + b`. Training berarti mencari nilai `w` dan `b` yang membuat garis sedekat mungkin dengan semua titik data.

```python
from sklearn.linear_model import LinearRegression
model = LinearRegression().fit(X_latih, y_latih)
print(model.coef_, model.intercept_)   # bobot w dan bias b yang ditemukan
```


#### Menghitung regresi linear dengan tangan

Data kecil: luas (ratusan m²) = 1, 2, 3 dan harga (miliar) = 2, 4, 5. Kita cari garis `harga = w × luas + b` yang paling pas.

1. Rata-rata luas = 2; rata-rata harga = 11/3 ≈ 3,667.
2. **Kemiringan** `w` = Σ[(x − x̄)(y − ȳ)] ÷ Σ(x − x̄)²
   - Pembilang: (−1)(−1,667) + (0)(0,333) + (1)(1,333) = 3,0
   - Penyebut: 1 + 0 + 1 = 2
   - `w` = 3,0 ÷ 2 = **1,5**
3. **Titik potong** `b` = ȳ − w × x̄ = 3,667 − 1,5 × 2 = **0,667**

Hasilnya: `harga ≈ 1,5 × luas + 0,667`. Setiap tambahan 100 m², harga naik sekitar 1,5 miliar. Tebakan untuk ketiga data: 2,17; 3,67; 5,17, cukup dekat dengan 2, 4, 5. Rumus ini disebut **least squares** (kuadrat terkecil): garis yang membuat **jumlah kuadrat kesalahan** sekecil mungkin. `LinearRegression` di scikit-learn menghitung hal yang sama untuk banyak fitur sekaligus.

### Regresi Logistik — klasifikasi ya/tidak
Meski namanya "regresi", model ini dipakai untuk **klasifikasi**. Hasil garis linear dimasukkan ke fungsi **sigmoid** yang mengubah angka apa pun menjadi probabilitas 0–1.

```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000).fit(X_latih, y_latih)
print(model.predict_proba(X_uji[:3]))   # probabilitas tiap kelas
```

### K-Nearest Neighbors (KNN) — "kamu mirip siapa?"
Untuk menebak data baru, lihat **K tetangga terdekat** di data latih, lalu ikuti jawaban mayoritas.
**Analogi:** ingin tahu sebuah rumah mahal atau tidak? Lihat 5 rumah terdekat.

### Decision Tree — serangkaian pertanyaan ya/tidak

![Contoh pohon keputusan sederhana](../gambar/04-pohon-keputusan.png)

Mudah dijelaskan kepada manusia, tetapi mudah mengalami overfitting jika pohonnya terlalu dalam.


#### Bagaimana pohon memilih pertanyaan? (Gini)

Pohon keputusan memilih pertanyaan yang **paling memisahkan** kelas-kelas. Ukurannya sering memakai **Gini impurity**: `Gini = 1 − Σ(proporsi tiap kelas)²`. Nilai 0 berarti kelompok "murni" (semua satu kelas).

Misalkan ada 10 hewan: 6 kucing, 4 anjing. Gini awal = 1 − (0,6² + 0,4²) = 1 − 0,52 = **0,48**.

Bandingkan dua kemungkinan pertanyaan:

- **Pertanyaan A** membagi menjadi (5 kucing, 0 anjing) dan (1 kucing, 4 anjing).
  Gini kiri = 0; Gini kanan = 1 − (0,2² + 0,8²) = 0,32. Rata-rata berbobot = 0,5×0 + 0,5×0,32 = **0,16**.
- **Pertanyaan B** membagi menjadi (3 kucing, 2 anjing) dan (3 kucing, 2 anjing).
  Gini masing-masing = 0,48. Rata-rata = **0,48**, tidak ada perbaikan sama sekali.

Pohon memilih **pertanyaan A** karena menurunkan Gini paling banyak. Proses ini diulang di setiap cabang sampai kelompoknya cukup murni atau mencapai kedalaman maksimum.

### Random Forest — keputusan bersama banyak pohon
Buat **ratusan pohon keputusan**, masing-masing dilatih pada sebagian data dan sebagian fitur secara acak. Hasil akhirnya ditentukan lewat voting. Hasilnya jauh lebih stabil daripada satu pohon.

### Gradient Boosting (XGBoost, LightGBM, CatBoost) — andalan untuk data tabel
Pohon dibangun **berurutan**; setiap pohon baru berfokus **memperbaiki kesalahan** pohon-pohon sebelumnya.
**Analogi:** seorang murid yang setiap selesai ujian khusus mempelajari soal-soal yang tadi ia jawab salah.
Untuk data tabel, model ini sering menjadi pilihan terbaik.

### Support Vector Machine (SVM)
Mencari garis pemisah dengan **jarak (celah) paling lebar** antara dua kelompok data.

### K-Means — clustering (unsupervised)
1. Taruh K titik pusat secara acak.
2. Setiap data dimasukkan ke kelompok dengan pusat terdekat.
3. Pindahkan pusat ke tengah-tengah anggotanya.
4. Ulangi sampai stabil.

```python
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
print(kmeans.labels_)    # kelompok tiap data
```

### PCA — meringkas banyak fitur menjadi sedikit
**Principal Component Analysis** memadatkan, misalnya, 100 fitur menjadi 2 fitur yang paling banyak menyimpan informasi. Berguna untuk visualisasi dan mempercepat model.

## 6.4 Evaluasi: bagaimana mengetahui model sudah bagus?

### Untuk klasifikasi

**Confusion matrix:**
| | **Prediksi: Positif** | **Prediksi: Negatif** |
|---|---|---|
| **Asli: Positif** | TP (benar) | FN (terlewat) |
| **Asli: Negatif** | FP (alarm palsu) | TN (benar) |

| Metrik | Rumus | Pertanyaan yang dijawab |
|---|---|---|
| **Accuracy** | (TP+TN)/semua | Berapa persen tebakan yang benar? |
| **Precision** | TP/(TP+FP) | Dari yang ditebak positif, berapa yang benar-benar positif? |
| **Recall** | TP/(TP+FN) | Dari semua yang benar-benar positif, berapa yang tertangkap? |
| **F1-score** | rata-rata harmonik precision & recall | Keseimbangan keduanya |

**Kenapa accuracy saja tidak cukup?** Bayangkan mendeteksi penyakit langka yang hanya dialami 1% orang. Model asal-asalan yang **selalu** menjawab "sehat" akan punya akurasi 99%! Padahal recall-nya 0%, karena semua orang yang sakit terlewat. Untuk data **tidak seimbang**, perhatikan precision, recall, dan F1.

- Deteksi kanker: utamakan **recall** (jangan sampai ada yang terlewat).
- Filter spam: utamakan **precision** (jangan sampai email penting masuk spam).

### Untuk regresi
- **MAE** (Mean Absolute Error): rata-rata selisih mutlak antara tebakan dan jawaban sebenarnya, artinya "rata-rata tebakan meleset sekian".
- **RMSE**: mirip dengan MAE, tetapi kesalahan besar diberi bobot hukuman lebih berat.
- **R²**: seberapa besar variasi data yang bisa dijelaskan model (1 = sempurna).

## 6.5 Overfitting vs Underfitting

![Model yang sama pada data yang sama: terlalu sederhana, pas, dan terlalu menghafal](../gambar/04-under-overfitting.png)

| | Underfitting | Pas | Overfitting |
|---|---|---|---|
| Loss latih | tinggi | rendah | **sangat** rendah |
| Loss uji | tinggi | rendah | tinggi |

**Mengatasi overfitting:**

- Tambah jumlah data.
- Sederhanakan model (pohon lebih dangkal, lebih sedikit fitur).
- **Regularisasi**: memberi "denda" pada bobot yang terlalu besar (L1/Lasso, L2/Ridge).
- Cross-validation untuk evaluasi yang lebih andal.

**Mengatasi underfitting:**

- Gunakan model yang lebih kompleks.
- Buat fitur yang lebih baik (feature engineering).
- Latih lebih lama.

### Cross-validation
Bagi data latih menjadi K bagian (misalnya 5). Latih model 5 kali; setiap kali, satu bagian dipakai untuk validasi dan sisanya untuk latihan. Lalu ambil rata-rata skornya. Hasilnya lebih bisa dipercaya dibanding hanya satu kali pembagian.

```python
from sklearn.model_selection import cross_val_score
skor = cross_val_score(model, X, y, cv=5)
print(skor.mean(), skor.std())
```

## 6.6 Hyperparameter vs Parameter

- **Parameter**: nilai yang dipelajari sendiri oleh model dari data (bobot, bias).
- **Hyperparameter**: pengaturan yang **kita** tentukan sebelum training (kedalaman pohon, jumlah pohon, learning rate, K pada KNN).

Mencari hyperparameter terbaik:
```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid={"n_estimators": [100, 300], "max_depth": [None, 5, 10]},
    cv=5, scoring="f1_macro",
)
grid.fit(X_latih, y_latih)
print(grid.best_params_, grid.best_score_)
```

## 6.7 Proyek lengkap: prediksi kanker payudara

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Data
data = load_breast_cancer()
X, y = data.data, data.target
print("Jumlah data:", X.shape, "| Fitur:", data.feature_names[:3], "...")

# 2. Bagi data (stratify = jaga proporsi kelas tetap sama)
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Bandingkan beberapa model
# Pipeline: standarisasi + model jadi satu, sehingga aman dari data leakage
kandidat = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
for nama, model in kandidat.items():
    model.fit(X_latih, y_latih)
    print(f"{nama:20s} akurasi uji: {model.score(X_uji, y_uji):.3f}")

# 4. Laporan detail untuk model terbaik
terbaik = kandidat["Logistic Regression"]
pred = terbaik.predict(X_uji)
print(confusion_matrix(y_uji, pred))
print(classification_report(y_uji, pred, target_names=data.target_names))

# 5. Simpan model untuk dipakai nanti
import joblib
joblib.dump(terbaik, "model_kanker.joblib")
# model_dimuat = joblib.load("model_kanker.joblib")
```

## 6.8 Feature engineering: cara membuat fitur yang baik

Kualitas model sangat bergantung pada fitur yang diberikan. Contoh:

- Dari tanggal → hari dalam minggu, bulan, apakah hari libur.
- Dari luas & harga → harga per meter.
- Dari teks → jumlah kata, jumlah tanda seru.
- Kategori teks → **one-hot encoding** (`pd.get_dummies`) atau **label encoding**.

Di deep learning, sebagian besar feature engineering **dilakukan otomatis** oleh model. Inilah salah satu keunggulan besar deep learning.


## 6.9 Memilih model: panduan praktis

| Situasi | Coba dulu | Alasan |
|---|---|---|
| Data tabel, ingin hasil cepat dan kuat | **Gradient boosting** (LightGBM, XGBoost, CatBoost) | Hampir selalu termasuk yang terbaik untuk data tabel |
| Perlu mudah dijelaskan ke atasan/regulator | **Regresi linear/logistik**, pohon keputusan dangkal | Setiap bobot atau aturan bisa dibaca manusia |
| Data sangat sedikit (puluhan–ratusan baris) | Model sederhana + cross-validation | Model rumit mudah overfitting |
| Data sangat banyak (jutaan baris) | Gradient boosting, atau neural network | Mampu memanfaatkan data besar |
| Data gambar, suara, atau teks mentah | **Deep learning** (Bab 7–12) | Fitur dipelajari otomatis |
| Tidak ada label | Clustering (K-Means), deteksi anomali | Unsupervised learning |

**Selalu mulai dari baseline yang sangat sederhana** (misalnya selalu menebak rata-rata, atau regresi logistik). Jika model canggih hanya sedikit lebih baik dari baseline, mungkin masalahnya ada di data, bukan di model.

## 6.10 Kesalahan umum dalam proyek ML klasik

| Kesalahan | Akibat | Cara menghindari |
|---|---|---|
| Standarisasi/isi nilai kosong **sebelum** membagi data | Data leakage, akurasi uji terlalu optimis | Gunakan `Pipeline` (lihat 6.7 dan Bab 44.5) |
| Memakai fitur yang "bocor" dari masa depan | Model hebat di uji, gagal di dunia nyata | Contoh: memprediksi gagal bayar dengan kolom "tanggal penagihan oleh penagih utang". Tanyakan: apakah fitur ini tersedia **saat prediksi dibuat**? |
| Data berurutan waktu dibagi acak | Model "melihat masa depan" saat latihan | Untuk data waktu, latih dengan data lama, uji dengan data yang lebih baru |
| Hanya melihat accuracy pada data tidak seimbang | Model terlihat bagus padahal tidak berguna | Gunakan precision, recall, F1, confusion matrix |
| Mencoba ratusan pengaturan lalu melaporkan skor uji terbaik | Skor uji tidak lagi jujur | Pilih pengaturan dengan validation/cross-validation; buka data uji sekali saja |
| Lupa menyimpan pipeline preprocessing bersama model | Prediksi di produksi kacau | Simpan seluruh pipeline dengan `joblib` |

## Latihan Bab 6

1. Jalankan proyek 6.7. Model mana yang terbaik? Coba tambahkan `KNeighborsClassifier` dan `SVC`.
2. Hitung manual: dari 100 email spam, model menandai 80 sebagai spam, dan dari 900 email normal, model salah menandai 20 sebagai spam. Hitung precision, recall, dan accuracy.
3. Latih `DecisionTreeClassifier(max_depth=None)` dan `max_depth=3`. Bandingkan akurasi latih vs uji. Mana yang overfitting?
4. Hitung dengan tangan regresi linear untuk data x = 1, 2, 3, 4 dan y = 3, 5, 7, 9. Apa yang istimewa dari hasilnya?
5. Hitung Gini untuk kelompok berisi 8 data: 4 kelas A, 4 kelas B. Lalu untuk pemisahan (4 A, 1 B) dan (0 A, 3 B).

**Intinya Bab 6:** Bagi data dengan benar, jangan mengintip data uji, pilih metrik yang sesuai dengan masalah, dan waspadai overfitting. Untuk data tabel, gradient boosting adalah pilihan andalan.
