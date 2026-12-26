# Bab 44 — Data dan MLOps: Merawat AI Sepanjang Hidupnya

> **Tingkat:** Lanjut · **Prasyarat:** Bab 6, 42 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak
>
> Bab tingkat lanjut. Jika tujuanmu **memakai** AI (bukan melatih atau mengubah model), bab ini boleh dilewati dulu dan dibaca nanti.

Banyak orang mengira proyek AI selesai ketika model mencapai akurasi tinggi di notebook. Kenyataannya, di dunia kerja, **melatih model hanyalah sebagian kecil pekerjaan**. Sebagian besar waktu justru habis untuk **mengurus data** dan **menjaga model tetap bekerja baik setelah dipakai**. Bab ini membahas keduanya: rekayasa data dan **MLOps** (Machine Learning Operations).

## 44.1 Gambaran besar: siklus hidup sistem AI

![Siklus hidup sistem machine learning: data, training, evaluasi, deployment, pemantauan, lalu kembali lagi](../gambar/30-siklus-mlops.png)

Sistem AI bukan proyek "sekali jadi", melainkan **siklus**:

1. **Kumpulkan & siapkan data**
2. **Latih model**
3. **Evaluasi** (Bab 40)
4. **Deploy** (Bab 42)
5. **Pantau** di dunia nyata
6. Saat kinerja turun atau data berubah → **kembali ke langkah 1**

**Analogi:** model AI seperti tanaman, bukan patung. Patung selesai dipahat lalu dipajang selamanya. Tanaman perlu disiram, dipupuk, dan dipangkas terus-menerus. **MLOps adalah ilmu berkebun untuk model AI.**

Mengapa model bisa "layu"? Karena **dunia berubah**: selera pelanggan bergeser, harga naik, muncul produk baru, pola penipuan berganti. Model yang dilatih dengan data tahun lalu perlahan menjadi usang.

## 44.2 Data: bahan baku utama

### Dari mana data berasal?

| Sumber | Contoh | Hal yang perlu diperhatikan |
|---|---|---|
| Sistem internal | Transaksi, log aplikasi, CRM | Paling relevan; perlu izin dan perlindungan data pribadi |
| Data publik | Kaggle, Hugging Face Datasets, data pemerintah (satu data) | Periksa lisensi dan kualitas |
| Pelabelan manual | Tim atau jasa pelabelan | Mahal; butuh panduan pelabelan yang jelas |
| Data sintetis | Dihasilkan AI generatif (Bab 38.5) | Harus dicampur dengan data nyata dan diperiksa |
| Web scraping | Mengambil data dari situs | Patuhi syarat layanan situs, hak cipta, dan privasi |

### Pelabelan data yang baik

Kualitas label menentukan batas atas kualitas model. Tips:

- Tulis **panduan pelabelan** yang jelas, lengkap dengan contoh kasus sulit ("ulasan sarkas dianggap negatif").
- Minta **lebih dari satu orang** melabeli sebagian data yang sama, lalu ukur tingkat kesepakatan mereka. Jika manusia saja sering tidak sepakat, model pun akan kesulitan.
- Mulailah dengan **sedikit data berkualitas tinggi**, latih model, lalu lihat kesalahan model untuk menentukan data apa yang perlu ditambah (*active learning*).

## 44.3 Membersihkan data: praktik

Data nyata hampir selalu "kotor". Program `kode/mlops_mini.py` membuat data harga rumah yang sengaja dikotori dengan masalah-masalah khas dunia nyata, lalu membersihkannya.

### Masalah-masalah umum

| Masalah | Contoh | Penanganan |
|---|---|---|
| **Nilai kosong** | Luas rumah tidak diisi | Isi dengan median/modus, isi dengan model, atau buang baris jika sedikit |
| **Duplikat** | Baris yang sama tercatat dua kali | `drop_duplicates()` (hati-hati: data duplikat bisa bocor ke data uji!) |
| **Format tidak konsisten** | `"jakarta "`, `"Jakarta"`, `"JAKARTA"` | Rapikan: hapus spasi, samakan huruf besar-kecil |
| **Nilai mustahil** | Harga −1, umur 250 tahun | Buang atau perbaiki berdasarkan aturan bisnis |
| **Outlier / salah input** | Luas 9999 m² (seharusnya 99) | Periksa; jika jelas salah, anggap kosong |
| **Tipe data salah** | Angka tersimpan sebagai teks `"1.500.000"` | Konversi dengan hati-hati (perhatikan titik/koma ala Indonesia) |
| **Kelas tidak seimbang** | 99% transaksi normal, 1% penipuan | Gunakan metrik yang tepat (Bab 6.4), pembobotan kelas, atau oversampling |

### Fungsi pembersihan

```python
def bersihkan(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["kota"] = d["kota"].str.strip().str.title()      # "jakarta " -> "Jakarta"
    d = d.drop_duplicates()
    d = d[(d["harga"] > 0)]                            # buang harga mustahil
    d.loc[d["luas"] > 1000, "luas"] = np.nan           # outlier jelas -> anggap kosong
    return d.reset_index(drop=True)
```

Penjelasan:

- `d.copy()` → jangan mengubah data asli; selalu bekerja pada salinan.
- `.str.strip().str.title()` → hapus spasi di awal/akhir, lalu ubah ke format "Huruf Awal Kapital".
- Luas > 1000 m² dianggap salah input dan **diubah menjadi kosong**, bukan dibuang. Nanti nilai kosong diisi oleh pipeline (lihat 44.5). Dengan begitu baris tersebut tetap bisa dipakai.
- Pembersihan dibungkus dalam **fungsi**, bukan dikerjakan manual di notebook. Alasannya: data baru di masa depan harus dibersihkan **dengan cara yang persis sama**.

Hasil nyata:

```
Data mentah: 615 baris | kosong: 25 sel | dobel: 15 baris
Data bersih: 597 baris | kota unik: ['Bandung', 'Jakarta', 'Medan', 'Surabaya']
```

## 44.4 Validasi data: "satpam" sebelum training

Pembersihan memperbaiki masalah yang **sudah kita ketahui**. Validasi data memeriksa **aturan yang harus selalu benar**, agar masalah baru langsung ketahuan, misalnya ketika sistem sumber tiba-tiba mengubah format datanya.

```python
ATURAN = {
    "kolom lengkap":      lambda d: set(["kota", "luas", "kamar", "harga"]) <= set(d.columns),
    "kota dikenal":       lambda d: d["kota"].isin(["Jakarta", "Bandung", "Surabaya", "Medan"]).all(),
    "harga positif":      lambda d: (d["harga"] > 0).all(),
    "luas wajar (≤1000)": lambda d: (d["luas"].dropna() <= 1000).all(),
    "kosong < 10%":       lambda d: d.isna().mean().max() < 0.10,
    "tidak ada duplikat": lambda d: not d.duplicated().any(),
}
def validasi(d):
    return [nama for nama, cek in ATURAN.items() if not cek(d)]
```

Hasil nyata:

```
Validasi data mentah gagal di: ['kota dikenal', 'harga positif', 'luas wajar (≤1000)', 'tidak ada duplikat']
Validasi data bersih gagal di: tidak ada (lolos)
```

Dalam sistem sungguhan, jika validasi gagal, proses training atau prediksi **dihentikan** dan tim diberi peringatan, daripada diam-diam menghasilkan model yang buruk. Pustaka seperti **Pandera** dan **Great Expectations** menyediakan cara yang lebih lengkap untuk menulis aturan seperti ini.

## 44.5 Pipeline: menyatukan preprocessing dan model

Salah satu penyebab bug paling umum di proyek ML: **preprocessing saat training berbeda dengan saat prediksi**. Misalnya saat training, nilai kosong diisi median dari data latih, tetapi di server produksi lupa diisi. Solusinya: satukan preprocessing dan model dalam satu **pipeline**.

```python
pra = ColumnTransformer([
    ("angka", Pipeline([("isi", SimpleImputer(strategy="median")),
                        ("skala", StandardScaler())]), ["luas", "kamar"]),
    ("kategori", OneHotEncoder(handle_unknown="ignore"), ["kota"]),
])
pipeline = Pipeline([("pra", pra), ("model", GradientBoostingRegressor(random_state=0))])
pipeline.fit(X_latih, y_latih)
```

Penjelasan:

- `ColumnTransformer` memproses kolom yang berbeda dengan cara berbeda: kolom angka diisi median lalu distandarisasi; kolom kota diubah menjadi one-hot.
- `handle_unknown="ignore"` → jika kelak muncul kota baru (misalnya "Makassar"), pipeline tidak error.
- Median untuk mengisi nilai kosong **dihitung dari data latih saja**, lalu disimpan di dalam pipeline. Ini mencegah kebocoran data (Bab 6.2).
- Saat disimpan, **seluruh pipeline** ikut tersimpan. Di produksi, kamu cukup memanggil `pipeline.predict(data_mentah)`.

## 44.6 Versi: data, kode, dan model

Bayangkan bulan depan model barumu tiba-tiba lebih buruk. Untuk mencari penyebabnya, kamu harus bisa menjawab: **model ini dilatih dengan data apa, kode versi berapa, dan pengaturan apa?**

| Yang perlu dicatat versinya | Alat yang umum dipakai |
|---|---|
| **Kode** | Git |
| **Data** | DVC, lakeFS, atau minimal sidik jari (hash) data |
| **Eksperimen** (hyperparameter, metrik) | MLflow, Weights & Biases (Bab 27.8) |
| **Model** | *Model registry* (MLflow, Hugging Face Hub, atau folder berversi yang rapi) |
| **Lingkungan** | `requirements.txt` dengan versi pasti, Docker (Bab 42.6) |

Program contoh menyimpan model bersama **"kartu identitas"**-nya:

```python
sidik_jari = hashlib.sha256(pd.util.hash_pandas_object(bersih, index=False).values.tobytes()).hexdigest()[:12]
joblib.dump(pipeline, f"registri_model/{versi}.joblib")
kartu = {"versi": versi, "dibuat": ..., "algoritma": "GradientBoostingRegressor",
         "sidik_jari_data": sidik_jari, "jumlah_data_latih": len(X_latih),
         "metrik": {"MAE_juta": round(mae, 1)}, "fitur": list(X.columns),
         "catatan": "Harga dalam juta rupiah. Hanya untuk 4 kota."}
json.dump(kartu, open(f"registri_model/{versi}.json", "w"), indent=2)
```

**Sidik jari data** (hash) adalah kode unik dari isi data. Jika satu angka saja di data berubah, sidik jarinya berubah total. Dengan mencatatnya, kamu selalu tahu data mana yang dipakai untuk melatih setiap model.

Hasil nyata:

```
MAE uji: 159 juta rupiah
Kartu model: {"versi": "rumah-v1", ..., "sidik_jari_data": "bb533b1cfaf4", "jumlah_data_latih": 477,
              "metrik": {"MAE_juta": 159.0}, ...}
Prediksi rumah Bandung 120 m², 3 kamar: Rp1.464 juta
```

### Contoh dengan MLflow

Untuk tim, gunakan alat khusus agar semua eksperimen tercatat otomatis dan bisa dibandingkan lewat tampilan web:

```python
# pip install mlflow      lalu lihat hasilnya dengan:  mlflow ui
import mlflow, mlflow.sklearn
mlflow.set_experiment("harga-rumah")
with mlflow.start_run():
    mlflow.log_params({"model": "GradientBoosting", "data_hash": sidik_jari})
    pipeline.fit(X_latih, y_latih)
    mlflow.log_metric("mae", mean_absolute_error(y_uji, pipeline.predict(X_uji)))
    mlflow.sklearn.log_model(pipeline, name="model")    # di MLflow versi lama: artifact_path="model"
```

## 44.7 Memantau model di dunia nyata

Setelah model dipakai, ada tiga hal yang perlu dipantau:

| Yang dipantau | Pertanyaan | Contoh tanda bahaya |
|---|---|---|
| **Kesehatan sistem** | Apakah layanannya berjalan? | Latensi naik, banyak error, server kehabisan memori |
| **Data masukan** | Apakah data yang masuk masih mirip data latih? | Rata-rata luas rumah tiba-tiba turun drastis, muncul kategori baru |
| **Kualitas prediksi** | Apakah tebakannya masih akurat? | Selisih prediksi dan harga sebenarnya makin besar |

Masalah terbesarnya: **jawaban yang benar sering datang terlambat.** Harga jual rumah baru diketahui berbulan-bulan kemudian. Karena itu, kita memantau **data masukan** sebagai tanda peringatan dini.

### Jenis-jenis pergeseran (drift)

- **Data drift:** distribusi data masukan berubah. Contoh: pasar bergeser ke rumah berukuran kecil.
- **Concept drift:** hubungan antara masukan dan jawaban berubah. Contoh: harga rumah dengan luas yang sama naik karena inflasi atau ada stasiun MRT baru.
- **Perubahan di hulu:** sistem lain mengubah format data. Contoh: satuan luas berubah dari m² menjadi kaki persegi.

### Mengukur drift dengan PSI

**PSI (Population Stability Index)** membandingkan distribusi data baru dengan data acuan (data latih):

1. Bagi data acuan menjadi 10 kelompok sama besar (desil).
2. Hitung berapa persen data baru yang jatuh ke setiap kelompok.
3. Jika persentasenya jauh berbeda dari 10% per kelompok, PSI-nya besar.

```
PSI = Σ (persen_baru − persen_acuan) × ln(persen_baru / persen_acuan)
```

Pedoman umum: **< 0,1 aman**, **0,1–0,25 waspada**, **> 0,25 terjadi pergeseran besar**.

Hasil nyata dari program:

```
PSI luas (bulan ini): 0.053 -> aman
PSI luas (tahun depan): 3.732 -> DRIFT! latih ulang model
```

Pada skenario "tahun depan", luas rumah yang masuk rata-rata hanya 70 m², padahal model dilatih dengan rata-rata sekitar 110 m². PSI langsung menunjukkan bahwa model perlu ditinjau dan kemungkinan dilatih ulang.

### Untuk sistem LLM

Pemantauan sistem LLM (chatbot, RAG, agen) mencakup hal-hal yang sama, ditambah: biaya token, tingkat penolakan, umpan balik pengguna (suka/tidak suka), dan skor evaluasi otomatis pada sampel percakapan (Bab 40.8).

## 44.8 Otomatisasi: CI/CD untuk ML

Di pengembangan perangkat lunak, **CI/CD** berarti setiap perubahan kode otomatis diuji lalu dirilis. Di ML, prinsip yang sama diperluas ke data dan model:

| Tahap | Apa yang diotomatiskan |
|---|---|
| **CI (Continuous Integration)** | Setiap perubahan kode: jalankan unit test, cek format, jalankan validasi data pada sampel |
| **CT (Continuous Training)** | Terjadwal atau saat drift terdeteksi: ambil data terbaru → validasi → latih → evaluasi |
| **CD (Continuous Delivery)** | Jika model baru **lebih baik** dari model lama pada eval set yang sama → rilis bertahap |

Aturan emas saat merilis model baru:

1. **Bandingkan dengan model yang sedang berjalan** pada data uji yang sama, bukan hanya melihat angka model baru.
2. **Rilis bertahap:** mulai dari sebagian kecil pengguna (*canary*), atau jalankan diam-diam berdampingan dengan model lama tanpa memengaruhi pengguna (*shadow deployment*).
3. **Siapkan rollback:** pastikan bisa kembali ke versi lama dalam hitungan menit.

Alat orkestrasi yang populer: **GitHub Actions** atau **GitLab CI** untuk otomatisasi sederhana; **Airflow**, **Prefect**, atau **Dagster** untuk jadwal alur data; **Kubeflow** dan layanan cloud (SageMaker, Vertex AI, Azure ML) untuk skala besar.

## 44.9 Tingkat kematangan MLOps

Tidak semua proyek butuh MLOps yang rumit. Naikkan tingkatnya sesuai kebutuhan:

| Tingkat | Ciri-ciri | Cocok untuk |
|---|---|---|
| **0 — Manual** | Training di notebook, model disalin manual ke server | Eksperimen, prototipe |
| **1 — Terulang** | Kode training dalam skrip, data & model berversi, eksperimen tercatat | Proyek kecil yang sudah dipakai |
| **2 — Otomatis** | Training ulang & evaluasi otomatis, pemantauan drift, rilis bertahap | Sistem penting dengan banyak pengguna |

Untuk sebagian besar proyek pribadi dan usaha kecil, **tingkat 1 sudah sangat baik**: skrip yang rapi, Git, kartu model, eval set, dan pemantauan sederhana.

## 44.10 Daftar periksa Data & MLOps

- [ ] Sumber data jelas, legal, dan izinnya tercatat
- [ ] Ada panduan pelabelan dan pengukuran kesepakatan antar-pelabel
- [ ] Pembersihan data berupa **fungsi/skrip**, bukan langkah manual
- [ ] Validasi data otomatis sebelum training dan sebelum prediksi
- [ ] Preprocessing + model disatukan dalam pipeline
- [ ] Kode di Git, data & model berversi, eksperimen tercatat
- [ ] Setiap model punya kartu identitas (data, metrik, keterbatasan)
- [ ] Pemantauan sistem, data masukan (drift), dan kualitas prediksi
- [ ] Prosedur training ulang, perbandingan dengan model lama, dan rollback

## Latihan Bab 44

1. Jalankan `mlops_mini.py`. Tambahkan masalah baru ke data kotor (misalnya kamar bernilai 0), lalu tambahkan aturan validasi yang menangkapnya.
2. Ganti `GradientBoostingRegressor` dengan `RandomForestRegressor`. Simpan sebagai `rumah-v2` dan bandingkan kartu model keduanya.
3. Hitung PSI untuk kolom `kamar`. Buat skenario data baru yang membuat PSI berada di zona "waspada".
4. Pasang MLflow, catat tiga eksperimen dengan hyperparameter berbeda, lalu bandingkan di `mlflow ui`.
5. Rancang (di atas kertas) alur MLOps untuk chatbot RAG kantormu: apa yang dipantau, kapan dokumen diperbarui, dan bagaimana mengujinya sebelum dirilis.

**Intinya Bab 44:** Model AI perlu dirawat seperti tanaman. Data harus dikumpulkan dengan benar, dibersihkan dengan fungsi yang bisa diulang, dan divalidasi otomatis. Satukan preprocessing dan model dalam pipeline, catat versi data, kode, dan model, lalu pantau drift dan kualitas setelah model dipakai. Otomatiskan secukupnya: rilis bertahap dan selalu siapkan jalan kembali ke versi lama.
