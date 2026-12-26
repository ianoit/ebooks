# Bab 4 — Python untuk AI

> **Tingkat:** Pemula · **Prasyarat:** Bab 3 · **Perkiraan waktu belajar:** ±3,5 jam · **Jalur Pemula:** ya

Python adalah bahasa utama di dunia AI. Alasannya bukan karena Python paling cepat, melainkan karena **mudah dibaca** dan memiliki **banyak sekali pustaka** pendukung. Pekerjaan beratnya (seperti perkalian matriks) sebenarnya dikerjakan oleh kode C/C++/CUDA di balik layar.

Pastikan Python dan paket dasarnya sudah terpasang (Bab 2). Bab ini berfokus pada bagian Python yang **paling sering dipakai di AI**: NumPy, pandas, dan matplotlib.

- **Belum pernah memrogram?** Baca Bab 3 dulu. Subbab 4.1 dan 4.2 di bawah ini hanyalah ringkasan untuk mengingat kembali.
- **Sudah mahir Python?** Langsung saja ke subbab 4.4.

## 4.1 Ringkasan dasar Python (sudah dibahas di Bab 3)

```python
# Variabel & tipe data
nama = "Budi"          # string
umur = 25              # integer
tinggi = 170.5         # float
aktif = True           # boolean

# List (daftar, bisa diubah)
buah = ["apel", "jeruk", "mangga"]
buah.append("pisang")
print(buah[0])        # apel  (indeks mulai dari 0)
print(buah[-1])       # pisang (indeks negatif = dari belakang)
print(buah[1:3])      # ['jeruk', 'mangga']  (slicing)

# Dictionary (pasangan kunci-nilai) — sangat sering dipakai untuk config & data
model_config = {"nama": "gpt-mini", "lapisan": 6, "dropout": 0.1}
print(model_config["lapisan"])

# Perulangan & kondisi
for i in range(3):
    if i % 2 == 0:
        print(i, "genap")
    else:
        print(i, "ganjil")

# List comprehension — cara ringkas membuat list
kuadrat = [x**2 for x in range(5)]       # [0, 1, 4, 9, 16]

# Fungsi
def hitung_akurasi(benar, total):
    return benar / total

# Class — PyTorch memakai class untuk mendefinisikan model
class Hewan:
    def __init__(self, nama):
        self.nama = nama
    def bersuara(self):
        return f"{self.nama} bersuara!"

kucing = Hewan("Kucing")
print(kucing.bersuara())
```

## 4.2 Konsep Python yang sering muncul di kode AI

```python
# Unpacking
X_latih, X_uji = [1, 2], [3, 4]

# *args dan **kwargs — fungsi yang menerima argumen fleksibel
def latih(**kwargs):
    print(kwargs)       # {'epoch': 3, 'lr': 0.001}
latih(epoch=3, lr=0.001)

# Meneruskan dictionary sebagai argumen (sangat umum di Hugging Face)
config = {"epoch": 3, "lr": 0.001}
latih(**config)

# with — mengelola sumber daya (file, mode tanpa gradien di PyTorch)
with open("catatan.txt", "w") as f:
    f.write("halo")

# Type hints — membantu membaca kode
def prediksi(teks: str) -> float:
    return 0.5

# f-string untuk format angka
loss = 0.123456
print(f"loss = {loss:.3f}")    # loss = 0.123
```

## 4.3 Lingkungan kerja: Jupyter Notebook

Praktisi AI banyak memakai **Jupyter Notebook** (atau Google Colab, yang berbasis Jupyter). Kode ditulis per **sel**, dan setiap sel bisa dijalankan secara terpisah sehingga hasilnya langsung terlihat. Cara ini sangat cocok untuk bereksperimen.

```bash
pip install jupyter
jupyter notebook
```

Tips: di notebook, tambahkan tanda `!` di depan perintah untuk menjalankan perintah terminal, misalnya `!pip install transformers`.

## 4.4 NumPy: kalkulator canggih untuk array

NumPy menjadi dasar bagi hampir semua pustaka AI.

```python
import numpy as np

# Membuat array
a = np.array([1, 2, 3])
b = np.zeros((2, 3))          # matriks 2x3 berisi 0
c = np.ones((3,))             # vektor isi 1
d = np.random.randn(2, 3)     # angka acak distribusi normal
e = np.arange(0, 10, 2)       # [0 2 4 6 8]

# Bentuk (shape) — INI YANG PALING SERING BIKIN ERROR, biasakan selalu cek!
print(d.shape)                # (2, 3)

# Operasi elemen-per-elemen (tanpa perulangan!)
print(a * 2)                  # [2 4 6]
print(a + a)                  # [2 4 6]
print(np.exp(a))

# Perkalian matriks
W = np.random.randn(3, 4)
x = np.random.randn(2, 3)
y = x @ W
print(y.shape)                # (2, 4)

# Mengubah bentuk
f = np.arange(12)
print(f.reshape(3, 4))
print(f.reshape(3, -1).shape) # -1 = "hitung sendiri" → (3, 4)

# Agregasi
m = np.array([[1, 2], [3, 4]])
print(m.sum())                # 10
print(m.sum(axis=0))          # [4 6]  → jumlahkan ke bawah (per kolom)
print(m.sum(axis=1))          # [3 7]  → jumlahkan ke samping (per baris)
print(m.mean(), m.max(), m.argmax())

# Indexing dengan kondisi (boolean mask)
nilai = np.array([55, 80, 90, 40])
print(nilai[nilai > 60])      # [80 90]
```

### Broadcasting: fitur praktis NumPy
NumPy otomatis menyesuaikan ukuran array yang lebih kecil agar bisa dioperasikan dengan array yang lebih besar.

```python
data = np.array([[1, 2, 3],
                 [4, 5, 6]])        # shape (2, 3)
bias = np.array([10, 20, 30])       # shape (3,)
print(data + bias)                  # bias ditambahkan ke setiap baris
# [[11 22 33]
#  [14 25 36]]
```

Dengan cara inilah **bias** ditambahkan di neural network.


### Memahami `axis` dengan benar

`axis` sering membingungkan. Cara mudah mengingatnya: **`axis` adalah dimensi yang "hilang" (diringkas)** setelah operasi.

```python
nilai = np.array([[80, 90, 70],     # siswa A: matematika, IPA, bahasa
                  [60, 75, 85]])    # siswa B
print(nilai.shape)                  # (2, 3): 2 siswa, 3 mata pelajaran
print(nilai.mean(axis=0))           # [70.  82.5 77.5] → rata-rata per MATA PELAJARAN (dimensi siswa hilang)
print(nilai.mean(axis=1))           # [80.  73.3]      → rata-rata per SISWA (dimensi pelajaran hilang)
```

Di deep learning, data biasanya berbentuk `(batch, ...)`. Misalnya `logits.argmax(dim=1)` pada tensor berukuran `(32, 10)` berarti "untuk setiap data dari 32 data, cari kelas mana (dari 10) yang skornya tertinggi".

### Aturan broadcasting secara lengkap

> **Boleh dilewati saat pertama membaca.** Contoh broadcasting di atas sudah cukup untuk mulai. Kembali ke sini saat kamu bertemu error tentang ukuran (shape) array.

NumPy membandingkan ukuran dua array **dari belakang**. Dua dimensi dianggap cocok jika **sama**, atau salah satunya **1**.

| A | B | Hasil | Keterangan |
|---|---|---|---|
| (2, 3) | (3,) | (2, 3) | B dianggap (1, 3), lalu disalin ke 2 baris |
| (2, 3) | (2, 1) | (2, 3) | B disalin ke 3 kolom |
| (4, 1) | (1, 5) | (4, 5) | Keduanya direntangkan |
| (2, 3) | (2,) | **Error** | Dari belakang: 3 vs 2 tidak cocok |

Kasus terakhir adalah error yang sangat umum. Solusinya: ubah B menjadi `(2, 1)` dengan `B.reshape(2, 1)` atau `B[:, None]`.

### Mengapa harus memakai operasi array (vektorisasi)?
```python
import time
x = np.random.rand(1_000_000)

t = time.time(); s = sum(v*v for v in x); print("loop  :", time.time()-t)
t = time.time(); s = np.dot(x, x);       print("numpy :", time.time()-t)
```
Versi NumPy bisa ratusan kali lebih cepat. **Aturan penting:** hindari perulangan `for` Python untuk operasi angka; gunakan operasi array.

## 4.5 Pandas: Excel di dalam Python

Pandas dipakai untuk membaca, membersihkan, dan menjelajahi data tabel.

```python
import pandas as pd

df = pd.DataFrame({
    "luas":  [120, 80, 200, 150, None],
    "kamar": [3, 2, 5, 4, 3],
    "kota":  ["Jakarta", "Bandung", "Jakarta", "Surabaya", "Bandung"],
    "harga": [1500, 700, 3000, 1800, 900],
})
# Dari file: df = pd.read_csv("rumah.csv")

print(df.head())              # 5 baris pertama
print(df.info())              # tipe kolom & nilai kosong
print(df.describe())          # statistik ringkas

# Memilih data
print(df["harga"])                          # satu kolom
print(df[df["kota"] == "Jakarta"])          # filter baris
print(df.groupby("kota")["harga"].mean())   # rata-rata per kota

# Membersihkan data
df["luas"] = df["luas"].fillna(df["luas"].median())  # isi nilai kosong
df = pd.get_dummies(df, columns=["kota"])            # ubah teks jadi kolom 0/1 (one-hot)

# Ke NumPy untuk dimasukkan ke model
X = df.drop(columns="harga").values.astype(float)
y = df["harga"].values
```


### Operasi pandas yang paling sering dipakai

```python
# Menggabungkan dua tabel (seperti VLOOKUP di Excel / JOIN di SQL)
pelanggan = pd.DataFrame({"id": [1, 2, 3], "nama": ["Rina", "Budi", "Sari"]})
pesanan = pd.DataFrame({"id_pelanggan": [1, 1, 3], "total": [50, 75, 20]})
gabung = pesanan.merge(pelanggan, left_on="id_pelanggan", right_on="id", how="left")

# Ringkasan per kelompok dengan beberapa statistik sekaligus
ringkas = gabung.groupby("nama")["total"].agg(["count", "sum", "mean"])

# Membuat kolom baru dari kolom lain
gabung["kategori"] = gabung["total"].apply(lambda t: "besar" if t >= 50 else "kecil")

# Mengurutkan dan mengambil 10 teratas
top = gabung.sort_values("total", ascending=False).head(10)

# Data waktu
df_waktu = pd.DataFrame({"tanggal": pd.to_datetime(["2026-01-05", "2026-02-10"]), "nilai": [3, 5]})
df_waktu["bulan"] = df_waktu["tanggal"].dt.month

# Menyimpan hasil
gabung.to_csv("hasil.csv", index=False)
```

**Tips penting:** hindari memproses DataFrame baris demi baris dengan `for` (sangat lambat). Gunakan operasi kolom, `groupby`, atau `apply` sebagai pilihan terakhir.

## 4.6 Matplotlib: melihat data

"Selalu lihat datamu" adalah nasihat paling penting dalam AI.

```python
import matplotlib.pyplot as plt

# Grafik garis — misalnya kurva loss saat training
loss_per_epoch = [2.3, 1.5, 1.0, 0.7, 0.55, 0.5]
plt.plot(loss_per_epoch, marker="o")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Kurva Training")
plt.show()

# Scatter plot — hubungan dua variabel
plt.scatter([120, 80, 200, 150], [1500, 700, 3000, 1800])
plt.xlabel("Luas"); plt.ylabel("Harga")
plt.show()
```

## 4.7 Peta pustaka AI di Python

| Pustaka | Kegunaan |
|---|---|
| `numpy` | Operasi array & matematika |
| `pandas` | Data tabel |
| `matplotlib`, `seaborn` | Visualisasi |
| `scikit-learn` | Machine learning klasik (Bab 6) |
| `torch` (PyTorch) | Deep learning (Bab 7–8) — standar riset & industri |
| `tensorflow` / `keras` | Deep learning alternatif |
| `jax` | Deep learning berkinerja tinggi (dipakai Google) |
| `transformers` | Ribuan model siap pakai dari Hugging Face (Bab 17) |
| `datasets` | Memuat dataset dengan mudah |
| `peft`, `trl` | Fine-tuning efisien & RLHF/DPO (Bab 28) |
| `sentence-transformers` | Embedding teks (Bab 19) |
| `chromadb`, `faiss`, `qdrant-client` | Vector database (Bab 19) |
| `langchain`, `llama-index` | Kerangka kerja RAG & agen (Bab 20–21) |
| `fastapi`, `gradio`, `streamlit` | Membuat API dan antarmuka (Bab 42) |


## 4.8 Kesalahan umum Python di proyek AI dan cara membacanya

| Pesan error | Arti | Penyebab umum & solusi |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` | Pustaka belum terpasang | Jalankan `pip install torch`; pastikan virtual environment yang benar sedang aktif |
| `ValueError: shapes (32,10) and (5,4) not aligned` | Ukuran matriks tidak cocok untuk dikalikan | Cetak `.shape` kedua array; periksa aturan dimensi dalam (Bab 5.2) |
| `IndexError: index 10 is out of bounds` | Mengakses posisi yang tidak ada | Ingat indeks mulai dari 0; array berisi 10 elemen hanya punya indeks 0–9 |
| `KeyError: 'harga'` | Kolom/kunci tidak ditemukan | Cek ejaan dan huruf besar-kecil; cetak `df.columns` |
| `TypeError: unsupported operand type(s) for +: 'int' and 'str'` | Menjumlahkan angka dan teks | Data angka terbaca sebagai teks; konversi dengan `pd.to_numeric` |
| `SettingWithCopyWarning` (pandas) | Mengubah salinan, bukan data asli | Gunakan `df.loc[baris, kolom] = nilai` atau `.copy()` |
| `MemoryError` / komputer macet | Data terlalu besar untuk RAM | Baca per bagian (`chunksize`), pakai tipe data lebih kecil (`float32`) |

## 4.9 Mini proyek: analisis data penjualan

Gabungkan semua yang sudah dipelajari dalam satu proyek kecil:

```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt

rng = np.random.default_rng(0)
n = 500
df = pd.DataFrame({
    "tanggal": pd.to_datetime("2026-01-01") + pd.to_timedelta(rng.integers(0, 180, n), unit="D"),
    "produk": rng.choice(["Kopi Gayo", "Kopi Toraja", "Teh Melati"], n, p=[.5, .3, .2]),
    "jumlah": rng.integers(1, 6, n),
})
harga = {"Kopi Gayo": 95_000, "Kopi Toraja": 105_000, "Teh Melati": 35_000}
df["pendapatan"] = df["jumlah"] * df["produk"].map(harga)       # operasi kolom, tanpa loop
df["bulan"] = df["tanggal"].dt.to_period("M")

per_bulan = df.pivot_table(index="bulan", columns="produk", values="pendapatan", aggfunc="sum")
print(per_bulan / 1e6)                                             # dalam juta rupiah

(per_bulan / 1e6).plot(marker="o", title="Pendapatan per bulan (juta Rp)")
plt.ylabel("juta rupiah"); plt.tight_layout(); plt.show()
```

Pertanyaan yang bisa kamu jawab dari data ini: produk mana yang paling menguntungkan? Apakah ada bulan yang penjualannya turun? Kebiasaan menjawab pertanyaan seperti ini dengan data adalah fondasi semua pekerjaan AI.

## Latihan Bab 4

1. Buat array NumPy berisi 100 angka acak. Hitung rata-rata, standar deviasi, lalu standarisasi.
2. Buat matriks `A` ukuran (4, 3) dan `B` ukuran (3, 2). Kalikan. Berapa shape hasilnya? Coba kalikan `B @ A`. Apa yang terjadi?
3. Unduh dataset CSV apa saja (misalnya dari Kaggle), muat dengan pandas, tampilkan `describe()`, lalu buat satu grafik.
4. Jalankan mini proyek 4.9. Tambahkan grafik batang total pendapatan per produk.
5. Buat array A berukuran (3, 4) dan B berukuran (3,). Mengapa `A + B` error? Perbaiki dengan `reshape`.

**Intinya Bab 4:** Gunakan NumPy untuk mengolah angka, pandas untuk data tabel, dan matplotlib untuk visualisasi. Selalu periksa `.shape`. Hindari perulangan; gunakan operasi array.
