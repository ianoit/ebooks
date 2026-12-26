# Bab 7 — Neural Network dari Nol

> **Tingkat:** Menengah · **Prasyarat:** Bab 5–6 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** ya

Di bab ini kita akan membangun jaringan saraf tiruan **tanpa pustaka deep learning**, hanya dengan NumPy. Tujuannya bukan untuk dipakai di aplikasi sungguhan, melainkan agar kamu **benar-benar paham** apa yang terjadi di balik PyTorch, GPT, dan model lainnya. Setelah bab ini, cara kerja model AI tidak akan terasa seperti sulap lagi.

## 7.1 Neuron: satu unit kecil

**Analogi:** seorang juri lomba masak memberi nilai. Ia menilai beberapa aspek (rasa, tampilan, aroma), memberi **bobot** kepentingan pada tiap aspek, menjumlahkan semuanya, menambahkan "selera pribadinya" (**bias**), lalu mengambil keputusan.

Secara matematis:
```
z = w₁·x₁ + w₂·x₂ + w₃·x₃ + b      ← jumlah berbobot (dot product + bias)
a = aktivasi(z)                     ← "keputusan"
```

![Satu neuron: jumlah berbobot + bias, lalu aktivasi](../gambar/05-neuron.png)

## 7.2 Fungsi aktivasi: mengapa diperlukan?

Tanpa fungsi aktivasi, menumpuk 100 lapisan linear hasilnya tetap setara dengan **satu** lapisan linear saja (karena hasil perkalian matriks dengan matriks tetaplah sebuah matriks). Model hanya bisa membuat garis lurus. Fungsi aktivasi menambahkan **kelengkungan (non-linearitas)** sehingga model bisa mempelajari pola yang rumit.

| Aktivasi | Rumus | Kegunaan |
|---|---|---|
| **ReLU** | `max(0, z)` | Paling populer di lapisan tersembunyi. Sederhana & cepat. |
| **Sigmoid** | `1/(1+e⁻ᶻ)` | Output 0–1, untuk klasifikasi biner. |
| **Tanh** | `(eᶻ−e⁻ᶻ)/(eᶻ+e⁻ᶻ)` | Output −1 sampai 1. |
| **Softmax** | lihat Bab 5 | Lapisan output untuk klasifikasi banyak kelas. |
| **GELU / SiLU (Swish)** | versi "halus" dari ReLU | Dipakai di Transformer & LLM modern. |

## 7.3 Dari neuron ke jaringan

Susun banyak neuron dalam **lapisan (layer)**:

![Jaringan saraf dengan dua hidden layer](../gambar/05-jaringan-saraf.png)

Satu lapisan = satu perkalian matriks + bias + aktivasi:
```
H = aktivasi(X @ W₁ + b₁)
Ŷ = aktivasi_output(H @ W₂ + b₂)
```

Disebut "**deep**" learning karena memiliki banyak hidden layer. Lapisan awal mempelajari pola sederhana (garis, tepi), lalu lapisan berikutnya menggabungkannya menjadi pola yang lebih rumit (mata, wajah).

## 7.4 Cara jaringan belajar: 4 langkah yang diulang

![Empat langkah training yang diulang terus-menerus](../gambar/05-siklus-training.png)

**Backpropagation** adalah cara menghitung "bagian mana yang salah dan seberapa besar kesalahannya", dimulai dari output mundur ke input.
**Analogi:** sebuah tim memasak gagal membuat kue. Kepala koki menelusuri penyebabnya dari belakang: "kue terlalu manis → karena adonan → karena takaran gula dari asisten B terlalu banyak". Setiap orang mendapat "teguran" sesuai besar andilnya dalam kesalahan itu, lalu memperbaiki diri sedikit demi sedikit.

## 7.5 Kode: neural network dari nol dengan NumPy

Kita akan melatih jaringan untuk memecahkan masalah **XOR** — masalah terkenal yang **tidak bisa** diselesaikan oleh satu neuron (satu garis lurus), tetapi bisa diselesaikan oleh jaringan dengan satu hidden layer.

| x₁ | x₂ | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

```python
import numpy as np
np.random.seed(0)

# ---------- Data ----------
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)  # shape (4, 2)
y = np.array([[0], [1], [1], [0]], dtype=float)              # shape (4, 1)

# ---------- Inisialisasi bobot ----------
n_input, n_hidden, n_output = 2, 8, 1
W1 = np.random.randn(n_input, n_hidden) * 0.5
b1 = np.zeros((1, n_hidden))
W2 = np.random.randn(n_hidden, n_output) * 0.5
b2 = np.zeros((1, n_output))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

lr = 1.0
for epoch in range(5000):
    # ===== 1. FORWARD PASS =====
    z1 = X @ W1 + b1          # (4, 8)
    a1 = np.tanh(z1)          # aktivasi hidden layer
    z2 = a1 @ W2 + b2         # (4, 1)
    y_pred = sigmoid(z2)      # probabilitas output

    # ===== 2. LOSS (binary cross-entropy) =====
    eps = 1e-9
    loss = -np.mean(y * np.log(y_pred + eps) + (1 - y) * np.log(1 - y_pred + eps))

    # ===== 3. BACKWARD PASS (chain rule, dari belakang ke depan) =====
    n = X.shape[0]
    dz2 = (y_pred - y) / n              # gradien loss terhadap z2 (sigmoid + BCE)
    dW2 = a1.T @ dz2                    # (8, 1)
    db2 = dz2.sum(axis=0, keepdims=True)
    da1 = dz2 @ W2.T                    # sebarkan kesalahan ke hidden layer
    dz1 = da1 * (1 - a1 ** 2)           # turunan tanh = 1 - tanh²
    dW1 = X.T @ dz1                     # (2, 8)
    db1 = dz1.sum(axis=0, keepdims=True)

    # ===== 4. UPDATE BOBOT (gradient descent) =====
    W2 -= lr * dW2;  b2 -= lr * db2
    W1 -= lr * dW1;  b1 -= lr * db1

    if epoch % 1000 == 0:
        print(f"epoch {epoch:4d} | loss {loss:.4f}")

print("\nPrediksi akhir:")
print(np.round(y_pred, 3).ravel())   # mendekati [0, 1, 1, 0]
```

Jalankan kode ini. Kamu akan melihat loss turun dari sekitar 0.7–0.8 ke hampir 0, dan prediksinya mendekati `[0, 1, 1, 0]`. **Selamat, kamu baru saja melatih neural network buatanmu sendiri!**

Semua yang terjadi di PyTorch, termasuk saat melatih GPT, pada dasarnya adalah empat langkah ini. Bedanya, PyTorch menghitung bagian **backward pass secara otomatis** (autograd), berjalan di GPU, dan memakai arsitektur yang jauh lebih besar.


### Membedah backward pass baris demi baris

> **Boleh dilewati saat pertama membaca.** Cukup pahami empat langkah di 7.4. Penjelasan baris demi baris ini untuk yang ingin tahu detailnya.

Bagian backward pada kode XOR mungkin terlihat seperti mantra. Mari kita urai dengan bahasa sehari-hari, memakai aturan rantai dari Bab 5.3:

| Baris kode | Arti |
|---|---|
| `dz2 = (y_pred - y) / n` | "Seberapa salah output?" Untuk sigmoid + binary cross-entropy, turunannya disederhanakan menjadi selisih tebakan dan jawaban (persis seperti Bab 5.7). Dibagi `n` karena loss adalah rata-rata. |
| `dW2 = a1.T @ dz2` | Bobot `W2` yang terhubung ke neuron hidden yang **aktif** (nilai `a1` besar) ikut **bertanggung jawab** lebih besar atas kesalahan. |
| `db2 = dz2.sum(axis=0)` | Bias ikut menanggung kesalahan dari semua data. |
| `da1 = dz2 @ W2.T` | Kesalahan output **dikirim mundur** ke setiap neuron hidden, sebanding dengan besar bobot penghubungnya. |
| `dz1 = da1 * (1 - a1 ** 2)` | Dikalikan turunan tanh. Jika neuron hidden sudah "jenuh" (nilainya dekat −1 atau 1), turunannya mendekati 0 dan neuron itu hampir tidak berubah. Inilah asal mula masalah *vanishing gradient*. |
| `dW1 = X.T @ dz1` | Bobot lapisan pertama diperbarui sesuai input yang masuk ke sana. |

Polanya selalu sama di setiap lapisan: **gradien bobot = input lapisan (ditranspose) @ gradien output lapisan**, lalu gradien dikirim mundur dengan **mengalikan bobot (ditranspose)** dan **turunan aktivasi**. PyTorch melakukan persis ini secara otomatis.

### Melacak bentuk (shape) setiap tensor

> **Boleh dilewati saat pertama membaca.** Kembali ke sini saat kamu bertemu error ukuran tensor.

| Tensor | Bentuk | Penjelasan |
|---|---|---|
| `X` | (4, 2) | 4 contoh, 2 fitur |
| `W1` | (2, 8) | dari 2 input ke 8 neuron hidden |
| `a1` | (4, 8) | 8 nilai hidden untuk setiap contoh |
| `W2` | (8, 1) | dari 8 hidden ke 1 output |
| `y_pred` | (4, 1) | 1 probabilitas untuk setiap contoh |
| `dW1` | (2, 8) | **selalu sama bentuknya dengan `W1`** |

Aturan praktis: **gradien suatu parameter selalu berbentuk sama dengan parameternya**. Jika bentuknya berbeda, ada yang salah dalam perhitungan.

## 7.6 Konsep-konsep penting dalam training neural network

### Batch, mini-batch, epoch, step
- **Batch gradient descent**: hitung gradien dari *seluruh* data sekaligus. Akurat, tetapi lambat dan boros memori.
- **Stochastic GD (SGD)**: satu data per update. Cepat, tetapi arah langkahnya tidak stabil ("berisik").
- **Mini-batch**: jalan tengah, misalnya 32 atau 64 data per update. **Cara inilah yang dipakai hampir semua orang.**
- **Step/iteration**: satu kali update bobot.
- **Epoch**: satu putaran melihat seluruh data. Jika ada 1.000 data dan batch size 100, maka 1 epoch = 10 step.

### Optimizer: cara melangkah yang lebih cerdas
- **SGD**: langkah biasa tanpa tambahan apa pun.
- **SGD + Momentum**: seperti bola yang menggelinding: punya dorongan dari gerakan sebelumnya (momentum), sehingga tidak mudah tersangkut dan gerakannya lebih mulus.
- **Adam / AdamW**: mengatur besar langkah **untuk tiap parameter secara otomatis**. Ini **pilihan standar** untuk hampir semua deep learning modern, termasuk LLM. AdamW = Adam dengan *weight decay* yang benar.

### Inisialisasi bobot
Bobot awal tidak boleh semuanya nol, karena semua neuron akan belajar hal yang sama. Biasanya diisi angka acak kecil dengan skala tertentu (inisialisasi Xavier/He). PyTorch sudah mengaturnya otomatis.

### Masalah gradien
- **Vanishing gradient**: gradien makin mengecil saat dirambatkan ke lapisan awal, sehingga lapisan awal hampir tidak belajar. Solusi: ReLU, normalisasi, **residual connection**.
- **Exploding gradient**: gradien membesar tak terkendali, loss jadi `NaN`. Solusi: **gradient clipping**, learning rate lebih kecil.

### Teknik-teknik untuk menstabilkan training
- **Normalisasi (BatchNorm, LayerNorm, RMSNorm)**: menjaga angka di tiap lapisan tetap dalam rentang wajar. Transformer memakai LayerNorm/RMSNorm.
- **Residual / skip connection**: `output = x + lapisan(x)`. Memberi "jalan pintas" bagi gradien. Inilah kunci yang memungkinkan jaringan menjadi sangat dalam (ResNet, Transformer).
- **Dropout**: saat training, mematikan sebagian neuron secara acak. **Analogi:** sebuah tim yang anggotanya kadang absen secara acak, sehingga setiap anggota harus mampu bekerja sendiri dan tim tidak bergantung pada satu orang saja. Teknik ini mengurangi overfitting.

## 7.7 Universal Approximation Theorem (secara singkat)

> **Boleh dilewati saat pertama membaca.** Teori yang menarik, tetapi tidak dibutuhkan untuk praktik.

Secara teori, neural network dengan satu hidden layer yang **cukup lebar** dapat mendekati **fungsi kontinu apa pun** sedekat yang kita mau. Artinya, neural network ibarat tanah liat yang bisa dibentuk menjadi hampir apa saja. Tantangannya adalah menemukan bentuk yang tepat melalui training dengan data yang cukup.


## 7.8 Intuisi geometris: mengapa hidden layer bisa memecahkan XOR

> **Boleh dilewati saat pertama membaca.** Pendalaman intuisi; boleh dibaca nanti.

Gambarkan keempat titik XOR di bidang datar: (0,0) dan (1,1) berlabel 0, sedangkan (0,1) dan (1,0) berlabel 1. Coba tarik **satu garis lurus** yang memisahkan titik berlabel 0 dari titik berlabel 1. Tidak mungkin! Titik-titik itu bersilangan.

Hidden layer menyelesaikannya dengan cara **mengubah sudut pandang**. Setiap neuron hidden adalah sebuah garis yang membagi bidang. Misalnya:

- Neuron 1 menyala jika "setidaknya satu input bernilai 1" (seperti OR).
- Neuron 2 menyala jika "kedua input bernilai 1" (seperti AND).

Di "ruang baru" yang dibentuk kedua neuron ini, XOR menjadi mudah: **"OR menyala tetapi AND tidak"**, yang bisa dipisahkan dengan satu garis lurus oleh neuron output.

Inilah inti kekuatan deep learning: **setiap lapisan mengubah data ke ruang baru, sampai masalahnya menjadi mudah dipisahkan**. Pada gambar, lapisan-lapisan awal mengubah piksel menjadi tepi, lalu bentuk, lalu bagian objek, sampai akhirnya "kucing" dan "anjing" terpisah dengan jelas.

## 7.9 Mendiagnosis jaringan yang tidak mau belajar

| Gejala | Kemungkinan penyebab | Coba ini |
|---|---|---|
| Loss tidak turun sama sekali | Learning rate terlalu kecil, ada bug di backward, semua bobot awal nol | Naikkan LR 10×; cek bobot awal acak; coba overfit 1 batch |
| Loss naik atau menjadi `nan` | Learning rate terlalu besar; log dari 0 | Turunkan LR 10×; tambahkan `eps` kecil di dalam `log` |
| Loss turun lalu macet di nilai tinggi | Model terlalu kecil; neuron "mati" (ReLU selalu 0) | Tambah neuron/lapisan; coba aktivasi lain atau LR lebih kecil |
| Hasil berbeda jauh setiap dijalankan | Bobot awal acak, data sedikit | Tetapkan seed; jalankan beberapa kali dan rata-ratakan |
| Akurasi latih tinggi, uji rendah | Overfitting | Lebih banyak data, dropout, weight decay, model lebih kecil |

## Latihan Bab 7

1. Di kode XOR, ganti `n_hidden` menjadi 2, lalu 1. Apa yang terjadi? Mengapa model kesulitan jika hanya ada 1 neuron hidden?
2. Ganti `lr` menjadi 0.01 dan 10. Amati loss-nya.
3. Ganti `np.tanh` dengan ReLU (`np.maximum(0, z1)`). Turunan ReLU adalah `(z1 > 0)`. Ubah baris `dz1` sesuai itu.
4. Jelaskan dengan bahasamu sendiri: apa yang dilakukan backpropagation?
5. Hitung jumlah parameter jaringan XOR di kode 7.5 (semua bobot dan bias). Cocokkan dengan menjumlahkan `.size` setiap array.
6. Tambahkan satu hidden layer lagi (8 → 8) pada kode XOR. Tuliskan backward pass-nya mengikuti pola di subbab 7.6.

**Intinya Bab 7:** Neural network tersusun dari lapisan-lapisan (perkalian matriks + aktivasi). Proses belajarnya adalah forward → loss → backward → update, yang diulang terus-menerus. Semua model besar dibangun dari prinsip yang sama.
