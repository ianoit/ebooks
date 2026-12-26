# Bab 5 — Matematika Secukupnya untuk AI

> **Tingkat:** Pemula–Menengah · **Prasyarat:** Bab 4 · **Perkiraan waktu belajar:** ±3 jam · **Jalur Pemula:** ya

Banyak orang mundur dari belajar AI karena menganggap matematikanya sulit. Kabar baiknya, untuk **memakai dan memodifikasi** model, kamu cukup memahami **konsep dasarnya** secara intuitif; perhitungannya dikerjakan oleh komputer. Contoh-contoh hitungan di bab ini juga disertai kode NumPy yang sudah kamu kenal di Bab 4, jadi kamu bisa langsung mencocokkan hitungan tangan dengan hasil komputer. Bab ini menjelaskan empat hal: **vektor, matriks, turunan, dan probabilitas**.

**Cara membaca bab ini untuk pemula:** fokus pada **gagasan**, bukan rumusnya. Jika sebuah rumus terasa berat, baca kalimat penjelasannya saja, lalu lanjutkan. Bagian yang diberi tanda **"Boleh dilewati saat pertama membaca"** bisa kamu lompati dulu tanpa mengganggu bab-bab berikutnya. Yang benar-benar perlu dipahami hanyalah:

- **vektor** sebagai daftar angka dan cara mengukur kemiripan dua vektor (5.1);
- **perkalian matriks** dan arti ukuran (*shape*) (5.2);
- **turunan dan gradien** sebagai "arah menurun", serta peran learning rate (5.3);
- **softmax** dan **cross-entropy** (5.4).

## 5.1 Vektor: daftar angka yang punya arti

**Vektor** hanyalah daftar angka.

```
rumah_A = [120, 3, 2]   # luas (m²), jumlah kamar, jumlah kamar mandi
```

Dalam AI, **semuanya diubah menjadi vektor**: gambar, kata, suara, pengguna, produk.

**Analogi:** Setiap orang bisa dideskripsikan dengan daftar angka: [tinggi, berat, umur]. Jika angka dua orang mirip, kemungkinan besar postur tubuh mereka juga mirip.

### Kemiripan antar vektor
Ini konsep yang **sangat penting** untuk RAG dan pencarian pintar (Bab 19–20).

**Dot product (perkalian titik):** kalikan elemen-elemen yang posisinya sama, lalu jumlahkan hasilnya.
```
a = [1, 2, 3]
b = [4, 5, 6]
a · b = 1×4 + 2×5 + 3×6 = 32
```

**Cosine similarity (kemiripan kosinus):** mengukur apakah dua vektor "menunjuk ke arah yang sama".

- Nilai 1 → sangat mirip (searah)
- Nilai 0 → tidak berhubungan (tegak lurus)
- Nilai -1 → berlawanan

```python
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

kucing  = np.array([0.9, 0.8, 0.1])   # misal: [hewan, peliharaan, kendaraan]
anjing  = np.array([0.9, 0.9, 0.0])
mobil   = np.array([0.0, 0.1, 0.95])

print(cosine_similarity(kucing, anjing))  # ~0.99 → sangat mirip
print(cosine_similarity(kucing, mobil))   # ~0.17 → tidak mirip
```


### Operasi-operasi dasar vektor (dengan contoh angka)

Misalkan `a = [3, 4]` dan `b = [1, 2]`.

| Operasi | Cara menghitung | Hasil | Artinya |
|---|---|---|---|
| Penjumlahan | `[3+1, 4+2]` | `[4, 6]` | Menggabungkan dua arah/perpindahan |
| Perkalian skalar | `2 × a = [2×3, 2×4]` | `[6, 8]` | Memperpanjang vektor 2 kali, arah sama |
| Panjang (norma) | `√(3² + 4²) = √25` | `5` | "Besar" vektor; jarak dari titik nol |
| Dot product | `3×1 + 4×2` | `11` | Seberapa searah dua vektor (belum dinormalisasi) |

**Mengapa panjang vektor penting?** Dot product dipengaruhi panjang vektor. Vektor panjang yang sedikit searah bisa memberi dot product lebih besar daripada vektor pendek yang benar-benar searah. Karena itu, untuk mengukur kemiripan **arah saja**, kita membagi dengan panjang kedua vektor, dan hasilnya adalah **cosine similarity**.

Contoh: `[3, 4]` dan `[4, 3]` → dot product = 12 + 12 = 24; panjang keduanya 5. Cosine similarity = 24 ÷ (5 × 5) = **0,96**. Sangat mirip arahnya, walaupun angkanya tertukar.

**Jarak (Euclidean distance)** antara dua titik: `√((3−1)² + (4−2)²) = √8 ≈ 2,83`. Jarak kecil berarti mirip. Beberapa vector database (Bab 19) memakai jarak ini, sebagian lain memakai cosine similarity.

## 5.2 Matriks: tabel angka

**Matriks** = kumpulan vektor yang ditumpuk, seperti tabel Excel.

| | luas | kamar | kamar mandi |
|---|---|---|---|
| rumah_A | 120 | 3 | 2 |
| rumah_B | 80 | 2 | 1 |
| rumah_C | 200 | 5 | 3 |

Matriks ini berukuran **3×3** (3 baris, 3 kolom).

### Perkalian matriks: inti dari neural network
Hampir semua yang dilakukan neural network adalah **perkalian matriks**. Aturannya: setiap baris matriks kiri dipasangkan dengan setiap kolom matriks kanan, lalu dihitung dot product-nya.

![Perkalian matriks: baris kiri dipasangkan dengan kolom kanan](../gambar/02-perkalian-matriks.png)

Syarat: jumlah **kolom** matriks kiri harus sama dengan jumlah **baris** matriks kanan. Ukuran `(2×3) × (3×4)` menghasilkan `(2×4)`.

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A @ B)   # tanda @ = perkalian matriks di Python
```

Kenapa GPU penting untuk AI? Karena GPU mampu mengerjakan **ribuan perkalian kecil secara bersamaan (paralel)**, dan perkalian matriks memang terdiri dari pekerjaan seperti itu.


### Matriks sebagai "mesin pengubah" vektor

> **Boleh dilewati saat pertama membaca.** Ini cara pandang yang memperdalam intuisi, tetapi tidak dibutuhkan untuk bab-bab berikutnya.

Mengalikan matriks dengan vektor bisa dibayangkan sebagai **mengubah** vektor itu: memperbesar, memutar, atau mencampur isinya.

```
W = [[2, 0],      x = [1, 1]      W × x = [2×1 + 0×1, 0×1 + 3×1] = [2, 3]
     [0, 3]]
```

Matriks ini **meregangkan** sumbu pertama 2 kali dan sumbu kedua 3 kali. Contoh lain, matriks `[[0, −1], [1, 0]]` **memutar** vektor 90°: `[1, 0]` menjadi `[0, 1]`.

Setiap lapisan neural network melakukan hal ini: mengubah vektor input menjadi vektor baru yang **lebih berguna** untuk tugasnya. Lapisan demi lapisan, data "diputar dan diregangkan" sampai kelas-kelas yang berbeda mudah dipisahkan.

### Operasi matriks lain yang sering muncul

> **Boleh dilewati saat pertama membaca.** Cukup dikenali namanya; kamu akan kembali ke sini jika menemuinya di kode.

- **Transpose (`Aᵀ`)**: menukar baris menjadi kolom. `[[1, 2, 3], [4, 5, 6]]` (2×3) menjadi `[[1, 4], [2, 5], [3, 6]]` (3×2). Di kode: `A.T`. Sering dipakai agar ukuran matriks cocok untuk dikalikan, misalnya `Q @ K.T` di attention (Bab 12).
- **Matriks identitas (`I`)**: angka 1 di diagonal, 0 di tempat lain. Mengalikan dengan `I` tidak mengubah apa pun, seperti mengalikan angka dengan 1.
- **Perkalian elemen demi elemen** (`A * B` di NumPy/PyTorch) **berbeda** dengan perkalian matriks (`A @ B`). Tertukar keduanya adalah sumber bug yang sangat umum.

### Membaca ukuran (shape) dalam neural network

Jika input berisi 32 data, masing-masing dengan 10 fitur, bentuknya `(32, 10)`. Lapisan dengan 10 input dan 4 output memiliki bobot berukuran `(10, 4)`:

```
(32, 10) @ (10, 4) = (32, 4)
  data      bobot     hasil: 32 data, masing-masing kini punya 4 angka
```

Aturannya: **angka "dalam" harus sama** (10 dan 10), dan hasilnya memakai **angka "luar"** (32 dan 4). Jika menemui error `shape mismatch`, periksa aturan ini terlebih dahulu.

### Tensor
**Tensor** adalah sebutan umum untuk semua bentuk di atas:

- Skalar (satu angka) = tensor dimensi 0
- Vektor = tensor dimensi 1
- Matriks = tensor dimensi 2
- Gambar berwarna (tinggi × lebar × 3 warna) = tensor dimensi 3
- Sekumpulan (batch) gambar = tensor dimensi 4

Jadi, "tensor" di PyTorch dan TensorFlow berarti kumpulan angka (array) dengan jumlah dimensi berapa pun.

## 5.3 Turunan (derivatif): arah menuju jawaban yang lebih baik

Turunan adalah kunci untuk memahami **bagaimana model belajar**.

**Analogi: turun gunung dalam kabut tebal.**
Kamu berdiri di lereng gunung, kabut sangat tebal, tidak bisa melihat lembah. Tujuanmu sampai ke titik terendah. Apa yang kamu lakukan? Rasakan kemiringan tanah di bawah kakimu, lalu **melangkah ke arah yang menurun**. Ulangi terus. Lama-lama kamu sampai di lembah.

- **Ketinggian** = loss (seberapa salah model).
- **Posisimu** = nilai parameter model.
- **Kemiringan tanah** = **turunan / gradien**.
- **Melangkah turun** = **gradient descent**.
- **Panjang langkah** = **learning rate**.

**Turunan** menjawab pertanyaan: *"Kalau saya ubah angka ini sedikit, hasilnya berubah seberapa banyak, dan ke arah mana?"*

Contoh: `f(x) = x²`. Turunannya `f'(x) = 2x`.

- Di x = 3, turunan = 6 (positif) → kalau x dinaikkan, f naik. Jadi untuk turun, **kurangi** x.
- Di x = -2, turunan = -4 (negatif) → untuk turun, **tambah** x.

Rumus pembaruan (update) pada gradient descent:
```
parameter_baru = parameter_lama - learning_rate × gradien
```

```python
# Mencari nilai x yang membuat x² paling kecil (jawabannya: 0)
x = 5.0
learning_rate = 0.1
for langkah in range(30):
    gradien = 2 * x               # turunan dari x²
    x = x - learning_rate * gradien
    if langkah % 5 == 0:
        print(f"langkah {langkah}: x = {x:.4f}, loss = {x**2:.4f}")
```

Jalankan dan lihat x makin mendekati 0. **Itulah inti dari training semua model AI**, dari regresi sederhana sampai GPT. Bedanya hanya jumlah parameternya: di sini 1, di GPT miliaran.

![Gradient descent pada loss = x²: setiap titik oranye adalah satu langkah](../gambar/02-gradient-descent.png)


### Aturan-aturan turunan yang perlu dikenal

> **Boleh dilewati saat pertama membaca.** Yang penting adalah arti turunan (arah dan kecuraman). Aturan-aturan ini dikerjakan otomatis oleh PyTorch.

Kamu tidak perlu menghitung turunan sendiri (PyTorch melakukannya), tetapi mengenal aturan dasarnya membantu memahami apa yang terjadi.

| Fungsi | Turunannya | Contoh di x = 3 |
|---|---|---|
| `c` (konstanta) | `0` | 0 |
| `x` | `1` | 1 |
| `xⁿ` | `n · xⁿ⁻¹` | `x²` → `2x` = 6 |
| `c · f(x)` | `c · f'(x)` | `5x²` → `10x` = 30 |
| `f(x) + g(x)` | `f'(x) + g'(x)` | `x² + x` → `2x + 1` = 7 |
| `eˣ` | `eˣ` | ≈ 20,09 |
| `ln(x)` | `1/x` | ≈ 0,333 |
| `sigmoid(x)` | `sigmoid(x) × (1 − sigmoid(x))` | dipakai di Bab 7 |

### Chain rule dengan contoh angka

> **Boleh dilewati saat pertama membaca.** Bagian ini membantu memahami backpropagation secara mendalam, tetapi PyTorch menghitungnya otomatis untukmu (Bab 8).

Banyak fungsi di AI adalah fungsi **bersarang**: hasil satu fungsi menjadi masukan fungsi lain. Contoh: `f(x) = (3x + 1)²`.

Pecah menjadi dua tahap:

- Tahap dalam: `u = 3x + 1` → turunannya terhadap x adalah **3**
- Tahap luar: `f = u²` → turunannya terhadap u adalah **2u**

**Chain rule:** kalikan turunan tiap tahap: `f'(x) = 2u × 3 = 2(3x + 1) × 3`.

Di x = 1: u = 4, sehingga f'(1) = 2 × 4 × 3 = **24**.

Cek secara numerik: f(1) = 16 dan f(1,001) = 16,024009. Perubahannya 0,024009 untuk perubahan x sebesar 0,001, yaitu sekitar 24,009 per satuan. Cocok!

**Analogi:** jika harga bensin naik 3 kali lebih cepat dari inflasi, dan ongkos ojek naik 2 kali lebih cepat dari harga bensin, maka ongkos ojek naik 2 × 3 = 6 kali lebih cepat dari inflasi. Laju perubahan yang berantai **dikalikan**. Neural network adalah rantai panjang lapisan, dan backpropagation adalah chain rule yang diterapkan dari lapisan terakhir mundur ke lapisan pertama.

### Turunan parsial: banyak variabel sekaligus

> **Boleh dilewati saat pertama membaca.** Cukup pahami bahwa setiap bobot punya "turunannya sendiri"; detail hitungannya bisa dibaca nanti.

Model punya banyak parameter. **Turunan parsial** menghitung pengaruh **satu** parameter sambil menganggap yang lain tetap.

Contoh: `f(x, y) = x² + 3y²` di titik (1, 2):

- Terhadap x (y dianggap konstanta): `∂f/∂x = 2x` = **2**
- Terhadap y (x dianggap konstanta): `∂f/∂y = 6y` = **12**

**Gradien** adalah kumpulan semua turunan parsial: `[2, 12]`. Artinya, di titik ini fungsi naik jauh lebih curam ke arah y daripada ke arah x. Gradient descent akan bergerak berlawanan arah gradien, yaitu mengurangi y lebih banyak daripada x.

### Gradien
Jika model punya banyak parameter, kita hitung turunan untuk **setiap** parameter. Kumpulan semua turunan itu disebut **gradien** (sebuah vektor).

### Chain rule (aturan rantai)
Neural network adalah fungsi yang bertumpuk: `f(g(h(x)))`. Untuk menghitung turunannya, kita kalikan turunan tiap lapisan secara berantai, dari belakang ke depan. Inilah yang disebut **backpropagation**. Kabar baiknya, PyTorch menghitungnya secara **otomatis** (fitur ini disebut *autograd*), jadi kamu cukup memahami idenya.

### Learning rate: terlalu besar vs terlalu kecil
- **Terlalu kecil**: langkahmu sangat pendek sehingga butuh waktu lama untuk sampai ke lembah.
- **Terlalu besar**: kamu melompat melewati lembah, bolak-balik, bahkan bisa makin menjauh ke atas (loss membesar tak terkendali hingga bernilai `NaN`).
- **Pas**: turun dengan cepat dan stabil.

Coba ubah `learning_rate` di kode di atas menjadi `0.01`, `0.5`, dan `1.1`. Perhatikan bedanya.

![Pengaruh learning rate: terlalu kecil, pas, dan terlalu besar](../gambar/02-learning-rate.png)

## 5.4 Probabilitas: bahasa ketidakpastian

AI jarang memberi jawaban yang "pasti". Biasanya ia menyatakan "kemungkinan 92% ini kucing".

- **Probabilitas** = angka antara 0 dan 1 (atau 0%–100%).
- **Distribusi probabilitas** = daftar kemungkinan untuk semua pilihan, totalnya 1.
  ```
  kucing: 0.92, anjing: 0.07, kelinci: 0.01   (total = 1.00)
  ```

### Softmax: mengubah skor menjadi probabilitas
Model mengeluarkan skor mentah (disebut **logits**) yang nilainya bisa berapa saja, misalnya `[2.0, 1.0, 0.1]`. **Softmax** mengubahnya menjadi probabilitas:

```python
def softmax(logits):
    e = np.exp(logits - np.max(logits))   # dikurangi max agar stabil secara numerik
    return e / e.sum()

print(softmax(np.array([2.0, 1.0, 0.1])))  # [0.66, 0.24, 0.10]
```

**LLM bekerja persis seperti ini:** untuk menentukan kata berikutnya, model memberi skor untuk *seluruh kosakata* (misalnya 50.000 kata), lalu softmax mengubahnya menjadi probabilitas, lalu satu kata dipilih.

### Cross-entropy: mengukur "seberapa terkejut" model
**Cross-entropy loss** adalah loss paling umum untuk klasifikasi dan LLM. Idenya:

```
loss = -log(probabilitas yang diberikan model untuk jawaban yang benar)
```

- Model yakin benar (p = 0.99) → loss = 0.01 (kecil, bagus)
- Model ragu (p = 0.5) → loss = 0.69
- Model yakin salah (p = 0.01) → loss = 4.6 (besar, dihukum berat)

**Analogi:** bayangkan seberapa terkejut model ketika diberi tahu jawaban yang benar. Jika ia sudah menduganya, ia tidak terkejut (loss kecil). Jika ia sama sekali tidak menduga, ia sangat terkejut (loss besar).

### Perplexity

> **Boleh dilewati saat pertama membaca.** Istilah ini baru dipakai di bab-bab LLM. Baca saat kamu menemuinya di sana.

Untuk LLM, sering dipakai **perplexity** = `exp(loss)`. Artinya kira-kira: "model sedang ragu memilih di antara berapa banyak kata". Perplexity 10 = seolah-olah model bimbang antara 10 pilihan. Makin kecil makin baik.


### Peluang bersyarat dan teorema Bayes

> **Boleh dilewati saat pertama membaca.** Menarik dan berguna untuk berpikir jernih, tetapi tidak dibutuhkan untuk bab-bab inti.

**Peluang bersyarat** `P(A | B)` dibaca "peluang A, jika diketahui B terjadi".

Contoh yang sering mengejutkan: sebuah penyakit diderita **1%** penduduk. Tes untuk penyakit itu **90%** berhasil mendeteksi orang yang sakit, tetapi juga memberi hasil positif palsu pada **5%** orang sehat. Jika hasil tesmu positif, berapa peluang kamu benar-benar sakit?

Bayangkan 10.000 orang:

- 100 orang sakit → 90 di antaranya positif
- 9.900 orang sehat → 5% atau 495 di antaranya juga positif (palsu)
- Total yang positif: 90 + 495 = 585 orang
- Yang benar-benar sakit di antara yang positif: 90 ÷ 585 ≈ **15,4%**

Hanya sekitar 15%, bukan 90%! Inilah **teorema Bayes**: `P(sakit | positif) = P(positif | sakit) × P(sakit) ÷ P(positif)`.

Pelajaran untuk AI: saat sesuatu yang dicari sangat **langka** (penipuan, penyakit langka, cacat produksi), model yang "akurasinya 95%" pun bisa menghasilkan sangat banyak alarm palsu. Inilah alasan precision dan recall (Bab 6.4) sangat penting.

### Distribusi normal

> **Boleh dilewati saat pertama membaca.** Cukup ingat bentuk lonceng dan bahwa bobot awal model sering diambil acak dari distribusi ini.

Banyak data di alam (tinggi badan, kesalahan pengukuran) berbentuk **lonceng**, disebut **distribusi normal**. Ciri-cirinya ditentukan oleh **rata-rata** (letak puncak) dan **standar deviasi** (lebar lonceng). Aturan praktis:

- sekitar **68%** data berada dalam 1 standar deviasi dari rata-rata,
- sekitar **95%** dalam 2 standar deviasi,
- sekitar **99,7%** dalam 3 standar deviasi.

Di AI, distribusi normal ada di mana-mana: bobot awal neural network diisi angka acak dari distribusi normal (`torch.randn`), noise pada model difusi (Bab 33) juga berasal dari distribusi normal.

### Logaritma: mengapa AI suka memakai log?

Peluang sebuah kalimat panjang adalah hasil **perkalian** banyak peluang kecil. Misalnya 100 kata dengan peluang masing-masing 0,5: hasil kalinya 0,5¹⁰⁰ ≈ 0,000…0008 (30 angka nol di belakang koma). Komputer kesulitan menyimpan angka sekecil itu.

Dengan logaritma, **perkalian berubah menjadi penjumlahan**: `log(a × b) = log(a) + log(b)`. Jadi 100 × log(0,5) ≈ **−69,3**, angka yang mudah dikelola. Itulah mengapa loss memakai **log**-probabilitas (cross-entropy), dan mengapa kamu sering melihat istilah "log-likelihood" atau "log-prob".

## 5.5 Statistik dasar

- **Rata-rata (mean)**: jumlah semua nilai dibagi banyaknya data.
- **Standar deviasi**: seberapa tersebar data dari rata-rata.
- **Normalisasi/standarisasi**: mengubah data agar rata-rata 0 dan standar deviasi 1. Ini membuat training jauh lebih stabil, karena fitur seperti "luas = 120" dan "kamar = 3" menjadi berskala sama.

```python
data = np.array([120, 80, 200, 150])
standar = (data - data.mean()) / data.std()
print(standar)   # sekarang di sekitar 0
```


### Menghitung rata-rata, varians, dan standar deviasi dengan tangan

> **Boleh dilewati saat pertama membaca.** Python menghitungnya dengan satu baris (`np.mean`, `np.std`).

Data: nilai ujian 5 siswa = 4, 8, 6, 5, 7.

1. **Rata-rata** = (4 + 8 + 6 + 5 + 7) ÷ 5 = 30 ÷ 5 = **6**
2. **Selisih dari rata-rata**: −2, 2, 0, −1, 1
3. **Kuadratkan**: 4, 4, 0, 1, 1 → jumlahnya 10
4. **Varians** = 10 ÷ 5 = **2** (rata-rata kuadrat selisih)
5. **Standar deviasi** = √2 ≈ **1,41**

Standar deviasi menunjukkan bahwa nilai siswa rata-rata menyimpang sekitar 1,4 poin dari 6.

> Catatan: jika data adalah **sampel** dari populasi yang lebih besar, varians biasanya dibagi (n − 1), bukan n. Hasilnya menjadi 10 ÷ 4 = 2,5 dan standar deviasinya ≈ 1,58. NumPy memakai n secara default (`np.std(x)`), pandas memakai n − 1 (`df.std()`). Jangan heran jika hasil keduanya berbeda sedikit.

### Korelasi

> **Boleh dilewati saat pertama membaca.** Berguna untuk analisis data, tetapi tidak dibutuhkan untuk memahami bab-bab inti.

**Korelasi** (dari −1 sampai 1) mengukur seberapa kuat dua variabel bergerak bersama. Luas rumah dan harga biasanya berkorelasi positif kuat (misalnya 0,8). Hati-hati: **korelasi bukan sebab-akibat**. Penjualan es krim dan kasus tenggelam sama-sama naik di musim panas, tetapi es krim tidak menyebabkan orang tenggelam.

```python
import pandas as pd
df = pd.DataFrame({"luas": [60, 80, 100, 120, 150], "harga": [600, 750, 1000, 1150, 1500]})
print(df.corr())       # korelasi luas–harga mendekati 1
```

## 5.6 Ringkasan rumus yang perlu kamu kenali (bukan dihafal)

| Konsep | Rumus/ide | Dipakai di |
|---|---|---|
| Dot product | `Σ aᵢ·bᵢ` | Neuron, attention, pencarian vektor |
| Perkalian matriks | `Y = X @ W` | Setiap lapisan neural network |
| Gradient descent | `w ← w − lr · ∂L/∂w` | Semua training |
| Softmax | `eˣⁱ / Σ eˣʲ` | Output klasifikasi, attention, LLM |
| Cross-entropy | `−log p(benar)` | Loss klasifikasi & LLM |
| Cosine similarity | `a·b / (‖a‖‖b‖)` | Embedding, RAG |


## 5.7 Menggabungkan semuanya: satu langkah training dihitung dengan tangan

> **Boleh dilewati saat pertama membaca.** Ini latihan pendalaman. Jika sudah memahami 5.1–5.4 secara garis besar, kamu boleh lanjut ke Bab 6 dan kembali ke sini kapan saja.

Mari kita lihat bagaimana vektor, turunan, dan probabilitas bekerja **bersama** dalam satu langkah training. Modelnya satu neuron yang menebak apakah seorang pelanggan akan membeli (1) atau tidak (0).

**Data:** satu pelanggan dengan fitur `x = [2, 3]` (misalnya jumlah kunjungan dan lama melihat produk), dan jawaban sebenarnya `y = 1` (membeli).

**Parameter awal:** bobot `w = [0,5; −1]`, bias `b = 1`, learning rate 0,1.

**Langkah 1 — forward (vektor):**
`z = w · x + b = 0,5×2 + (−1)×3 + 1 = 1 − 3 + 1 = −1`

**Langkah 2 — ubah menjadi probabilitas (sigmoid):**
`p = 1 / (1 + e^(1)) ≈ 0,269`. Model hanya 27% yakin pelanggan ini membeli.

**Langkah 3 — hitung loss (cross-entropy):**
`loss = −ln(0,269) ≈ 1,313`. Cukup besar, karena model salah menduga.

**Langkah 4 — hitung gradien (chain rule):**
Untuk sigmoid + cross-entropy, turunan loss terhadap z ternyata sangat sederhana: `p − y = 0,269 − 1 = −0,731`.
Lalu dengan chain rule:

- `∂loss/∂w = (p − y) × x = −0,731 × [2, 3] = [−1,462; −2,193]`
- `∂loss/∂b = p − y = −0,731`

**Langkah 5 — update (gradient descent):**

- `w_baru = w − 0,1 × gradien = [0,5 + 0,146; −1 + 0,219] = [0,646; −0,781]`
- `b_baru = 1 + 0,073 = 1,073`

**Langkah 6 — cek hasilnya:**
`z_baru = 0,646×2 + (−0,781)×3 + 1,073 ≈ 0,023`, sehingga `p_baru ≈ 0,506` dan `loss ≈ 0,681`.

Hanya dengan **satu langkah**, keyakinan model naik dari 27% menjadi 51%, dan loss turun hampir setengahnya. Training sungguhan mengulang langkah ini jutaan kali untuk jutaan data dan miliaran parameter, tetapi **logikanya persis sama**.

Kamu bisa memeriksa semua angka di atas dengan Python:

```python
import numpy as np
x, y = np.array([2, 3]), 1
w, b, lr = np.array([0.5, -1.0]), 1.0, 0.1

z = w @ x + b                       # -1.0
p = 1 / (1 + np.exp(-z))            # 0.269
loss = -np.log(p)                   # 1.313
grad_w, grad_b = (p - y) * x, (p - y)
w, b = w - lr * grad_w, b - lr * grad_b
p_baru = 1 / (1 + np.exp(-(w @ x + b)))
print(round(p, 3), round(loss, 3), "->", round(p_baru, 3), round(-np.log(p_baru), 3))   # 0.269 1.313 -> 0.506 0.681
```

## Latihan Bab 5

1. Hitung manual cosine similarity antara `[1, 0]` dan `[0, 1]`. Lalu antara `[1, 1]` dan `[2, 2]`. Apa artinya?
2. Di kode gradient descent, ganti fungsinya menjadi `(x - 3)²`. Turunannya `2(x - 3)`. Ke mana x akan menuju?
3. Hitung softmax dari `[1, 1, 1]`. Mengapa hasilnya seperti itu?
4. Hitung turunan `f(x) = (2x − 1)³` di x = 1 dengan chain rule, lalu periksa secara numerik.
5. Sebuah tes penipuan transaksi mendeteksi 95% penipuan dan salah menandai 2% transaksi normal. Jika 0,1% transaksi adalah penipuan, berapa persen transaksi yang ditandai sebagai penipuan yang benar-benar penipuan?
6. Ulangi perhitungan di subbab 5.7 untuk langkah kedua (mulai dari w dan b yang baru). Apakah loss turun lagi?

**Intinya Bab 5:** Data diubah menjadi vektor/tensor. Model terdiri dari perkalian matriks yang bertumpuk. Model belajar dengan cara "turun gunung" mengikuti gradien. Output diubah menjadi probabilitas dengan softmax, dan kesalahannya diukur dengan cross-entropy.
