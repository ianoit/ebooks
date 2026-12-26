# Bab 1 — Dasar-Dasar AI: Apa Sebenarnya AI Itu?

> **Tingkat:** Pemula · **Prasyarat:** tidak ada · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** ya

## 1.1 Definisi paling sederhana

**AI (Artificial Intelligence / Kecerdasan Buatan)** adalah usaha membuat komputer melakukan hal-hal yang biasanya membutuhkan kecerdasan manusia: mengenali wajah, memahami bahasa, menerjemahkan, bermain catur, menyetir mobil, menjawab pertanyaan.

Itu definisi umumnya. Namun, hal yang lebih penting untuk dipahami adalah bahwa AI modern **mengubah cara kita memprogram komputer**:

**Pemrograman biasa:**

![Pemrograman biasa: manusia menulis aturannya](../gambar/01-pemrograman-biasa.png)

Contoh: "Jika suhu > 38, tulis 'demam'." Manusia menulis aturannya.

**Machine Learning (cara kerja AI modern):**

![Machine learning: komputer menemukan aturannya sendiri dari contoh](../gambar/01-pemrograman-ml.png)

Contoh: kita beri komputer 10.000 foto kucing dan anjing yang sudah diberi label. Komputer **menemukan sendiri** aturan untuk membedakannya.

**Analogi:** Mengajari anak kecil mengenali kucing. Kamu tidak menjelaskan "kucing punya telinga segitiga dengan sudut 60 derajat dan kumis sepanjang 7 cm". Kamu cukup menunjuk: "itu kucing", "itu juga kucing", "itu anjing, bukan kucing". Setelah cukup banyak contoh, anak itu bisa mengenali kucing yang belum pernah ia lihat. Machine Learning bekerja persis seperti itu.

**Intinya:** AI modern tidak diprogram dengan aturan, tetapi *dilatih* dengan contoh.

### Contoh nyata: filter spam dengan dua cara

Misalkan kita ingin membuat filter email spam.

**Cara pemrograman biasa:** kita menulis aturan sendiri.

```python
def apakah_spam(email):
    kata_curiga = ["menang undian", "transfer sekarang", "klik di sini", "hadiah gratis"]
    return any(kata in email.lower() for kata in kata_curiga)
```

Masalahnya: pengirim spam terus mengganti kata-katanya ("m3nang und1an"), sehingga kita harus terus menambah aturan. Daftar aturan menjadi ribuan baris dan tetap saja kebobolan.

**Cara machine learning:** kita mengumpulkan, misalnya, 50.000 email yang sudah ditandai "spam" atau "bukan spam", lalu membiarkan model menemukan sendiri polanya: kata-kata tertentu, jumlah tautan, pengirim yang tidak dikenal, waktu pengiriman, dan ratusan petunjuk kecil lainnya yang bahkan tidak terpikirkan oleh manusia. Saat pola spam berubah, kita cukup **melatih ulang** model dengan contoh-contoh baru.

### Kapan cukup memakai aturan biasa?

Machine learning bukan selalu jawaban terbaik. Gunakan aturan biasa jika:

- aturannya **jelas dan sedikit** (misalnya menghitung pajak sesuai undang-undang),
- kesalahan **tidak boleh terjadi sama sekali** dan harus bisa dijelaskan dengan pasti,
- **tidak ada data** contoh yang cukup.

Gunakan machine learning jika polanya terlalu rumit untuk ditulis sebagai aturan (mengenali wajah, memahami bahasa), polanya berubah-ubah, atau ada banyak data contoh.


## 1.2 AI, Machine Learning, Deep Learning, LLM — apa bedanya?

Hubungan keempatnya seperti kotak di dalam kotak: yang besar membungkus yang lebih kecil.

![AI, Machine Learning, Deep Learning, dan Generative AI/LLM saling bertumpuk](../gambar/01-ai-ml-dl.png)

- **AI**: istilah yang paling luas. Termasuk di dalamnya sistem berbasis aturan yang populer di masa lalu (misalnya program catur klasik yang menghitung semua kemungkinan langkah).
- **Machine Learning (ML)**: bagian AI yang belajar dari data. Contoh: filter spam email, rekomendasi produk.
- **Deep Learning (DL)**: bagian ML yang memakai **jaringan saraf tiruan (neural network)** berlapis-lapis ("deep" = dalam = banyak lapisan). Contoh: pengenalan wajah, pengenalan suara.
- **Generative AI & LLM (Large Language Model)**: bagian Deep Learning yang bisa *menghasilkan* konten baru (teks, gambar, suara). ChatGPT, Claude, Gemini, Llama adalah LLM.

## 1.3 Sejarah singkat (agar paham mengapa AI kini begitu populer)

| Tahun | Peristiwa | Mengapa penting |
|---|---|---|
| 1950 | Alan Turing menulis "Computing Machinery and Intelligence" | Memunculkan pertanyaan "bisakah mesin berpikir?" |
| 1956 | Konferensi Dartmouth, istilah "AI" lahir | AI resmi menjadi bidang ilmu |
| 1958 | Perceptron (Frank Rosenblatt) | Neuron tiruan pertama yang bisa belajar |
| 1970-an & 1980-an | "Musim dingin AI" | Harapan terlalu tinggi, hasil mengecewakan, dana dipotong |
| 1986 | Backpropagation dipopulerkan | Cara melatih jaringan saraf berlapis |
| 1997 | Deep Blue mengalahkan juara catur Kasparov | AI berbasis pencarian, bukan belajar |
| 2012 | AlexNet menang kompetisi ImageNet | Deep learning + GPU = lompatan besar |
| 2017 | Makalah "Attention Is All You Need" | Lahirnya arsitektur **Transformer** |
| 2018–2020 | BERT, GPT-2, GPT-3 | Model bahasa makin besar, makin pintar |
| 2022 | ChatGPT dirilis | AI masuk ke kehidupan sehari-hari |
| 2023–sekarang | Model terbuka (Llama, Mistral, Qwen, Gemma, dll.), agen AI, model multimodal | Siapa pun bisa mengunduh dan memodifikasi model |

Mengapa AI baru berkembang pesat sekarang? Karena tiga hal ini tersedia secara bersamaan:

1. **Data** sangat banyak (internet).
2. **Komputasi** sangat kuat (GPU).
3. **Algoritma** yang tepat (Transformer).

## 1.4 Cara-cara mesin belajar

### a. Supervised Learning (belajar dengan guru)
Setiap data sudah dilengkapi **label**, yaitu jawaban yang benar.

- Contoh: foto + label "kucing/anjing", email + label "spam/bukan spam", luas rumah + harga rumah.
- Dua jenis tugas utama:
  - **Klasifikasi**: menebak kategori (kucing atau anjing?).
  - **Regresi**: menebak angka (harga rumah berapa?).

### b. Unsupervised Learning (belajar tanpa guru)
Data **tanpa label**. Mesin mencari pola sendiri.

- Contoh: mengelompokkan pelanggan berdasarkan kebiasaan belanja (**clustering**), tanpa memberi tahu sebelumnya kelompok apa saja yang ada.

### c. Reinforcement Learning (belajar dari hadiah & hukuman)
Mesin (disebut **agen**) mencoba-coba, lalu mendapat **hadiah** jika benar dan **hukuman** jika salah.

- **Analogi:** melatih anjing dengan memberi camilan saat ia duduk.
- Contoh: AlphaGo, robot belajar berjalan, dan juga **RLHF** (Reinforcement Learning from Human Feedback) yang dipakai untuk membuat chatbot lebih sopan dan membantu.


### Contoh tambahan untuk setiap cara belajar

| Cara belajar | Contoh di kehidupan sehari-hari | Data yang dibutuhkan |
|---|---|---|
| **Supervised** | Memprediksi harga rumah, mendeteksi transaksi kartu kredit palsu, mengenali penyakit dari foto rontgen | Contoh + jawaban benar |
| **Unsupervised** | Mengelompokkan pelanggan e-commerce, menemukan transaksi yang "aneh", merangkum ribuan ulasan menjadi beberapa tema | Contoh saja, tanpa jawaban |
| **Reinforcement** | Robot gudang belajar mengambil barang, AI bermain game, mengatur lampu lalu lintas | Lingkungan untuk mencoba + aturan hadiah |
| **Self-supervised** | Melatih LLM dengan teks internet, melatih model gambar dengan menutup sebagian foto lalu menebaknya | Data mentah dalam jumlah sangat besar |

Dalam praktik, sistem AI modern sering **menggabungkan** beberapa cara: LLM seperti ChatGPT atau Claude dilatih dengan self-supervised learning (pretraining), lalu supervised learning (SFT), lalu reinforcement learning dari umpan balik manusia (RLHF, Bab 30).

### d. Self-Supervised Learning (sangat penting untuk LLM)
Labelnya **dibuat otomatis dari data itu sendiri**. Contoh: ambil kalimat "Saya suka makan nasi goreng", sembunyikan kata terakhir, minta model menebak "goreng". Tidak perlu manusia memberi label! Inilah cara LLM dilatih dengan triliunan kata dari internet.

## 1.5 Istilah-istilah dasar yang akan sering muncul

| Istilah | Penjelasan sederhana |
|---|---|
| **Model** | "Otak" hasil training. Secara teknis: fungsi matematika dengan banyak angka di dalamnya. |
| **Parameter / bobot (weights)** | Angka-angka di dalam model yang diatur selama training. GPT-3 punya 175 miliar parameter. |
| **Training (pelatihan)** | Proses menyetel parameter agar model makin benar. |
| **Inference (inferensi)** | Memakai model yang sudah jadi untuk menjawab/memprediksi. |
| **Dataset** | Kumpulan data untuk training. |
| **Fitur (feature)** | Informasi masukan. Contoh: luas, jumlah kamar, lokasi rumah. |
| **Label / target** | Jawaban yang benar. Contoh: harga rumah. |
| **Loss (galat)** | Angka yang mengukur "seberapa salah" model. Makin kecil makin baik. |
| **Epoch** | Satu putaran penuh model melihat seluruh dataset. |
| **Overfitting** | Model menghafal data latihan tapi gagal di data baru. Seperti siswa yang menghafal kunci jawaban tapi tidak paham materi. |
| **Underfitting** | Model terlalu sederhana, bahkan data latihan pun tidak dikuasai. |

## 1.6 Apa yang *bisa* dan *tidak bisa* dilakukan AI saat ini

**Sangat bagus untuk:**

- Mengenali pola yang berulang dalam data berjumlah besar (gambar, suara, teks).
- Merangkum, menerjemahkan, menulis draf, menjawab pertanyaan, menulis kode.
- Klasifikasi dan prediksi dari data terstruktur.

**Masih lemah atau berisiko:**

- **Halusinasi**: LLM bisa menjawab dengan sangat yakin padahal salah.
- Bekerja dengan data yang sangat sedikit atau sangat berbeda dari data latihannya.
- Tugas yang membutuhkan kepastian 100% tanpa verifikasi (medis, hukum, keuangan) — harus selalu diperiksa manusia.
- Bias: model mewarisi prasangka dari data latihannya.

## 1.7 Contoh pertama: AI dalam 10 baris

Sebelum masuk ke teori yang lebih dalam, mari langsung mencoba. Kode ini melatih model untuk membedakan jenis bunga iris dari ukuran kelopaknya:

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)          # X = ukuran bunga, y = jenisnya
X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier()           # pilih jenis "otak"
model.fit(X_latih, y_latih)                # TRAINING: belajar dari contoh
akurasi = model.score(X_uji, y_uji)        # uji di data yang belum pernah dilihat
print(f"Akurasi: {akurasi:.0%}")           # biasanya sekitar 95-100%
```

Perhatikan langkah-langkahnya. Pola ini **akan terus kamu temui di seluruh buku**:

1. Siapkan data.
2. Pisahkan data latihan dan data uji.
3. Pilih model.
4. Latih (`fit`).
5. Evaluasi di data uji.


## 1.8 Bagaimana model "belajar"? Gambaran langkah demi langkah

Sebelum masuk ke detail matematika di Bab 5, berikut gambaran sederhana apa yang terjadi saat sebuah model belajar. Contohnya: model menebak harga rumah dari luasnya.

1. **Model dimulai dengan tebakan asal.** Misalnya rumusnya `harga = w × luas`, dengan `w` diisi angka acak, katakanlah 2 (juta per m²).
2. **Model menebak.** Untuk rumah 100 m², tebakannya 2 × 100 = 200 juta.
3. **Bandingkan dengan jawaban sebenarnya.** Harga sebenarnya 1.000 juta. Tebakan meleset 800 juta. Inilah **loss** (kesalahan).
4. **Ubah `w` sedikit ke arah yang mengurangi kesalahan.** Karena tebakan terlalu kecil, `w` dinaikkan, misalnya menjadi 3.
5. **Ulangi** untuk ribuan rumah, ribuan kali. Lama-kelamaan `w` mendekati nilai yang membuat tebakan paling akurat, misalnya 10 juta per m².

Itulah seluruh inti "belajar" pada model AI: **tebak → ukur kesalahan → perbaiki sedikit → ulangi**. Bedanya, model sungguhan tidak hanya punya satu angka `w`, melainkan jutaan hingga miliaran angka yang diperbaiki secara bersamaan.

## 1.9 Siklus proyek AI di dunia nyata

Membuat model hanyalah satu bagian dari proyek AI. Proyek yang berhasil biasanya melewati langkah-langkah berikut:

| Langkah | Pertanyaan kunci | Dibahas di |
|---|---|---|
| 1. Rumuskan masalah | Apa yang ingin diprediksi atau dihasilkan? Apakah AI memang perlu? | Bab 1, 6 |
| 2. Kumpulkan & siapkan data | Datanya dari mana? Bersih? Legal? | Bab 4, 44 |
| 3. Pilih pendekatan | ML klasik, deep learning, LLM siap pakai, atau RAG? | Bab 6–30 |
| 4. Latih / rancang sistem | Model apa, prompt apa, alat apa? | Bab 7–38 |
| 5. Evaluasi | Seberapa bagus? Di mana gagalnya? | Bab 40 |
| 6. Deploy | Bagaimana pengguna memakainya? | Bab 42 |
| 7. Pantau & perbaiki | Apakah tetap bagus seiring waktu? | Bab 44 |
| 8. Pertimbangkan dampak | Siapa yang bisa dirugikan? Aman? Adil? | Bab 45 |

Kesalahan paling umum pemula adalah langsung melompat ke langkah 4 ("model apa yang paling canggih?") tanpa memikirkan langkah 1 dan 2 dengan matang.

## 1.10 Mitos dan fakta tentang AI

| Mitos | Fakta |
|---|---|
| "AI memahami dunia seperti manusia." | AI modern sangat pandai menangkap pola dari data. Apakah itu sama dengan "memahami" masih diperdebatkan, tetapi yang jelas AI bisa salah dengan cara yang tidak akan dilakukan manusia. |
| "Kalau AI menjawab dengan yakin, berarti benar." | LLM bisa **berhalusinasi**: menjawab salah dengan sangat meyakinkan (Bab 13.8). Selalu periksa informasi penting. |
| "Makin besar model, pasti makin bagus untuk semua tugas." | Untuk tugas sempit, model kecil yang dilatih khusus sering lebih cepat, murah, dan akurat (Bab 28–29). |
| "Butuh superkomputer untuk belajar AI." | Hampir semua contoh di buku ini berjalan di laptop biasa atau Google Colab gratis. |
| "AI akan menggantikan semua pekerjaan." | AI mengubah banyak pekerjaan, terutama tugas yang berulang. Orang yang paham cara memakai AI dengan baik justru makin dibutuhkan. |
| "Data sebanyak-banyaknya selalu lebih baik." | Data yang **bersih dan relevan** lebih penting daripada sekadar banyak (Bab 27.1, 44). |

## Latihan Bab 1

1. Sebutkan 3 aplikasi di ponselmu yang kemungkinan memakai AI. Menurutmu, aplikasi tersebut termasuk supervised, unsupervised, atau reinforcement learning?
2. Jelaskan dengan kata-katamu sendiri perbedaan pemrograman biasa dan machine learning.
3. Jalankan kode 1.7. Ubah `test_size` menjadi `0.5`. Apa yang terjadi pada akurasi? Kenapa menurutmu?

**Intinya Bab 1:** AI modern adalah komputer yang belajar pola dari contoh. Machine Learning mencakup Deep Learning, dan Deep Learning mencakup LLM. Semua model mengikuti siklus: data → latih → evaluasi → pakai.
