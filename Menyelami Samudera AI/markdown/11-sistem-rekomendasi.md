# Bab 11 — Sistem Rekomendasi: Bagaimana Aplikasi Menebak Seleramu

> **Tingkat:** Menengah · **Prasyarat:** Bab 6 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** tidak

"Pelanggan yang membeli ini juga membeli…", "Video yang mungkin kamu suka", "Lagu untukmu hari ini". Sistem rekomendasi ada di hampir setiap aplikasi yang kita pakai: toko online, aplikasi video, musik, berita, bahkan aplikasi ojek dan pesan-antar makanan. Bagi banyak perusahaan, sistem inilah yang paling banyak menghasilkan uang dari AI.

Bab ini menjelaskan cara kerja sistem rekomendasi dari yang paling sederhana sampai yang dipakai perusahaan besar, lengkap dengan program yang membandingkan tiga metode pada data toko kopi online.

## 11.1 Masalah dasarnya

Ada banyak **pengguna** dan banyak **item** (produk, video, lagu). Kita punya catatan **interaksi**: siapa membeli/menonton/menyukai apa. Tugasnya: untuk setiap pengguna, urutkan item yang belum pernah ia sentuh dari yang paling mungkin disukai.

Interaksi biasanya disusun sebagai tabel besar pengguna × item:

| | Kopi Gayo | Dripper V60 | Teh Melati | Kopi Toraja |
|---|---|---|---|---|
| **Ani** | 1 | 1 | 0 | 1 |
| **Budi** | 1 | 1 | 0 | ? |
| **Citra** | 0 | 0 | 1 | 0 |
| **Dodi** | 1 | 0 | 0 | 1 |

(1 = pernah membeli, 0 = belum.) Apakah Budi perlu direkomendasikan Kopi Toraja?

Dua jenis umpan balik:

- **Eksplisit:** pengguna memberi nilai (bintang 1–5, suka/tidak suka). Jelas, tetapi jarang diberikan.
- **Implisit:** dilihat dari perilaku (membeli, mengklik, menonton sampai habis). Jauh lebih banyak, tetapi ambigu: tidak membeli belum tentu tidak suka, mungkin belum tahu produknya ada.

Kebanyakan sistem nyata bergantung pada umpan balik **implisit**. Data di bab ini juga implisit.

## 11.2 Tiga keluarga metode

| Metode | Ide | Analogi |
|---|---|---|
| **Berdasarkan popularitas** | Rekomendasikan yang paling laris | Rak "terlaris" di depan toko |
| **Berdasarkan konten (*content-based*)** | Rekomendasikan item yang **ciri-cirinya** mirip dengan yang pernah disukai | Pelayan toko buku: "Anda suka novel detektif? Ini novel detektif lain." |
| **Collaborative filtering** | Rekomendasikan berdasarkan **perilaku orang lain yang mirip** | Teman dengan selera mirip: "Aku dan kamu sama-sama suka A dan B; aku juga suka C, coba deh." |

Collaborative filtering tidak perlu tahu apa pun tentang isi produknya; ia hanya melihat **pola** siapa membeli apa. Ini kekuatan sekaligus kelemahannya, seperti yang akan kita lihat.

## 11.3 Item-item collaborative filtering dengan hitungan tangan

Ide: dua produk dianggap **mirip** jika sering dibeli oleh orang yang sama. Kita ukur kemiripan dua kolom tabel di atas dengan **cosine similarity** (Bab 5):

```
cosine(A, B) = (jumlah orang yang membeli keduanya) ÷ (√jumlah pembeli A × √jumlah pembeli B)
```

Dari tabel di 11.1:

- Kopi Gayo dibeli 3 orang (Ani, Budi, Dodi); Dripper V60 dibeli 2 orang (Ani, Budi); yang membeli keduanya: 2 orang.
  `cosine(Gayo, V60) = 2 ÷ (√3 × √2) = 2 ÷ 2,449 = 0,816`
- Kopi Toraja dibeli 2 orang (Ani, Dodi). Gayo & Toraja dibeli bersama oleh 2 orang:
  `cosine(Gayo, Toraja) = 2 ÷ (√3 × √2) = 0,816`
- V60 & Toraja dibeli bersama oleh 1 orang (Ani):
  `cosine(V60, Toraja) = 1 ÷ (√2 × √2) = 0,5`
- Teh Melati tidak pernah dibeli bersama produk lain: kemiripannya 0 dengan semuanya.

Budi sudah membeli Gayo dan V60. Skor untuk produk yang belum ia beli = jumlah kemiripan dengan semua yang pernah ia beli:
```
skor(Toraja) = cosine(Toraja, Gayo) + cosine(Toraja, V60) = 0,816 + 0,5 = 1,316
skor(Teh)    = 0 + 0 = 0
```
Rekomendasi untuk Budi: **Kopi Toraja**. Masuk akal: orang yang membeli kopi gayo dan alat seduh juga cenderung membeli kopi single origin lain.

Dalam kode, semua kemiripan bisa dihitung sekaligus dengan perkalian matriks:

```python
norma = np.linalg.norm(R, axis=0) + 1e-9           # √(jumlah pembeli) setiap produk
mirip = (R.T @ R) / np.outer(norma, norma)         # tabel kemiripan produk × produk
np.fill_diagonal(mirip, 0)                         # produk tidak dibandingkan dengan dirinya sendiri
skor_cf = R @ mirip                                # skor setiap produk untuk setiap pelanggan
```

- `R.T @ R` menghasilkan tabel produk × produk berisi **berapa orang membeli keduanya**.
- Dibagi `np.outer(norma, norma)` untuk menjadikannya cosine similarity.
- `R @ mirip` menjumlahkan kemiripan dengan semua produk yang pernah dibeli setiap pelanggan, persis seperti hitungan tangan untuk Budi.

## 11.4 Matrix factorization: belajar "selera" sebagai vektor

Item-item CF bekerja baik, tetapi punya batas: ia hanya melihat produk yang **pernah dibeli bersama**. Jika dua produk kopi arabika belum pernah dibeli oleh orang yang sama, CF menganggap keduanya tidak berhubungan.

**Matrix factorization** mengambil pendekatan lain: setiap pengguna dan setiap produk diwakili sebuah **vektor** pendek (misalnya 16 angka), mirip embedding (Bab 19). Skor kecocokan = **dot product** vektor pengguna dan vektor produk.

**Analogi:** bayangkan setiap angka dalam vektor mewakili satu "sifat" tersembunyi, misalnya "suka kopi pekat", "suka yang manis", "peduli alat seduh", "sensitif harga". Pengguna dengan angka tinggi di "suka kopi pekat" akan cocok dengan produk yang juga tinggi di sifat itu. Bedanya, model **menemukan sendiri** sifat-sifat itu dari data, tanpa kita beri nama.

```
tabel pembelian (400 × 120)  ≈  vektor pelanggan (400 × 16)  ×  vektor produk (16 × 120)
```

Nama "matrix factorization" berasal dari sini: tabel besar diuraikan menjadi perkalian dua tabel yang jauh lebih kecil.

### Melatihnya dengan BPR

Untuk umpan balik implisit, cara melatih yang populer adalah **BPR (Bayesian Personalized Ranking)**. Idenya sederhana: untuk setiap pembelian (pengguna *u* membeli produk *i*), ambil satu produk acak *j* yang tidak dibeli *u*. Latih agar **skor(u, i) > skor(u, j)**.

```python
for u, i in pasangan:                                   # setiap pembelian
    j = rng.integers(N_PRODUK)                           # produk acak
    while R[u, j] > 0:                                   # pastikan belum dibeli
        j = rng.integers(N_PRODUK)
    selisih = P[u] @ (Q[i] - Q[j])                       # skor(u,i) - skor(u,j)
    g = 1 / (1 + np.exp(selisih))                        # besar koreksi
    pu = P[u].copy()
    P[u] += lr * (g * (Q[i] - Q[j]) - reg * P[u])
    Q[i] += lr * (g * pu - reg * Q[i])
    Q[j] += lr * (-g * pu - reg * Q[j])
```

Penjelasan:

- `selisih` besar dan positif berarti model sudah benar (produk yang dibeli mendapat skor lebih tinggi). Maka `g` mendekati 0: hampir tidak perlu koreksi.
- Jika `selisih` negatif (model salah urut), `g` mendekati 1: koreksi besar.
- Vektor pelanggan `P[u]` digeser ke arah produk yang dibeli dan menjauhi produk acak. Vektor produk `Q[i]` digeser mendekati pelanggan, `Q[j]` menjauhinya. Ini gradient descent (Bab 5) untuk loss `−log(sigmoid(selisih))`.
- `reg` (regularisasi) mencegah angka-angka vektor membesar tanpa batas (Bab 27.5).

## 11.5 Menguji rekomendasi dengan jujur

Seperti deret waktu (Bab 10), kita harus menguji dengan "masa depan". Program menyembunyikan **2 pembelian terakhir** setiap pelanggan, melatih model dengan sisanya, lalu bertanya: apakah 2 produk yang disembunyikan itu muncul di **10 rekomendasi teratas**?

Metrik ini disebut **HitRate@10** (atau Recall@10). Metrik lain yang umum:

- **Precision@k:** dari k rekomendasi, berapa persen yang relevan.
- **NDCG@k:** seperti HitRate, tetapi memberi nilai lebih tinggi jika item yang benar muncul di urutan atas.
- **Cakupan (*coverage*):** berapa persen produk di katalog yang pernah direkomendasikan. Sistem yang hanya merekomendasikan 10 produk terlaris punya cakupan buruk.

Hasil program:

```
Pelanggan 400, produk 120, pembelian latih 3402
Metode                              HitRate@10
Terpopuler (sama untuk semua)          25.0%
Item-item collaborative filtering      46.8%
Matrix factorization (BPR)             41.4%

Produk #3 (kopi arabika) paling mirip dengan: #12 (kopi arabika), #5 (kopi arabika), #15 (kopi arabika), #8 (kopi arabika), #17 (kopi arabika)
(Model tidak pernah diberi tahu kategori produk; ia menemukannya dari pola pembelian.)
```

Pelajaran:

1. **Personalisasi sangat membantu:** CF hampir dua kali lebih baik daripada rekomendasi "terlaris" yang sama untuk semua orang.
2. **Metode sederhana bisa sangat kuat.** Pada data kecil ini, item-item CF justru sedikit lebih baik daripada matrix factorization. Matrix factorization biasanya unggul pada data yang jauh lebih besar dan lebih jarang (setiap pengguna hanya menyentuh sebagian kecil dari jutaan item). Selalu bandingkan beberapa metode di datamu sendiri.
3. **Vektor produk menemukan kategori sendiri.** Lima produk yang paling mirip dengan produk #3 semuanya kopi arabika, padahal model tidak pernah diberi tahu kategori. Inilah kekuatan belajar representasi, sama seperti embedding kata di Bab 12.

Jalankan sendiri:
```
python kode/rekomendasi_mini.py
```

## 11.6 Masalah cold start: pengguna atau produk baru

Collaborative filtering butuh riwayat. Bagaimana dengan:

- **Pengguna baru** yang belum membeli apa pun?
- **Produk baru** yang belum pernah dibeli siapa pun?

Inilah **masalah cold start**. Solusi yang umum:

| Situasi | Solusi |
|---|---|
| Pengguna baru | Tampilkan yang populer atau sedang tren; tanyakan minat saat mendaftar ("Kamu suka kopi atau teh?"); gunakan konteks (lokasi, waktu, halaman yang sedang dilihat) |
| Produk baru | **Content-based**: cocokkan dari deskripsi, kategori, harga, atau gambar produk. Embedding teks/gambar (Bab 19 dan 38) sangat membantu di sini |
| Keduanya | Sistem **hibrida**: gabungkan sinyal perilaku dengan sinyal konten |

## 11.7 Sistem rekomendasi skala besar: retrieval lalu ranking

Aplikasi dengan jutaan item tidak bisa menghitung skor untuk semua item setiap kali halaman dibuka. Arsitektur yang umum memakai dua tahap, mirip RAG (Bab 20):

1. **Retrieval (penyaringan kasar):** dari jutaan item, ambil beberapa ratus kandidat dengan cepat. Sering memakai model **two-tower**: satu jaringan saraf membuat vektor pengguna, satu lagi membuat vektor item, lalu kandidat dicari dengan pencarian vektor (Bab 19).
2. **Ranking (pengurutan teliti):** model yang lebih berat (misalnya gradient boosting atau jaringan saraf dengan banyak fitur: harga, waktu, riwayat terbaru, perangkat) mengurutkan beberapa ratus kandidat itu.
3. **Aturan bisnis:** buang produk yang stoknya habis, jaga keragaman (jangan 10 produk yang hampir sama), sisipkan produk baru agar mendapat kesempatan.

LLM juga mulai dipakai dalam sistem rekomendasi, misalnya untuk memahami deskripsi produk dan ulasan, menjelaskan alasan rekomendasi ("Karena kamu suka kopi dengan rasa cokelat…"), atau menerima permintaan dalam bahasa sehari-hari ("carikan kado untuk ayah yang suka kopi, budget 200 ribu").

## 11.8 Tanggung jawab dalam rekomendasi

Sistem rekomendasi memengaruhi apa yang dilihat dan dibeli jutaan orang. Beberapa hal yang perlu diperhatikan:

- **Gelembung filter (*filter bubble*):** pengguna hanya disuguhi hal yang mirip dengan yang sudah ia sukai, sehingga pandangannya menyempit. Sisipkan keragaman dan hal baru.
- **Efek kaya makin kaya:** produk populer makin sering direkomendasikan sehingga makin populer, dan penjual kecil sulit muncul.
- **Mengoptimalkan hal yang salah:** mengejar klik atau durasi tonton semata bisa mendorong konten sensasional. Pilih metrik yang mencerminkan kepuasan jangka panjang.
- **Privasi:** riwayat pembelian dan tontonan adalah data pribadi (Bab 45).

## 11.9 Kesalahan umum

| Kesalahan | Akibat | Solusi |
|---|---|---|
| Menguji dengan data acak, bukan "masa depan" | Hasil uji terlalu optimis | Sembunyikan interaksi terakhir atau berdasarkan waktu |
| Merekomendasikan yang sudah dibeli | Rekomendasi terasa bodoh | Saring item yang sudah dibeli (kecuali produk habis pakai yang memang dibeli ulang) |
| Tidak membandingkan dengan "terlaris" | Tidak tahu apakah model berguna | Popularitas selalu jadi baseline |
| Menganggap "tidak membeli" = "tidak suka" | Model meremehkan produk yang jarang terlihat | Pertimbangkan apakah produk itu pernah ditampilkan |
| Hanya melihat akurasi | Rekomendasi monoton, katalog tidak tereksplorasi | Ukur juga cakupan dan keragaman |

## Latihan Bab 11

1. Dari tabel 10.1, hitung skor rekomendasi untuk Dodi (sudah membeli Gayo dan Toraja). Produk apa yang direkomendasikan?
2. Jalankan `rekomendasi_mini.py`. Ubah panjang vektor `D` menjadi 4 dan 64. Bagaimana HitRate@10 matrix factorization berubah?
3. Ubah jumlah pembelian per pelanggan menjadi 3–6 (data lebih jarang). Metode mana yang paling terpengaruh?
4. Tambahkan pengukuran cakupan: berapa persen dari 120 produk yang muncul setidaknya sekali di rekomendasi semua pelanggan, untuk setiap metode?
5. Rancang (di atas kertas) cara merekomendasikan produk baru yang belum pernah dibeli siapa pun, memakai deskripsi produknya.

**Intinya Bab 11:** Sistem rekomendasi mengurutkan item yang paling mungkin disukai setiap pengguna. Collaborative filtering belajar dari pola perilaku orang-orang yang mirip; matrix factorization meringkas selera pengguna dan sifat produk menjadi vektor; content-based memakai ciri-ciri item dan menolong saat ada produk atau pengguna baru. Uji dengan "masa depan" yang disembunyikan, bandingkan dengan rekomendasi terlaris, dan perhatikan keragaman serta dampaknya bagi pengguna.
