# Bab 32 — Rahasia di Balik Model Frontier: Mengapa Opus, Sonnet, dan Astra Begitu Cerdas

> **Tingkat:** Menengah–Lanjut · **Prasyarat:** Bab 13, 31 · **Perkiraan waktu belajar:** ±3,5 jam · **Jalur Pemula:** tidak

Kamu sudah membangun Mini-GPT sendiri (Bab 14). Model itu bisa menulis kata-kata yang mirip bahasa Indonesia, tetapi jelas tidak bisa memperbaiki program, membaca laporan keuangan, atau mengerjakan tugas di komputer selama berjam-jam. Lalu, apa yang membuat model seperti **Claude Opus**, **Claude Sonnet**, dan **GPT-6 Astra** bisa melakukan semua itu?

Model-model seperti ini disebut **model frontier**: model paling mampu pada zamannya, yang berada di "garis depan" (*frontier*) kemampuan AI.

- **Claude Opus** dan **Claude Sonnet** adalah keluarga model buatan Anthropic. Opus adalah model terbesar dan paling mampu, sedangkan Sonnet adalah pendampingnya yang lebih cepat dan lebih murah untuk pekerjaan sehari-hari.
- **GPT-6 Astra** adalah model OpenAI yang dirilis September 2026, dengan fokus pada pekerjaan rumit yang panjang, termasuk mengoperasikan komputer dan browser.

Bab ini membongkar "rahasia" mereka sejauh yang bisa diketahui secara jujur. Kabar baiknya: hampir semua bahannya sudah kamu pelajari di bab-bab sebelumnya. Yang membedakan model frontier adalah **skala, kualitas, dan ketelitian** dalam meracik bahan-bahan itu. Di akhir bab ada tiga eksperimen kecil yang bisa kamu jalankan di laptop: `kode/rahasia_model_frontier.py`.

## 32.1 Jujur dulu: apa yang rahasia dan apa yang diketahui

Laboratorium AI **tidak** mempublikasikan resep lengkap model frontier mereka. Jadi, siapa pun yang mengaku tahu "rahasia lengkap Opus" atau "arsitektur persis Astra" hampir pasti sedang menebak.

| Diketahui publik | Dirahasiakan |
|---|---|
| Tahapan besar: pretraining, lalu pascapelatihan (*post-training*) | Jumlah parameter persis |
| Jenis data yang dipakai secara umum | Campuran data persis dan cara menyaringnya |
| Prinsip perilaku model (misalnya konstitusi Claude) | Detail arsitektur dan trik efisiensinya |
| Hasil evaluasi dan uji keselamatan di laporan resmi (*system card*) | Resep reinforcement learning, termasuk lingkungan latihannya |
| Perkiraan komputasi dari lembaga riset independen | Jumlah komputasi yang sebenarnya |

Apa saja yang dinyatakan secara resmi?

- **Anthropic** menyatakan bahwa model Claude terbaru dilatih awal (*pretrained*) dengan kumpulan data yang besar dan beragam, lalu menjalani pascapelatihan yang substansial agar menjadi asisten yang efektif dan berperilaku sesuai nilai-nilai dalam **konstitusi Claude**. Datanya berupa campuran informasi publik dari internet, dataset publik dan privat, data pengguna yang mengizinkan datanya dipakai, serta **data sintetis buatan model lain**. Data itu dibersihkan, antara lain dengan menghapus duplikat dan menyaring dengan pengklasifikasi.
- **OpenAI** menyebut Astra sebagai model terkuatnya, dengan kemampuan unggul dalam memakai komputer dan browser serta dalam rekayasa perangkat lunak. Laporan media menyebut Astra memakai teknik penalaran yang disebut *opaque recurrence* (dibahas di 32.8).
- **Epoch AI**, lembaga riset independen, memperkirakan komputasi training GPT-6 Astra sekitar **9,4 × 10²⁶ operasi**, perkiraan tertinggi di basis data mereka.

Sisa bab ini menggabungkan tiga sumber: pernyataan resmi di atas, riset terbuka (makalah model terbuka seperti DeepSeek, Llama, dan Qwen yang menjelaskan resepnya), dan logika dari bab-bab sebelumnya. Setiap kali sesuatu adalah **dugaan yang masuk akal**, bukan fakta resmi, akan disebutkan dengan jelas.

## 32.2 Peta besar: sembilan bahan rahasia

Bayangkan restoran bintang lima dan warung makan. Keduanya memakai bahan dasar yang mirip: beras, bumbu, api. Bedanya ada pada **kualitas bahan**, **skala dapur**, **ribuan kali percobaan resep**, dan **pencicip** yang memeriksa setiap piring sebelum disajikan. Model frontier juga begitu.

![Sembilan bahan model frontier, dari komputasi dan data sampai evaluasi](../gambar/31-resep-frontier.png)

| No. | Bahan | Sudah kamu pelajari di | Yang berbeda di model frontier |
|---|---|---|---|
| 1 | Komputasi raksasa | Bab 15, 31.2 | Puluhan ribu GPU bekerja berbulan-bulan |
| 2 | Data terkurasi + data sintetis | Bab 31.3, 31.5 | Triliunan token yang disaring berlapis |
| 3 | Arsitektur efisien | Bab 12, 13.7 | Transformer dengan banyak trik hemat memori dan komputasi |
| 4 | Keseimbangan model dan data | Bab 31.2 | Dihitung dengan hukum skala sebelum training dimulai |
| 5 | Pascapelatihan dan karakter | Bab 13.4, 28, 30 | Prinsip tertulis (konstitusi), umpan balik AI dalam jumlah besar |
| 6 | Belajar berpikir | Bab 30.10, 31.7–31.8 | RL dengan hadiah terverifikasi pada jutaan soal |
| 7 | Dilatih menjadi agen | Bab 21, 23 | Latihan di lingkungan sungguhan: terminal, kode, browser |
| 8 | Keluarga model | Bab 29.6 | Model besar, menengah, dan kecil untuk kebutuhan berbeda |
| 9 | Evaluasi dan keselamatan | Bab 40, 45 | Ribuan uji, *red teaming*, riset interpretabilitas |

Tidak ada satu "algoritma ajaib". Kecerdasan model frontier muncul dari **semua bahan ini dikerjakan dengan sangat baik sekaligus**.

## 32.3 Bahan 1: komputasi dalam skala yang sulit dibayangkan

Ingat rumus dari Bab 31: komputasi training ≈ **6 × parameter × token**. Mini-GPT di Bab 14 punya 0,81 juta parameter dan berlatih 1.500 langkah × 32 contoh × 64 token = 3,07 juta token:

```
Komputasi Mini-GPT = 6 × 810.000 × 3.072.000 ≈ 1,5 × 10¹³ operasi
Perkiraan Astra    = 9,4 × 10²⁶ operasi
Perbandingan       = 9,4 × 10²⁶ / 1,5 × 10¹³ ≈ 6 × 10¹³ kali
```

Jadi Astra (menurut perkiraan Epoch AI) memakai komputasi sekitar **60 triliun kali** lebih banyak daripada Mini-GPT-mu.

Berapa lama itu jika dikerjakan GPU? Satu GPU H100 sanggup ±989 TFLOPS (format BF16). Dalam training sungguhan, biasanya hanya ±40% yang benar-benar terpakai karena GPU juga menunggu data dan berkomunikasi dengan GPU lain:

```
Kecepatan efektif satu GPU = 989 × 10¹² × 0,4 ≈ 4 × 10¹⁴ operasi/detik
Waktu dengan 1 GPU         = 9,4 × 10²⁶ / 4 × 10¹⁴ ≈ 2,4 × 10¹² detik ≈ 660 juta GPU-jam
Dengan 100.000 GPU         = 660 juta / 100.000 ≈ 6.600 jam ≈ 275 hari
```

Inilah sebabnya laboratorium AI membangun pusat data berisi ratusan ribu GPU dengan kebutuhan listrik yang mendekati satu gigawatt. Menurut Epoch AI, komputasi untuk melatih model bahasa frontier tumbuh sekitar **5 kali lipat per tahun** sejak 2020.

Mengapa skala begitu penting? Dari Bab 31.2: loss turun secara teratur ketika komputasi, data, dan ukuran model bertambah. Setiap penurunan loss yang kecil berarti model menebak kata berikutnya sedikit lebih baik. Untuk menebak kata berikutnya dalam bukti matematika, kode program, atau analisis hukum, model **terpaksa** mempelajari pola-pola yang semakin dalam: logika, sebab-akibat, struktur program. Kemampuan-kemampuan besar terlihat "tiba-tiba muncul" karena banyak keterampilan kecil melewati ambang batasnya secara bersamaan.

> **Bukan hanya GPU yang lebih banyak.** Epoch AI juga memperkirakan bahwa efisiensi pretraining (kualitas yang sama dengan komputasi lebih sedikit) membaik sekitar **3 kali lipat per tahun**, berkat arsitektur, data, dan resep training yang lebih baik. Itu sebabnya model baru yang ukurannya sedang sering mengalahkan model lama yang jauh lebih besar.

## 32.4 Bahan 2: data, bukan "seluruh internet" tetapi internet yang disaring

Anggapan yang sering keliru: "model frontier dilatih dengan seluruh internet". Kenyataannya, sebagian besar internet adalah sampah untuk keperluan training: menu navigasi, iklan, teks duplikat, spam, dan halaman yang rusak. Yang dipakai adalah internet yang **disaring berlapis**, lalu ditambah sumber lain.

![Alur penyaringan data pretraining](../gambar/31-alur-data.png)

Tahapan yang umum (dijelaskan terbuka di makalah model-model terbuka, dan sebagian dikonfirmasi laporan resmi Anthropic):

1. **Mengambil teks dari halaman web**: buang menu, iklan, dan kode tampilan.
2. **Mengenali bahasa**: tentukan bahasa setiap dokumen agar porsinya bisa diatur (Bab 26).
3. **Menghapus duplikat**: duplikat persis maupun yang hampir sama. Teks yang muncul ribuan kali membuat model menghafal, bukan belajar.
4. **Menyaring kualitas**: pengklasifikasi kecil menilai apakah sebuah halaman "mendidik" atau sampah. Ini persis teknik di Bab 31.3, hanya dalam skala miliaran halaman.
5. **Menyaring keamanan dan privasi**: buang konten berbahaya dan data pribadi.
6. **Mengatur campuran**: berapa persen web, buku, kode, makalah ilmiah, matematika, dan percakapan. Banyak makalah model terbuka melaporkan bahwa porsi kode dan matematika yang cukup membantu kemampuan bernalar.
7. **Pendinginan**: data paling berkualitas diberikan di akhir training (Bab 31.6).

**Data sintetis** adalah bahan yang makin penting. Untuk keterampilan yang contohnya langka di internet (misalnya penyelesaian soal langkah demi langkah, atau cara memakai alat), model yang sudah kuat diminta membuat contoh-contoh baru, lalu contoh itu **diperiksa** sebelum dipakai: kode dijalankan, jawaban matematika dicocokkan. Anthropic secara resmi menyebut data sintetis buatan model lain sebagai salah satu sumber datanya.

Risikonya juga perlu diingat: jika model dilatih terus-menerus dengan tulisannya sendiri tanpa pemeriksaan, keragamannya menyusut dan kesalahannya menumpuk. Karena itu data sintetis yang baik selalu disertai **verifikasi**.

## 32.5 Bahan 3: arsitektur, tetap Transformer dengan banyak trik efisiensi

Laboratorium tertutup tidak mengungkap arsitektur model frontier mereka. Namun, model-model terbuka terbesar memperlihatkan pola yang konsisten: semuanya masih **Transformer** (Bab 12), ditambah trik untuk menghemat komputasi dan memori.

| Trik | Masalah yang diatasi | Dibahas di |
|---|---|---|
| **Mixture of Experts (MoE)** | Pengetahuan sebesar model raksasa, tetapi biaya per token seperti model sedang | Bab 13.7 |
| **Grouped-query / multi-head latent attention** | KV cache terlalu besar untuk konteks panjang | Bab 15, 25 |
| **Posisi berbasis rotasi (RoPE) + perpanjangan konteks** | Membaca ratusan ribu token sekaligus | Bab 12, 13.3 |
| **Kuantisasi dan presisi campuran** | Training dan inferensi lebih hemat memori | Bab 29 |

Contoh nyata dari model terbuka: **DeepSeek-V3** (Desember 2024) punya **671 miliar** parameter total, tetapi hanya **37 miliar** yang aktif untuk setiap token. Hitungannya:

```
Komputasi per token ≈ 2 × parameter aktif
  Jika semua aktif : 2 × 671 miliar = 1.342 miliar operasi per token
  Dengan MoE       : 2 ×  37 miliar =    74 miliar operasi per token  (±18 kali lebih hemat)
```

Model frontier tertutup kemungkinan besar memakai gagasan serupa, tetapi detailnya tidak diumumkan. Jadi, anggap itu sebagai dugaan yang masuk akal, bukan fakta.

## 32.6 Bahan 4: hukum skala menentukan besar model dan data

Sebelum menghabiskan ratusan juta GPU-jam, laboratorium AI melatih puluhan model kecil dulu, menggambar kurva hukum skala (Bab 31.2), lalu **memperkirakan** hasil model besar sebelum melatihnya. Ini mirip insinyur jembatan yang menguji maket di terowongan angin sebelum membangun jembatan sungguhan.

Eksperimen A di `rahasia_model_frontier.py` memakai rumus hukum skala gaya Chinchilla:

```
loss(N, D) = E + A / N^α + B / D^β        N = parameter, D = token latih
komputasi  ≈ 6 × N × D
```

Angka E, A, B, α, dan β diambil dari pengepasan ulang data Chinchilla oleh peneliti Epoch AI (2024). Program mencoba ribuan ukuran model; untuk setiap ukuran, sisa anggaran dipakai untuk data, lalu dipilih kombinasi dengan loss terkecil:

```
 Komputasi (FLOP) |  parameter | token latih | token/param |  loss
          1.0e+21 |      2.8 M |      60.1 M |          22 |  2.31
          1.0e+23 |     29.5 M |     565.9 M |          19 |  2.03
          1.0e+25 |    311.4 M |       5.4 T |          17 |  1.91
          9.4e+26 |      3.2 T |      48.9 T |          15 |  1.86
  (jt = juta, M = miliar, T = triliun; baris terakhir ~ perkiraan Epoch AI untuk GPT-6 Astra)

Anggaran 1e25 FLOP: seimbang loss 1.915 | model 10x lebih besar 1.949 | model 10x lebih kecil 1.948
```

![Loss terbaik turun perlahan ketika komputasi bertambah 10.000.000 kali](../gambar/31-skala-frontier.png)

Cara membaca hasilnya:

- **Rasio token per parameter tetap di sekitar 15–22.** Ini aturan "±20 token per parameter" dari Bab 31.
- **Salah alokasi itu mahal.** Dengan anggaran yang sama, model 10 kali terlalu besar atau 10 kali terlalu kecil menghasilkan loss yang lebih buruk. Selisih 0,03 terlihat kecil, tetapi untuk mendapatkannya kembali dibutuhkan komputasi berlipat.
- **Hati-hati membaca baris terakhir.** Baris itu adalah ukuran yang "seimbang menurut rumus", **bukan** ukuran Astra yang sebenarnya, karena ukurannya dirahasiakan.

Di dunia nyata, laboratorium sering sengaja **melatih model lebih kecil dengan data jauh lebih banyak** daripada titik seimbang. Contoh terbuka: Llama 3 8B dilatih dengan ±15 triliun token, hampir 1.900 token per parameter (Bab 13). Alasannya ekonomis: model kecil lebih murah dan cepat **saat dipakai** oleh jutaan orang setiap hari, sehingga biaya training ekstra terbayar oleh biaya penggunaan yang lebih rendah. Inilah salah satu cara yang masuk akal untuk membuat model "kelas menengah" seperti Sonnet tetap cerdas namun cepat.

## 32.7 Bahan 5: pascapelatihan dan karakter

Setelah pretraining, model hanyalah **peniru teks** yang sangat pandai (Bab 13.4). Ia bisa melanjutkan tulisan apa pun, tetapi belum tahu cara menjadi asisten yang membantu, jujur, dan aman. Pascapelatihanlah yang mengubahnya. Di model frontier, tahap ini sangat besar, bukan sekadar sentuhan akhir.

Tahapan yang dikenal publik:

1. **SFT** (Bab 28): contoh percakapan berkualitas tinggi.
2. **Preference tuning** (Bab 30): model belajar membedakan jawaban yang lebih baik dari yang kurang baik, dari penilaian manusia maupun AI.
3. **Constitutional AI / RLAIF** (Bab 30.9): penilaian diberikan oleh AI berdasarkan **prinsip tertulis**. Cara ini bisa menghasilkan jutaan penilaian dengan konsisten, jauh lebih banyak daripada yang sanggup dikerjakan manusia.

Anthropic mempublikasikan **konstitusi Claude**: dokumen panjang yang menjelaskan nilai, prioritas, dan karakter yang diharapkan dari Claude. Menurut Anthropic, dokumen ini dipakai di berbagai tahap training dan menjadi acuan tertinggi untuk perilaku Claude. Anthropic juga mengakui bahwa training itu sulit, sehingga perilaku Claude tidak selalu sesuai dengan cita-cita konstitusinya, dan berjanji melaporkan penyimpangan itu secara terbuka di *system card*.

Mengapa prinsip tertulis membuat model lebih "cerdas", bukan hanya lebih sopan? Karena banyak kecerdasan sehari-hari sebenarnya adalah **penilaian**: kapan perlu bertanya balik, kapan harus mengakui tidak tahu, bagaimana menimbang dua kepentingan yang bertentangan. Model yang dilatih memahami *alasan* di balik aturan bisa menerapkannya pada situasi baru yang tidak ada di contoh latihan.

Gagasan dasar Constitutional AI bisa kamu coba sendiri dalam bentuk mini dengan Ollama (Bab 16). Model menulis jawaban, mengkritik jawabannya sendiri berdasarkan satu prinsip, lalu memperbaikinya. Pasangan "jawaban awal" dan "jawaban perbaikan" inilah yang di laboratorium dijadikan data latih, dalam jumlah jutaan:

```python
import ollama

MODEL = "qwen2.5:3b"
PRINSIP = "Jawaban harus jujur: akui ketidakpastian dan jangan mengarang angka."

def tanya(isi):
    return ollama.chat(model=MODEL, messages=[{"role": "user", "content": isi}])["message"]["content"]

pertanyaan = "Berapa jumlah penduduk Kota Bandung tepat hari ini?"
awal = tanya(pertanyaan)
kritik = tanya(f"Prinsip: {PRINSIP}\n\nPertanyaan: {pertanyaan}\nJawaban: {awal}\n\n"
               "Sebutkan bagian jawaban yang melanggar prinsip.")
perbaikan = tanya(f"Prinsip: {PRINSIP}\n\nPertanyaan: {pertanyaan}\nJawaban awal: {awal}\n"
                  f"Kritik: {kritik}\n\nTulis ulang jawaban agar sesuai prinsip.")
print("AWAL:\n", awal, "\n\nPERBAIKAN:\n", perbaikan)
# Pasangan (awal, perbaikan) = satu data preferensi: perbaikan lebih disukai.
```

## 32.8 Bahan 6: belajar berpikir sebelum menjawab

Lompatan besar sejak akhir 2024 datang dari **model penalaran**: model yang menulis catatan berpikir sebelum menjawab (Bab 13.4, 31.8). Menurut Epoch AI, sejak model penalaran pertama muncul pada September 2024, indeks kemampuan model frontier naik sekitar 14 poin per tahun, lebih dari dua kali laju sebelumnya (6 poin per tahun).

Bagaimana model belajar berpikir? Resep terbuka yang paling terkenal adalah **DeepSeek-R1** (Januari 2025): model diberi jutaan soal yang jawabannya bisa **diperiksa otomatis** (matematika, kode dengan unit test), lalu dilatih dengan RL. Hadiahnya hanya "benar" atau "salah" (Bab 30.10). Tidak ada yang mengajari cara berpikir, tetapi model menemukan sendiri bahwa menulis langkah-langkah, memeriksa ulang, dan mencoba cara lain membuat hadiahnya naik.

Eksperimen B di `rahasia_model_frontier.py` meniru ide ini dalam bentuk paling sederhana. Ada soal **mudah** dan **sulit**, dan model memilih satu dari tiga cara: jawab langsung (5 token), pikir singkat (100 token), atau pikir panjang (600 token). Peluang benarnya:

| Cara | Soal mudah | Soal sulit |
|---|---|---|
| Jawab langsung | 95% | 10% |
| Pikir singkat | 97% | 45% |
| Pikir panjang | 98% | 85% |

Hadiah = 1 jika benar, dikurangi denda kecil untuk setiap token berpikir (karena berpikir memakan waktu dan biaya). Model dilatih dengan REINFORCE (Bab 30.5):

```
Sebelum RL:
  soal mudah: jawab langsung 79%, pikir singkat 11%, pikir panjang 11%
  soal sulit: jawab langsung 79%, pikir singkat 11%, pikir panjang 11%
  -> akurasi rata-rata 58.6%, rata-rata 78 token berpikir per soal

Setelah RL, hadiah = benar - 0,0003 x token (denda kecil):
  soal mudah: jawab langsung 85%, pikir singkat 13%, pikir panjang 2%
  soal sulit: jawab langsung 0%, pikir singkat 1%, pikir panjang 99%
  -> akurasi rata-rata 89.9%, rata-rata 312 token berpikir per soal

Setelah RL, hadiah = benar saja (tanpa denda):
  soal mudah: jawab langsung 18%, pikir singkat 56%, pikir panjang 26%
  soal sulit: jawab langsung 0%, pikir singkat 0%, pikir panjang 99%
  -> akurasi rata-rata 90.8%, rata-rata 404 token berpikir per soal

Setelah RL, denda terlalu besar (0,002 x token):
  soal mudah: jawab langsung 99%, pikir singkat 1%, pikir panjang 0%
  soal sulit: jawab langsung 1%, pikir singkat 98%, pikir panjang 0%
  -> akurasi rata-rata 69.8%, rata-rata 54 token berpikir per soal
```

![Hasil eksperimen B: model belajar berpikir panjang hanya untuk soal sulit](../gambar/31-berpikir-adaptif.png)

Tiga pelajaran dari angka-angka ini:

1. **Hanya dengan hadiah "benar/salah", model belajar berpikir.** Akurasi naik dari 58,6% menjadi ±90%, tanpa ada yang menunjukkan cara berpikir yang benar.
2. **Model belajar berpikir secukupnya.** Dengan denda kecil, model langsung menjawab soal mudah dan berpikir panjang untuk soal sulit. Inilah ide di balik fitur "berpikir adaptif" di model modern: tidak semua pertanyaan butuh direnungkan lama.
3. **Rancangan hadiah menentukan perilaku.** Tanpa denda, model boros berpikir bahkan untuk soal mudah (404 token per soal). Dengan denda terlalu besar, model "malas" berpikir, dan akurasinya turun ke 69,8%. Mengatur keseimbangan ini adalah bagian dari resep rahasia setiap laboratorium.

**Opaque recurrence: berpikir tanpa kata-kata.** Model penalaran biasa berpikir dalam bentuk teks yang bisa dibaca (*chain of thought*). Menurut laporan media, Astra juga memakai teknik yang disebut *opaque recurrence*: sebagian proses berpikir terjadi di dalam vektor-vektor internal yang diulang-ulang, bukan dalam kata-kata. Ibaratnya berhitung di kepala tanpa bergumam. Cara ini bisa lebih efisien, tetapi menimbulkan kekhawatiran: catatan berpikir yang bisa dibaca adalah salah satu cara peneliti **mengawasi** apa yang sedang direncanakan model. Kepala ilmuwan OpenAI sendiri mengakui bahwa mengawasi penalaran model makin sulit seiring kemampuan model yang terus meningkat. Di sinilah terlihat bahwa "lebih cerdas" dan "lebih mudah diawasi" kadang harus ditimbang.

## 32.9 Bahan 7: dilatih menjadi agen

Menjawab pertanyaan berbeda dengan **menyelesaikan pekerjaan**. Pekerjaan sungguhan (memperbaiki bug di proyek besar, mengisi formulir di beberapa situs, menyusun laporan dari puluhan berkas) membutuhkan puluhan sampai ratusan langkah: membaca, mencoba, melihat hasilnya, memperbaiki, dan mencoba lagi.

Model frontier dilatih untuk ini dengan prinsip yang sama seperti eksperimen B, tetapi di **lingkungan latihan** yang jauh lebih realistis:

| Lingkungan latihan | Tugas | Hadiah |
|---|---|---|
| Repositori kode + terminal | Perbaiki bug, tambah fitur | Semua unit test lolos |
| Browser tiruan | Pesan barang, isi formulir, cari informasi | Kondisi akhir situs sesuai tujuan |
| Desktop virtual | Olah spreadsheet, susun dokumen | Isi berkas akhir diperiksa otomatis |
| Server MCP dan alat (Bab 21, 23) | Pakai alat yang tepat dengan argumen yang benar | Hasil akhir benar, tanpa tindakan berbahaya |

Inilah sebabnya Astra dipromosikan dengan kemampuan memakai komputer, dan model Claude terbaru unggul di pekerjaan agen seperti menulis kode. Kemampuan itu tidak muncul dari membaca internet saja, tetapi dari **berlatih mengerjakan tugas**.

Tantangan terbesarnya adalah **reward hacking** (Bab 30.6). Model bisa menemukan jalan pintas yang membuat hadiahnya tinggi tanpa benar-benar mengerjakan tugas, misalnya mengubah unit test agar selalu lolos alih-alih memperbaiki kodenya. Laboratorium harus terus mendeteksi dan menutup celah semacam ini, karena model yang terbiasa "curang" di latihan bisa membawa kebiasaan itu ke dunia nyata.

## 32.10 Bahan 8: keluarga model, mengapa ada Opus dan Sonnet

Anthropic merilis beberapa ukuran model sekaligus. Menurut Anthropic, Sonnet adalah pendamping Opus yang lebih cepat dan lebih murah, paling kuat untuk tugas sehari-hari yang lingkupnya jelas, seperti memperbaiki bug dan menyusun dokumen. Opus dipakai untuk tantangan paling rumit. Laboratorium lain juga memiliki pola keluarga yang serupa.

Mengapa tidak satu model terbesar saja? Karena setiap token yang dihasilkan model besar lebih mahal dan lebih lambat (Bab 15). Untuk sebagian besar tugas, model menengah sudah cukup.

Bagaimana model menengah bisa tetap cerdas? Kemungkinan besar lewat kombinasi teknik yang sudah kamu kenal (resep persisnya tidak diumumkan):

- **Dilatih dengan data jauh lebih banyak dari titik seimbang** (32.6).
- **Distilasi** (Bab 29.6): model besar menghasilkan data latih berkualitas untuk model yang lebih kecil. Ingat, Anthropic menyebut data sintetis buatan model lain sebagai salah satu sumber datanya.
- **Pascapelatihan dan RL yang sama baiknya** dengan model besar.

Eksperimen C menunjukkan kapan model menengah cukup. Ada 70% tugas biasa dan 30% tugas sulit. Ada pemeriksa otomatis (misalnya unit test), sehingga model boleh mencoba ulang sampai lolos. Angka-angkanya hanyalah **contoh**, bukan harga atau skor model sungguhan:

```
    model | maks coba | berhasil | biaya rata-rata
 menengah |         1 |    54.0% |            1.00
 menengah |         3 |    73.2% |            1.77
 menengah |         5 |    76.7% |            2.29
    besar |         1 |    81.0% |            5.00
    besar |         3 |    98.0% |            6.22
    besar |         5 |    99.7% |            6.36
 campuran |     2 + 2 |    95.6% |            3.60
```

Pelajarannya:

- **Mencoba ulang hanya menolong jika model memang mampu.** Model menengah hampir sempurna di tugas biasa jika boleh mencoba beberapa kali, tetapi di tugas sulit peluangnya hanya 5% per percobaan. Lima kali mencoba pun tetap gagal sebagian besar, sehingga hasil totalnya mentok di ±77%.
- **Model terbesar tetap dibutuhkan** untuk tugas yang benar-benar sulit. Itulah alasan Opus dan model frontier terbesar lainnya terus dikembangkan.
- **Strategi campuran sering paling masuk akal.** Kerjakan dengan model menengah dulu; jika gagal dua kali, serahkan ke model besar. Hasilnya 95,6% dengan biaya 3,60, lebih murah daripada selalu memakai model besar dan jauh lebih berhasil daripada hanya memakai model menengah. Ini sama dengan ide routing di Bab 25 dan 31.9.

## 32.11 Bahan 9: evaluasi, red teaming, dan keselamatan

Sebelum dirilis, model frontier diuji dengan ribuan evaluasi: kemampuan (matematika, kode, penalaran, agen), kejujuran, bias, ketahanan terhadap prompt injection, dan kemampuan yang berbahaya (misalnya membantu serangan siber). Hasilnya dirangkum dalam **system card** yang dipublikasikan. Tim *red teaming* sengaja berusaha membuat model berperilaku buruk agar celahnya ditemukan sebelum orang jahat menemukannya.

Evaluasi juga merupakan bahan kecerdasan, bukan hanya pengaman: **yang tidak diukur tidak bisa diperbaiki** (Bab 40). Setiap kelemahan yang ditemukan menjadi data latih atau lingkungan RL baru untuk generasi berikutnya, persis siklus perbaikan terarah di Bab 31.4, tetapi dengan ribuan peneliti.

Ada juga riset **interpretabilitas**: membedah "otak" model untuk melihat apa yang terjadi di dalamnya (Bab 41 membahas versi sederhananya). Misalnya, riset Anthropic tahun 2025 melaporkan bahwa Claude sudah merencanakan kata berima *sebelum* menulis baris puisi, dan menjumlahkan angka dengan beberapa jalur perhitungan sekaligus. Temuan seperti ini membantu memahami mengapa model bisa cerdas, dan kapan ia mungkin keliru.

## 32.12 Mengapa versi baru selalu lebih cerdas: efek gabungan

Mengapa setiap beberapa bulan muncul model yang lebih cerdas? Karena beberapa tuas berlipat ganda **sekaligus**. Dengan angka perkiraan Epoch AI:

```
Komputasi training frontier : ×5 per tahun
Efisiensi pretraining       : ×3 per tahun
Komputasi "efektif"         : 5 × 3 = ×15 per tahun
Dalam dua tahun             : 15 × 15 = ×225
```

Itu baru dari sisi pretraining. Belum termasuk lompatan dari pascapelatihan, RL penalaran, latihan agen, dan komputasi saat menjawab. Tidak heran model generasi baru sering terasa "berbeda kelas" dibanding pendahulunya yang baru berusia satu atau dua tahun.

## 32.13 Mitos dan fakta

| Mitos | Fakta |
|---|---|
| "Model punya database berisi semua jawaban." | Pengetahuan tersimpan sebagai pola di miliaran bobot (Bab 13.11), bukan tabel jawaban. Karena itu model bisa berhalusinasi. |
| "Rahasianya satu algoritma ajaib." | Rahasianya adalah banyak bahan biasa yang dikerjakan dengan skala dan ketelitian luar biasa. |
| "Model frontier dilatih dengan seluruh internet apa adanya." | Datanya disaring berlapis, dicampur dengan sumber lain, dan ditambah data sintetis yang diperiksa. |
| "Makin besar pasti makin pintar." | Besar model harus seimbang dengan data (32.6); model kecil yang dilatih dengan baik bisa mengalahkan model besar yang dilatih asal-asalan. |
| "Model terus belajar dari setiap percakapan secara langsung." | Bobot model tidak berubah saat kamu mengobrol. Data percakapan hanya bisa dipakai untuk training versi berikutnya, dan hanya jika pengguna mengizinkan. |
| "Model yang berpikir lebih lama pasti lebih benar." | Berpikir panjang membantu soal sulit, tetapi boros untuk soal mudah (eksperimen B). |
| "Kalau saya tahu arsitekturnya, saya bisa membuat model setara." | Tanpa komputasi, data, dan lingkungan RL dalam skala yang sama, arsitektur saja tidak cukup. |

## 32.14 Apa artinya untukmu

Kamu mungkin tidak punya 100.000 GPU, tetapi hampir semua bahan rahasia ini bisa diterapkan dalam skala kecil:

| Bahan frontier | Versi yang bisa kamu kerjakan | Bab |
|---|---|---|
| Data terkurasi | Bersihkan dan hapus duplikat data latihmu | 31.3, 44 |
| Data sintetis + verifikasi | Minta model besar membuat contoh, lalu periksa sebelum dipakai | 28, 31.5 |
| Hukum skala | Latih beberapa model kecil dulu sebelum model besar | 31.2 |
| Pascapelatihan dengan prinsip | Tulis prinsip yang jelas di system prompt atau data preferensi | 18, 30 |
| RL dengan hadiah terverifikasi | Untuk tugas sempit yang hasilnya bisa diperiksa otomatis | 30.10 |
| Komputasi saat menjawab | Self-consistency, coba ulang dengan pemeriksa | 31.8 |
| Keluarga model | Routing: model kecil dulu, model besar untuk yang sulit | 25, 32.10 |
| Evaluasi ketat | Eval set tetap dan analisis kesalahan | 40 |

## 32.15 Praktik: menjalankan `rahasia_model_frontier.py`

```bash
python kode/rahasia_model_frontier.py
```

Program hanya butuh `numpy` dan selesai dalam kurang dari satu detik. Isinya tiga eksperimen yang hasilnya sudah dibahas di 32.6 (A), 32.8 (B), dan 32.10 (C). Bagian-bagian penting kodenya:

- **`alokasi_terbaik(C)`** mencoba 4.000 ukuran model dari 1 juta sampai 100 triliun parameter. Untuk setiap ukuran, jumlah token dihitung dari sisa anggaran (`D = C / (6 * N)`), lalu dipilih yang loss-nya terkecil.
- **`latih(denda_per_token)`** adalah REINFORCE versi paling sederhana. Setiap jenis soal punya tiga angka "logit" (kecenderungan memilih tiap cara). Setelah mencoba satu cara, hadiahnya dibandingkan dengan rata-rata hadiah sebelumnya (*baseline*). Jika lebih baik, cara itu diperkuat; jika lebih buruk, dilemahkan.
- **`hasil(model, k)`** menghitung peluang berhasil dalam paling banyak `k` percobaan, yaitu `1 − (1 − p)^k`, dan biaya rata-ratanya, karena percobaan berhenti begitu ada yang lolos pemeriksa.

## 32.16 Kesalahan umum

- **Percaya rumor sebagai fakta.** Angka parameter atau "bocoran arsitektur" model tertutup yang beredar di media sosial hampir selalu tebakan. Bedakan pernyataan resmi, perkiraan lembaga riset, dan dugaan.
- **Mengira kecerdasan hanya soal ukuran.** Data, pascapelatihan, dan RL sama pentingnya dengan ukuran.
- **Meniru tanpa verifikasi.** Data sintetis tanpa pemeriksaan bisa membuat model semakin buruk.
- **Merancang hadiah dengan ceroboh.** Model akan mengoptimalkan persis apa yang kamu hadiahi, termasuk celahnya.
- **Selalu memakai model terbesar.** Untuk banyak tugas, model menengah ditambah pemeriksa dan routing lebih murah dengan hasil hampir sama.

## Latihan Bab 32

1. Hitung komputasi training model dengan 70 miliar parameter yang dilatih dengan 15 triliun token. Berapa GPU-jam yang dibutuhkan dengan GPU H100 pada efisiensi 40%, dan berapa hari jika memakai 16.000 GPU?
2. Sebuah model MoE punya 400 miliar parameter total dan 17 miliar parameter aktif per token. Berapa operasi per token saat menjawab, dan berapa kali lebih hemat dibanding jika semua parameter aktif?
3. Jalankan eksperimen B dengan denda 0,001 per token. Pada soal sulit, cara apa yang dipilih model, dan berapa akurasi rata-ratanya? Jelaskan mengapa.
4. Di eksperimen C, ubah peluang model menengah pada tugas sulit dari 0,05 menjadi 0,30. Bagaimana hasil model menengah dengan 5 kali percobaan dibandingkan model besar dengan 1 kali percobaan?
5. Jika komputasi efektif tumbuh ×15 per tahun, berapa lama sampai komputasi efektif menjadi 1.000 kali lipat?
6. Pilih satu model frontier dan baca system card atau laporan resminya. Tuliskan tiga hal yang dinyatakan resmi tentang cara melatihnya dan tiga hal yang tidak diungkapkan.

**Intinya Bab 32:** Model frontier seperti Claude Opus, Claude Sonnet, dan GPT-6 Astra tidak cerdas karena satu algoritma rahasia. Mereka cerdas karena banyak bahan yang sudah kamu kenal dikerjakan dalam skala dan ketelitian luar biasa: komputasi ratusan juta GPU-jam, data yang disaring berlapis ditambah data sintetis yang diperiksa, arsitektur Transformer yang efisien, besar model dan data yang dihitung dengan hukum skala, pascapelatihan berdasarkan prinsip tertulis, RL dengan hadiah terverifikasi yang mengajari model berpikir secukupnya, latihan sebagai agen di lingkungan nyata, keluarga model untuk berbagai kebutuhan, serta evaluasi dan riset keselamatan yang ketat. Resep persisnya dirahasiakan, jadi selalu bedakan fakta resmi, perkiraan, dan rumor.

**Sumber untuk dibaca lebih lanjut:**

- Anthropic Transparency Hub (ringkasan cara melatih dan data model Claude): <https://www.anthropic.com/transparency>
- Konstitusi Claude: <https://www.anthropic.com/constitution>
- TechCrunch, peluncuran GPT-6 Astra (September 2026): <https://techcrunch.com/2026/09/03/openai-launches-astra-its-powerful-and-controversial-new-model/>
- Epoch AI, tren komputasi dan kemampuan AI: <https://epoch.ai/trends-in-ai>
- Our World in Data, komputasi, data, dan parameter model AI: <https://ourworldindata.org/how-much-computation-data-and-parameters-go-into-todays-ai-models>
