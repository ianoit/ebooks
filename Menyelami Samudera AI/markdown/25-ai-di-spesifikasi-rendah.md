# Bab 25 — AI di Komputer Spesifikasi Rendah: Hemat Sumber Daya, Hasil Tetap Maksimal

> **Tingkat:** Menengah · **Prasyarat:** Bab 15–16 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak

Tidak semua orang punya GPU mahal. Kabar baiknya, dengan pilihan yang tepat, laptop biasa dengan RAM 8–16 GB pun bisa menjalankan LLM yang berguna: merangkum dokumen, menjawab pertanyaan dari SOP kantor, membantu menulis kode, atau mengekstrak data dari teks.

Bab ini merangkum semua yang sudah kamu pelajari (GPU dan memori di Bab 15, Ollama di Bab 16, prompt di Bab 18, RAG di Bab 20) menjadi satu panduan praktis: **bagaimana memilih, mengatur, dan memakai model agar hasilnya maksimal di perangkat yang terbatas.**

## 25.1 Tiga hal yang menentukan segalanya

Ingat kembali Bab 15:

| Faktor | Menentukan | Cara mengendalikannya |
|---|---|---|
| **Kapasitas memori** (RAM/VRAM) | Model sebesar apa yang **muat** | Pilih ukuran model dan tingkat kuantisasi |
| **Bandwidth memori** | Seberapa **cepat** model menulis | Model lebih kecil = lebih cepat; usahakan model muat seluruhnya di GPU |
| **Cara memakai model** | Seberapa **bagus** hasilnya | Prompt yang tepat, RAG, tugas yang sempit, output terstruktur |

Faktor ketiga sering dilupakan, padahal paling murah. Model 3B yang diberi tugas sempit, contoh yang jelas, dan dokumen yang relevan sering mengalahkan model 70B yang diberi pertanyaan asal-asalan tanpa konteks.

**Analogi:** mahasiswa tingkat awal yang boleh membuka buku catatan yang tepat (RAG), diberi soal yang jelas, dan diberi contoh jawaban, sering menjawab lebih baik daripada profesor yang ditanya mendadak tentang aturan internal kantormu yang tidak pernah ia baca.

## 25.2 Kenali perangkatmu

Sebelum memilih model, periksa tiga hal:

| Yang diperiksa | Windows | macOS | Linux |
|---|---|---|---|
| Kapasitas RAM | Task Manager → Performance → Memory | Menu Apple → About This Mac | `free -h` |
| GPU & VRAM | Task Manager → Performance → GPU ("Dedicated GPU memory") | Mac chip Apple: GPU memakai RAM yang sama | `nvidia-smi` |
| Jenis RAM (perkiraan bandwidth) | Task Manager → Memory ("Speed") | Lihat spesifikasi chip | `sudo dmidecode -t memory` |

Perkiraan bandwidth (dibulatkan):

| Memori | Bandwidth kira-kira |
|---|---|
| RAM DDR4 dua kanal (dua keping RAM) | 40–50 GB/detik |
| RAM DDR4 satu kanal (satu keping) | 20–25 GB/detik |
| RAM DDR5 dua kanal | 70–100 GB/detik |
| Mac chip Apple (varian dasar sampai Max/Ultra) | 100–800 GB/detik |
| GPU kelas menengah | 250–450 GB/detik |
| GPU kelas atas | 900–1.800 GB/detik |

**Tips murah yang sering terlewat:** jika laptopmu hanya memakai **satu keping RAM**, menambah keping kedua yang sama (menjadi *dual channel*) bisa **menggandakan** bandwidth, sehingga LLM berjalan hampir dua kali lebih cepat di CPU.

## 25.3 Peta pilihan model per kelas perangkat

![Memilih ukuran model berdasarkan memori yang tersedia](../gambar/19-pilih-model.png)

| Perangkat | Model yang realistis (Q4_K_M) | Perkiraan kecepatan menulis | Cocok untuk |
|---|---|---|---|
| RAM 8 GB, tanpa GPU | 1,5B–4B | ±10–20 token/detik | Ringkasan, klasifikasi, ekstraksi, RAG sederhana, tanya-jawab singkat |
| RAM 16 GB, tanpa GPU | 7B–8B | ±8–12 token/detik | Asisten umum, RAG dokumen kantor, bantuan menulis |
| GPU 6–8 GB | 7B–8B (seluruhnya di GPU) | ±30–50 token/detik | Semua di atas, jauh lebih responsif |
| GPU 12–16 GB / Mac 32 GB | 12B–14B | ±15–40 token/detik | Penalaran lebih baik, kode, dokumen panjang |
| GPU 24 GB+ / Mac 64 GB+ | 24B–32B (bahkan 70B di Mac besar) | bervariasi | Mendekati kualitas model komersial untuk banyak tugas |

Contoh perintah Ollama (nama model terus diperbarui; cek daftar model di situs Ollama):

```
ollama run qwen2.5:3b          # ±2 GB, untuk RAM 8 GB
ollama run llama3.2:3b         # alternatif ukuran sama, coba bandingkan
ollama run qwen2.5:7b          # ±5 GB, untuk RAM 16 GB atau GPU 8 GB
ollama run qwen2.5:14b         # ±9 GB, untuk GPU 12 GB ke atas
```

Hitung sendiri untuk perangkatmu dengan kalkulator dari Bab 15:

```
python kode/kalkulator_memori_ai.py --memori 8 --bandwidth 45
```
```
Memori yang bisa dipakai model: 5.0 GB, bandwidth ±45.0 GB/detik, konteks 4096 token

Model           Kuant.   Memori   Perkiraan kecepatan
Qwen2.5-3B        Q8_0     3.9G           8.2 token/detik
Qwen2.5-3B      Q5_K_M     2.9G          12.3 token/detik
Qwen2.5-3B      Q4_K_M     2.5G          14.4 token/detik
...
```

Program menyisakan 3 GB untuk sistem operasi dan aplikasi lain (bisa diubah dengan `--sisa-os`). Di Windows dengan browser terbuka, sisa 3 GB pun kadang kurang; tutup aplikasi yang tidak perlu.

## 25.4 Memilih tingkat kuantisasi

Kuantisasi (cara kerjanya di Bab 29.4) mengecilkan model dengan menyimpan bobot memakai lebih sedikit bit.

| Tingkat | Ukuran (model 7B) | Kualitas dibanding aslinya | Kapan dipakai |
|---|---|---|---|
| F16 | ±15 GB | 100% (acuan) | Jarang perlu untuk penggunaan pribadi |
| Q8_0 | ±8 GB | Hampir tidak bisa dibedakan | Jika memori berlebih |
| Q5_K_M | ±5,4 GB | Sangat dekat | Pilihan seimbang jika masih muat |
| **Q4_K_M** | **±4,7 GB** | **Sedikit turun, umumnya tidak terasa** | **Pilihan standar** |
| Q3_K_M | ±3,8 GB | Mulai terasa turun | Hanya jika terpaksa, untuk model ≥7B |
| Q2_K | ±3 GB | Turun cukup banyak | Hindari, kecuali untuk model sangat besar |

**Aturan praktis yang paling penting:**

1. **Model lebih besar dengan Q4 biasanya lebih pintar daripada model lebih kecil dengan Q8.** Misalnya, 7B-Q4 (±4,7 GB) umumnya lebih baik daripada 3B-Q8 (±3,3 GB), selama memorinya cukup.
2. **Jangan turun di bawah Q4 untuk model kecil** (di bawah 7B). Model kecil punya "cadangan" pengetahuan yang lebih sedikit, sehingga lebih rusak oleh kuantisasi.
3. **Model pengolah kode dan matematika** lebih sensitif terhadap kuantisasi. Untuk tugas ini, coba Q5/Q6 jika muat.
4. Selalu **uji dengan soal-soalmu sendiri** (25.10). Aturan di atas hanyalah titik awal.

## 25.5 Tujuh cara agar model kecil memberi hasil maksimal

**1. Persempit tugasnya.** Model kecil lemah untuk "lakukan apa saja", tetapi bisa sangat bagus untuk satu tugas yang jelas. Pecah pekerjaan besar menjadi beberapa langkah kecil (*prompt chaining*, Bab 18.3).

**2. Pakai prompt yang cocok untuk model kecil** (Bab 18.10): instruksi pendek dan langsung, 2–3 contoh (few-shot), instruksi terpenting di akhir, temperature rendah.

**3. Berikan pengetahuan lewat RAG, bukan berharap model "tahu".** Model kecil menyimpan lebih sedikit fakta dan lebih mudah berhalusinasi. Dengan RAG (Bab 20), model cukup **membaca dan merangkum** dokumen yang relevan, tugas yang bisa dikerjakan model kecil dengan baik.

**4. Paksa format output.** Gunakan fitur structured output (`format` dengan skema JSON di Ollama, Bab 16.7) daripada hanya meminta "jawab dalam JSON". Model kecil sering melenceng dari format; fitur ini menjamin format yang benar.

**5. Pakai model khusus untuk tugas khusus.** Model coder kecil untuk kode, model embedding kecil untuk pencarian, model vision kecil untuk membaca gambar. Model khusus 3B sering lebih baik daripada model umum 7B di bidangnya.

**6. Fine-tune untuk tugas yang sangat sempit dan berulang** (Bab 28). Model 1,5B–3B yang di-fine-tune dengan 1.000 contoh untuk satu tugas (misalnya mengekstrak data faktur) bisa menyamai model yang jauh lebih besar untuk tugas itu, sekaligus jauh lebih cepat.

**7. Gunakan *routing*.** Model lokal kecil menangani sebagian besar permintaan yang mudah; hanya permintaan yang sulit (misalnya model kecil tidak yakin, atau pertanyaannya rumit) yang diteruskan ke model besar atau API. Cara ini menghemat biaya sekaligus menjaga kualitas.

## 25.6 Mengatur konteks dan memori dengan cermat

**Panjang konteks memakan memori.** Ingat KV cache (Bab 15.9): setiap token di konteks butuh memori. Jangan memasang `num_ctx` sangat besar jika tidak perlu.

| Kebutuhan | `num_ctx` yang wajar |
|---|---|
| Chat singkat, klasifikasi, ekstraksi | 2.048–4.096 |
| RAG dengan 3–5 potongan dokumen | 4.096–8.192 |
| Merangkum dokumen panjang | 16.384+ (atau ringkas per bagian, lihat di bawah) |

Pengaturan Ollama yang membantu perangkat terbatas (lewat environment variable, Bab 16.10):

| Pengaturan | Efek |
|---|---|
| `OLLAMA_FLASH_ATTENTION=1` | Attention lebih hemat memori; diperlukan untuk kuantisasi KV cache |
| `OLLAMA_KV_CACHE_TYPE=q8_0` | KV cache 8-bit: memori konteks kira-kira setengahnya, penurunan kualitas sangat kecil |
| `OLLAMA_MAX_LOADED_MODELS=1` | Hanya satu model di memori pada satu waktu |
| `OLLAMA_NUM_PARALLEL=1` | Tidak menyiapkan memori untuk banyak permintaan bersamaan |

Dukungan setiap pengaturan bisa berbeda antarversi Ollama dan antarmodel; cek dokumentasi versi yang kamu pakai.

**Dokumen yang lebih panjang daripada konteks?** Gunakan pola **map-reduce**: potong dokumen menjadi bagian-bagian (misalnya per 2.000 token), ringkas setiap bagian, lalu ringkas gabungan ringkasan itu. Cara ini memungkinkan model dengan konteks kecil mengolah dokumen ratusan halaman.

## 25.7 Model sedikit terlalu besar? Offload sebagian ke GPU

Jika kamu punya GPU kecil (misalnya 4–6 GB) dan model tidak muat seluruhnya, Ollama dan llama.cpp bisa menaruh **sebagian lapisan di GPU dan sisanya di CPU**. Ollama melakukannya otomatis; `ollama ps` menunjukkan pembagiannya (misalnya `35%/65% CPU/GPU`).

Hal yang perlu dipahami:

- Kecepatan ditentukan oleh **bagian paling lambat**. Jika 35% lapisan dikerjakan CPU, kecepatannya bisa jauh lebih dekat ke kecepatan CPU daripada kecepatan GPU.
- Karena itu, **model yang sedikit lebih kecil tetapi muat 100% di GPU sering jauh lebih cepat** daripada model yang lebih besar dengan offloading. Contoh: GPU 8 GB menjalankan 7B-Q4 (100% GPU) jauh lebih cepat daripada 14B-Q4 (sebagian di CPU).
- Parameter `num_gpu` di Ollama (atau `-ngl` di llama.cpp) mengatur jumlah lapisan yang ditaruh di GPU, jika kamu ingin mengaturnya sendiri.

## 25.8 Trik mempercepat respons

| Trik | Mengapa bekerja |
|---|---|
| Pakai model lebih kecil atau kuantisasi lebih rendah | Data yang dibaca per token lebih sedikit (Bab 15.6) |
| Perpendek prompt dan system prompt | Di CPU, membaca prompt (prefill) juga lambat; prompt 3.000 token bisa butuh puluhan detik |
| Ambil lebih sedikit potongan RAG (misalnya 3, bukan 10) | Prompt lebih pendek, jawaban sering juga lebih fokus |
| Biarkan model tetap dimuat (`keep_alive`) | Memuat model 5 GB dari disk bisa butuh beberapa detik setiap kali |
| Pakai awalan prompt yang sama untuk banyak permintaan | Server LLM bisa menyimpan hasil membaca bagian awal yang sama (*prompt caching*) |
| Tampilkan jawaban secara streaming | Total waktu sama, tetapi pengguna bisa mulai membaca lebih cepat |
| Batasi panjang jawaban (`num_predict`) dan minta jawaban ringkas | Setiap token yang tidak ditulis menghemat waktu |
| Tutup aplikasi lain yang berat | Membebaskan RAM dan bandwidth memori |

**Speculative decoding** (topik lanjutan): model kecil yang sangat cepat menebak beberapa token sekaligus, lalu model besar memeriksa tebakan itu dalam satu langkah (seperti prefill yang cepat). Jika tebakannya benar, beberapa token selesai sekaligus. Hasilnya identik dengan model besar, tetapi lebih cepat. Fitur ini tersedia di beberapa server inferensi seperti llama.cpp dan vLLM.

## 25.9 RAG yang ringan

RAG sangat cocok untuk perangkat terbatas, asalkan komponennya juga ringan:

| Komponen | Pilihan ringan |
|---|---|
| Model embedding | Model kecil seperti `nomic-embed-text` di Ollama, atau `multilingual-e5-small` di sentence-transformers (ratusan MB, cepat di CPU) |
| Vector database | Chroma atau SQLite dengan ekstensi vektor; cukup untuk puluhan ribu potongan dokumen |
| LLM | Model 3B–8B dengan Q4_K_M |
| Pencarian | Hybrid (BM25 + embedding, Bab 19.5) membantu model embedding kecil menemukan kata kunci dan kode produk |

Proses membuat embedding untuk ribuan dokumen memang memakan waktu di CPU, tetapi **hanya dilakukan sekali** (dan setiap ada dokumen baru). Saat menjawab, sistem hanya membuat embedding untuk satu pertanyaan, sehingga cepat.

## 25.10 Mengukur: apakah hasilnya benar-benar "maksimal"?

"Terasa bagus" tidak cukup. Ukur **kecepatan dan kualitas** bersamaan dengan soal-soal dari pekerjaanmu sendiri. Program `kode/uji_model_lokal.py` membandingkan beberapa model sekaligus:

```
python kode/uji_model_lokal.py qwen2.5:3b llama3.2:3b qwen2.5:7b
```

Bagian terpentingnya:

```python
SOAL = [
    ("Berapa hasil 17 × 23? Jawab angkanya saja.", ["391"]),
    ("Apa ibu kota Provinsi Sulawesi Selatan? Jawab satu kata.", ["makassar"]),
    ...
]
```

- Setiap soal berisi pertanyaan dan **kata kunci yang wajib muncul** di jawaban yang benar. Cara menilai sederhana ini cukup untuk tugas berjawaban pasti. Untuk jawaban terbuka, gunakan rubrik atau LLM-as-a-judge (Bab 40).

```python
chat(model=model, messages=[...], options={"num_predict": 1})   # pemanasan
```

- Panggilan pertama memuat model ke memori. Panggilan ini tidak diukur, agar waktu muat tidak tercampur dengan kecepatan menjawab.

```python
token += r.eval_count or 0
detik_tulis += (r.eval_duration or 0) / 1e9
detik_baca += (r.prompt_eval_duration or 0) / 1e9
```

- Ollama melaporkan jumlah token yang ditulis (`eval_count`), lama menulis (`eval_duration`), dan lama membaca prompt (`prompt_eval_duration`) dalam **nanodetik**, sehingga dibagi 10⁹ untuk mendapat detik.
- Dua angka ini memisahkan dua tahap yang dijelaskan di Bab 15.6: membaca prompt dan menulis jawaban.

Contoh tampilan hasil (angkanya akan berbeda di komputermu):
```
Model                      Benar         Menulis   Baca prompt    Total
qwen2.5:3b                 4/5        15.2 tok/s       0.41 s    12.3 s
qwen2.5:7b                 5/5         7.9 tok/s       0.95 s    24.8 s
```

Cara mengambil keputusan: pilih model **terkecil** yang kualitasnya sudah memenuhi kebutuhan. Jika 3B sudah benar 48 dari 50 soal pekerjaanmu, tidak ada gunanya memakai 7B yang dua kali lebih lambat. Perluas daftar soal menjadi 30–50 soal agar hasilnya bisa dipercaya (Bab 40.10).

Kamu juga bisa melihat kecepatan langsung di terminal dengan `ollama run qwen2.5:3b --verbose`. Setelah menjawab, Ollama menampilkan statistik, termasuk `eval rate` (token per detik saat menulis).

## 25.11 Studi kasus: asisten SOP di laptop kantor RAM 8 GB

**Situasi:** kantor kecil ingin asisten tanya-jawab dari 40 dokumen SOP. Dokumen bersifat internal, jadi tidak boleh dikirim ke layanan luar. Perangkat: laptop RAM 8 GB, tanpa GPU, RAM DDR4 dua kanal.

**Langkah dan keputusan:**

| Keputusan | Pilihan | Alasan |
|---|---|---|
| LLM | Model 3B instruct, Q4_K_M (±2 GB) | Muat dengan sisa memori untuk sistem; perkiraan ±12–15 token/detik |
| Embedding | `nomic-embed-text` lewat Ollama | Kecil, berjalan di CPU |
| Pencarian | Hybrid (BM25 + embedding), top-3 | SOP banyak memakai nomor formulir dan istilah khusus |
| Konteks | `num_ctx` 4.096, KV cache q8_0 | 3 potongan + pertanyaan + jawaban muat dengan nyaman |
| Prompt | Pendek, wajib mengutip nomor SOP, wajib berkata "tidak ditemukan di SOP" bila tidak ada | Mengurangi halusinasi model kecil |
| Evaluasi | 40 pertanyaan nyata dari karyawan, dengan jawaban acuan | Mengukur sebelum dipakai |

**Hasil yang biasanya terjadi dan perbaikannya:**

- Versi pertama sering menjawab benar tetapi mengutip nomor SOP yang salah. **Perbaikan:** tampilkan nomor SOP dari **metadata** potongan dokumen secara otomatis, bukan meminta model menuliskannya.
- Pertanyaan yang memakai singkatan internal sering gagal ditemukan. **Perbaikan:** tambahkan daftar singkatan ke dokumen yang diindeks, dan perluas pertanyaan dengan singkatan tersebut sebelum pencarian.
- Pertanyaan rumit yang membutuhkan gabungan tiga SOP tetap sulit untuk model 3B. **Perbaikan:** arahkan pertanyaan seperti ini ke staf atau ke model yang lebih besar di server kantor (routing, 25.5).

**Pelajaran:** sebagian besar peningkatan datang dari **data, pencarian, dan desain prompt**, bukan dari memperbesar model.

## 25.12 Kesalahan umum

| Kesalahan | Akibat | Solusi |
|---|---|---|
| Langsung memakai model terbesar yang "muat" | Sistem operasi kehabisan memori, semua aplikasi menjadi lambat | Sisakan memori untuk sistem; pilih model terkecil yang cukup bagus |
| Memakai Q2/Q3 pada model kecil | Jawaban kacau dan sering salah | Untuk model di bawah 7B, gunakan minimal Q4_K_M |
| `num_ctx` sangat besar "untuk jaga-jaga" | Memori habis, model lebih lambat | Sesuaikan dengan kebutuhan (25.6) |
| Model hanya sebagian di GPU tanpa disadari | Lambat padahal punya GPU | Cek `ollama ps`; pilih model yang muat 100% di GPU |
| Menilai model dari satu-dua pertanyaan | Keputusan berdasarkan kebetulan | Uji dengan 30–50 soal nyata (25.10) |
| Berharap model kecil hafal banyak fakta | Halusinasi | Berikan fakta lewat RAG |
| Membuat model kecil mengerjakan semuanya dalam satu prompt panjang | Instruksi terlupa, format kacau | Pecah tugas; gunakan structured output |

## Latihan Bab 25

1. Periksa RAM, VRAM, dan jenis RAM komputermu (25.2). Lalu jalankan `kalkulator_memori_ai.py` dengan angka komputermu. Model apa yang direkomendasikan?
2. Jalankan model yang sama dengan dua tingkat kuantisasi (misalnya `qwen2.5:3b` dan `qwen2.5:3b-instruct-q8_0`) memakai `uji_model_lokal.py`. Seberapa besar perbedaan kecepatan dan kualitasnya?
3. Tambahkan 10 soal dari pekerjaanmu ke daftar `SOAL`. Model terkecil mana yang masih menjawab minimal 9 soal dengan benar?
4. Coba `num_ctx` 2.048 dan 16.384 untuk model yang sama, lalu lihat pemakaian memorinya dengan `ollama ps`. Berapa selisihnya?
5. Buat ringkasan dokumen 30 halaman dengan pola map-reduce (25.6) memakai model 3B.
6. Rancang (di atas kertas) sistem routing untuk kantormu: permintaan apa yang cukup dijawab model lokal kecil, dan apa yang harus diteruskan ke model yang lebih besar?

**Intinya Bab 25:** Di perangkat terbatas, memori menentukan model apa yang muat, bandwidth menentukan kecepatannya, dan cara memakai model menentukan kualitasnya. Pilih model terbesar yang muat dengan Q4_K_M, usahakan seluruhnya di GPU, atur panjang konteks secukupnya, lalu maksimalkan hasil dengan tugas yang sempit, prompt yang jelas, RAG, structured output, dan pengukuran dengan soal-soal nyata.
