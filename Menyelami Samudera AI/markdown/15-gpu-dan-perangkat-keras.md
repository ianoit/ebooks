# Bab 15 — GPU dan Perangkat Keras untuk AI

> **Tingkat:** Menengah · **Prasyarat:** Bab 13 · **Perkiraan waktu belajar:** ±3 jam · **Jalur Pemula:** tidak

Di Bab 8 kamu sudah menulis `model.to("cuda")`, dan di Bab 12–14 kamu sudah memahami cara kerja LLM sampai membangun Mini-GPT sendiri. Sebelum mulai menjalankan model sungguhan di bagian berikutnya, ada pertanyaan penting: apa sebenarnya GPU itu? Mengapa hampir semua orang yang serius belajar AI membicarakan GPU, VRAM, dan "kartu grafis"? Mengapa model AI besar tidak bisa jalan di laptop biasa, padahal laptop sekarang sudah sangat cepat?

Bab ini menjawab semua pertanyaan itu dari nol. Setelah membacanya, kamu akan bisa:

- menjelaskan **mengapa** AI butuh komputer kuat, lengkap dengan hitungannya;
- memahami **cara kerja GPU** dan mengapa ia jauh lebih cepat daripada CPU untuk AI;
- menghitung sendiri **berapa memori** yang dibutuhkan sebuah model;
- memperkirakan **seberapa cepat** model berjalan di komputermu;
- memilih perangkat (atau layanan cloud) yang tepat untuk kebutuhanmu.

## 15.1 Mengapa AI butuh komputer yang kuat?

Jawabannya sederhana: **AI melakukan perkalian dan penjumlahan dalam jumlah yang luar biasa banyak.**

Ingat Bab 5 dan Bab 7: sebuah neural network pada dasarnya adalah tumpukan **perkalian matriks**. Setiap bobot dikalikan dengan input, lalu hasilnya dijumlahkan. Mari hitung berapa banyak pekerjaannya.

**Aturan praktis:** untuk menghasilkan **satu token**, sebuah LLM melakukan kira-kira **2 operasi untuk setiap parameter** (satu perkalian dan satu penjumlahan).

| Model | Parameter | Operasi per token | Jawaban 500 token |
|---|---|---|---|
| Mini-GPT (Bab 14) | 0,81 juta | 1,6 juta | 0,8 miliar |
| Model 8B (misalnya Llama 3.1 8B) | 8 miliar | 16 miliar | **8 triliun** |
| Model 70B | 70 miliar | 140 miliar | 70 triliun |

Itu baru untuk **menjawab**. Untuk **melatih** model, aturan praktisnya:

```
operasi training ≈ 6 × jumlah_parameter × jumlah_token_data
```

(Angka 6 berasal dari: 2 untuk forward pass, dan sekitar 4 untuk backward pass, yaitu menghitung gradien.)

Model 8B yang dilatih dengan 15 triliun token membutuhkan:
```
6 × 8.000.000.000 × 15.000.000.000.000 ≈ 7,2 × 10²³ operasi
```

Angka ini sulit dibayangkan. Sebagai pembanding, CPU laptop yang cepat bisa melakukan sekitar beberapa ratus miliar operasi per detik. Dengan kecepatan itu, training tadi butuh **puluhan ribu tahun**. Dengan ribuan GPU pusat data yang bekerja bersamaan, waktunya menjadi beberapa minggu. Kartu model Llama 3 mencatat penggunaan sekitar 1,3 juta jam GPU kelas H100 untuk model 8B-nya.

Jadi ada **dua hal** yang membuat AI berat:

1. **Jumlah hitungan** yang sangat besar → butuh prosesor yang bisa menghitung sangat banyak sekaligus.
2. **Jumlah data (bobot)** yang sangat besar → butuh memori yang besar **dan cepat**.

Kedua hal inilah yang dikuasai oleh GPU.

## 15.2 CPU vs GPU: profesor vs ribuan siswa

**Analogi.** Bayangkan kamu harus mengoreksi **satu juta soal penjumlahan sederhana**.

- **Pilihan A:** 8 profesor matematika. Mereka sangat pintar, bisa mengerjakan soal apa pun, termasuk soal yang rumit dan berurutan. Tetapi jumlahnya hanya 8.
- **Pilihan B:** 10.000 siswa SD. Masing-masing hanya bisa penjumlahan sederhana, tetapi mereka bekerja **serentak**.

Untuk satu juta soal penjumlahan sederhana, pilihan B jauh lebih cepat. Untuk satu soal rumit yang langkahnya harus berurutan, pilihan A yang menang.

- **CPU** (Central Processing Unit) adalah para profesor: biasanya 4–32 **inti (core)** yang sangat pintar dan serbabisa. CPU cocok untuk menjalankan sistem operasi, browser, logika program yang penuh percabangan `if`, dan tugas yang harus berurutan.
- **GPU** (Graphics Processing Unit) adalah ribuan siswa: ribuan inti sederhana yang mengerjakan **instruksi yang sama pada data yang berbeda** secara bersamaan.

![CPU memiliki sedikit inti besar; GPU memiliki ribuan inti kecil yang bekerja serentak](../gambar/gpu-cpu-vs-gpu.png)

GPU awalnya dibuat untuk **gim**: menghitung warna jutaan piksel di layar, 60 kali per detik. Setiap piksel dihitung dengan rumus yang sama, hanya datanya berbeda. Ternyata pola ini **persis sama** dengan kebutuhan neural network. Sekitar tahun 2012, peneliti mulai melatih neural network dengan GPU (salah satu yang terkenal adalah AlexNet, Bab 9), dan sejak itu deep learning berkembang pesat.

## 15.3 Mengapa perkalian matriks sangat cocok untuk GPU

Lihat perkalian matriks sederhana ini:

```
[1 2]   [5 6]   [1×5 + 2×7   1×6 + 2×8]   [19 22]
[3 4] × [7 8] = [3×5 + 4×7   3×6 + 4×8] = [43 50]
```

Perhatikan: untuk menghitung angka **19**, kita tidak perlu menunggu angka 22, 43, atau 50. Setiap sel hasil bisa dihitung **sendiri-sendiri, pada waktu yang sama**. Pekerjaan seperti ini disebut **paralel**.

Pada model sungguhan, matriksnya berukuran ribuan × ribuan. Perkalian matriks 4096 × 4096 menghasilkan 16,7 juta sel, dan setiap sel butuh 4096 perkalian. Semua sel itu bisa dibagikan ke ribuan inti GPU sekaligus.

Bandingkan dengan tugas yang **tidak** paralel, misalnya menghitung bunga majemuk tahun demi tahun: saldo tahun ke-5 baru bisa dihitung setelah saldo tahun ke-4 diketahui. Tugas seperti ini tidak mendapat manfaat dari ribuan inti.

**Kabar menarik:** di dalam LLM pun ada bagian yang tidak paralel. Token ke-101 baru bisa dibuat setelah token ke-100 selesai (Bab 13). Kita akan melihat akibatnya di 15.6.

## 15.4 Bagian-bagian penting GPU

**Analogi: dapur restoran besar.**

- **Inti (core)** = para juru masak.
- **Tensor Core** = mesin khusus yang bisa memotong sayur dalam jumlah besar sekali tekan.
- **VRAM** = lemari bahan di dalam dapur.
- **Bandwidth memori** = seberapa cepat bahan bisa diambil dari lemari ke meja masak.
- **RAM komputer** = gudang di luar dapur (lebih besar, tetapi jauh).

| Bagian | Penjelasan | Mengapa penting untuk AI |
|---|---|---|
| **Inti CUDA / shader core** | Ribuan unit hitung sederhana (dikelompokkan dalam *Streaming Multiprocessor* pada GPU NVIDIA) | Mengerjakan banyak hitungan sekaligus |
| **Tensor Core** (NVIDIA) / Matrix Core (AMD) | Unit khusus yang mengalikan potongan matriks kecil dalam satu langkah, terutama untuk FP16, BF16, FP8, dan INT8 | Membuat perkalian matriks presisi rendah berkali-kali lebih cepat |
| **VRAM** | Memori milik GPU sendiri, terpisah dari RAM komputer | Menentukan **model sebesar apa** yang muat |
| **Bandwidth memori** | Banyaknya data yang bisa dibaca per detik dari VRAM (GB/detik) | Menentukan **seberapa cepat** LLM menulis jawaban |
| **Cache** | Memori sangat kecil tetapi sangat cepat di dalam chip | Menyimpan data yang sedang sering dipakai |
| **PCIe** | Jalur penghubung GPU dengan bagian komputer lainnya | Memindahkan data dari RAM ke VRAM (jauh lebih lambat daripada VRAM) |

Istilah kecepatan hitung yang sering kamu temui:

- **FLOPS** = *floating-point operations per second*, operasi bilangan desimal per detik.
- **GFLOPS** = miliar operasi per detik. **TFLOPS** = triliun operasi per detik.

GPU modern untuk AI mampu ratusan sampai ribuan TFLOPS pada presisi rendah, sedangkan CPU biasanya puluhan sampai beberapa ratus GFLOPS. Selisihnya bisa ratusan sampai ribuan kali.

## 15.5 Memori: lemari, gudang, dan jalan di antaranya

Kecepatan hitung saja tidak cukup. Juru masak secepat apa pun akan menganggur jika bahan datang terlambat. Data di komputer tersimpan di beberapa tingkat memori, masing-masing dengan ukuran dan kecepatan berbeda:

![Hierarki memori: SSD, RAM, VRAM, dan inti GPU, beserta kecepatan baca masing-masing](../gambar/gpu-hierarki-memori.png)

Perhatikan angka-angkanya (dibulatkan, tergantung perangkat):

- Dari **SSD** ke RAM: ±3–7 GB/detik. Hanya terjadi sekali saat model dimuat.
- Dari **RAM ke VRAM** lewat PCIe: ±16–64 GB/detik.
- Dari **VRAM ke inti GPU**: ±250–1.800 GB/detik pada GPU konsumen, dan lebih dari 2.000 GB/detik pada GPU pusat data yang memakai memori **HBM** (*High Bandwidth Memory*).

Inilah alasan **model harus muat seluruhnya di VRAM** agar cepat. Jika sebagian model tersimpan di RAM (disebut *offloading*), bagian itu harus dikirim lewat PCIe yang jauh lebih lambat, sehingga kecepatan anjlok.

### Dua jenis "macet": kekurangan hitungan atau kekurangan pasokan data

Setiap pekerjaan dibatasi oleh salah satu dari dua hal:

- **Compute-bound** (dibatasi hitungan): datanya sedikit, tetapi hitungannya banyak. Inti prosesor sibuk terus.
- **Memory-bound** (dibatasi memori): hitungannya sedikit untuk setiap data yang dibaca. Inti prosesor banyak **menunggu** data datang.

Kamu bisa membuktikannya sendiri dengan `kode/gpu_vs_cpu.py` (penjelasan lengkap di 15.11). Hasil di komputer penulis (CPU 2 inti, tanpa GPU):

```
Matriks x vektor (1 token)    :    22.1 GFLOPS, membaca bobot   44.1 GB/detik
Matriks x matriks (512 token) :   292.1 GFLOPS
```

Prosesor yang sama, bobot yang sama, tetapi kecepatan hitungnya berbeda **13 kali**! Saat memproses 1 token, setiap angka bobot yang dibaca hanya dipakai untuk satu perkalian, sehingga prosesor lebih banyak menunggu memori. Saat memproses 512 token sekaligus, setiap angka bobot dipakai ulang 512 kali, sehingga prosesor bisa bekerja penuh.

## 15.6 Mengapa LLM membaca cepat tetapi menulis lambat

Saat kamu mengirim pertanyaan ke LLM, ada dua tahap:

1. **Prefill (membaca prompt).** Semua token prompt diproses **sekaligus**, seperti contoh "512 token" di atas. Pekerjaan ini **compute-bound**, sehingga GPU bekerja penuh. Prompt 2.000 token bisa selesai dibaca dalam sepersekian detik pada GPU.
2. **Decode (menulis jawaban).** Token dibuat **satu per satu** (Bab 13). Untuk setiap token baru, **seluruh bobot model harus dibaca dari memori sekali**, tetapi hanya dipakai untuk satu token. Pekerjaan ini **memory-bound**.

Dari sini kita mendapat rumus praktis yang sangat berguna:

```
token per detik (maksimum) ≈ bandwidth memori ÷ ukuran model di memori
```

Dalam praktik, hasilnya sekitar 50–70% dari angka maksimum itu.

**Contoh:** model 8B dengan kuantisasi Q4_K_M berukuran ±4,9 GB.

- Laptop tanpa GPU, RAM DDR5 dua kanal (±90 GB/detik): 90 ÷ 4,9 ≈ 18 token/detik maksimum, dalam praktik ±11.
- GPU kelas atas (±1.000 GB/detik): 1.000 ÷ 4,9 ≈ 204 maksimum, dalam praktik ±120.

![Perkiraan kecepatan menulis model 8B pada berbagai perangkat](../gambar/gpu-token-per-detik.png)

Kesimpulan penting dari grafik ini:

- **Bandwidth memori lebih menentukan kecepatan menulis daripada jumlah inti.** GPU dengan TFLOPS besar tetapi bandwidth kecil akan tetap lambat untuk chat.
- **Model yang lebih kecil (atau dikuantisasi lebih kecil) menulis lebih cepat**, karena data yang harus dibaca per token lebih sedikit. Inilah salah satu alasan kuantisasi sangat populer (Bab 25 dan 29).
- Kecepatan membaca orang sekitar 5–10 token per detik. Di atas ±10 token/detik, chat sudah terasa nyaman.

## 15.7 Presisi angka: mengapa ukuran model bisa berubah-ubah

Setiap bobot disimpan sebagai angka. Semakin banyak bit yang dipakai, semakin teliti angkanya, tetapi semakin besar memorinya.

| Format | Byte per bobot | Model 8B | Dipakai untuk |
|---|---|---|---|
| FP32 | 4 | 32 GB | Training klasik, bawaan PyTorch |
| FP16 / BF16 | 2 | 16 GB | Training modern (mixed precision), inferensi kualitas penuh |
| FP8 / INT8 | 1 | 8 GB | Inferensi cepat di GPU baru, kuantisasi 8-bit |
| INT4 (misalnya Q4_K_M) | ±0,6 | ±4,9 GB | Menjalankan LLM di komputer pribadi |

Rumusnya sangat sederhana:
```
memori bobot (GB) ≈ jumlah_parameter (miliar) × bit_per_bobot ÷ 8
```
Contoh: 8 miliar × 16 bit ÷ 8 = 16 GB. Untuk 4,85 bit (rata-rata Q4_K_M): 8 × 4,85 ÷ 8 ≈ 4,9 GB.

Tensor Core pada GPU modern dirancang khusus untuk presisi rendah. Karena itu, training dengan BF16 bisa beberapa kali lebih cepat daripada FP32, sekaligus menghemat memori (Bab 27.6).

## 15.8 Perangkat lunak: CUDA, ROCm, dan Metal

GPU tidak bisa dipakai begitu saja; ia butuh perangkat lunak penghubung.

| Platform | Produsen | Catatan |
|---|---|---|
| **CUDA** | NVIDIA | Paling matang dan paling banyak didukung pustaka AI. Hampir semua tutorial memakai CUDA. |
| **ROCm** | AMD | Didukung PyTorch untuk GPU AMD tertentu; dukungannya terus membaik, tetapi periksa daftar GPU yang didukung. |
| **Metal / MPS** | Apple | Dipakai PyTorch (`"mps"`), Ollama, llama.cpp, dan MLX di Mac dengan chip Apple. |
| **NPU** | Intel, AMD, Qualcomm, Apple | Unit AI hemat daya di laptop/ponsel baru. Cocok untuk model kecil; dukungan untuk LLM masih terbatas dan bergantung pada aplikasinya. |

Di PyTorch, memilih perangkat cukup satu baris:

```python
import torch
if torch.cuda.is_available():
    perangkat = "cuda"                       # GPU NVIDIA (atau AMD lewat ROCm)
elif torch.backends.mps.is_available():
    perangkat = "mps"                        # Mac dengan chip Apple
else:
    perangkat = "cpu"
print("Memakai:", perangkat)
if perangkat == "cuda":
    print(torch.cuda.get_device_name(0))
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

Untuk GPU NVIDIA, perintah `nvidia-smi` di terminal menampilkan kondisi GPU:

```
| GPU  Name        | Memory-Usage        | GPU-Util |
|   0  RTX ...     |  6120MiB / 12288MiB |    97%   |
```

- **Memory-Usage**: VRAM yang terpakai dari total VRAM. Jika hampir penuh, kamu berisiko mendapat error *CUDA out of memory*.
- **GPU-Util**: seberapa sibuk GPU. Jika terus rendah saat training, kemungkinan GPU menunggu data dari CPU (misalnya proses memuat gambar terlalu lambat, perbaiki dengan `num_workers` di `DataLoader`).

**Penting:** model dan datanya harus berada di perangkat yang sama. Error `Expected all tensors to be on the same device` berarti ada tensor yang lupa dipindahkan dengan `.to(perangkat)` (Bab 8).

## 15.9 Menghitung kebutuhan memori sendiri

Sebelum mengunduh model atau membeli perangkat, hitung dulu. Kebutuhan memori terdiri dari:

**1. Untuk menjalankan model (inferensi):**
```
total ≈ bobot + KV cache + sedikit tambahan (±0,5 GB)
```
**KV cache** menyimpan "catatan" attention untuk setiap token di konteks (Bab 13), agar tidak dihitung ulang:
```
KV cache per token = 2 × jumlah_lapisan × jumlah_KV_head × dimensi_head × byte
```
Angka-angka arsitektur ini ada di `config.json` model (Bab 17.11).

**2. Untuk training:** jauh lebih besar, karena selain bobot, kita juga menyimpan gradien, catatan optimizer, dan aktivasi (Bab 27.7).

Program `kode/kalkulator_memori_ai.py` menghitung semuanya. Hasilnya untuk konteks 4.096 token:

```
Model            Q3_K_M   Q4_K_M   Q5_K_M     Q8_0      F16   KV cache
----------------------------------------------------------------------
Qwen2.5-0.5B       0.8G     0.8G     0.9G     1.1G     1.5G     0.05 G
Qwen2.5-1.5B       1.4G     1.6G     1.7G     2.3G     3.7G     0.12 G
Qwen2.5-3B         2.2G     2.5G     2.9G     3.9G     6.8G     0.15 G
Qwen2.5-7B         4.4G     5.4G     6.2G     8.8G    16.0G     0.23 G
Llama-3.1-8B       5.0G     5.9G     6.8G     9.6G    17.1G     0.54 G
Qwen2.5-14B        8.5G    10.2G    11.8G    16.9G    30.7G     0.81 G

Memori training (tanpa aktivasi):
  Qwen2.5-1.5B   penuh   24.6 GB | LoRA   3.4 GB | QLoRA   1.0 GB
  Qwen2.5-7B     penuh  121.9 GB | LoRA  16.8 GB | QLoRA   4.8 GB
  Llama-3.1-8B   penuh  128.5 GB | LoRA  17.7 GB | QLoRA   5.1 GB
```

Cara membacanya:

- Kolom kuantisasi menunjukkan total memori untuk **menjalankan** model. Model 7B dengan Q4_K_M butuh ±5,4 GB, jadi muat di GPU 8 GB.
- Perhatikan KV cache Llama-3.1-8B (0,54 GB) lebih dari dua kali Qwen2.5-7B (0,23 GB), padahal ukuran modelnya mirip. Penyebabnya, Llama memakai 8 KV head sedangkan Qwen hanya 4 (teknik GQA, Bab 12.9). Untuk konteks panjang, perbedaan ini sangat terasa.
- **Training penuh** model 7B butuh lebih dari 120 GB, yaitu beberapa GPU pusat data. Dengan **QLoRA** (Bab 28), cukup ±5 GB ditambah aktivasi, sehingga bisa dilakukan di GPU gratis Google Colab.

**Contoh hitungan KV cache dengan tangan** (Llama-3.1-8B: 32 lapisan, 8 KV head, dimensi head 128, FP16 = 2 byte):
```
per token = 2 × 32 × 8 × 128 × 2 = 131.072 byte ≈ 0,13 MB
4.096 token × 0,13 MB ≈ 0,54 GB
128.000 token × 0,13 MB ≈ 16,8 GB   ← lebih besar dari bobot modelnya sendiri!
```
Inilah sebabnya memakai konteks yang sangat panjang membutuhkan memori besar, walaupun modelnya kecil.

## 15.10 Memilih perangkat yang tepat

**Aturan nomor satu: untuk AI, VRAM (atau memori yang bisa dipakai GPU) lebih penting daripada kecepatan GPU.** GPU yang cepat tetapi VRAM-nya kecil tidak bisa menjalankan model yang tidak muat. GPU yang sedikit lebih lambat tetapi VRAM-nya besar tetap bisa menjalankannya.

| Kebutuhan | Perangkat minimal yang nyaman | Alternatif tanpa membeli |
|---|---|---|
| Belajar Bab 1–14 (ML klasik, CNN kecil, Mini-GPT) | Laptop biasa, RAM 8 GB, tanpa GPU | Google Colab / Kaggle gratis |
| Menjalankan LLM lokal 3–8B | RAM 16 GB tanpa GPU, atau GPU 8 GB | API LLM |
| Menjalankan LLM 14B dengan nyaman | GPU 12–16 GB atau Mac dengan memori 32 GB | Sewa GPU per jam |
| Fine-tuning QLoRA model 7–8B | GPU 12–24 GB | Colab (T4 16 GB) untuk model kecil–menengah; sewa GPU 24–48 GB |
| Membuat gambar dengan model difusi (Bab 33) | GPU 8–12 GB | Colab, layanan online |
| Melatih model besar dari nol | Klaster GPU pusat data | Hanya realistis untuk perusahaan/lembaga riset |

Tips memilih:

- **NVIDIA** masih paling mudah karena dukungan CUDA paling luas.
- **Mac dengan chip Apple** memakai **memori terpadu (unified memory)**: RAM dan memori GPU adalah satu. Mac dengan memori 32–128 GB bisa menjalankan model besar yang tidak muat di GPU konsumen, walaupun lebih lambat daripada GPU kelas atas untuk ukuran model yang sama.
- **GPU laptop** biasanya lebih lambat dan VRAM-nya lebih kecil daripada GPU desktop dengan nama mirip. Perhatikan juga panas: laptop yang kepanasan akan menurunkan kecepatannya.
- **Sewa GPU di cloud** sering lebih hemat untuk pekerjaan sesekali (misalnya fine-tuning beberapa jam per bulan) daripada membeli GPU mahal.
- Untuk **belajar**, kamu tidak perlu membeli apa pun dulu. Colab dan Kaggle cukup untuk hampir semua latihan di buku ini.

> Angka spesifikasi di bab ini dibulatkan dan berbeda antarmodel perangkat. Produk baru terus bermunculan; selalu cek VRAM dan bandwidth memori pada spesifikasi resminya.

## 15.11 Praktik: mengukur sendiri dengan `gpu_vs_cpu.py`

Jalankan:
```
python kode/gpu_vs_cpu.py
```

Hasil di komputer penulis (CPU 2 inti, tanpa GPU):

```
=== 1. Perkalian matriks: siapa paling cepat? ===
Loop Python   120x120:     234.3 ms  ->    0.015 GFLOPS
NumPy         120x120:     0.075 ms  ->   45.905 GFLOPS
PyTorch CPU   2048x2048:      54.2 ms  ->    316.9 GFLOPS  (2 thread)
(Tidak ada GPU terdeteksi; bagian GPU dilewati.)

=== 2. Dibatasi hitungan atau dibatasi memori? ===
Matriks x vektor (1 token)    :    22.1 GFLOPS, membaca bobot   44.1 GB/detik
Matriks x matriks (512 token) :   292.1 GFLOPS
```

Penjelasan bagian-bagian pentingnya:

```python
def ukur(fungsi, ulang=3):
    fungsi()                                  # pemanasan
    terbaik = float("inf")
    for _ in range(ulang):
        t0 = time.perf_counter(); fungsi(); terbaik = min(terbaik, time.perf_counter() - t0)
    return terbaik
```

- Fungsi dijalankan sekali dulu sebagai **pemanasan**. Percobaan pertama sering lebih lambat karena ada persiapan (memuat pustaka, mengalokasikan memori, mengompilasi kernel GPU).
- Kita mengambil waktu **tercepat** dari beberapa percobaan agar tidak terganggu program lain yang kebetulan sedang berjalan.

```python
flop_kecil = 2 * n_kecil ** 3
```

- Perkalian dua matriks n × n menghasilkan n² sel, dan setiap sel butuh n perkalian dan n penjumlahan: total 2n³ operasi. Dengan membagi jumlah operasi dengan waktu, kita mendapat GFLOPS.

```python
def sinkron(dev):
    if dev == "cuda": torch.cuda.synchronize()
```

- GPU bekerja **asinkron**: Python memberi perintah, lalu langsung lanjut tanpa menunggu GPU selesai. Tanpa `synchronize()`, waktu yang terukur hanya waktu *memberi perintah*, bukan waktu *mengerjakan*. Ini kesalahan paling umum saat mengukur kecepatan GPU.

Apa yang kita pelajari dari hasilnya?

1. **Loop Python ±3.000 kali lebih lambat daripada NumPy** untuk soal yang sama (0,015 vs 45,9 GFLOPS). NumPy dan PyTorch memakai kode C yang sudah dioptimalkan dan memanfaatkan instruksi paralel CPU (SIMD). Pelajaran: **jangan pernah menulis loop Python untuk hitungan matriks.**
2. **Matriks yang lebih besar mencapai GFLOPS lebih tinggi** (316,9 vs 45,9), karena prosesor punya lebih banyak pekerjaan untuk disibukkan.
3. **Matriks × vektor jauh lebih lambat** daripada matriks × matriks: inilah tahap *decode* LLM yang memory-bound (15.6).
4. Jika kamu punya GPU NVIDIA, baris FP16 biasanya menunjukkan angka beberapa kali lipat dari FP32 berkat Tensor Core.

## 15.12 Kesalahan umum dan mitos

| Mitos / kesalahan | Kenyataan |
|---|---|
| "GPU dengan inti lebih banyak pasti lebih cepat untuk LLM." | Untuk menulis jawaban, **bandwidth memori** yang paling menentukan (15.6). |
| "RAM 32 GB berarti bisa menjalankan model 30 GB di GPU." | RAM komputer dan VRAM GPU terpisah (kecuali Mac). Model yang tidak muat di VRAM harus di-*offload* dan menjadi lambat. |
| "Model 7B pasti butuh 14 GB." | Itu untuk FP16. Dengan Q4_K_M cukup ±5 GB (15.7). |
| Mengukur kecepatan GPU tanpa `synchronize()` | Hasilnya terlihat sangat cepat padahal salah. |
| Lupa memindahkan data ke GPU | Error *same device*, atau training diam-diam berjalan di CPU. |
| "Butuh GPU untuk belajar AI." | Hampir semua konsep bisa dipelajari di CPU atau dengan GPU gratis (Colab/Kaggle). GPU baru penting untuk model besar. |
| Mengabaikan panjang konteks | Konteks sangat panjang bisa membutuhkan memori KV cache lebih besar daripada bobot model (15.9). |

## Latihan Bab 15

1. Hitung jumlah operasi untuk menghasilkan jawaban 300 token dengan model 3B. Berapa lama waktunya jika komputermu mampu 300 GFLOPS dan pekerjaan ini compute-bound? Mengapa kenyataannya jauh lebih lambat?
2. Model 14B dengan Q4_K_M (±4,85 bit per bobot): berapa GB bobotnya? Berapa perkiraan token per detik di GPU dengan bandwidth 360 GB/detik (pakai efisiensi 60%)?
3. Hitung KV cache per token untuk Qwen2.5-7B (28 lapisan, 4 KV head, dimensi head 128, FP16). Berapa GB untuk konteks 32.000 token?
4. Jalankan `gpu_vs_cpu.py` di komputermu dan di Google Colab (pilih runtime GPU T4). Bandingkan hasilnya.
5. Jalankan `kalkulator_memori_ai.py --memori 16 --bandwidth 90` dan `--memori 12 --gpu --bandwidth 360`. Model apa yang direkomendasikan untuk masing-masing?
6. Jelaskan dengan bahasamu sendiri mengapa LLM bisa membaca prompt panjang dengan cepat tetapi menulis jawaban kata demi kata dengan lebih lambat.

**Intinya Bab 15:** AI berat karena dua hal: jumlah hitungan yang sangat besar dan jumlah bobot yang sangat besar. GPU unggul karena ribuan intinya mengerjakan perkalian matriks secara paralel, dan memorinya (VRAM) sangat cepat. Untuk LLM, ukuran VRAM menentukan model apa yang muat, sedangkan bandwidth memori menentukan seberapa cepat model menulis: token per detik ≈ bandwidth ÷ ukuran model. Presisi yang lebih rendah (kuantisasi) membuat model lebih kecil sekaligus lebih cepat.
