# Bab 27 — Teknik Melatih Model (Training) dengan Baik

> **Tingkat:** Lanjut · **Prasyarat:** Bab 8 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** tidak
>
> Bab tingkat lanjut. Jika tujuanmu **memakai** AI (bukan melatih atau mengubah model), bab ini boleh dilewati dulu dan dibaca nanti.

Bab ini membuka bagian "Melatih & Mengubah Model". Di bagian sebelumnya kamu sudah memakai LLM yang dilatih orang lain; sekarang kamu belajar melatih dan mengubah model sendiri, untuk kasus ketika prompt dan RAG belum cukup.

Menulis training loop itu mudah. Membuat training **berhasil** butuh keterampilan tersendiri. Bab ini berisi pengetahuan praktis yang biasanya baru didapat setelah bertahun-tahun berpengalaman.

## 27.1 Data adalah yang terpenting

> "Garbage in, garbage out." Jika data yang masuk buruk, hasilnya pun buruk.

Model yang biasa-biasa saja dengan data bagus hampir selalu mengalahkan model canggih dengan data buruk.

**Kualitas data:**

- **Bersih**: buang data duplikat, data rusak, dan label yang salah.
- **Representatif**: data latih harus mirip dengan data yang akan dihadapi model saat dipakai nanti. Model yang dilatih dengan foto siang hari akan kesulitan dengan foto malam hari.
- **Seimbang**: jika satu kelas sangat dominan, pertimbangkan oversampling, undersampling, atau pembobotan loss (`class_weight`).
- **Bebas kebocoran**: pastikan tidak ada data yang sama (atau hampir sama) di data latih dan data uji.

**Untuk LLM:** kualitas data instruksi jauh lebih penting daripada jumlahnya. 1.000 contoh yang dipilih dengan sangat teliti bisa mengalahkan 100.000 contoh asal-asalan.

**Augmentasi data** (memperbanyak data secara buatan):

- Gambar: putar, balik, potong, ubah kecerahan.
- Teks: parafrase, terjemahan bolak-balik (back-translation), atau **data sintetis** yang dihasilkan LLM lain (lalu disaring!).

## 27.2 Langkah debugging: mulai dari yang kecil

Langkah-langkah yang disarankan para praktisi berpengalaman:

1. **Lihat datamu.** Cetak beberapa contoh secara acak. Periksa label. Langkah ini sering menemukan bug paling besar.
2. **Tentukan baseline.** Berapa skor model paling sederhana (misalnya selalu menebak kelas terbanyak, atau regresi linear)? Model canggihmu harus bisa mengalahkannya.
3. **Cek loss awal.** Untuk klasifikasi C kelas, loss awal sekitar `ln(C)`.
4. **Overfit satu batch.** Latih pada satu batch kecil saja. Loss harus bisa turun mendekati 0. Jika tidak bisa, ada bug di model atau training loop.
5. **Perbesar bertahap.** Tambah data, lalu tambah ukuran model, sambil terus memantau.
6. **Ubah satu hal setiap kali.** Jika mengubah lima hal sekaligus, kamu tidak akan tahu mana yang berpengaruh.

## 27.3 Membaca kurva loss

![Kurva loss yang sehat (kiri) dan yang overfitting (kanan)](../gambar/10-kurva-loss.png)

| Pola | Diagnosis | Tindakan |
|---|---|---|
| Latih & val tinggi, datar | Underfitting / learning rate terlalu kecil / bug | Model lebih besar, LR lebih tinggi, cek bug |
| Latih turun, val naik | Overfitting | Lebih banyak data, regularisasi, early stopping |
| Loss naik-turun liar | LR terlalu besar / batch terlalu kecil | Turunkan LR, perbesar batch |
| Loss tiba-tiba `NaN` | Exploding gradient / pembagian nol / LR terlalu besar | Gradient clipping, LR lebih kecil, cek data |
| Loss turun lalu datar terlalu cepat | LR terlalu kecil atau model terlalu kecil | Naikkan LR / perbesar model |

## 27.4 Hyperparameter penting dan nilai awal yang wajar

| Hyperparameter | Nilai awal yang wajar | Catatan |
|---|---|---|
| Optimizer | AdamW | Default yang aman |
| Learning rate | 1e-3 (model kecil dari nol), 1e-5 – 5e-5 (fine-tuning penuh), 1e-4 – 2e-4 (LoRA) | Hyperparameter **paling penting** |
| Batch size | 16–64 (atau sebesar yang muat di memori) | Batch besar → bisa LR lebih besar |
| Weight decay | 0.01 – 0.1 | Regularisasi |
| Warmup | 3–10% dari total langkah | LR naik pelan di awal agar stabil |
| Scheduler | Cosine decay atau linear decay | LR menurun perlahan menjelang akhir |
| Dropout | 0 – 0.1 (Transformer) | Model besar dengan data besar sering memakai 0 |
| Gradient clipping | 1.0 | Pengaman |
| Epoch (fine-tuning LLM) | 1–3 | Lebih dari itu sering overfit |


### Bagaimana Adam bekerja? Contoh angka

Adam menyimpan dua "catatan" untuk setiap parameter:

- **m** (momentum): rata-rata gradien terakhir → **arah** yang konsisten.
- **v**: rata-rata kuadrat gradien → seberapa **besar** gradien biasanya.

Langkah update-nya kira-kira: `perubahan = lr × m ÷ √v`.

Contoh langkah pertama dengan `lr = 0,001`:

- Jika gradiennya **0,5**: m ≈ 0,5 dan √v ≈ 0,5 → perubahan = 0,001 × 0,5 ÷ 0,5 = **0,001**
- Jika gradiennya **5**: m ≈ 5 dan √v ≈ 5 → perubahan = 0,001 × 5 ÷ 5 = **0,001**

Menarik: besar langkahnya **sama**, walaupun gradiennya 10 kali berbeda! Adam menyesuaikan skala sendiri untuk setiap parameter. Parameter yang gradiennya biasanya kecil tetap bisa bergerak, dan parameter yang gradiennya besar tidak melompat terlalu jauh. Itulah mengapa Adam/AdamW bekerja baik "langsung pakai" pada banyak jenis model, dan mengapa learning rate untuk Adam (misalnya 0,001) jauh lebih kecil daripada SGD biasa.

**AdamW** menambahkan *weight decay* yang dipisahkan dari perhitungan gradien, sehingga regularisasinya bekerja sebagaimana mestinya. Inilah pilihan standar untuk Transformer.

### Learning rate schedule

![Jadwal learning rate: warmup lalu cosine decay](../gambar/10-lr-schedule.png)

**Analogi:** seperti mengemudi. Mulai pelan (warmup), melaju kencang di jalan tol, lalu melambat saat mendekati tujuan agar bisa parkir dengan tepat.

### Early stopping
Hentikan training saat loss validasi tidak membaik selama beberapa evaluasi berturut-turut, lalu gunakan checkpoint terbaik.

## 27.5 Regularisasi: mencegah model menghafal

- **Weight decay (L2)**: mendorong nilai bobot agar tetap kecil.
- **Dropout**: mematikan neuron secara acak saat training.
- **Data augmentation**: memperbanyak variasi data.
- **Early stopping**: berhenti sebelum overfit.
- **Label smoothing**: target tidak dibuat 100% yakin (misalnya 0.9), agar model tidak terlalu percaya diri.

## 27.6 Melatih lebih cepat dan hemat memori

### Mixed precision (FP16 / BF16)
Komputasi memakai angka 16-bit (setengah ukuran FP32). Hasilnya sekitar 2× lebih cepat dan lebih hemat memori, dengan kualitas yang hampir sama. **BF16** lebih stabil dan menjadi pilihan utama di GPU modern.

```python
scaler = torch.amp.GradScaler()              # diperlukan untuk FP16 (tidak untuk BF16)
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    logits = model(x)
    loss = loss_fn(logits, y)
loss.backward()
```


### FP16 vs BF16: apa bedanya?

Keduanya memakai 16 bit, tetapi membaginya dengan cara berbeda:

| Format | Rentang angka | Ketelitian | Catatan |
|---|---|---|---|
| FP32 | Sangat lebar | Tinggi | Bawaan, tetapi boros memori |
| FP16 | **Sempit** (maksimum ±65.504) | Sedang | Angka sangat besar/kecil bisa "meluap"; butuh `GradScaler` |
| BF16 | **Selebar FP32** | Lebih rendah | Jarang meluap, jadi lebih stabil; didukung GPU modern |

**Analogi:** FP16 seperti penggaris 30 cm dengan skala milimeter (teliti, tetapi pendek). BF16 seperti meteran 30 meter dengan skala sentimeter (kurang teliti, tetapi tidak pernah "kepanjangan"). Untuk deep learning, kemampuan menampung angka yang sangat besar atau sangat kecil ternyata lebih penting daripada ketelitian di digit belakang, sehingga BF16 lebih disukai jika GPU mendukungnya.

### Gradient accumulation
GPU-mu hanya muat batch berisi 4 data, padahal kamu ingin batch 32? Jalankan 8 batch kecil, **jumlahkan gradiennya**, lalu update bobot sekali saja.

```python
akumulasi = 8
for i, (x, y) in enumerate(loader):
    loss = loss_fn(model(x), y) / akumulasi
    loss.backward()
    if (i + 1) % akumulasi == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### Gradient checkpointing
Tidak semua hasil perhitungan sementara disimpan di memori; sebagian dihitung ulang saat backward. Cara ini sangat menghemat memori, dengan konsekuensi training sekitar 20–30% lebih lambat. Di Hugging Face: `model.gradient_checkpointing_enable()`.

### Training terdistribusi (banyak GPU)
- **Data Parallel (DDP)**: setiap GPU memegang salinan model lengkap, memproses batch berbeda, lalu gradien disinkronkan.
- **FSDP / DeepSpeed ZeRO**: parameter, gradien, dan state optimizer **dipecah** ke banyak GPU, sehingga model yang tidak muat di satu GPU tetap bisa dilatih.
- **Tensor & pipeline parallel**: memecah lapisan atau bagian model ke GPU berbeda (dipakai untuk model sangat besar).
- Pustaka **Accelerate** dari Hugging Face menyederhanakan semua ini: kode yang sama bisa dijalankan di 1 GPU maupun banyak GPU.

## 27.7 Memori GPU saat training: mengapa jauh lebih besar daripada saat inferensi?

Untuk training penuh dengan AdamW dan mixed precision, setiap parameter kira-kira membutuhkan:

- Bobot: 2 byte (BF16) + salinan master 4 byte (FP32)
- Gradien: 2–4 byte
- State Adam (momentum & variance): 8 byte

Total sekitar **16 byte per parameter**, **belum termasuk aktivasi**. Model 7B butuh lebih dari 112 GB. Itulah sebabnya fine-tuning penuh model 7B membutuhkan beberapa GPU besar, sedangkan **QLoRA** (Bab 28) bisa melakukannya di satu GPU ~16–24 GB.

## 27.8 Melacak eksperimen

Catat setiap eksperimen: hyperparameter, versi data, kurva loss, skor evaluasi. Alat populer:

- **Weights & Biases (wandb)**, **MLflow**, **TensorBoard**.
- Paling tidak, simpan konfigurasi dalam file JSON/YAML bersama checkpoint model.

```python
import wandb
wandb.init(project="belajar-ai", config={"lr": 3e-4, "batch_size": 32})
wandb.log({"loss": loss.item(), "step": step})
```

## 27.9 Reproducibility (hasil bisa diulang)

```python
import random, numpy as np, torch
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(42)
```
Catat juga versi pustaka yang dipakai (`pip freeze > requirements.txt`).

## 27.10 Tempat mendapatkan GPU

| Pilihan | Keterangan |
|---|---|
| Google Colab (gratis/berbayar) | Paling mudah untuk belajar |
| Kaggle Notebooks | Kuota GPU gratis mingguan |
| Hugging Face Spaces / Inference Endpoints | Demo & deployment |
| Penyewaan GPU cloud (RunPod, Lambda, Vast.ai, dll.) | Bayar per jam, fleksibel |
| Cloud besar (AWS, GCP, Azure) | Untuk skala produksi |
| GPU sendiri | NVIDIA dengan VRAM besar (misalnya 16–24 GB) cukup untuk QLoRA model 7–8B |


## 27.11 Studi kasus: mendiagnosis training yang gagal

**Kasus 1 — "Loss tidak turun sama sekali."**
Fine-tuning model klasifikasi teks. Loss bertahan di 0,69 (persis ln 2) selama 3 epoch.

- *Diagnosis:* 0,69 adalah loss tebakan acak untuk 2 kelas. Model tidak belajar apa pun.
- *Pemeriksaan:* label ternyata semuanya 0 karena kesalahan saat membaca CSV (kolom label terbaca sebagai teks "positif"/"negatif", lalu diubah salah).
- *Pelajaran:* **lihat datamu** dan cek loss awal (Bab 27.2).

**Kasus 2 — "Akurasi validasi 99%, tetapi di dunia nyata buruk."**
Model mendeteksi penyakit dari foto daun.

- *Diagnosis:* foto latih dan validasi berasal dari sesi pemotretan yang sama, bahkan ada foto yang hampir identik di keduanya.
- *Pelajaran:* pisahkan data berdasarkan **sumber/sesi/waktu**, bukan acak per foto.

**Kasus 3 — "Loss turun lalu tiba-tiba menjadi `nan` di epoch ke-2."**

- *Diagnosis:* learning rate terlalu besar untuk ukuran batch yang kecil, tanpa warmup dan tanpa gradient clipping. Ada juga beberapa data berisi nilai sangat ekstrem.
- *Perbaikan:* tambahkan warmup, `clip_grad_norm_(…, 1.0)`, turunkan learning rate, bersihkan data.

**Kasus 4 — "Fine-tuning LLM membuat model mengulang-ulang kalimat."**

- *Diagnosis:* terlalu banyak epoch (5 epoch pada 300 contoh), learning rate tinggi, dan contoh latih sangat seragam.
- *Perbaikan:* 1–2 epoch, learning rate lebih kecil, contoh yang lebih beragam, evaluasi dengan pertanyaan baru setiap epoch (Bab 28.8).

## 27.12 Kalkulator praktis: langkah, waktu, dan memori

**Jumlah langkah update:**
```
langkah_per_epoch = jumlah_data ÷ (batch_size × gradient_accumulation)
total_langkah     = langkah_per_epoch × jumlah_epoch
```
Contoh: 10.000 contoh, batch 8, akumulasi 4 → 10.000 ÷ 32 ≈ 312 langkah per epoch; 3 epoch ≈ **937 langkah**. Warmup 5% ≈ 47 langkah pertama.

**Perkiraan waktu:** jalankan 20–50 langkah dulu, ukur waktunya, lalu kalikan. Jika 50 langkah butuh 2 menit, maka 937 langkah ≈ 37 menit.

**Perkiraan memori fine-tuning LLM** (selain aktivasi):
| Metode | Model 7B, kira-kira |
|---|---|
| Full fine-tuning (AdamW, mixed precision) | ±112 GB (16 byte/parameter, Bab 27.7) |
| LoRA dengan model dasar BF16 | ±16–20 GB |
| QLoRA (model dasar 4-bit) | ±6–10 GB |

## Latihan Bab 27

1. Pada `mini_gpt.py`, coba overfit satu batch: ambil satu batch saja dan latih berulang. Apakah loss mendekati 0?
2. Tambahkan warmup linear 100 langkah sebelum cosine decay.
3. Hitung: jika kamu punya 2.000 contoh, batch size 8, gradient accumulation 4, dan 3 epoch, berapa total langkah update (optimizer step)?
4. Dengan rumus Adam di 27.4, hitung besar langkah pertama jika gradiennya −0,01 dan lr = 0,001. Apa arah perubahannya?
5. Pilih satu dari studi kasus di 27.11. Tuliskan langkah-langkah yang akan kamu lakukan untuk memastikan diagnosisnya.

**Intinya Bab 27:** Data berkualitas lebih penting daripada model canggih. Mulailah dari yang kecil, coba overfit satu batch, baca kurva loss, dan ubah satu hal setiap kali. Learning rate adalah hyperparameter terpenting. Mixed precision, gradient accumulation, dan gradient checkpointing memungkinkan training di hardware yang terbatas.
