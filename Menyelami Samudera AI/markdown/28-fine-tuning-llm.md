# Bab 28 — Fine-Tuning LLM: Melatih Ulang Model yang Sudah Pintar

> **Tingkat:** Lanjut · **Prasyarat:** Bab 17, 27 · **Perkiraan waktu belajar:** ±3 jam · **Jalur Pemula:** tidak
>
> Bab tingkat lanjut. Jika tujuanmu **memakai** AI (bukan melatih atau mengubah model), bab ini boleh dilewati dulu dan dibaca nanti.

**Fine-tuning** adalah melanjutkan training model yang sudah dilatih sebelumnya (pretrained) dengan data khusus milikmu, agar model menguasai tugas, gaya, atau bidang tertentu.

**Analogi:** kamu merekrut dokter umum yang sudah pintar (model pretrained), lalu mengirimnya mengikuti program spesialis jantung selama beberapa bulan (fine-tuning). Ia tidak belajar dari nol, tetapi mempertajam keahlian yang sudah dimilikinya.

## 28.1 Kapan perlu fine-tuning? (Baca ini dulu!)

Fine-tuning **bukan** langkah pertama. Urutan yang disarankan:

![Urutan yang disarankan sebelum memutuskan fine-tuning](../gambar/12-alur-keputusan.png)

| Masalah | Solusi yang tepat |
|---|---|
| "Model tidak tahu isi SOP perusahaan kami" | **RAG** (fine-tuning buruk untuk menanamkan fakta baru yang sering berubah) |
| "Model harus selalu menjawab dalam format JSON tertentu" | Prompt dulu; jika masih sering salah → **fine-tuning** |
| "Model harus berbicara dengan gaya merek kami" | **Fine-tuning** |
| "Model kecil harus sebagus model besar untuk satu tugas sempit" | **Fine-tuning** (sering dengan data dari model besar = distillation) |
| "Model harus paham bahasa daerah yang langka" | **Continued pretraining** + fine-tuning |
| "Prompt kami sangat panjang dan mahal" | **Fine-tuning** agar instruksi "tertanam" di model |

## 28.2 Jenis-jenis fine-tuning

| Jenis | Data | Tujuan |
|---|---|---|
| **Continued pretraining** | Teks mentah domain (buku hukum, data medis, bahasa daerah) | Menambah pengetahuan/bahasa |
| **SFT (Supervised Fine-Tuning)** | Pasangan instruksi → jawaban | Mengajari tugas/format/gaya |
| **Preference tuning (DPO, ORPO, KTO, RLHF)** | Pasangan jawaban "dipilih" vs "ditolak" | Menyelaraskan dengan preferensi |
| **RL dengan reward terverifikasi (misalnya GRPO)** | Soal yang jawabannya bisa dicek otomatis | Meningkatkan penalaran (matematika, kode) |

Dari sisi **berapa banyak parameter yang dilatih**:

| Metode | Parameter dilatih | Memori | Kualitas |
|---|---|---|---|
| **Full fine-tuning** | 100% | Sangat besar | Maksimal, tapi rawan "lupa" pengetahuan lama |
| **LoRA** | ~0,1–2% | Kecil | Sangat dekat dengan full fine-tuning untuk banyak tugas |
| **QLoRA** | ~0,1–2% (model dasar dimuat 4-bit) | Sangat kecil | Sedikit di bawah LoRA, tapi bisa di 1 GPU konsumer |

## 28.3 LoRA: cara cerdas melatih model besar dengan murah

**Masalahnya:** model 7B memiliki 7 miliar parameter. Melatih semuanya membutuhkan memori ratusan GB.

**Ide LoRA (Low-Rank Adaptation):** jangan mengubah bobot asli. **Bekukan** bobot asli `W`, lalu tambahkan dua matriks kecil `A` dan `B` di sampingnya. Hanya `A` dan `B` yang dilatih.

![LoRA: bobot asli dibekukan, hanya dua matriks kecil A dan B yang dilatih](../gambar/12-lora.png)

```
W_baru = W + (B × A) × (alpha / r)
```

- **r (rank)**: "lebar" jalur tambahan tersebut. Nilai yang umum: 8, 16, 32, 64. Makin besar nilainya, makin banyak yang bisa dipelajari.
- **alpha**: faktor pengali (skala). Sering diatur sama dengan r atau 2×r.
- **target_modules**: lapisan mana yang diberi LoRA. Umumnya proyeksi attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) dan sering juga MLP (`gate_proj`, `up_proj`, `down_proj`).

**Analogi:** daripada menulis ulang seluruh buku pelajaran (full fine-tuning), kamu menempelkan **catatan tempel (sticky notes)** di halaman-halaman penting. Bukunya tetap utuh, sedangkan catatan tempelnya kecil dan bisa dilepas atau diganti.

**Keuntungan besar LoRA:**

- Hemat memori, sehingga bisa dijalankan di GPU kecil.
- File hasilnya (**adapter**) sangat kecil (puluhan–ratusan MB, bukan belasan GB).
- Satu model dasar bisa dipakai dengan banyak adapter berbeda (adapter "customer service", adapter "penulis puisi", dll.).
- Adapter bisa **digabung (merge)** ke model dasar jika ingin satu file utuh.


### Contoh hitungan jumlah parameter LoRA

Satu lapisan proyeksi berukuran 4096 × 4096 = **16.777.216** bobot. Dengan LoRA rank r = 16:

- Matriks A: 4096 × 16 = 65.536
- Matriks B: 16 × 4096 = 65.536
- Total yang dilatih: **131.072**, hanya **0,78%** dari lapisan aslinya.

Untuk model 7B dengan 32 lapisan dan LoRA dipasang di 7 proyeksi per lapisan (q, k, v, o, gate, up, down), jumlah parameter yang dilatih biasanya berkisar puluhan juta, sekitar 0,5–1% dari total. File adapter-nya pun hanya puluhan sampai ratusan MB.

**Memilih r dan alpha:**

- Tugas sederhana (format, gaya): r = 8–16 sudah cukup.
- Tugas yang butuh banyak pengetahuan/keterampilan baru: r = 32–64.
- `lora_alpha` sering diatur 1–2× nilai r. Perbandingan `alpha / r` berperan seperti pengali learning rate untuk adapter.

### QLoRA
QLoRA adalah LoRA dengan model dasar yang dimuat dalam format **4-bit** (NF4). Model 7–8B bisa di-fine-tune di GPU dengan VRAM sekitar 12–16 GB. Untuk model yang lebih kecil, GPU gratis di Colab (T4 16 GB) pun cukup.

## 28.4 Menyiapkan dataset SFT

Format percakapan (paling disarankan untuk model chat):

```json
{"messages": [
  {"role": "system", "content": "Kamu adalah CS Toko Kopi Nusantara. Jawab ramah dan singkat."},
  {"role": "user", "content": "Jam buka toko berapa?"},
  {"role": "assistant", "content": "Halo Kak! Kami buka setiap hari pukul 08.00–22.00 WIB. Ada yang bisa kami bantu lagi?"}
]}
```

**Tips data SFT:**

- **Kualitas lebih penting daripada jumlah.** Mulailah dengan 200–1.000 contoh berkualitas tinggi, lalu tambah jika perlu.
- **Beragam**: variasikan pertanyaan, panjang kalimat, dan gaya bahasa pengguna (formal, gaul, bahkan yang salah ketik).
- **Konsisten**: semua jawaban harus mencerminkan perilaku yang kamu inginkan.
- **Sertakan kasus sulit**: pertanyaan di luar topik, permintaan yang harus ditolak dengan sopan.
- **Sisihkan data evaluasi** (sekitar 10%) yang tidak ikut dilatih.
- Data bisa dibuat manual, diambil dari log percakapan nyata (dengan izin & anonimisasi), atau dihasilkan model besar lalu **diperiksa manusia**.


### Mengubah data mentah menjadi format percakapan

Data sering tersedia dalam bentuk tabel (misalnya ekspor FAQ dari spreadsheet). Ubah ke JSONL berformat `messages`:

```python
import pandas as pd, json
faq = pd.DataFrame({
    "pertanyaan": ["Jam berapa toko buka?", "Bisa kirim ke Papua?"],
    "jawaban": ["Kami buka setiap hari pukul 08.00–22.00 WIB.", "Bisa Kak, estimasi 5–7 hari kerja."],
})
SYSTEM = "Kamu adalah Sari, CS Toko Kopi Nusantara. Jawab ramah dan singkat."
with open("data_cs.jsonl", "w", encoding="utf-8") as f:
    for _, r in faq.iterrows():
        contoh = {"messages": [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": r["pertanyaan"]},
                               {"role": "assistant", "content": r["jawaban"]}]}
        f.write(json.dumps(contoh, ensure_ascii=False) + "\n")
```

Sebelum training, **lihat bagaimana satu contoh diubah menjadi teks oleh chat template**:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
print(tok.apply_chat_template(contoh["messages"], tokenize=False))
```

Pastikan system prompt, giliran pengguna, giliran asisten, dan token penutup muncul dengan benar. Langkah kecil ini mencegah banyak masalah (Bab 28.8).

### Berapa banyak data yang dibutuhkan?

| Tujuan | Jumlah contoh yang umum |
|---|---|
| Mengubah format/gaya jawaban | 100–500 |
| Tugas sempit (klasifikasi, ekstraksi) | 500–5.000 |
| Persona/asisten domain dengan banyak jenis pertanyaan | 2.000–20.000 |
| Kemampuan baru yang kompleks (bahasa langka, penalaran domain) | Puluhan ribu+ (sering juga butuh continued pretraining) |

Mulailah dari jumlah kecil, evaluasi, lalu tambah data **khusus untuk jenis kesalahan yang masih terjadi**. Cara ini jauh lebih efektif daripada langsung mengumpulkan data dalam jumlah besar.

## 28.5 Kode: fine-tuning dengan QLoRA + TRL

Kode di bawah memakai pustaka **TRL** (`SFTTrainer`) dan **PEFT** (LoRA). Kode ini membutuhkan GPU NVIDIA (misalnya Colab T4/L4/A100).

```bash
pip install -U transformers datasets accelerate peft trl bitsandbytes
```

```python
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

nama_model = "Qwen/Qwen2.5-1.5B-Instruct"   # ganti sesuai kebutuhan & memori

# ---------- 1. Data ----------
# File JSONL berisi {"messages": [...]} per baris (lihat 28.4)
ds = load_dataset("json", data_files="data_cs.jsonl", split="train")
ds = ds.train_test_split(test_size=0.1, seed=42)

# ---------- 2. Model dasar dalam 4-bit (QLoRA) ----------
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,   # gunakan torch.float16 jika GPU tidak mendukung bf16 (misal T4)
    bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(nama_model)
model = AutoModelForCausalLM.from_pretrained(nama_model, quantization_config=bnb, device_map="auto")

# ---------- 3. Konfigurasi LoRA ----------
lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

# ---------- 4. Konfigurasi training ----------
cfg = SFTConfig(
    output_dir="qlora-cs-kopi",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,       # batch efektif = 16
    learning_rate=2e-4,                  # LoRA memakai LR lebih tinggi dari full fine-tuning
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    bf16=True,                           # ganti fp16=True untuk GPU lama
    gradient_checkpointing=True,
    max_length=1024,                     # di versi TRL lama: max_seq_length
    assistant_only_loss=False,           # True = hanya hitung loss pada jawaban asisten (jika template mendukung)
    report_to="none",
)

# ---------- 5. Latih ----------
trainer = SFTTrainer(
    model=model,
    args=cfg,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    peft_config=lora,
    processing_class=tokenizer,          # di versi TRL lama: tokenizer=tokenizer
)
trainer.model.print_trainable_parameters()   # lihat: hanya ~1% yang dilatih
trainer.train()

# ---------- 6. Simpan adapter ----------
trainer.save_model("adapter-cs-kopi")        # hanya file LoRA, ukurannya kecil
```

> **Tentang perubahan API:** TRL dan PEFT berkembang cepat. Jika muncul error parameter tidak dikenal, periksa nama parameternya di dokumentasi versi yang kamu pakai (komentar di dalam kode menunjukkan nama-nama lama yang sering ditemui).

### Alternatif yang lebih mudah dan cepat
- **Unsloth**: mempercepat fine-tuning sekitar 2× dan menghemat memori; tersedia banyak notebook Colab siap pakai.
- **Axolotl**, **LLaMA-Factory**: fine-tuning lewat file konfigurasi YAML atau antarmuka web, tanpa banyak menulis kode.
- **Layanan fine-tuning dari penyedia cloud/API**: cukup unggah data, mereka yang melakukan training.

## 28.6 Memakai hasil fine-tuning

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

dasar = AutoModelForCausalLM.from_pretrained(nama_model, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(dasar, "adapter-cs-kopi")    # pasang "catatan tempel"
tokenizer = AutoTokenizer.from_pretrained(nama_model)

pesan = [{"role": "user", "content": "Ada promo apa minggu ini?"}]
ids = tokenizer.apply_chat_template(pesan, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=150, temperature=0.3, do_sample=True)
print(tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True))

# Gabungkan adapter ke model agar jadi satu model utuh (untuk deployment)
gabungan = model.merge_and_unload()
gabungan.save_pretrained("model-cs-kopi-full")
tokenizer.save_pretrained("model-cs-kopi-full")
```

> Merge sebaiknya dilakukan pada model dasar dalam presisi 16-bit (bukan versi 4-bit), seperti contoh di atas.

## 28.7 Preference tuning dengan DPO

Setelah SFT, model bisa diselaraskan lebih jauh dengan **DPO**. Datanya terdiri dari tiga kolom:

```json
{"prompt": "Bagaimana cara membatalkan pesanan?",
 "chosen": "Tentu Kak! Buka menu Pesanan Saya → pilih pesanan → tekan Batalkan. Pembatalan gratis jika pesanan belum dikirim.",
 "rejected": "Tidak bisa dibatalkan."}
```

```python
from trl import DPOTrainer, DPOConfig

ds_pref = load_dataset("json", data_files="preferensi.jsonl", split="train")
cfg = DPOConfig(
    output_dir="dpo-cs-kopi",
    beta=0.1,                     # seberapa jauh model boleh menyimpang dari versi awal
    learning_rate=5e-6,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    report_to="none",
)
trainer = DPOTrainer(
    model=model_hasil_sft,        # model setelah SFT
    ref_model=None,               # None = TRL otomatis memakai salinan beku sebagai pembanding
    args=cfg,
    train_dataset=ds_pref,
    processing_class=tokenizer,
    peft_config=lora,             # DPO juga bisa dengan LoRA
)
trainer.train()
```

**Cara kerja DPO secara sederhana:** naikkan peluang jawaban "chosen", turunkan peluang jawaban "rejected", tetapi jangan sampai model berubah terlalu jauh dari versi awalnya (diatur oleh `beta`).

## 28.8 Masalah umum saat fine-tuning

| Masalah | Gejala | Solusi |
|---|---|---|
| **Overfitting** | Loss latih sangat rendah, model mengulang kalimat data latih | Kurangi epoch, tambah data, turunkan LR, naikkan dropout LoRA |
| **Catastrophic forgetting** | Model jadi lupa kemampuan umum | Pakai LoRA, LR lebih kecil, campur data umum ke dataset |
| **Chat template salah** | Jawaban aneh, tidak berhenti, keluar token aneh | Pastikan template saat training = saat inferensi |
| **Model tidak berhenti bicara** | Terus menghasilkan teks | Pastikan token akhir (EOS) ada di data latih |
| **Out of memory (OOM)** | Error CUDA OOM | Kecilkan batch, naikkan gradient accumulation, aktifkan gradient checkpointing, kurangi max_length, pakai QLoRA |
| **Tidak ada perubahan** | Model berperilaku sama seperti sebelum fine-tuning | LR terlalu kecil, adapter tidak terpasang, data terlalu sedikit |

## 28.9 Evaluasi hasil fine-tuning

Jangan hanya melihat loss! Lakukan juga:

1. **Uji manual** dengan 20–50 pertanyaan yang **tidak ada** di data latih.
2. **Bandingkan** model sebelum vs sesudah fine-tuning pada pertanyaan yang sama.
3. **Pastikan kemampuan umumnya tidak rusak** (ajukan pertanyaan-pertanyaan umum).
4. **Evaluasi otomatis** dengan metrik atau LLM-as-a-judge (Bab 40).


## 28.10 Proyek ujung ke ujung: chatbot CS dari nol sampai jalan di laptop

Rangkaian bab-bab di buku ini bisa dirangkai menjadi satu proyek utuh:

| Langkah | Kegiatan | Bab |
|---|---|---|
| 1 | Coba dulu model instruct + system prompt yang baik. Catat jenis kesalahannya. | 18 |
| 2 | Jika masalahnya pengetahuan (SOP, katalog), tambahkan RAG. | 20 |
| 3 | Jika masalahnya gaya/format/konsistensi, siapkan 300–1.000 contoh percakapan. | 28.4 |
| 4 | Buat eval set 50–100 pertanyaan yang **tidak** ada di data latih. | 40 |
| 5 | Fine-tune dengan QLoRA di Colab (1–3 epoch). | 28.5 |
| 6 | Bandingkan model dasar vs hasil fine-tuning di eval set yang sama. | 28.9, 40 |
| 7 | Gabungkan adapter, ubah ke GGUF, kuantisasi Q4_K_M. | 28.6, 29.4 |
| 8 | Jalankan di Ollama dengan Modelfile berisi system prompt. | 16.5 |
| 9 | Sajikan lewat API/antarmuka, pantau, dan kumpulkan contoh gagal untuk perbaikan berikutnya. | 42, 44 |

## 28.11 Perkiraan waktu dan biaya

Sebagai gambaran kasar (sangat bergantung pada GPU, panjang teks, dan pengaturan):

| Skenario | Perangkat | Perkiraan waktu |
|---|---|---|
| QLoRA model 1,5B, 1.000 contoh pendek, 3 epoch | GPU T4 (Colab gratis) | ±15–40 menit |
| QLoRA model 7–8B, 5.000 contoh, 2 epoch | GPU 24 GB | ±1–3 jam |
| LoRA model 7–8B (BF16), 20.000 contoh | GPU 40–80 GB | beberapa jam |

Selalu jalankan percobaan kecil dulu (misalnya 50 langkah) untuk mengukur waktu per langkah dan memastikan tidak ada error, sebelum menjalankan training penuh.

## Latihan Bab 28

1. Buat dataset SFT berisi 50 contoh percakapan untuk sebuah toko/usaha fiktif.
2. Fine-tune model kecil (0.5B–1.5B) dengan QLoRA di Google Colab memakai kode 28.5.
3. Bandingkan jawaban model sebelum dan sesudah fine-tuning untuk 10 pertanyaan baru.
4. Hitung: jika satu lapisan berukuran 2048 × 2048 diberi LoRA dengan r = 8, berapa parameter yang dilatih? Berapa persen dari lapisan aslinya?
5. Ubah 20 baris FAQ dari spreadsheet milikmu menjadi JSONL berformat `messages`, lalu cetak hasil `apply_chat_template` untuk satu contoh.
6. Rancang eval set 30 pertanyaan untuk proyek 28.10. Pisahkan menjadi pertanyaan umum, sulit, dan di luar topik.

**Intinya Bab 28:** Coba prompt dan RAG terlebih dahulu. Lakukan fine-tuning untuk mengubah perilaku model, bukan untuk menambah pengetahuan. LoRA/QLoRA membuat fine-tuning murah dan bisa dilakukan di satu GPU. Data yang berkualitas dan chat template yang benar adalah kunci keberhasilannya.
