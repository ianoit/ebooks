# Bab 29 — Memodifikasi Model dari Hugging Face

> **Tingkat:** Lanjut · **Prasyarat:** Bab 17, 28 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak
>
> Bab tingkat lanjut. Jika tujuanmu **memakai** AI (bukan melatih atau mengubah model), bab ini boleh dilewati dulu dan dibaca nanti.

Selain fine-tuning, ada banyak cara lain untuk **mengubah** model yang sudah ada: mengganti "kepala" (bagian output), mengecilkan ukurannya, menggabungkan beberapa model, memperpanjang konteks, menambah kosakata, atau mengubahnya ke format lain. Bab ini membahas teknik-teknik tersebut.

## 29.1 Melihat isi model

Langkah pertama sebelum memodifikasi sesuatu adalah memahami bentuknya.

```python
from transformers import AutoModelForCausalLM, AutoConfig

nama = "Qwen/Qwen2.5-0.5B-Instruct"
config = AutoConfig.from_pretrained(nama)
print(config)          # jumlah lapisan, dimensi, jumlah head, ukuran vocab, panjang konteks, dll.

model = AutoModelForCausalLM.from_pretrained(nama)
print(model)           # struktur lengkap lapisan

for nama_param, p in list(model.named_parameters())[:10]:
    print(nama_param, tuple(p.shape))

total = sum(p.numel() for p in model.parameters())
print(f"Total parameter: {total/1e6:.1f} juta")
```

Kamu akan melihat struktur yang sudah dikenal dari Bab 12 dan 13: `embed_tokens`, sederet `layers` yang masing-masing berisi `self_attn` (`q_proj`, `k_proj`, `v_proj`, `o_proj`) dan `mlp` (`gate_proj`, `up_proj`, `down_proj`), normalisasi, dan `lm_head`.

## 29.2 Membekukan sebagian lapisan

```python
# Bekukan semua, lalu buka beberapa lapisan terakhir saja
for p in model.parameters():
    p.requires_grad = False
for p in model.model.layers[-2:].parameters():     # 2 lapisan terakhir
    p.requires_grad = True
for p in model.lm_head.parameters():
    p.requires_grad = True

dilatih = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameter yang dilatih: {dilatih/1e6:.1f} juta")
```

Lapisan awal menyimpan pengetahuan umum (misalnya tata bahasa dasar), sedangkan lapisan akhir lebih spesifik terhadap tugas. Melatih lapisan akhir saja merupakan bentuk fine-tuning yang ringan.

## 29.3 Mengganti atau menambah "kepala" (head)

Model bisa dipakai sebagai **badan (backbone)** yang menghasilkan representasi, lalu dipasangi kepala baru sesuai tugas kita.

```python
import torch, torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class KlasifikasiKustom(nn.Module):
    def __init__(self, nama_backbone, n_kelas):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(nama_backbone)
        dim = self.backbone.config.hidden_size
        self.kepala = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, n_kelas))

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # mean pooling: rata-rata vektor semua token (abaikan padding)
        mask = attention_mask.unsqueeze(-1).float()
        rata = (out * mask).sum(1) / mask.sum(1)
        return self.kepala(rata)

model = KlasifikasiKustom("indobenchmark/indobert-base-p1", n_kelas=5)
tok = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
batch = tok(["Barangnya bagus sekali!", "Pengiriman lama."], padding=True, return_tensors="pt")
print(model(**batch).shape)     # (2, 5)
```

Contoh lain: menambahkan kepala regresi (menebak skor 1–5), kepala multi-label, atau beberapa kepala sekaligus (multi-task).

## 29.4 Quantization: mengecilkan model

**Quantization** menyimpan bobot dengan angka berpresisi lebih rendah (misalnya dari 16-bit menjadi 4-bit).

**Analogi:** mengubah foto RAW berukuran 50 MB menjadi JPEG 2 MB. Ada sedikit detail yang hilang, tetapi untuk dilihat sehari-hari perbedaannya hampir tidak terasa.

| Format/metode | Dipakai untuk | Catatan |
|---|---|---|
| **bitsandbytes** (8-bit/4-bit NF4) | Memuat model di GPU NVIDIA via `transformers`; QLoRA | Paling mudah, langsung saat memuat |
| **GPTQ**, **AWQ** | Inferensi cepat di GPU (vLLM, TGI) | Kuantisasi dengan data kalibrasi |
| **GGUF** (llama.cpp) | Menjalankan di CPU, Mac, laptop, Ollama, LM Studio | Banyak varian: Q8_0, Q6_K, Q5_K_M, Q4_K_M, dll. |
| **FP8** | GPU modern (seri Hopper/Blackwell ke atas) | Hampir tanpa penurunan kualitas |


### Bagaimana kuantisasi bekerja? Contoh angka

Misalkan ada 4 bobot: **0,12 · −0,50 · 0,33 · 0,90**. Kita ingin menyimpannya sebagai bilangan bulat 8-bit (−127 sampai 127).

1. Cari nilai absolut terbesar: 0,90.
2. Hitung **skala** = 0,90 ÷ 127 ≈ **0,00709**. Artinya, satu "langkah" bilangan bulat mewakili 0,00709.
3. Bagi setiap bobot dengan skala, lalu bulatkan: 0,12 ÷ 0,00709 ≈ 16,9 → **17**; hasil lengkapnya **[17, −71, 47, 127]**.
4. Saat dipakai, kalikan kembali dengan skala: [0,1205; −0,5031; 0,3331; 0,9000].

Kesalahannya sangat kecil (paling besar sekitar 0,003), sementara ukuran penyimpanan turun dari 16 bit menjadi 8 bit per bobot. Kuantisasi 4-bit bekerja serupa dengan hanya 16 kemungkinan nilai, sehingga kesalahannya lebih besar. Teknik canggih seperti **NF4**, **GPTQ**, **AWQ**, atau varian **K-quant** di GGUF memakai trik tambahan: skala terpisah untuk setiap blok kecil bobot, memilih titik-titik nilai yang sesuai dengan sebaran bobot, atau melindungi bobot-bobot yang paling berpengaruh.

**Mengapa model tetap pintar setelah dikuantisasi?** Karena kesalahan kecil yang tersebar acak di miliaran bobot cenderung saling meniadakan, dan model besar punya banyak "cadangan" informasi.

**Panduan memilih tingkat kuantisasi GGUF:**

- `Q8_0`: hampir identik dengan aslinya, ukurannya sekitar setengah dari FP16.
- `Q5_K_M` / `Q6_K`: kualitas sangat baik.
- `Q4_K_M`: paling populer karena seimbang antara ukuran dan kualitas.
- `Q3`, `Q2`: sangat kecil, tetapi kualitasnya mulai turun dengan jelas.

Model besar yang dikuantisasi biasanya **lebih bagus** daripada model kecil berpresisi penuh dengan ukuran file yang sama.

### Mengubah model Hugging Face ke GGUF

```bash
# 1. Ambil llama.cpp
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
pip install -r requirements.txt

# 2. Konversi model HF (folder berisi config.json & safetensors) ke GGUF 16-bit
python convert_hf_to_gguf.py /path/ke/model-cs-kopi-full --outfile model-f16.gguf --outtype f16

# 3. Kuantisasi ke 4-bit (setelah build llama.cpp, lihat README-nya)
./build/bin/llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M

# 4. Coba jalankan
./build/bin/llama-cli -m model-Q4_K_M.gguf -p "Halo, apa kabar?"
```

Setelah itu, model bisa dipakai di **Ollama** (Bab 16) dengan `Modelfile`.

## 29.5 Pruning: memangkas bagian yang kurang penting

**Pruning** membuang bobot, neuron, attention head, atau bahkan seluruh lapisan yang kontribusinya kecil.

**Analogi:** memangkas ranting pohon yang tidak berbuah agar pohon lebih ringan.

- **Unstructured pruning**: menolkan bobot-bobot kecil satu per satu. Ukuran file belum tentu berkurang tanpa dukungan hardware khusus.
- **Structured pruning**: membuang struktur utuh (head, neuron, lapisan). Model benar-benar menjadi lebih kecil dan cepat.
- Setelah pruning, biasanya model dilatih sedikit lagi (**healing**) untuk memulihkan kualitas, sering dikombinasikan dengan distillation.

```python
# Contoh sederhana: membuang beberapa lapisan tengah (layer dropping) — eksperimen!
import torch.nn as nn
lapisan = model.model.layers
simpan = [i for i in range(len(lapisan)) if i not in (10, 11, 12)]
model.model.layers = nn.ModuleList([lapisan[i] for i in simpan])
model.config.num_hidden_layers = len(simpan)
# Catatan: beberapa arsitektur menyimpan indeks lapisan (layer_idx) untuk KV cache;
# sesuaikan atribut itu jika generate() error. Lalu evaluasi & latih ulang sebentar.
```

## 29.6 Knowledge distillation: model besar mengajari model kecil

**Distillation** melatih model kecil (**student/murid**) untuk meniru model besar (**teacher/guru**).

**Analogi:** seorang profesor senior tidak hanya memberi kunci jawaban ("jawabannya B"), tetapi juga menunjukkan seberapa yakin ia pada setiap pilihan ("70% B, 25% C, 5% A; C juga masuk akal karena..."). Dari penjelasan seperti ini, murid belajar jauh lebih banyak dibanding hanya dari kunci jawaban.

Dua cara umum:

1. **Logit distillation**: murid dilatih agar distribusi probabilitasnya mirip guru (pakai *KL divergence* dengan *temperature*).
2. **Data distillation (sequence-level)**: guru menghasilkan banyak jawaban berkualitas, lalu murid di-SFT dengan jawaban-jawaban itu. **Ini cara yang paling praktis** dan banyak dipakai untuk membuat model kecil yang kuat.

```python
import torch.nn.functional as F

def loss_distillation(logits_murid, logits_guru, label, T=2.0, alpha=0.5):
    # bagian "meniru nuansa guru"
    kl = F.kl_div(F.log_softmax(logits_murid / T, dim=-1),
                  F.softmax(logits_guru / T, dim=-1),
                  reduction="batchmean") * (T * T)
    # bagian "jawaban benar"
    ce = F.cross_entropy(logits_murid, label)
    return alpha * kl + (1 - alpha) * ce
```

> Perhatikan **syarat lisensi dan ketentuan layanan**: beberapa penyedia model melarang memakai output modelnya untuk melatih model pesaing. Selalu periksa.

## 29.7 Model merging: menggabungkan beberapa model

Beberapa model hasil fine-tuning **dari model dasar yang sama** bisa digabungkan bobotnya menjadi satu model, tanpa training tambahan!

**Analogi:** mencampur cat. Model A pintar matematika, model B pintar menulis puisi; campuran yang tepat bisa menghasilkan model yang cukup baik untuk keduanya.

Metode populer:

- **Linear / model soup**: rata-rata berbobot.
- **SLERP**: mencampur dua model mengikuti lintasan melengkung, bukan garis lurus.
- **Task arithmetic**: `model_dasar + (fine_tune_A − dasar) + (fine_tune_B − dasar)`.
- **TIES / DARE**: mengurangi pertentangan antara perubahan-perubahan dari model yang berbeda.

Alat utama: **mergekit**.

```yaml
# merge.yaml
merge_method: slerp
base_model: model-matematika
slices:
  - sources:
      - model: model-matematika
        layer_range: [0, 24]
      - model: model-puisi
        layer_range: [0, 24]
parameters:
  t: 0.5          # 0 = sepenuhnya model pertama, 1 = sepenuhnya model kedua
dtype: bfloat16
```
```bash
pip install mergekit
mergekit-yaml merge.yaml ./model-gabungan
```

Syarat penting: arsitektur harus sama, idealnya berasal dari model dasar yang sama. Selalu evaluasi hasil penggabungan, karena kadang hasilnya bagus, tetapi kadang justru rusak.

## 29.8 Menambah token baru ke tokenizer

Berguna jika bidangmu memiliki istilah atau token khusus (misalnya `<PRODUK>`, atau penanda format).

```python
tokenizer.add_special_tokens({"additional_special_tokens": ["<PRODUK>", "</PRODUK>"]})
model.resize_token_embeddings(len(tokenizer))
# Embedding untuk token baru masih acak → WAJIB dilatih (fine-tuning),
# dan jika memakai LoRA, sertakan embed_tokens & lm_head di modules_to_save.
```

## 29.9 Memperpanjang konteks (context extension)

Model yang dilatih dengan konteks 4K bisa diperpanjang menjadi 16K–128K dengan teknik **RoPE scaling** (misalnya *linear*, *NTK-aware*, **YaRN**), biasanya diikuti fine-tuning singkat pada teks panjang. Banyak model modern mendukung pengaturan ini lewat `config.json` (`rope_scaling`). Baca model card untuk mengetahui cara yang dianjurkan pembuatnya.

## 29.10 Steering & interpretability (topik lanjutan)

Bidang **mechanistic interpretability** mempelajari "apa yang terjadi di dalam" model. Salah satu temuan praktis: konsep tertentu (misalnya "sopan", "bahasa formal") sering berhubungan dengan **arah tertentu** dalam ruang aktivasi model. Dengan menambahkan vektor arah tersebut saat inferensi (**activation steering**), perilaku model bisa digeser tanpa training. Alat seperti **TransformerLens** dan riset tentang *sparse autoencoders* bisa menjadi titik awal untuk mempelajari topik ini.

## 29.11 Mengekspor model ke format lain

| Tujuan | Format/alat |
|---|---|
| Laptop/CPU/Mac, Ollama, LM Studio | **GGUF** (llama.cpp) |
| Server GPU berperforma tinggi | Safetensors + **vLLM** / **SGLang** / **TGI**, versi AWQ/GPTQ/FP8 |
| Aplikasi lintas platform, edge device | **ONNX** (`optimum`), **ExecuTorch** |
| Mac (Apple Silicon) | **MLX** (`mlx-lm`) |
| HP Android/iOS | GGUF (llama.cpp), MLC LLM, ExecuTorch, Core ML |
| Browser | **Transformers.js**, WebLLM (WebGPU) |

```bash
# Contoh ekspor ke ONNX dengan Optimum
pip install optimum[onnxruntime]
optimum-cli export onnx --model distilbert-base-uncased-finetuned-sst-2-english onnx-sentimen/
```

## 29.12 Mengunggah model modifikasimu

Saat membagikan model hasil modifikasi:

1. Patuhi **lisensi model dasar** (beberapa lisensi mewajibkan nama/atribusi tertentu).
2. Tulis **model card**: model dasar, data latih, cara training, hasil evaluasi, keterbatasan, risiko.
3. Gunakan format **safetensors**.


## 29.13 Memilih teknik modifikasi yang tepat

| Tujuan | Teknik | Bab |
|---|---|---|
| Model muat di laptop/GPU kecil | Kuantisasi (GGUF Q4_K_M, AWQ, bitsandbytes 4-bit) | 29.4 |
| Model lebih cepat untuk satu tugas sempit | Distillation ke model kecil, lalu kuantisasi | 29.6 |
| Model mengikuti gaya/format tertentu | Fine-tuning LoRA/QLoRA | 28 |
| Menambah tugas klasifikasi/regresi di atas LLM/encoder | Ganti/tambah kepala | 29.3 |
| Menggabungkan kemampuan dua model sejenis tanpa training | Model merging | 29.7 |
| Membaca dokumen lebih panjang | Context extension (RoPE scaling) | 29.9 |
| Mengurangi ukuran model secara struktural | Pruning + healing | 29.5 |
| Menjalankan di HP, browser, atau Mac | Ekspor (GGUF, ONNX, MLX, Transformers.js) | 29.11 |

**Urutan yang aman:** buat eval set dulu (Bab 40) → lakukan **satu** modifikasi → ukur ulang → lanjutkan modifikasi berikutnya. Jika melakukan beberapa modifikasi sekaligus lalu hasilnya buruk, kamu tidak akan tahu mana penyebabnya.

## Latihan Bab 29

1. Cetak struktur `Qwen/Qwen2.5-0.5B-Instruct`. Hitung jumlah parameter per lapisan dan di `embed_tokens`.
2. Bangun `KlasifikasiKustom` (29.3) dan latih untuk klasifikasi topik berita Indonesia.
3. Konversi sebuah model kecil ke GGUF Q4_K_M, bandingkan ukuran file dan kualitas jawabannya dengan versi aslinya.
4. Coba buang 2–4 lapisan dari model kecil (29.5). Seberapa besar kualitasnya turun?
5. Kuantisasi 8-bit secara manual bobot [−0,8; 0,05; 0,4; 0,6] seperti contoh di 29.4. Berapa kesalahan terbesarnya?

**Intinya Bab 29:** Model terbuka bisa dimodifikasi dengan berbagai cara: membekukan atau melatih lapisan tertentu, mengganti kepala, mengecilkan ukuran dengan quantization/pruning/distillation, menggabungkan dengan merging, memperpanjang konteks, dan mengekspor ke berbagai format. Selalu evaluasi setelah setiap modifikasi.
