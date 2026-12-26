# Bab 17 — Hugging Face: Pusat Model AI Terbuka

> **Tingkat:** Menengah · **Prasyarat:** Bab 8, 13 · **Perkiraan waktu belajar:** ±3 jam · **Jalur Pemula:** tidak

**Hugging Face** adalah platform tempat ratusan ribu model, dataset, dan aplikasi demo AI dibagikan secara terbuka. Bisa dibilang, Hugging Face adalah "GitHub-nya AI". Jika ingin memakai, memodifikasi, atau melatih ulang model terbuka, hampir pasti kamu akan memakai Hugging Face.

## 17.1 Ekosistem Hugging Face

| Komponen | Fungsi |
|---|---|
| **Hub** (huggingface.co) | Tempat menyimpan & mengunduh model, dataset, dan Spaces |
| **transformers** | Pustaka untuk memuat & memakai ribuan model |
| **datasets** | Memuat & memproses dataset dengan efisien |
| **tokenizers** | Tokenizer super cepat |
| **accelerate** | Training di CPU/GPU/multi-GPU dengan kode sama |
| **peft** | Fine-tuning efisien (LoRA, QLoRA, dll.) |
| **trl** | Training LLM: SFT, DPO, reward model, RL |
| **evaluate** | Metrik evaluasi |
| **Spaces** | Hosting demo aplikasi (Gradio/Streamlit) gratis |
| **safetensors** | Format penyimpanan bobot yang aman dan cepat |

### Akun & token
1. Daftar di huggingface.co.
2. Buat **Access Token** di Settings → Access Tokens.
3. Login dari terminal/notebook:
```bash
pip install -U huggingface_hub
huggingface-cli login        # atau: hf auth login (versi baru)
```
Beberapa model (misalnya Llama atau Gemma) mengharuskan kamu menyetujui lisensinya di halaman model terlebih dulu.

## 17.2 Membaca halaman model (model card)

Sebelum memakai model, baca **model card**-nya:

- **Tugas** (text-generation, text-classification, dll.)
- **Ukuran** (jumlah parameter) → apakah memorimu cukup?
- **Bahasa** yang didukung → apakah bagus untuk bahasa Indonesia?
- **Lisensi** → apakah boleh dipakai untuk tujuan komersial?
- **Base vs Instruct/Chat** → untuk chatbot, pilih yang *Instruct/Chat*.
- **Format file** → `safetensors` (asli), `GGUF` (untuk llama.cpp/Ollama), `AWQ/GPTQ` (terkuantisasi).

Nama model biasanya berformat `pemilik/nama-model`, misalnya `Qwen/Qwen2.5-0.5B-Instruct` atau `indobenchmark/indobert-base-p1`.

## 17.3 Pipeline: cara tercepat memakai model

```python
from transformers import pipeline

# Analisis sentimen
klasifikasi = pipeline("sentiment-analysis")
print(klasifikasi("I love this product!"))

# Model multibahasa untuk teks Indonesia
sentimen_id = pipeline("text-classification",
                       model="cardiffnlp/twitter-xlm-roberta-base-sentiment")
print(sentimen_id("Pelayanannya lambat sekali, saya kecewa."))

# Zero-shot classification: klasifikasi tanpa training!
zs = pipeline("zero-shot-classification", model="joeddav/xlm-roberta-large-xnli")
print(zs("Harga BBM naik lagi mulai bulan depan",
         candidate_labels=["ekonomi", "olahraga", "teknologi"]))

# Menjawab pertanyaan dari teks
qa = pipeline("question-answering")
print(qa(question="Where is Borobudur?", context="Borobudur is a temple in Central Java, Indonesia."))

# Ringkasan, terjemahan, NER, speech-to-text, image-classification, dll.
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")
# print(asr("rekaman.mp3"))
```

> Nama model di atas hanya contoh. Selalu cari di Hub model terbaru yang paling cocok untuk tugas dan bahasamu (filter berdasarkan *Tasks* dan *Languages*).

## 17.4 Memakai LLM untuk chat

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

nama = "Qwen/Qwen2.5-0.5B-Instruct"        # model kecil, bisa jalan di CPU
tokenizer = AutoTokenizer.from_pretrained(nama)
model = AutoModelForCausalLM.from_pretrained(
    nama,
    torch_dtype="auto",      # pakai presisi bawaan model (misal bf16)
    device_map="auto",       # otomatis taruh di GPU jika ada
)

pesan = [
    {"role": "system", "content": "Kamu asisten yang menjelaskan dengan bahasa sederhana."},
    {"role": "user", "content": "Jelaskan apa itu fotosintesis dalam 3 kalimat."},
]

# Ubah percakapan ke format yang dipahami model ini (chat template)
input_ids = tokenizer.apply_chat_template(
    pesan, add_generation_prompt=True, return_tensors="pt"
).to(model.device)

output = model.generate(
    input_ids,
    max_new_tokens=200,
    do_sample=True, temperature=0.7, top_p=0.9,
)
jawaban = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)
print(jawaban)
```

Hal penting:

- `AutoTokenizer` dan `AutoModel...` otomatis memilih kelas yang tepat berdasarkan konfigurasi model.
- `apply_chat_template` mengubah percakapan ke format token khusus milik model tersebut (Bab 13.5).
- `add_generation_prompt=True` menambahkan penanda "sekarang giliran asisten".
- Hasil `generate` berisi input dan jawaban, jadi bagian input perlu dipotong.


### Apa saja yang dikeluarkan tokenizer?

```python
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
hasil = tok(["Halo!", "Apa kabar hari ini?"], padding=True, return_tensors="pt")
print(hasil["input_ids"])
print(hasil["attention_mask"])
```

| Keluaran | Arti |
|---|---|
| `input_ids` | ID setiap token. Kalimat yang lebih pendek ditambah **token padding** agar panjangnya sama dalam satu batch. |
| `attention_mask` | 1 untuk token asli, 0 untuk padding. Model mengabaikan posisi yang bernilai 0. |
| `token_type_ids` | (Hanya model tertentu seperti BERT) menandai kalimat pertama/kedua. |

Pengaturan penting:

- `truncation=True, max_length=512` → potong teks yang terlalu panjang. Tanpa ini, teks panjang bisa membuat error.
- `padding_side` → untuk **generasi** dengan model decoder (GPT, Llama, Qwen) dalam batch, padding sebaiknya di **kiri** (`tok.padding_side = "left"`), agar token terakhir setiap baris adalah teks asli dan bukan padding.
- `tok.decode(ids, skip_special_tokens=True)` → mengubah ID kembali menjadi teks tanpa token khusus.

### Pengaturan generasi yang sering dipakai

| Parameter `generate()` | Fungsi |
|---|---|
| `max_new_tokens` | Batas jumlah token baru |
| `do_sample=False` | Greedy (selalu pilih token terbaik) |
| `do_sample=True, temperature, top_p, top_k` | Sampling (Bab 13.2) |
| `repetition_penalty` | Mengurangi pengulangan (misalnya 1,1) |
| `num_beams` | Beam search: mencari beberapa kemungkinan jalur sekaligus (lebih umum untuk terjemahan/ringkasan) |
| `eos_token_id` | Token yang menandakan jawaban selesai |

### Kelas `AutoModel` yang umum

| Kelas | Untuk |
|---|---|
| `AutoModelForCausalLM` | LLM / generasi teks (GPT, Llama, Qwen) |
| `AutoModelForSequenceClassification` | Klasifikasi teks |
| `AutoModelForTokenClassification` | NER (mengenali nama orang, tempat, dll.) |
| `AutoModelForQuestionAnswering` | QA ekstraktif |
| `AutoModelForSeq2SeqLM` | Terjemahan/ringkasan (T5, BART) |
| `AutoModel` | Hanya "badan" model, tanpa kepala tugas (untuk embedding) |

## 17.5 Streaming: teks muncul kata demi kata

```python
from transformers import TextStreamer
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
model.generate(input_ids, max_new_tokens=200, streamer=streamer)
```

## 17.6 Memuat model besar di memori kecil (quantization saat memuat)

```python
from transformers import BitsAndBytesConfig
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained("nama/model-7b-instruct",
                                             quantization_config=bnb, device_map="auto")
# Model 7B yang butuh ~14 GB di BF16 kini hanya ~4-5 GB. (Butuh GPU NVIDIA + pip install bitsandbytes)
```

## 17.7 Pustaka `datasets`

```python
from datasets import load_dataset

ds = load_dataset("imdb")            # unduh dari Hub
print(ds)                            # DatasetDict: train, test
print(ds["train"][0])

# Dari file sendiri
ds_csv  = load_dataset("csv",  data_files="data_saya.csv")
ds_json = load_dataset("json", data_files="data_saya.jsonl")

# Memproses massal dengan map (cepat & hemat memori)
def tokenisasi(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)
ds_tok = ds.map(tokenisasi, batched=True)

# Filter, acak, ambil sebagian, bagi
kecil = ds["train"].shuffle(seed=42).select(range(1000))
pisah = kecil.train_test_split(test_size=0.1)
```

Format **JSONL** (satu objek JSON per baris) adalah format paling umum untuk dataset fine-tuning LLM:
```json
{"messages": [{"role": "user", "content": "Apa ibu kota Jawa Barat?"}, {"role": "assistant", "content": "Bandung."}]}
{"messages": [{"role": "user", "content": "Sebutkan 3 warna primer."}, {"role": "assistant", "content": "Merah, kuning, dan biru."}]}
```

## 17.8 Fine-tuning model klasifikasi dengan `Trainer`

Contoh berikut melatih model untuk klasifikasi sentimen. Pola yang sama berlaku untuk banyak tugas lain.

```python
import numpy as np
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)

nama_model = "distilbert-base-uncased"   # untuk teks Indonesia, coba "indobenchmark/indobert-base-p1"
ds = load_dataset("imdb")
ds = {"train": ds["train"].shuffle(seed=42).select(range(2000)),
      "test":  ds["test"].shuffle(seed=42).select(range(500))}

tokenizer = AutoTokenizer.from_pretrained(nama_model)
def tok(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)
ds = {k: v.map(tok, batched=True) for k, v in ds.items()}

model = AutoModelForSequenceClassification.from_pretrained(
    nama_model, num_labels=2,
    id2label={0: "negatif", 1: "positif"}, label2id={"negatif": 0, "positif": 1})

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": (np.argmax(logits, axis=-1) == labels).mean()}

args = TrainingArguments(
    output_dir="hasil-sentimen",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=2,
    weight_decay=0.01,
    eval_strategy="epoch",          # di versi lama namanya evaluation_strategy
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_steps=20,
    report_to="none",
)

trainer = Trainer(
    model=model, args=args,
    train_dataset=ds["train"], eval_dataset=ds["test"],
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)
trainer.train()
print(trainer.evaluate())

trainer.save_model("model-sentimen-saya")
tokenizer.save_pretrained("model-sentimen-saya")
```

`Trainer` mengurus training loop, evaluasi, checkpoint, mixed precision, multi-GPU, dan pencatatan (logging) untukmu.

## 17.9 Menyimpan dan membagikan model

```python
model.save_pretrained("folder-model")          # simpan lokal (format safetensors)
tokenizer.save_pretrained("folder-model")

model.push_to_hub("username/nama-model-saya")   # unggah ke Hub
tokenizer.push_to_hub("username/nama-model-saya")

# Memuat kembali
from transformers import pipeline
clf = pipeline("text-classification", model="folder-model")
```

Isi folder model biasanya:
```
config.json              ← arsitektur (jumlah lapisan, dimensi, dll.)
model.safetensors        ← bobot (parameter)
tokenizer.json, tokenizer_config.json, special_tokens_map.json
generation_config.json   ← pengaturan default generate
```

## 17.10 Model yang bagus untuk Bahasa Indonesia

Ekosistem AI berubah sangat cepat, jadi anggaplah daftar ini sebagai **titik awal pencarian**, bukan rekomendasi akhir:

- **Encoder (klasifikasi, NER, embedding):** keluarga IndoBERT/IndoNLU, XLM-RoBERTa, model embedding multibahasa (misalnya keluarga `multilingual-e5`, `bge-m3`).
- **LLM terbuka multibahasa:** keluarga Qwen, Llama, Gemma, Mistral — banyak yang sudah cukup baik berbahasa Indonesia.
- **Model khusus Asia Tenggara/Indonesia:** misalnya SeaLLM, SEA-LION, Sailor, dan berbagai proyek komunitas Indonesia (cari "Indonesian" di Hub).
- **Benchmark & dataset Indonesia:** IndoNLU, NusaX, dan proyek NusaCrowd.

Bab 26 membahas lebih dalam cara model memahami bahasa Indonesia dan bahasa daerah. Untuk membandingkan model, gunakan halaman *Open LLM Leaderboard* dan papan peringkat khusus bahasa atau wilayah.


## 17.11 Membaca `config.json` sebuah model

Setiap model di Hub punya `config.json` yang menjelaskan arsitekturnya. Berikut contoh isi (disederhanakan) dan artinya:

```json
{
  "architectures": ["Qwen2ForCausalLM"],
  "hidden_size": 896,                 // panjang vektor setiap token (n_embd)
  "num_hidden_layers": 24,            // jumlah blok Transformer
  "num_attention_heads": 14,          // jumlah head attention
  "num_key_value_heads": 2,           // < num_attention_heads berarti memakai GQA (Bab 12.9)
  "intermediate_size": 4864,          // lebar lapisan feed-forward
  "vocab_size": 151936,               // jumlah token di kosakata
  "max_position_embeddings": 32768,   // panjang konteks maksimum
  "rope_theta": 1000000.0,            // pengaturan RoPE
  "torch_dtype": "bfloat16"           // presisi bobot yang disimpan
}
```

Dari angka-angka ini kamu bisa memperkirakan ukuran model dan kebutuhan memorinya, serta memahami istilah di model card. Bandingkan dengan Mini-GPT di Bab 14 (`n_embd` 128, 4 lapisan, 4 head, kosakata 31): strukturnya sama, hanya skalanya yang jauh berbeda.

## 17.12 Kesalahan umum saat memakai Hugging Face

| Masalah | Penyebab | Solusi |
|---|---|---|
| Unduhan sangat besar/lambat, disk penuh | Model disimpan di cache (`~/.cache/huggingface`) | Atur lokasi cache dengan env `HF_HOME`; hapus model yang tidak dipakai |
| Error `401`/`403` saat mengunduh | Model berlisensi khusus (gated) | Setujui lisensi di halaman model, lalu login dengan token |
| `trust_remote_code` diminta | Model memakai kode arsitektur sendiri | Hanya aktifkan untuk sumber tepercaya; baca kodenya (Bab 45.5) |
| Jawaban chat aneh atau tidak berhenti | Tidak memakai `apply_chat_template` | Selalu gunakan chat template untuk model instruct |
| Peringatan "Some weights were not initialized" | Kepala baru (misalnya klasifikasi) belum dilatih | Normal saat fine-tuning; kepala itu memang harus dilatih |
| Hasil berbeda dengan contoh di model card | Versi pustaka berbeda | Perbarui `transformers`, atau samakan versinya dengan model card |

## Latihan Bab 17

1. Pakai `pipeline("zero-shot-classification")` untuk mengelompokkan 10 judul berita Indonesia ke kategori pilihanmu.
2. Jalankan contoh chat 17.4. Ubah system prompt agar model menjawab seperti guru SD.
3. Fine-tune model klasifikasi (17.8) di dataset sentimen Bahasa Indonesia dari Hub (cari "indonesian sentiment").
4. Buka `config.json` dua model berbeda ukuran dari keluarga yang sama. Bandingkan `hidden_size`, `num_hidden_layers`, dan `vocab_size`.
5. Tokenisasi dua kalimat berbeda panjang dengan `padding=True`. Tunjukkan di mana `attention_mask` bernilai 0.

**Intinya Bab 17:** Hugging Face menyediakan model dan pustaka. Gunakan `pipeline` untuk hasil cepat, `AutoTokenizer` + `AutoModel...` untuk kontrol penuh, `datasets` untuk data, dan `Trainer` untuk fine-tuning. Selalu baca model card dan lisensinya.
