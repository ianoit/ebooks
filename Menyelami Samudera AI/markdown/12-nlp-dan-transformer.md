# Bab 12 — NLP dan Arsitektur Transformer

> **Tingkat:** Menengah · **Prasyarat:** Bab 8 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** tidak

**NLP (Natural Language Processing)** adalah cabang AI yang membuat komputer mampu memahami dan menghasilkan bahasa manusia. **Transformer** adalah arsitektur yang mengubah total bidang NLP dan menjadi dasar semua LLM modern (GPT, Claude, Llama, Gemini, Qwen, Mistral, dan lainnya).

Bab ini mungkin yang paling penting di buku ini, jadi bacalah pelan-pelan.

## 12.1 Masalah pertama: komputer tidak mengerti huruf

Komputer hanya mengerti angka. Jadi, teks harus diubah menjadi angka melalui tiga tahap:

![Dari teks menjadi vektor: tokenisasi, ID, embedding](../gambar/07-teks-ke-vektor.png)

## 12.2 Tokenisasi

**Token** adalah potongan teks yang menjadi satuan terkecil yang diproses model. Ada tiga cara memotong teks:

| Pendekatan | Contoh "makanan" | Kelebihan | Kekurangan |
|---|---|---|---|
| Per kata | `["makanan"]` | Intuitif | Kosakata sangat besar; kata baru tidak dikenal |
| Per huruf | `["m","a","k","a","n","a","n"]` | Kosakata kecil | Urutan sangat panjang, makna per huruf lemah |
| **Subword** | `["makan", "an"]` | Seimbang | — |

LLM modern memakai **subword tokenization**, misalnya **BPE (Byte-Pair Encoding)**, WordPiece, atau SentencePiece.

**Cara kerja BPE (versi sederhana):**

1. Mulai dari huruf-huruf individual.
2. Cari pasangan yang paling sering muncul berdampingan di data (misalnya `a`+`n`).
3. Gabungkan pasangan itu menjadi satu token baru (`an`).
4. Ulangi sampai jumlah kosakata mencapai target (misalnya 32.000–200.000 token).

Hasilnya, kata yang umum menjadi 1 token, sedangkan kata yang jarang dipecah menjadi beberapa token.

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
teks = "Saya suka makan nasi goreng"
print(tok.tokenize(teks))     # potongan token
print(tok.encode(teks))       # ID token
print(len(tok.encode(teks)))
```

> **Fakta menarik:** Tokenizer yang sebagian besar dilatih dengan teks bahasa Inggris memecah teks Bahasa Indonesia menjadi **lebih banyak token**. Akibatnya, untuk isi yang sama, teks Indonesia lebih "mahal" (biaya API dihitung per token) dan lebih cepat menghabiskan batas panjang konteks. Model yang tokenizernya dilatih dengan data multibahasa lebih efisien.

**Aturan praktis:** dalam bahasa Inggris, 1 token ≈ ¾ kata. Bahasa Indonesia biasanya membutuhkan lebih banyak token per kata.


### Contoh BPE langkah demi langkah

Misalkan korpus kecil kita berisi kata "makan" (5 kali), "makanan" (3 kali), "makam" (2 kali), dan "malam" (2 kali). Awalnya setiap kata dipecah per huruf. BPE lalu berulang kali menggabungkan **pasangan yang paling sering muncul berdampingan**:

| Langkah | Pasangan digabung | Muncul | Alasan |
|---|---|---|---|
| 1 | `m` + `a` → `ma` | 12 kali | Ada di awal keempat kata |
| 2 | `a` + `n` → `an` | 11 kali | Ada di "makan" dan dua kali di "makanan" |
| 3 | `ma` + `k` → `mak` | 10 kali | "makan", "makanan", "makam" |
| 4 | `mak` + `an` → `makan` | 8 kali | "makan" dan "makanan" |

Setelah 4 langkah, kata-kata itu terpecah menjadi:

- "makan" → `[makan]` (1 token)
- "makanan" → `[makan] [an]` (2 token)
- "makam" → `[mak] [a] [m]` (3 token)
- "malam" → `[ma] [l] [a] [m]` (4 token)

Kata yang sering muncul menjadi satu token utuh, sedangkan kata jarang dipecah menjadi potongan. Perhatikan juga bahwa `an` menjadi token tersendiri. Akhiran seperti "-an" sangat umum dalam bahasa Indonesia, sehingga tokenizer yang dilatih dengan teks Indonesia akan mempelajarinya secara alami. Tokenizer LLM sungguhan menjalankan proses ini puluhan ribu kali pada miliaran kata.

## 12.3 Embedding: kata sebagai titik di "peta makna"

**Embedding** mengubah setiap token menjadi vektor (misalnya 768 atau 4096 angka). Vektor ini **dipelajari** selama training sehingga kata yang maknanya mirip letaknya berdekatan.

**Analogi:** bayangkan peta sebuah kota. Semua tempat makan berkumpul di satu area, semua sekolah di area lain. "Rendang" dekat dengan "gulai", jauh dari "sepeda".

Contoh terkenal dari Word2Vec:
```
vektor("raja") − vektor("pria") + vektor("wanita") ≈ vektor("ratu")
```
Artinya, arah tertentu dalam ruang embedding bisa mewakili konsep seperti "jenis kelamin" atau "kerajaan".

Di PyTorch, embedding sebenarnya hanyalah sebuah tabel besar:
```python
import torch.nn as nn
emb = nn.Embedding(num_embeddings=50000, embedding_dim=768)   # 50.000 token, masing-masing 768 angka
```

### Masalah: makna kata bergantung pada konteks
"Bisa" dalam "dia **bisa** berenang" (mampu) berbeda dengan "**bisa** ular" (racun). Embedding biasa memberi vektor yang sama untuk keduanya. Di sinilah **attention** berperan.

## 12.4 Attention: setiap kata "melihat" kata lain

**Ide utama:** untuk memahami satu kata, lihat kata-kata lain dalam kalimat dan tentukan **mana yang paling berkaitan**.

Kalimat: *"Kucing itu tidak menyeberang jalan karena **ia** terlalu lelah."*
Saat memproses "ia", model perlu tahu "ia" merujuk ke "kucing", bukan "jalan". Attention membuat "ia" memberi perhatian besar pada kata "kucing".

### Query, Key, Value — analogi perpustakaan

Setiap token membuat tiga vektor:

- **Query (Q)** = "Apa yang sedang saya cari?" — seperti pertanyaan yang kamu ketik di mesin pencari perpustakaan.
- **Key (K)** = "Apa isi saya?" — seperti label atau judul di punggung buku.
- **Value (V)** = "Informasi yang saya berikan" — isi buku itu sendiri.

Proses:

1. Bandingkan **Query** sebuah kata dengan **Key** semua kata (dot product) → skor relevansi.
2. Ubah skor menjadi persentase dengan **softmax** → bobot perhatian.
3. Gabungkan **Value** semua kata sesuai bobot tersebut → representasi baru yang kaya akan konteks.

Rumus terkenalnya:

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d ) · V
```

Pembagian dengan `√d` (akar dari dimensi) dilakukan agar angkanya tidak terlalu besar, sehingga softmax tetap stabil.

```python
import torch, torch.nn.functional as F, math

def attention(Q, K, V, mask=None):
    d = Q.size(-1)
    skor = Q @ K.transpose(-2, -1) / math.sqrt(d)       # (seq, seq): relevansi tiap pasangan kata
    if mask is not None:
        skor = skor.masked_fill(mask == 0, float("-inf"))
    bobot = F.softmax(skor, dim=-1)                     # tiap baris jumlahnya 1
    return bobot @ V, bobot

seq_len, d = 4, 8
x = torch.randn(seq_len, d)                    # 4 token, masing-masing vektor 8 dimensi
Wq, Wk, Wv = (torch.randn(d, d) for _ in range(3))
out, bobot = attention(x @ Wq, x @ Wk, x @ Wv)
print(bobot)      # matriks 4x4: seberapa besar tiap token memperhatikan token lain
```


### Contoh attention dengan angka

Kalimat: "kucing itu tidur". Supaya mudah dihitung, setiap vektor hanya berisi 2 angka.

| Token | Key (K) | Value (V) |
|---|---|---|
| kucing | [1, 0] | [1, 0] |
| itu | [0, 1] | [0, 1] |
| tidur | [1, 1] | [0,5; 0,5] |

Kita hitung representasi baru untuk kata **"tidur"**, dengan Query `q = [1, 0]` (anggap saja artinya "aku mencari subjek: siapa yang tidur?").

**Langkah 1 — skor relevansi** (dot product q dengan setiap K, dibagi √2 ≈ 1,414):

- kucing: (1×1 + 0×0) ÷ 1,414 = **0,707**
- itu: (1×0 + 0×1) ÷ 1,414 = **0**
- tidur: (1×1 + 0×1) ÷ 1,414 = **0,707**

**Langkah 2 — softmax** menjadi bobot perhatian: **[0,401; 0,198; 0,401]**. Kata "tidur" memberi perhatian besar pada "kucing" dan dirinya sendiri, dan perhatian kecil pada "itu".

**Langkah 3 — campurkan Value** sesuai bobot:
`0,401 × [1, 0] + 0,198 × [0, 1] + 0,401 × [0,5; 0,5] = [0,602; 0,398]`

Vektor baru "tidur" kini **mengandung informasi dari "kucing"**. Setelah melewati banyak lapisan attention, model "tahu" bahwa yang tidur adalah kucing. Pada model sungguhan, vektor Q, K, dan V berisi ratusan hingga ribuan angka, dan nilainya **dipelajari** saat training melalui matriks Wq, Wk, dan Wv.

### Self-attention & causal mask
- **Self-attention**: Q, K, V semuanya berasal dari kalimat yang sama.
- **Causal (masked) attention**: dalam model seperti GPT yang menebak kata berikutnya, sebuah kata **tidak boleh mengintip kata-kata setelahnya**. Untuk itu dipasang "penutup" (mask) berbentuk segitiga:

![Causal mask: setiap kata hanya boleh melihat dirinya dan kata-kata sebelumnya](../gambar/07-causal-mask.png)

```python
mask = torch.tril(torch.ones(seq_len, seq_len))   # segitiga bawah
```

### Multi-head attention
Alih-alih satu attention, digunakan beberapa attention (**heads**) secara paralel, misalnya 12 atau 32. Setiap head bisa berfokus pada aspek yang berbeda: satu memperhatikan hubungan subjek-predikat, satu memperhatikan kata ganti, satu memperhatikan kata yang berdekatan, dan seterusnya. Hasilnya digabung.

**Analogi:** sebuah tim editor; ada yang memeriksa tata bahasa, ada yang memeriksa fakta, dan ada yang memeriksa gaya bahasa.

## 12.5 Positional encoding: memberi tahu urutan kata

Attention sendiri tidak memperhatikan urutan kata. "Anjing menggigit orang" dan "orang menggigit anjing" akan terlihat sama! Karena itu, ditambahkan informasi posisi:

- **Sinusoidal** (Transformer asli): pola gelombang sinus/kosinus.
- **Learned** (GPT-2): tabel posisi yang dipelajari.
- **RoPE (Rotary Position Embedding)**: "memutar" vektor Q dan K sesuai posisinya. Dipakai di sebagian besar LLM modern (Llama, Qwen, Mistral) karena lebih baik untuk konteks panjang.

## 12.6 Satu blok Transformer

Satu **blok Transformer** terdiri dari:

![Satu blok Transformer](../gambar/07-blok-transformer.png)

- **Attention** = tahap "berdiskusi": token-token saling bertukar informasi.
- **Feed-forward (MLP)** = tahap "berpikir sendiri": tiap token mengolah informasi yang sudah ia kumpulkan secara mandiri. Banyak "pengetahuan fakta" model diduga tersimpan di bagian ini.
- **Residual + LayerNorm** = menjaga training tetap stabil walaupun bloknya ditumpuk sangat banyak.

Sebuah LLM terdiri dari **embedding → N blok Transformer yang ditumpuk (misalnya 32 atau 80) → lapisan output** yang memberi skor untuk setiap token di kosakata.

## 12.7 Tiga keluarga Transformer

| Jenis | Contoh | Cara kerja | Cocok untuk |
|---|---|---|---|
| **Encoder-only** | BERT, RoBERTa, IndoBERT | Melihat seluruh kalimat dua arah | Klasifikasi, NER, embedding, pencarian |
| **Decoder-only** | GPT, Llama, Claude, Qwen, Mistral | Melihat ke belakang saja, menebak token berikutnya | Menghasilkan teks, chat, kode |
| **Encoder-decoder** | T5, BART, model terjemahan | Encoder membaca, decoder menulis | Terjemahan, ringkasan |

Hampir semua LLM populer sekarang adalah **decoder-only**.

## 12.8 Mengapa Transformer unggul?

1. **Paralel**: semua token diproses sekaligus saat training (tidak seperti RNN) → sangat cocok untuk GPU.
2. **Jangkauan panjang**: setiap token bisa langsung "melihat" token mana pun, sejauh apa pun.
3. **Bisa diperbesar (scalable)**: makin besar model, data, dan komputasinya, makin pintar pula modelnya, dengan pola peningkatan yang cukup bisa diprediksi (**scaling laws**).

Kelemahannya: biaya attention tumbuh **kuadrat** terhadap panjang teks (teks 2× lebih panjang → 4× lebih berat). Banyak riset (FlashAttention, sliding window, state-space models seperti Mamba) berusaha mengatasi masalah ini.


## 12.9 Arsitektur LLM modern dijelaskan sederhana

Mini-GPT di Bab 14 memakai Transformer "klasik". LLM terbaru memakai beberapa perbaikan. Kamu akan sering menemui istilah-istilah ini di model card:

| Komponen | Versi klasik | Versi modern | Mengapa lebih baik |
|---|---|---|---|
| Informasi posisi | Tabel posisi yang dipelajari | **RoPE** (Rotary Position Embedding) | Vektor Q dan K "diputar" sesuai posisinya, sehingga attention otomatis peka terhadap **jarak** antar kata. Lebih baik untuk konteks panjang dan bisa diperpanjang (Bab 29.9). |
| Normalisasi | LayerNorm | **RMSNorm** | Lebih sederhana (tanpa mengurangi rata-rata), sedikit lebih cepat, hasilnya setara |
| Aktivasi di feed-forward | GELU | **SwiGLU** | Memakai "gerbang" yang mengatur informasi mana yang diteruskan; terbukti meningkatkan kualitas |
| Attention | Setiap head punya K dan V sendiri | **GQA** (Grouped-Query Attention) | Beberapa head **berbagi** K dan V, sehingga KV cache jauh lebih kecil dan generasi lebih cepat |
| Implementasi attention | Hitung seluruh matriks skor | **FlashAttention** | Hasil sama persis, tetapi dihitung per blok sehingga jauh lebih hemat memori dan cepat |
| Feed-forward | Satu MLP per lapisan | **Mixture of Experts** (Bab 13.7) | Kapasitas besar dengan biaya komputasi per token yang kecil |

**Analogi RoPE:** bayangkan setiap kata adalah jarum jam. Kata di posisi 1 diputar sedikit, kata di posisi 10 diputar lebih jauh. Saat dua kata dibandingkan, yang penting adalah **selisih sudutnya**, yaitu jarak antar kata, bukan posisi mutlaknya. Karena itu "kucing ... tidur" dikenali dengan cara yang sama, baik di awal maupun di akhir dokumen.

## 12.10 Salah paham yang sering terjadi

| Salah paham | Yang sebenarnya |
|---|---|
| "Satu token = satu kata." | Token bisa berupa kata utuh, potongan kata, tanda baca, atau spasi. Satu kata Indonesia sering terdiri dari 2–3 token. |
| "Attention = model memahami seperti manusia memperhatikan." | Attention hanyalah rata-rata berbobot dari vektor-vektor. Nama "perhatian" hanya analogi. |
| "Model membaca kalimat kata per kata dari kiri ke kanan." | Saat **training**, semua token diproses **bersamaan** (paralel). Yang berurutan hanya saat **generasi**. |
| "Embedding = arti kata yang tetap." | Embedding awal tetap, tetapi setelah melewati lapisan-lapisan attention, representasi setiap token berubah sesuai konteksnya. |
| "Semakin banyak head, semakin pintar." | Jumlah head hanyalah salah satu pengaturan; ukuran total model dan kualitas data jauh lebih menentukan. |

## Latihan Bab 12

1. Pakai tokenizer `gpt2` untuk menghitung jumlah token kalimat Inggris dan terjemahan Indonesianya. Mana yang lebih banyak?
2. Di kode attention, tambahkan causal mask (`torch.tril`) lalu cetak `bobot`. Apa yang berubah?
3. Jelaskan Query, Key, Value dengan analogimu sendiri.
4. Ulangi contoh attention di 12.4 dengan query `q = [0, 1]`. Token mana yang mendapat bobot terbesar?
5. Jalankan BPE secara manual untuk korpus "minum" (4 kali) dan "minuman" (2 kali), sebanyak 3 langkah.

**Intinya Bab 12:** Teks diubah menjadi token, lalu menjadi embedding. Attention membuat setiap token mengumpulkan informasi dari token lain yang berkaitan. Blok Transformer terdiri dari attention, feed-forward, residual, dan normalisasi, yang ditumpuk berkali-kali.
