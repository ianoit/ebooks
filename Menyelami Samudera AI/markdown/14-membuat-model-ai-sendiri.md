# Bab 14 — Membuat Model AI Sendiri: Mini-GPT dari Nol

> **Tingkat:** Lanjut · **Prasyarat:** Bab 8, 12–13 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak
>
> Bab tingkat lanjut. Jika tujuanmu **memakai** AI (bukan melatih atau mengubah model), bab ini boleh dilewati dulu dan dibaca nanti.

Di bab ini, kita menggabungkan semua yang sudah dipelajari ke dalam satu proyek: **membangun dan melatih model bahasa mirip GPT dari nol**. Modelnya kecil (sekitar 0,8 juta parameter) sehingga bisa dilatih di laptop biasa (CPU) dalam beberapa menit. Arsitekturnya sama dengan GPT sungguhan, hanya ukurannya yang berbeda.

Kode lengkapnya tersedia di `kode/mini_gpt.py`. Di bawah ini, kita akan membahasnya bagian demi bagian.

## 14.1 Rencana proyek

1. **Data** → teks (peribahasa Indonesia atau file teks pilihanmu)
2. **Tokenizer** → level karakter (paling sederhana: 1 huruf = 1 token)
3. **Model** → embedding + N blok Transformer + lapisan output
4. **Training** → tebak karakter berikutnya, loss cross-entropy, optimizer AdamW
5. **Generasi** → beri awalan, model melanjutkan

## 14.2 Data dan tokenizer karakter

```python
chars = sorted(set(teks))                  # semua karakter unik = kosakata
stoi = {c: i for i, c in enumerate(chars)} # 'a' -> 5, 'b' -> 6, dst.
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

print(encode("Air"))          # deretan angka, misalnya [2, 17, 25]
print(decode(encode("Air")))  # "Air"
```

Model sungguhan memakai tokenizer subword (BPE) dengan puluhan ribu token. Di sini kita memakai karakter agar lebih sederhana.

## 14.3 Membuat pasangan input-target

Kuncinya: **target adalah input yang digeser satu posisi ke kanan.**

```
teks  : "Air tenang"
input : "Air tenan"
target: "ir tenang"
```

Dari satu potongan teks sepanjang `block_size`, model sebenarnya belajar **banyak** tebakan sekaligus:

- setelah "A" → "i"
- setelah "Ai" → "r"
- setelah "Air" → " "
- ... dan seterusnya.

```python
def ambil_batch(split):
    d = data_latih if split == "latih" else data_val
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))   # posisi awal acak
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])   # geser 1
    return x, y
```

## 14.4 Arsitektur (sama dengan Bab 11, sekarang dalam kode)

![Arsitektur Mini-GPT](../gambar/09-arsitektur-mini-gpt.png)

Bagian terpenting, **causal self-attention**:

```python
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd)       # hitung Q, K, V sekaligus
        self.proj = nn.Linear(n_embd, n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(n_embd, dim=2)
        hs = C // n_head
        # pecah menjadi beberapa head → (B, n_head, T, hs)
        q = q.view(B, T, n_head, hs).transpose(1, 2)
        k = k.view(B, T, n_head, hs).transpose(1, 2)
        v = v.view(B, T, n_head, hs).transpose(1, 2)
        skor = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
        skor = skor.masked_fill(self.mask[:T, :T] == 0, float("-inf"))  # topeng masa depan
        bobot = F.softmax(skor, dim=-1)
        out = (bobot @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)
```

> Di PyTorch versi baru, bagian `skor → mask → softmax → @ v` bisa diganti dengan satu baris yang jauh lebih cepat dan hemat memori:
> `out = F.scaled_dot_product_attention(q, k, v, is_causal=True)`


### Membaca `forward` Mini-GPT baris demi baris

```python
def forward(self, idx, target=None):
    B, T = idx.shape                                   # B = jumlah potongan teks, T = panjang tiap potongan
    pos = torch.arange(T, device=idx.device)           # posisi 0, 1, 2, ..., T-1
    x = self.tok_emb(idx) + self.pos_emb(pos)          # (B, T, n_embd): makna token + posisinya
    x = self.blok(x)                                   # lewati n_layer blok Transformer
    logits = self.head(self.ln_akhir(x))               # (B, T, vocab_size): skor tiap karakter berikutnya
    loss = None
    if target is not None:
        loss = F.cross_entropy(logits.view(-1, vocab_size), target.view(-1))
    return logits, loss
```

| Baris | Yang terjadi | Bentuk tensor (B=32, T=64) |
|---|---|---|
| `idx` | ID karakter | (32, 64) |
| `tok_emb(idx)` | Setiap ID diganti vektor 128 angka | (32, 64, 128) |
| `+ pos_emb(pos)` | Ditambah vektor posisi (broadcasting, Bab 4.4) | (32, 64, 128) |
| `self.blok(x)` | 4 blok attention + feed-forward | (32, 64, 128) |
| `head(...)` | Skor untuk 31 kemungkinan karakter berikutnya | (32, 64, 31) |
| `view(-1, vocab_size)` | Diratakan agar cocok dengan `cross_entropy` | (2048, 31) |

Perhatikan baris terakhir: dari **satu** batch, model belajar dari 32 × 64 = **2.048 tebakan** sekaligus. Inilah salah satu alasan Transformer sangat efisien saat training.

### Menghitung jumlah parameter Mini-GPT

| Bagian | Rumus | Jumlah |
|---|---|---|
| Token embedding | 31 × 128 | 3.968 |
| Position embedding | 64 × 128 | 8.192 |
| Per blok: `qkv` | 128 × 384 + 384 | 49.536 |
| Per blok: `proj` | 128 × 128 + 128 | 16.512 |
| Per blok: feed-forward | (128×512 + 512) + (512×128 + 128) | 131.712 |
| Per blok: 2 LayerNorm | 2 × (128 + 128) | 512 |
| **4 blok** | 4 × 198.272 | 793.088 |
| LayerNorm akhir + head | 256 + (128 × 31 + 31) | 4.255 |
| **Total** | | **≈ 809.503** |

Angka ini sama dengan yang dicetak program: "Jumlah parameter: 0.81 juta".

Feed-forward menyumbang porsi terbesar, sekitar dua pertiga parameter tiap blok. Pola ini juga berlaku di LLM besar.

## 14.5 Training

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(max_steps):
    xb, yb = ambil_batch("latih")
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # pengaman gradien
    optimizer.step()
```

Perhatikan **loss awal**: dengan kosakata 31 karakter, model yang menebak acak punya loss sekitar `ln(31) ≈ 3.4` (hasil nyata sedikit di atasnya, ~3.6, karena bobot awal acak). Jika loss awalmu jauh di atas angka itu, berarti ada yang salah. Ini trik debugging yang sangat berguna: **ketahui berapa nilai loss yang wajar di awal training**.

## 14.6 Generasi teks

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]           # hanya ambil konteks terakhir
        logits, _ = self(idx_cond)
        logits = logits[:, -1, :] / temperature   # skor untuk posisi terakhir
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)     # ambil sampel
        idx = torch.cat([idx, next_id], dim=1)    # tambahkan, ulangi
    return idx
```

Beginilah **persisnya** cara ChatGPT, Claude, atau Llama menghasilkan teks, hanya saja dalam skala yang jauh lebih besar dan dengan banyak optimasi (KV cache, batching, dll.).

## 14.7 Menjalankan

```bash
pip install torch
python kode/mini_gpt.py                 # pakai teks contoh peribahasa
python kode/mini_gpt.py novel_saya.txt  # pakai teksmu sendiri
```

Kamu akan melihat hasil seperti ini:
```
Jumlah parameter: 0.81 juta | vocab: 31
step     0 | loss latih 3.642 | loss val 3.639
step   250 | loss latih 0.068 | loss val 0.068
...
step  1500 | loss latih 0.050 | loss val 0.052

--- Contoh teks hasil model ---
Air tenang menghanyutkan. Bagai air di daun talas. Sedikit demi sedikit,
lama-lama menjadi bukit. Berakit-rakit ke hulu, berenang-renang ke tepian. ...
```
(Di CPU laptop biasa prosesnya sekitar 3–4 menit.)

Karena teks contohnya kecil dan berulang, model akan cepat menghafalnya (loss sangat rendah). Untuk eksperimen yang lebih menarik, gunakan teks yang lebih besar dan beragam, misalnya kumpulan cerita rakyat, artikel Wikipedia bahasa Indonesia, atau karya sastra domain publik (beberapa MB teks).

## 14.8 Dari Mini-GPT ke LLM sungguhan: apa bedanya?

| Aspek | Mini-GPT kita | LLM modern |
|---|---|---|
| Tokenizer | Karakter (31 token) | BPE (32 ribu–200 ribu token) |
| Parameter | ~0,8 juta | 1 miliar – ratusan miliar+ |
| Data | Beberapa KB | Belasan triliun token |
| Konteks | 64 karakter | 8 ribu – jutaan token |
| Posisi | Learned embedding | RoPE |
| Normalisasi | LayerNorm | RMSNorm |
| Aktivasi FFN | GELU | SwiGLU |
| Attention | Standar | Grouped-Query Attention, FlashAttention |
| Training | 1 CPU, menit | Ribuan GPU, berminggu-minggu, paralelisme data/tensor/pipeline |
| Setelahnya | — | SFT, RLHF/DPO, evaluasi keamanan |

Konsepnya sama! Jika ingin belajar lebih jauh:

- Ganti tokenizer karakter dengan BPE (pustaka `tokenizers` atau `tiktoken`).
- Terapkan RoPE, RMSNorm, dan SwiGLU.
- Pelajari proyek open-source edukatif seperti **nanoGPT** dan **nanochat** karya Andrej Karpathy, serta seri video "Neural Networks: Zero to Hero" miliknya.

## 14.9 Kapan perlu membuat model dari nol?

Sejujurnya, untuk keperluan praktis **hampir tidak pernah**. Melatih LLM yang berguna dari nol membutuhkan biaya yang sangat besar. Dalam praktiknya:

| Kebutuhan | Pendekatan terbaik |
|---|---|
| Model tahu informasi perusahaan/dokumen | **RAG** (Bab 20) |
| Model berbicara dengan gaya/format tertentu | **Prompt engineering** (Bab 18), lalu **fine-tuning** (Bab 28) jika perlu |
| Model menguasai tugas sempit (klasifikasi, ekstraksi) | **Fine-tune** model kecil (Bab 17 dan 28) |
| Model lebih kecil & cepat | **Distillation / quantization** (Bab 29) |
| Bahasa/domain yang sangat langka | *Continued pretraining* dari model terbuka (Bab 28) |
| Belajar & riset | **Dari nol** — seperti bab ini |

Meski begitu, membuat model dari nol **sangat berharga untuk belajar**: setelah ini, kode model di Hugging Face akan terasa jauh lebih mudah dipahami.


## 14.10 Eksperimen yang disarankan dan cara membaca hasilnya

| Eksperimen | Yang perlu diperhatikan | Yang biasanya terjadi |
|---|---|---|
| Perbesar `block_size` dari 64 ke 128 | Kualitas teks panjang, waktu training | Model lebih "ingat" konteks; training lebih lambat |
| `n_layer` 1 vs 4 vs 8 | Loss validasi, waktu | Lebih dalam biasanya lebih baik, sampai data menjadi batasnya |
| `dropout` 0 vs 0,2 | Selisih loss latih dan validasi | Dropout memperkecil selisihnya (mengurangi overfitting) |
| Data 10 KB vs 1 MB | Loss validasi, kreativitas teks | Data kecil → cepat menghafal; data besar → lebih umum |
| Temperature 0,5 vs 1,5 saat generasi | Keragaman teks | Rendah → berulang; tinggi → kacau |

**Cara membaca loss untuk model karakter:** loss 3,4 (acak) → 2,0 (mulai tahu huruf yang umum) → 1,5 (kata-kata mulai benar) → di bawah 1,2 (kalimat mulai masuk akal). Jika loss latih jauh lebih rendah dari loss validasi, model mulai menghafal.

## 14.11 Melangkah ke tokenizer BPE

Untuk membuat Mini-GPT yang lebih serius, ganti tokenizer karakter dengan BPE (Bab 12.2). Pustaka `tokenizers` dari Hugging Face bisa melatih tokenizer dari teksmu sendiri dalam hitungan detik:

```python
# pip install tokenizers
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

tok = Tokenizer(models.BPE(unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(vocab_size=2000, special_tokens=["[UNK]", "[EOS]"])
tok.train(["teks_saya.txt"], trainer)                 # latih dari file teks

ids = tok.encode("Air tenang menghanyutkan.").ids
print(ids, tok.decode(ids))
tok.save("tokenizer_saya.json")
```

Lalu di `mini_gpt.py`, ganti `encode`/`decode` dengan tokenizer ini dan atur `vocab_size = tok.get_vocab_size()`. Karena setiap token kini mewakili potongan kata, model bisa "melihat" teks yang jauh lebih panjang dengan `block_size` yang sama.

## Latihan Bab 14

1. Jalankan `mini_gpt.py`. Catat loss awal dan akhir.
2. Ubah `n_layer` menjadi 1 dan 8. Bandingkan loss validasi dan waktu training.
3. Latih dengan teksmu sendiri (minimal 1 MB). Coba temperature 0.5, 1.0, dan 1.5 saat generasi.
4. Ganti implementasi attention dengan `F.scaled_dot_product_attention(q, k, v, is_causal=True)`. Apakah hasilnya sama? Apakah lebih cepat?
5. Hitung jumlah parameter Mini-GPT jika `n_embd = 256` dan `n_layer = 6` (gunakan tabel di 14.5). Cocokkan dengan program.
6. Latih tokenizer BPE (14.11) dengan teksmu, lalu pakai di Mini-GPT.

**Intinya Bab 14:** GPT terdiri dari embedding, blok-blok Transformer yang ditumpuk, dan lapisan output, yang dilatih untuk menebak token berikutnya. Kamu sudah membangunnya sendiri. LLM raksasa pada dasarnya adalah versi yang sama, hanya diperbesar dan dioptimasi.
