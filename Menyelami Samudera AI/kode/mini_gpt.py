"""
mini_gpt.py — Membangun dan melatih GPT kecil dari nol (level karakter).
Bisa dijalankan di CPU dalam beberapa menit.

Jalankan:  python mini_gpt.py  [path_teks.txt]
Jika tidak diberi file, akan memakai teks contoh bawaan.
"""
import sys, math, torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===================== 1. DATA =====================
if len(sys.argv) > 1:
    teks = open(sys.argv[1], encoding="utf-8").read()
else:
    teks = (
        "Pelan-pelan saja asal selamat. Air tenang menghanyutkan. "
        "Bagai air di daun talas. Sedikit demi sedikit, lama-lama menjadi bukit. "
        "Berakit-rakit ke hulu, berenang-renang ke tepian. Bersakit-sakit dahulu, bersenang-senang kemudian. "
        "Di mana bumi dipijak, di situ langit dijunjung. Ada gula ada semut. "
        "Air beriak tanda tak dalam. Bagai pinang dibelah dua. Tong kosong nyaring bunyinya. "
        "Rajin pangkal pandai, hemat pangkal kaya. Malu bertanya sesat di jalan. "
    ) * 40

chars = sorted(set(teks))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}          # karakter -> angka
itos = {i: c for c, i in stoi.items()}              # angka -> karakter
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(teks), dtype=torch.long)
n = int(0.9 * len(data))
data_latih, data_val = data[:n], data[n:]

# ===================== 2. HYPERPARAMETER =====================
block_size = 64      # panjang konteks (berapa karakter yang bisa "dilihat")
batch_size = 32
n_embd = 128         # dimensi embedding
n_head = 4           # jumlah attention head
n_layer = 4          # jumlah blok Transformer
dropout = 0.1
lr = 3e-3
max_steps = 1500

def ambil_batch(split):
    d = data_latih if split == "latih" else data_val
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])   # target = geser satu ke kanan
    return x.to(device), y.to(device)

# ===================== 3. MODEL =====================
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd)       # hitung Q, K, V sekaligus
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape                               # batch, panjang, dimensi
        q, k, v = self.qkv(x).split(n_embd, dim=2)
        # pecah jadi beberapa head: (B, n_head, T, head_dim)
        hs = C // n_head
        q = q.view(B, T, n_head, hs).transpose(1, 2)
        k = k.view(B, T, n_head, hs).transpose(1, 2)
        v = v.view(B, T, n_head, hs).transpose(1, 2)
        skor = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
        skor = skor.masked_fill(self.mask[:T, :T] == 0, float("-inf"))   # tidak boleh mengintip masa depan
        bobot = self.drop(F.softmax(skor, dim=-1))
        out = (bobot @ v).transpose(1, 2).contiguous().view(B, T, C)     # gabungkan head
        return self.drop(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))
    def forward(self, x):
        return self.net(x)

class Blok(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(n_embd), CausalSelfAttention()
        self.ln2, self.ff = nn.LayerNorm(n_embd), FeedForward()
    def forward(self, x):
        x = x + self.attn(self.ln1(x))    # residual + attention ("berdiskusi")
        x = x + self.ff(self.ln2(x))      # residual + feed-forward ("merenung")
        return x

class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)    # makna token
        self.pos_emb = nn.Embedding(block_size, n_embd)    # posisi token
        self.blok = nn.Sequential(*[Blok() for _ in range(n_layer)])
        self.ln_akhir = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)          # skor untuk setiap token di kosakata

    def forward(self, idx, target=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.blok(x)
        logits = self.head(self.ln_akhir(x))               # (B, T, vocab_size)
        loss = None
        if target is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size), target.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]                # potong agar muat di konteks
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature        # ambil skor token terakhir saja
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)   # sampling
            idx = torch.cat([idx, next_id], dim=1)
        return idx

model = MiniGPT().to(device)
print(f"Jumlah parameter: {sum(p.numel() for p in model.parameters())/1e6:.2f} juta | vocab: {vocab_size}")

# ===================== 4. TRAINING =====================
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max_steps)

@torch.no_grad()
def estimasi_loss():
    model.eval()
    hasil = {}
    for split in ["latih", "val"]:
        hasil[split] = torch.stack([model(*ambil_batch(split))[1] for _ in range(20)]).mean().item()
    model.train()
    return hasil

for step in range(max_steps + 1):
    if step % 250 == 0:
        l = estimasi_loss()
        print(f"step {step:5d} | loss latih {l['latih']:.3f} | loss val {l['val']:.3f}")
    xb, yb = ambil_batch("latih")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cegah exploding gradient
    optimizer.step()
    sched.step()

# ===================== 5. GENERASI =====================
model.eval()
awal = torch.tensor([encode("Air ")], dtype=torch.long, device=device)
print("\n--- Contoh teks hasil model ---")
print(decode(model.generate(awal, 300, temperature=0.8, top_k=10)[0].tolist()))

torch.save(model.state_dict(), "mini_gpt.pt")
print("\nModel disimpan ke mini_gpt.pt")
