"""
difusi_mini.py — Model DIFUSI dari nol (prinsip yang sama dengan Stable Diffusion).
Agar bisa dilatih di CPU dalam ~1 menit, "gambar"-nya adalah titik-titik 2D
yang membentuk pola hati. Model belajar mengubah noise acak menjadi pola itu.

Jalankan:  python difusi_mini.py
Hasil   :  difusi_mini_hasil.png
"""
import math, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)

# ---------------- 1. DATA: titik-titik berbentuk hati ----------------
def data_hati(n):
    t = torch.rand(n) * 2 * math.pi
    x = 16 * torch.sin(t) ** 3
    y = 13 * torch.cos(t) - 5 * torch.cos(2 * t) - 2 * torch.cos(3 * t) - torch.cos(4 * t)
    titik = torch.stack([x, y], 1) / 10
    return titik + 0.03 * torch.randn_like(titik)

# ---------------- 2. JADWAL NOISE (noise schedule) ----------------
T = 200                                        # jumlah langkah difusi
beta = torch.linspace(1e-4, 0.03, T)           # seberapa banyak noise ditambah tiap langkah
alpha = 1 - beta
alpha_bar = torch.cumprod(alpha, 0)            # sisa "sinyal asli" setelah t langkah

def tambah_noise(x0, t):
    """Proses MAJU: langsung lompat ke langkah t.  x_t = √ᾱ·x0 + √(1-ᾱ)·noise"""
    noise = torch.randn_like(x0)
    ab = alpha_bar[t].unsqueeze(1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise, noise

# ---------------- 3. MODEL: menebak noise yang ditambahkan ----------------
class Denoiser(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 16, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(),
            nn.Linear(dim, 2))
    def forward(self, x, t):
        # time embedding sinusoidal: memberi tahu model "sekarang langkah ke berapa"
        frek = torch.exp(torch.arange(8) * -math.log(1000) / 8)
        sudut = t.float().unsqueeze(1) * frek.unsqueeze(0)
        emb_t = torch.cat([sudut.sin(), sudut.cos()], 1)
        return self.net(torch.cat([x, emb_t], 1))

model = Denoiser()
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

# ---------------- 4. TRAINING ----------------
# Resepnya sangat sederhana: ambil data, beri noise di langkah acak,
# minta model menebak noise-nya, loss = selisih kuadrat (MSE).
for step in range(4001):
    x0 = data_hati(512)
    t = torch.randint(0, T, (512,))
    xt, noise = tambah_noise(x0, t)
    loss = ((model(xt, t) - noise) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 1000 == 0:
        print(f"step {step:4d} | loss {loss.item():.4f}")

# ---------------- 5. SAMPLING: dari noise menjadi data (proses MUNDUR) ----------------
@torch.no_grad()
def sampling(n=1500, simpan_di=(199, 150, 100, 50, 0)):
    x = torch.randn(n, 2)                       # mulai dari noise murni
    jejak = {}
    for t in reversed(range(T)):
        tt = torch.full((n,), t)
        eps = model(x, tt)                      # tebak noise
        # hapus sebagian noise (rumus DDPM)
        x = (x - beta[t] / (1 - alpha_bar[t]).sqrt() * eps) / alpha[t].sqrt()
        if t > 0:
            x = x + beta[t].sqrt() * torch.randn_like(x)   # sedikit acak agar hasil beragam
        if t in simpan_di:
            jejak[t] = x.clone()
    return jejak

jejak = sampling()
fig, axs = plt.subplots(1, 6, figsize=(15, 2.8))
asli = data_hati(1500)
axs[0].scatter(asli[:, 0], asli[:, 1], s=2, color="#1f3a5f"); axs[0].set_title("data asli")
for ax, t in zip(axs[1:], [199, 150, 100, 50, 0]):
    p = jejak[t]; ax.scatter(p[:, 0], p[:, 1], s=2, color="#d9822b")
    ax.set_title("noise murni" if t == 199 else ("hasil akhir" if t == 0 else f"langkah t = {t}"))
for ax in axs:
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig("difusi_mini_hasil.png", dpi=150)
print("Gambar disimpan: difusi_mini_hasil.png")
