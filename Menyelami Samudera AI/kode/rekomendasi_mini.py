"""Bab 11 - Sistem rekomendasi mini untuk toko online (data sintetis).

Dibandingkan: (1) produk terpopuler, (2) item-item collaborative filtering,
(3) matrix factorization (BPR) yang mempelajari "selera" sebagai vektor.
Evaluasi: sembunyikan 2 pembelian terakhir setiap pelanggan, lalu cek apakah
produk itu muncul di 10 rekomendasi teratas (HitRate@10).
Butuh: numpy. Waktu: ±10-20 detik.
"""
import numpy as np

rng = np.random.default_rng(7)
KATEGORI = ["kopi arabika", "kopi robusta", "teh", "alat seduh", "camilan", "susu & sirup"]
N_PELANGGAN, N_PRODUK = 400, 120
kategori_produk = np.repeat(np.arange(6), N_PRODUK // 6)
popularitas = rng.gamma(1.0, 1.0, N_PRODUK)                       # sebagian produk memang lebih laris

# Setiap pelanggan menyukai 1-2 kategori; peluang membeli = selera x popularitas
pembelian = []
for u in range(N_PELANGGAN):
    suka = rng.choice(6, size=rng.integers(1, 3), replace=False)
    bobot = np.where(np.isin(kategori_produk, suka), 6.0, 0.4) * popularitas
    n = rng.integers(6, 16)
    item = rng.choice(N_PRODUK, size=n, replace=False, p=bobot / bobot.sum())
    pembelian.append(list(item))

# Sembunyikan 2 pembelian terakhir sebagai "masa depan" yang harus ditebak
latih = [p[:-2] for p in pembelian]
uji = [p[-2:] for p in pembelian]
R = np.zeros((N_PELANGGAN, N_PRODUK))
for u, items in enumerate(latih):
    R[u, items] = 1

def hit_rate(skor, k=10):
    kena = 0
    for u in range(N_PELANGGAN):
        s = skor[u].copy(); s[R[u] > 0] = -np.inf                  # jangan rekomendasikan yang sudah dibeli
        top = np.argpartition(-s, k)[:k]
        kena += len(set(top) & set(uji[u]))
    return kena / (2 * N_PELANGGAN)

# 1. Terpopuler: semua orang mendapat rekomendasi yang sama
skor_pop = np.tile(R.sum(0), (N_PELANGGAN, 1))

# 2. Item-item CF: produk yang sering dibeli bersama dianggap mirip (cosine similarity)
norma = np.linalg.norm(R, axis=0) + 1e-9
mirip = (R.T @ R) / np.outer(norma, norma)
np.fill_diagonal(mirip, 0)
skor_cf = R @ mirip                                                # jumlah kemiripan dengan semua yang pernah dibeli

# 3. Matrix factorization dengan BPR (Bayesian Personalized Ranking)
D = 16                                                            # panjang vektor "selera"
P = rng.normal(0, 0.1, (N_PELANGGAN, D))                          # vektor pelanggan
Q = rng.normal(0, 0.1, (N_PRODUK, D))                             # vektor produk
lr, reg = 0.05, 0.01
pasangan = [(u, i) for u in range(N_PELANGGAN) for i in latih[u]]
for epoch in range(40):
    rng.shuffle(pasangan)
    for u, i in pasangan:
        j = rng.integers(N_PRODUK)                                 # produk acak yang (kemungkinan) tidak dibeli
        while R[u, j] > 0:
            j = rng.integers(N_PRODUK)
        selisih = P[u] @ (Q[i] - Q[j])                             # harus: skor(dibeli) > skor(tidak dibeli)
        g = 1 / (1 + np.exp(selisih))                              # besar koreksi (sigmoid dari -selisih)
        pu = P[u].copy()
        P[u] += lr * (g * (Q[i] - Q[j]) - reg * P[u])
        Q[i] += lr * (g * pu - reg * Q[i])
        Q[j] += lr * (-g * pu - reg * Q[j])
skor_mf = P @ Q.T

print(f"Pelanggan {N_PELANGGAN}, produk {N_PRODUK}, pembelian latih {int(R.sum())}")
print(f"{'Metode':36s}HitRate@10")
for nama, s in [("Terpopuler (sama untuk semua)", skor_pop), ("Item-item collaborative filtering", skor_cf),
                ("Matrix factorization (BPR)", skor_mf)]:
    print(f"{nama:36s}{hit_rate(s):8.1%}")

# Apakah vektor produk menangkap kategori? Cek tetangga terdekat satu produk.
q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
contoh = 3
tetangga = np.argsort(-(q @ q[contoh]))[1:6]
print(f"\nProduk #{contoh} ({KATEGORI[kategori_produk[contoh]]}) paling mirip dengan:",
      ", ".join(f"#{t} ({KATEGORI[kategori_produk[t]]})" for t in tetangga))
print("(Model tidak pernah diberi tahu kategori produk; ia menemukannya dari pola pembelian.)")
