"""
rl_dan_rlhf_mini.py — Reinforcement Learning & RLHF versi mini (Bab 30). Hanya butuh NumPy.

Bagian A: Q-learning. Perahu belajar mencari jalan ke pelabuhan sambil menghindari karang.
Bagian B: RLHF mini.
   1) "Manusia" membandingkan pasangan jawaban  -> data preferensi
   2) Melatih REWARD MODEL dari preferensi (model Bradley-Terry)
   3) Melatih KEBIJAKAN (policy) dengan policy gradient + penalti KL terhadap model awal
Jalankan:  python rl_dan_rlhf_mini.py
"""
import numpy as np
rng = np.random.default_rng(0)

# ====================================================================
# BAGIAN A — Q-LEARNING DI PETA LAUT 4x5
# ====================================================================
PETA = ["S...K",
        ".K...",
        "...K.",
        "K...P"]          # S = start, K = karang (-10), P = pelabuhan (+10), . = laut (-1 per langkah)
TINGGI, LEBAR = len(PETA), len(PETA[0])
AKSI = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # atas, bawah, kiri, kanan
NAMA_AKSI = "↑↓←→"

def langkah(pos, a):
    r, c = pos[0] + AKSI[a][0], pos[1] + AKSI[a][1]
    if not (0 <= r < TINGGI and 0 <= c < LEBAR):
        return pos, -1, False                  # menabrak tepi: tetap di tempat
    sel = PETA[r][c]
    if sel == "K": return (r, c), -10, True     # karam
    if sel == "P": return (r, c), +10, True     # sampai!
    return (r, c), -1, False                     # biaya bahan bakar

Q = np.zeros((TINGGI, LEBAR, 4))                 # tabel nilai: "seberapa bagus aksi a di posisi s"
alpha, gamma, epsilon = 0.5, 0.9, 1.0
for episode in range(500):
    pos, selesai, total = (0, 0), False, 0
    while not selesai:
        # epsilon-greedy: kadang mencoba acak (eksplorasi), kadang memilih yang terbaik (eksploitasi)
        a = rng.integers(4) if rng.random() < epsilon else int(np.argmax(Q[pos]))
        baru, hadiah, selesai = langkah(pos, a)
        target = hadiah + (0 if selesai else gamma * np.max(Q[baru]))   # persamaan Bellman
        Q[pos][a] += alpha * (target - Q[pos][a])                       # geser sedikit ke target
        pos, total = baru, total + hadiah
    epsilon = max(0.05, epsilon * 0.99)                                  # makin lama makin jarang acak
    if episode in (0, 49, 499):
        print(f"episode {episode+1:3d} | total hadiah {total:4d} | epsilon {epsilon:.2f}")

print("\nKebijakan yang dipelajari (panah = aksi terbaik):")
for r in range(TINGGI):
    print(" ".join(PETA[r][c] if PETA[r][c] in "KP" else NAMA_AKSI[int(np.argmax(Q[r, c]))] for c in range(LEBAR)))

# ====================================================================
# BAGIAN B — RLHF MINI
# ====================================================================
# "Jawaban" disederhanakan menjadi 6 gaya jawaban. Setiap gaya punya 3 ciri:
#   [sopan, akurat, panjang]  (nilai 0-1)
GAYA = ["kasar & salah", "sopan tapi salah", "akurat tapi ketus",
        "sopan & akurat", "sopan, akurat, bertele-tele", "singkat & ragu"]
CIRI = np.array([[0.1, 0.1, 0.3], [0.9, 0.2, 0.5], [0.2, 0.9, 0.3],
                 [0.9, 0.9, 0.5], [0.9, 0.8, 1.0], [0.6, 0.4, 0.1]])
selera_manusia = np.array([1.0, 2.0, -0.8])       # tersembunyi: suka sopan, sangat suka akurat, kurang suka bertele-tele

# 1) Kumpulkan data preferensi: manusia membandingkan pasangan jawaban
pasangan = []
for _ in range(400):
    i, j = rng.choice(len(GAYA), 2, replace=False)
    pi = 1 / (1 + np.exp(-(CIRI[i] - CIRI[j]) @ selera_manusia))   # manusia juga kadang tidak konsisten
    pasangan.append((i, j) if rng.random() < pi else (j, i))       # (dipilih, ditolak)

# 2) Latih reward model:  P(dipilih > ditolak) = sigmoid(r(dipilih) - r(ditolak))
w = np.zeros(3)
for _ in range(1500):
    grad = np.zeros(3)
    for a, b in pasangan:
        p = 1 / (1 + np.exp(-(CIRI[a] - CIRI[b]) @ w))
        grad += (1 - p) * (CIRI[a] - CIRI[b])          # turunan log-likelihood Bradley-Terry
    w += 0.5 * grad / len(pasangan)
reward = CIRI @ w
print("\nReward model mempelajari bobot [sopan, akurat, panjang] =", np.round(w, 2))
for g, r in sorted(zip(GAYA, reward), key=lambda x: -x[1]):
    print(f"  reward {r:+.2f}  {g}")

# 3) Latih kebijakan (policy) dengan policy gradient + penalti KL
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
logit_awal = np.array([1.0, 1.5, 0.5, 0.5, 1.0, 1.5])   # "model SFT": belum selaras
logit, beta = logit_awal.copy(), 0.1
p_awal = softmax(logit_awal)
for it in range(2000):
    p = softmax(logit)
    a = rng.choice(len(GAYA), p=p)                       # model "menjawab"
    kl_per_aksi = np.log(p[a] / p_awal[a])               # seberapa jauh dari model awal
    nilai = reward[a] - beta * kl_per_aksi               # hadiah dikurangi penalti KL
    grad = -p; grad[a] += 1                              # gradien log p(a) terhadap logit
    logit += 0.05 * nilai * grad                         # REINFORCE
p_akhir = softmax(logit)
print("\nPeluang tiap gaya jawaban   sebelum -> sesudah RLHF")
for g, a0, a1 in zip(GAYA, p_awal, p_akhir):
    print(f"  {g:28s} {a0:6.1%} -> {a1:6.1%}")
