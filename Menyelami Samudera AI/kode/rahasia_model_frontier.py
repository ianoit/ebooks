"""Bab 32 - Tiga eksperimen kecil tentang "rahasia" model frontier.

  A. Hitungan skala: berapa besar model dan data yang "seimbang" untuk sebuah
     anggaran komputasi (rumus Chinchilla), dan berapa lama GPU harus bekerja.
  B. Belajar berpikir secukupnya: RL dengan hadiah yang bisa diverifikasi
     membuat model berpikir panjang HANYA untuk soal sulit.
  C. Keluarga model: kapan model menengah + coba ulang cukup, dan kapan
     model terbesar tetap dibutuhkan.

Butuh: numpy saja. Waktu: beberapa detik.
Semua angka di sini adalah model sederhana untuk belajar, BUKAN data rahasia
laboratorium AI mana pun.
"""
import numpy as np

# ============================================================ A. SKALA
print("=" * 72)
print("A. Hukum skala: model & data yang seimbang untuk sebuah anggaran komputasi")
print("=" * 72)

# Rumus loss gaya Chinchilla (Hoffmann dkk., 2022), dengan angka hasil pengepasan
# ulang oleh Besiroglu dkk. (Epoch AI, 2024):
#   L(N, D) = E + A / N^alpha + B / D^beta
# N = jumlah parameter, D = jumlah token latih. Komputasi C ~= 6 * N * D.
E, A, B, ALPHA, BETA = 1.82, 482.01, 2085.43, 0.3478, 0.3658

def loss(N, D):
    return E + A / N**ALPHA + B / D**BETA

def alokasi_terbaik(C):
    """Coba banyak ukuran model; data = sisa anggaran. Ambil yang loss-nya terkecil."""
    N = np.logspace(6, 14, 4000)
    D = C / (6 * N)
    L = loss(N, D)
    i = np.argmin(L)
    return N[i], D[i], L[i]

def teks(x):
    for batas, akhiran in [(1e12, " T"), (1e9, " M"), (1e6, " jt")]:
        if x >= batas:
            return f"{x / batas:,.1f}{akhiran}".replace(",", ".")
    return f"{x:,.0f}"

print(f"{'Komputasi (FLOP)':>17} | {'parameter':>10} | {'token latih':>11} | {'token/param':>11} | {'loss':>5}")
for C in [1e21, 1e23, 1e25, 9.4e26]:
    N, D, L = alokasi_terbaik(C)
    print(f"{C:>17.1e} | {teks(N):>10} | {teks(D):>11} | {D / N:>11.0f} | {L:>5.2f}")
print("  (jt = juta, M = miliar, T = triliun; baris terakhir ~ perkiraan Epoch AI untuk GPT-6 Astra)")
mini = 6 * 0.81e6 * (1500 * 32 * 64)      # Mini-GPT Bab 14: 0,81 jt parameter, 1500 langkah x 32 x 64 token
print(f"  Mini-GPT di Bab 14 memakai ±{mini:.1e} FLOP -> Astra ±{9.4e26 / mini:.0e} kali lebih banyak")

# Salah alokasi: anggaran sama, tetapi model dibuat 10x lebih besar dari titik seimbang
C = 1e25
N, D, L = alokasi_terbaik(C)
L_besar = loss(10 * N, C / (6 * 10 * N))
L_kecil = loss(N / 10, C / (6 * N / 10))
print(f"\nAnggaran 1e25 FLOP: seimbang loss {L:.3f} | model 10x lebih besar {L_besar:.3f} "
      f"| model 10x lebih kecil {L_kecil:.3f}")

# Berapa lama GPU harus bekerja?
FLOPS_GPU = 989e12 * 0.40          # satu H100 (BF16) dengan pemakaian efektif 40%
for C, nama in [(1e25, "1e25 FLOP"), (9.4e26, "9,4e26 FLOP")]:
    gpu_jam = C / FLOPS_GPU / 3600
    hari_100rb = C / (FLOPS_GPU * 100_000) / 86400
    print(f"{nama:>12}: {gpu_jam:,.0f} GPU-jam  ->  ±{hari_100rb:,.0f} hari dengan 100.000 GPU".replace(",", "."))

# ============================================================ B. BELAJAR BERPIKIR
print("\n" + "=" * 72)
print("B. RL dengan hadiah terverifikasi: kapan model perlu berpikir panjang?")
print("=" * 72)

AKSI = ["jawab langsung", "pikir singkat", "pikir panjang"]
TOKEN = np.array([5, 100, 600])                 # panjang 'catatan berpikir'
PELUANG_BENAR = {"mudah": np.array([0.95, 0.97, 0.98]),
                 "sulit": np.array([0.10, 0.45, 0.85])}

def latih(denda_per_token, langkah=4000, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    logit = {s: np.array([2.0, 0.0, 0.0]) for s in PELUANG_BENAR}   # awalnya: suka langsung menjawab
    rata = {s: 0.0 for s in PELUANG_BENAR}                          # baseline hadiah
    for _ in range(langkah):
        s = "mudah" if rng.random() < 0.5 else "sulit"
        p = np.exp(logit[s] - logit[s].max()); p /= p.sum()
        a = rng.choice(3, p=p)
        benar = rng.random() < PELUANG_BENAR[s][a]               # pemeriksa otomatis: benar/salah
        hadiah = float(benar) - denda_per_token * TOKEN[a]
        keunggulan = hadiah - rata[s]
        rata[s] += 0.05 * (hadiah - rata[s])
        grad = -p; grad[a] += 1                                     # turunan log-peluang aksi a
        logit[s] += lr * keunggulan * grad                          # REINFORCE
    return logit

def laporan(judul, logit):
    print(f"\n{judul}")
    akurasi = token = 0
    for s in PELUANG_BENAR:
        p = np.exp(logit[s] - logit[s].max()); p /= p.sum()
        pilihan = ", ".join(f"{AKSI[i]} {p[i]:.0%}" for i in range(3))
        print(f"  soal {s:5s}: {pilihan}")
        akurasi += 0.5 * (p * PELUANG_BENAR[s]).sum()
        token += 0.5 * (p * TOKEN).sum()
    print(f"  -> akurasi rata-rata {akurasi:.1%}, rata-rata {token:.0f} token berpikir per soal")

awal = {s: np.array([2.0, 0.0, 0.0]) for s in PELUANG_BENAR}
laporan("Sebelum RL:", awal)
laporan("Setelah RL, hadiah = benar - 0,0003 x token (denda kecil):", latih(0.0003))
laporan("Setelah RL, hadiah = benar saja (tanpa denda):", latih(0.0))
laporan("Setelah RL, denda terlalu besar (0,002 x token):", latih(0.002))

# ============================================================ C. KELUARGA MODEL
print("\n" + "=" * 72)
print("C. Model besar vs model menengah yang boleh mencoba ulang (ada pemeriksa)")
print("=" * 72)

# Angka contoh (bukan harga atau skor model sungguhan)
TUGAS = {"biasa": 0.7, "sulit": 0.3}                  # porsi tugas
P = {"besar": {"biasa": 0.90, "sulit": 0.60}, "menengah": {"biasa": 0.75, "sulit": 0.05}}
BIAYA = {"besar": 5.0, "menengah": 1.0}               # biaya per percobaan

def hasil(model, k):
    """Coba sampai lolos pemeriksa atau sudah k kali."""
    sukses = biaya = 0.0
    for jenis, porsi in TUGAS.items():
        p = P[model][jenis]
        sukses += porsi * (1 - (1 - p) ** k)
        biaya += porsi * BIAYA[model] * sum((1 - p) ** i for i in range(k))
    return sukses, biaya

print(f"{'model':>9} | {'maks coba':>9} | {'berhasil':>8} | {'biaya rata-rata':>15}")
for model in ["menengah", "besar"]:
    for k in [1, 3, 5]:
        s, b = hasil(model, k)
        print(f"{model:>9} | {k:>9} | {s:>8.1%} | {b:>15.2f}")

# Strategi campuran: menengah dulu (maks 2 kali); jika gagal, serahkan ke model besar (maks 2 kali)
sukses = biaya = 0.0
for jenis, porsi in TUGAS.items():
    pm, pb = P["menengah"][jenis], P["besar"][jenis]
    gagal_m = (1 - pm) ** 2
    biaya_m = BIAYA["menengah"] * (1 + (1 - pm))
    sukses_b = 1 - (1 - pb) ** 2
    biaya_b = BIAYA["besar"] * (1 + (1 - pb))
    sukses += porsi * ((1 - gagal_m) + gagal_m * sukses_b)
    biaya += porsi * (biaya_m + gagal_m * biaya_b)
print(f"{'campuran':>9} | {'2 + 2':>9} | {sukses:>8.1%} | {biaya:>15.2f}")
