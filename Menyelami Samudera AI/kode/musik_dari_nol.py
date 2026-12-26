"""
musik_dari_nol.py — Membuat musik dengan "AI" paling sederhana, tanpa unduhan model.

1. Model belajar pola melodi dari beberapa contoh lagu (rantai Markov orde-2:
   "setelah dua nada ini, nada apa yang biasanya muncul?"). Prinsipnya sama dengan
   LLM: menebak token berikutnya. Bedanya, tokennya nada, bukan kata.
2. Melodi baru dihasilkan token demi token (sampling dengan temperature).
3. Melodi diubah menjadi suara (sintesis gelombang) dengan NumPy, lalu disimpan ke WAV.

Jalankan:  python musik_dari_nol.py
Hasil   :  musik_ai.wav  dan  musik_ai_pianoroll.png
"""
import random, wave
import numpy as np

random.seed(7); np.random.seed(7)

# ---------------- 1. DATA LATIH: melodi ciptaan sendiri (nada:ketukan) ----------------
# Nada pakai notasi C4, D4, ... ; ketukan 1 = seperempat, 2 = setengah, 0.5 = seperdelapan
LAGU = [
    "C4:1 D4:1 E4:1 C4:1 E4:1 G4:2 G4:1 A4:1 G4:1 E4:1 D4:2 C4:2 "
    "E4:1 G4:1 A4:1 G4:1 E4:1 D4:1 C4:2 D4:1 E4:1 D4:1 C4:1 C4:4",
    "G4:1 E4:1 E4:2 F4:1 D4:1 D4:2 C4:1 D4:1 E4:1 F4:1 G4:1 G4:1 G4:2 "
    "G4:1 E4:1 E4:2 F4:1 D4:1 D4:2 C4:1 E4:1 G4:1 G4:1 C4:4",
    "E4:0.5 G4:0.5 A4:1 A4:1 G4:1 E4:1 D4:1 C4:2 D4:1 E4:1 G4:1 E4:1 D4:4 "
    "E4:0.5 G4:0.5 A4:1 C5:1 A4:1 G4:1 E4:1 D4:2 E4:1 D4:1 C4:4",
    "C5:1 A4:1 G4:1 E4:1 G4:2 A4:2 G4:1 E4:1 D4:1 E4:1 C4:4 "
    "D4:1 E4:1 G4:1 A4:1 C5:2 A4:2 G4:1 E4:1 D4:1 D4:1 C4:4",
]
data = [lagu.split() for lagu in LAGU]

# ---------------- 2. TRAINING: hitung pola "dua token → token berikutnya" ----------------
from collections import defaultdict, Counter
pola = defaultdict(Counter)
for lagu in data:
    token = ["<awal>", "<awal>"] + lagu + ["<akhir>"]
    for a, b, c in zip(token, token[1:], token[2:]):
        pola[(a, b)][c] += 1
print(f"Model mempelajari {len(pola)} pola konteks dari {sum(len(l) for l in data)} nada.")

# ---------------- 3. GENERASI: token demi token, dengan temperature ----------------
def buat_melodi(temperature=1.0, maks_ketukan=32):
    a, b, hasil, total = "<awal>", "<awal>", [], 0
    while total < maks_ketukan:
        kandidat = pola.get((a, b))
        if not kandidat:
            break
        token = list(kandidat); jumlah = np.array([kandidat[t] for t in token], float)
        p = jumlah ** (1 / temperature); p /= p.sum()           # temperature seperti di LLM
        c = np.random.choice(token, p=p)
        if c == "<akhir>":                    # lagu "ingin selesai"
            if total >= 16: break
            a, b = "<awal>", "<awal>"          # terlalu pendek: mulai frasa baru
            continue
        hasil.append(c); total += float(c.split(":")[1]); a, b = b, c
    return hasil

melodi = buat_melodi(temperature=1.2) + buat_melodi(temperature=0.8)
print("Melodi baru:", " ".join(melodi))

# ---------------- 4. SINTESIS SUARA ----------------
SR, TEMPO = 22050, 100                      # sample rate, ketukan per menit
DETIK_PER_KETUK = 60 / TEMPO
NAMA = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
def frekuensi(nada):                        # "A4" -> 440 Hz
    n = NAMA[nada[0]] + 12 * (int(nada[-1]) + 1)
    return 440 * 2 ** ((n - 69) / 12)

def nada_ke_gelombang(f, durasi, keras=0.5):
    t = np.arange(int(SR * durasi)) / SR
    # suara mirip bilah metalofon/gamelan: nada dasar + harmonik, meluruh pelan
    g = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) + 0.12 * np.sin(2 * np.pi * 3.01 * f * t)
    amplop = np.minimum(1, t / 0.01) * np.exp(-3 * t)          # serangan cepat, lalu meluruh
    return keras * g * amplop

bagian = []
for tok in melodi:
    nada, ketuk = tok.split(":")
    bagian.append(nada_ke_gelombang(frekuensi(nada), float(ketuk) * DETIK_PER_KETUK))
lagu = np.concatenate(bagian)

# iringan sederhana: nada bass C2/G2 bergantian setiap 2 ketukan
iringan = np.zeros_like(lagu); langkah = int(SR * 2 * DETIK_PER_KETUK)
for i, mulai in enumerate(range(0, len(lagu), langkah)):
    g = nada_ke_gelombang(frekuensi("C3" if i % 2 == 0 else "G2"), 2 * DETIK_PER_KETUK, 0.35)
    iringan[mulai:mulai + len(g)] += g[: len(iringan) - mulai]
audio = lagu + iringan
audio = audio / np.max(np.abs(audio)) * 0.9

with wave.open("musik_ai.wav", "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((audio * 32767).astype(np.int16).tobytes())
print(f"Tersimpan: musik_ai.wav ({len(audio)/SR:.1f} detik)")

# ---------------- 5. GAMBAR PIANO ROLL ----------------
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3)); waktu = 0
    for tok in melodi:
        nada, ketuk = tok.split(":"); ketuk = float(ketuk)
        tinggi = NAMA[nada[0]] + 12 * int(nada[-1])
        ax.barh(tinggi, ketuk * 0.95, left=waktu, height=0.8, color="#d9822b"); waktu += ketuk
    ax.set_xlabel("ketukan"); ax.set_ylabel("tinggi nada"); ax.set_title("Piano roll melodi buatan AI")
    fig.tight_layout(); fig.savefig("musik_ai_pianoroll.png", dpi=150)
    print("Tersimpan: musik_ai_pianoroll.png")
except ImportError:
    pass
