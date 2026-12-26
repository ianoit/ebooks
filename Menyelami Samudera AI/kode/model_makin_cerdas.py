"""Bab 31 - Eksperimen: apa yang benar-benar membuat model semakin cerdas?

  A. Hukum skala mini: galat turun saat data dan ukuran model bertambah.
  B. Kualitas data: label salah merusak model; membersihkannya memulihkan akurasi.
  C. Perbaikan terarah: menambah data KHUSUS untuk kelemahan model lebih efektif
     daripada menambah data acak dalam jumlah yang sama.
  D. Berpikir lebih lama saat menjawab: voting mayoritas (self-consistency).
Butuh: scikit-learn, numpy, matplotlib. Waktu: ±1-2 menit di CPU.
"""
import os, warnings
from math import comb
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16.0
X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
HASIL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contoh-hasil")
os.makedirs(HASIL, exist_ok=True)

def latih_mlp(Xl, yl, lebar=64, seed=0):
    m = MLPClassifier(hidden_layer_sizes=(lebar,), max_iter=600, random_state=seed)
    return m.fit(Xl, yl)

# ---------------------------------------------------------------- A. hukum skala
print("=== A. Lebih banyak data & model lebih besar ===")
ukuran_data = [40, 80, 160, 320, 640, 1257]
ukuran_model = [4, 16, 64]
galat = {}
print("jumlah data:   " + "  ".join(f"{n:>5d}" for n in ukuran_data))
for lebar in ukuran_model:
    baris = []
    for n in ukuran_data:
        idx = rng.choice(len(X_latih), n, replace=False) if n < len(X_latih) else np.arange(len(X_latih))
        akurasi = np.mean([accuracy_score(y_uji, latih_mlp(X_latih[idx], y_latih[idx], lebar, s).predict(X_uji))
                           for s in range(2)])
        baris.append(1 - akurasi)
    galat[lebar] = baris
    print(f"model {lebar:>3d} neuron: " + "  ".join(f"{g:5.1%}" for g in baris))

fig, ax = plt.subplots(figsize=(7, 4.2))
for lebar, warna in zip(ukuran_model, ["#d9822b", "#4a90c2", "#1f3a5f"]):
    ax.plot(ukuran_data, np.array(galat[lebar]) * 100, "o-", color=warna, lw=2, label=f"model {lebar} neuron")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("jumlah data latih (skala log)"); ax.set_ylabel("galat pada data uji, % (skala log)")
ax.set_title("Hukum skala mini: galat turun saat data & model bertambah")
ax.set_xticks(ukuran_data); ax.set_xticklabels(ukuran_data)
ax.set_yticks([2, 5, 10, 20, 50]); ax.set_yticklabels(["2", "5", "10", "20", "50"]); ax.minorticks_off()
ax.grid(alpha=0.3, which="both"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(HASIL, "skala_mini.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- B. kualitas data
print("\n=== B. Kualitas data: 25% label dirusak ===")
y_kotor = y_latih.copy()
rusak = rng.choice(len(y_kotor), int(0.25 * len(y_kotor)), replace=False)
y_kotor[rusak] = (y_kotor[rusak] + rng.integers(1, 10, len(rusak))) % 10      # pasti label yang salah
bersih = accuracy_score(y_uji, latih_mlp(X_latih, y_latih).predict(X_uji))
kotor = accuracy_score(y_uji, latih_mlp(X_latih, y_kotor).predict(X_uji))
# Membersihkan: model lain menebak label setiap contoh (tanpa pernah melihat contoh itu, cross-validation).
# Contoh yang labelnya sangat tidak masuk akal menurut model -> dicurigai salah -> dibuang.
peluang = cross_val_predict(LogisticRegression(max_iter=2000, C=0.5), X_latih, y_kotor, cv=5, method="predict_proba")
yakin_label = peluang[np.arange(len(y_kotor)), y_kotor]
curiga = yakin_label < 0.2
tertangkap = np.isin(np.where(curiga)[0], rusak).sum()
dibersihkan = accuracy_score(y_uji, latih_mlp(X_latih[~curiga], y_kotor[~curiga]).predict(X_uji))
print(f"Data bersih                 : akurasi {bersih:.1%}")
print(f"Data dengan 25% label salah : akurasi {kotor:.1%}")
print(f"Dibuang {curiga.sum()} contoh mencurigakan ({tertangkap} di antaranya memang salah label)")
print(f"Setelah dibersihkan         : akurasi {dibersihkan:.1%}  (data lebih SEDIKIT, tetapi model lebih pintar)")

# ---------------------------------------------------------------- C. perbaikan terarah
print("\n=== C. Perbaikan terarah ===")
lemah = [3, 8]                                     # anggap data angka 3 & 8 awalnya sangat sedikit
cadangan_idx, awal_idx = [], []
for k in range(10):
    idx_k = np.where(y_latih == k)[0]; rng.shuffle(idx_k)
    n_awal = 8 if k in lemah else 60
    awal_idx += list(idx_k[:n_awal]); cadangan_idx += list(idx_k[n_awal:])
awal_idx, cadangan_idx = np.array(awal_idx), np.array(cadangan_idx)

def per_kelas(model):
    pred = model.predict(X_uji)
    return {k: accuracy_score(y_uji[y_uji == k], pred[y_uji == k]) for k in range(10)}, accuracy_score(y_uji, pred)

m0 = latih_mlp(X_latih[awal_idx], y_latih[awal_idx])
kelas0, total0 = per_kelas(m0)
terlemah = sorted(kelas0, key=kelas0.get)[:2]
print(f"Model awal: akurasi {total0:.1%}. Kelas terlemah menurut analisis kesalahan: "
      + ", ".join(f"angka {k} ({kelas0[k]:.0%})" for k in terlemah))
tambah = 80
acak = rng.choice(cadangan_idx, tambah, replace=False)
khusus = rng.choice(cadangan_idx[np.isin(y_latih[cadangan_idx], terlemah)], tambah, replace=False)
_, total_acak = per_kelas(latih_mlp(X_latih[np.r_[awal_idx, acak]], y_latih[np.r_[awal_idx, acak]]))
kelas_k, total_khusus = per_kelas(latih_mlp(X_latih[np.r_[awal_idx, khusus]], y_latih[np.r_[awal_idx, khusus]]))
print(f"+{tambah} contoh ACAK                   : akurasi {total_acak:.1%}")
print(f"+{tambah} contoh KHUSUS kelas terlemah  : akurasi {total_khusus:.1%} "
      + "(" + ", ".join(f"angka {k}: {kelas0[k]:.0%} -> {kelas_k[k]:.0%}" for k in terlemah) + ")")

# ---------------------------------------------------------------- D. self-consistency
print("\n=== D. Menjawab beberapa kali lalu voting (self-consistency) ===")
def peluang_mayoritas_benar(p, n):
    """Peluang lebih dari separuh dari n jawaban benar (n ganjil, jawaban salah dianggap tersebar)."""
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))
for p in [0.6, 0.7]:
    print(f"Peluang benar sekali jawab {p:.0%}: " + ", ".join(
        f"{n} jawaban -> {peluang_mayoritas_benar(p, n):.1%}" for n in [1, 5, 11, 21]))
print("(Asumsi: tiap jawaban independen. Kenyataannya jawaban model saling mirip, jadi peningkatannya lebih kecil.)")
print(f"\nGrafik hukum skala disimpan di: {os.path.normpath(os.path.join(HASIL, 'skala_mini.png'))}")
