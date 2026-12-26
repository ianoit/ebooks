"""Bab 41 - Explainable AI: mengintip MENGAPA model mengambil keputusan.

  A. Data tabel (kanker payudara): fitur penting secara global (permutation importance)
     dan penjelasan untuk SATU pasien (kontribusi setiap fitur, setara SHAP untuk model linear).
  B. Gambar (angka tulisan tangan 8x8): peta "bagian gambar mana yang paling berpengaruh"
     dengan dua cara: gradien (saliency) dan menutup sebagian gambar (occlusion).
  C. Teks (ulasan berbahasa Indonesia): kata mana yang mendorong tebakan positif/negatif.
Butuh: scikit-learn, numpy, matplotlib, torch. Waktu: ±20-40 detik.
"""
import os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
HASIL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contoh-hasil")
os.makedirs(HASIL, exist_ok=True)

# ------------------------------------------------------------------ A. tabel
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance

data = load_breast_cancer()
X_latih, X_uji, y_latih, y_uji = train_test_split(data.data, data.target, test_size=0.25, random_state=0, stratify=data.target)
nama = data.feature_names

gb = GradientBoostingClassifier(random_state=0).fit(X_latih, y_latih)
print("=== A. Data tabel: diagnosis tumor (1 = jinak, 0 = ganas) ===")
print(f"Akurasi gradient boosting: {gb.score(X_uji, y_uji):.1%}")
pi = permutation_importance(gb, X_uji, y_uji, n_repeats=10, random_state=0)
print("Fitur paling penting (akurasi turun berapa jika fitur diacak):")
for i in np.argsort(-pi.importances_mean)[:5]:
    print(f"  {nama[i]:22s} -{pi.importances_mean[i]:.1%}")

skala = StandardScaler().fit(X_latih)
lr = LogisticRegression(penalty="l1", solver="liblinear", C=0.15, random_state=0).fit(skala.transform(X_latih), y_latih)  # L1: hanya sedikit fitur dipakai
print(f"Akurasi regresi logistik L1: {lr.score(skala.transform(X_uji), y_uji):.1%} (memakai {np.sum(lr.coef_[0] != 0)} dari {len(nama)} fitur)")
pasien = 3
x = skala.transform(X_uji[pasien:pasien + 1])[0]          # nilai fitur pasien, dalam satuan "simpangan baku dari rata-rata"
kontribusi = lr.coef_[0] * x                              # untuk model linear: kontribusi = bobot × (nilai − rata-rata)
logit = lr.intercept_[0] + kontribusi.sum()
print(f"\nPenjelasan untuk pasien #{pasien} (label asli: {'jinak' if y_uji[pasien] else 'ganas'}):")
print(f"  titik awal (pasien rata-rata) : {lr.intercept_[0]:+.2f}")
for i in np.argsort(-np.abs(kontribusi))[:5]:
    arah = "-> jinak" if kontribusi[i] > 0 else "-> ganas"
    print(f"  {nama[i]:22s} {kontribusi[i]:+.2f} {arah}   (nilai {X_uji[pasien, i]:.3g})")
sisa = np.argsort(-np.abs(kontribusi))[5:]
print(f"  ... {np.sum(kontribusi[sisa] != 0)} fitur lain         {kontribusi[sisa].sum():+.2f}   ({np.sum(lr.coef_[0] == 0)} fitur berbobot 0 tidak berpengaruh)")
print(f"  total skor = {logit:+.2f}  -> peluang jinak = {1 / (1 + np.exp(-logit)):.1%}"
      f"  (dicek: {lr.predict_proba(x[None])[0, 1]:.1%})")

# ------------------------------------------------------------------ B. gambar
import torch, torch.nn as nn
from sklearn.datasets import load_digits
torch.manual_seed(0)
dg = load_digits()
Xg = torch.tensor(dg.images / 16.0, dtype=torch.float32).unsqueeze(1)
yg = torch.tensor(dg.target)
idx = torch.randperm(len(Xg)); latih_i, uji_i = idx[:1400], idx[1400:]
cnn = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                    nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 16, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.Adam(cnn.parameters(), 1e-3)
for ep in range(30):
    for b in range(0, 1400, 64):
        j = latih_i[b:b + 64]
        loss = nn.functional.cross_entropy(cnn(Xg[j]), yg[j]); opt.zero_grad(); loss.backward(); opt.step()
cnn.eval()
akurasi = (cnn(Xg[uji_i]).argmax(1) == yg[uji_i]).float().mean().item()
print(f"\n=== B. Gambar: CNN angka tulisan tangan, akurasi {akurasi:.1%} ===")

def saliency(gbr, kelas):
    """Seberapa besar skor kelas berubah jika setiap piksel diubah sedikit (gradien)."""
    g = gbr.clone().requires_grad_(True)
    cnn(g)[0, kelas].backward()
    return g.grad.abs()[0, 0].numpy()

def occlusion(gbr, kelas, ukuran=2):
    """Tutup kotak 2x2 bergantian; catat seberapa turun SKOR (logit) kelas yang benar."""
    with torch.no_grad():
        dasar = cnn(gbr)[0, kelas].item()
        peta = np.zeros((8, 8))
        for r in range(0, 8, ukuran):
            for c in range(0, 8, ukuran):
                t = gbr.clone(); t[0, 0, r:r + ukuran, c:c + ukuran] = 0
                peta[r:r + ukuran, c:c + ukuran] = dasar - cnn(t)[0, kelas].item()
    return peta

contoh = [next(int(k) for k in uji_i if int(yg[k]) == d) for d in (0, 3, 7)]
fig, axs = plt.subplots(3, 3, figsize=(7, 7))
for baris, k in enumerate(contoh):
    gbr, kelas = Xg[k:k + 1], int(yg[k])
    peta_o = occlusion(gbr, kelas)
    r, c = np.unravel_index(peta_o.argmax(), peta_o.shape)
    with torch.no_grad():
        skor_awal = cnn(gbr)[0, kelas].item()
    print(f"Angka {kelas}: skor {skor_awal:.1f}; menutup kotak baris {r}-{r+1}, kolom {c}-{c+1} paling berpengaruh "
          f"(skor turun {peta_o.max():.1f})")
    for kol, (judul, img, cmap) in enumerate([(f"gambar (angka {kelas})", gbr[0, 0].numpy(), "gray_r"),
                                              ("saliency (gradien)", saliency(gbr, kelas), "hot"),
                                              ("occlusion", peta_o, "hot")]):
        axs[baris, kol].imshow(img, cmap=cmap); axs[baris, kol].set_title(judul, fontsize=9); axs[baris, kol].axis("off")
fig.suptitle("Bagian gambar yang paling memengaruhi keputusan CNN (makin terang makin penting)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HASIL, "xai_gambar.png"), dpi=150)
print("Peta disimpan: contoh-hasil/xai_gambar.png")

# ------------------------------------------------------------------ C. teks
from sklearn.feature_extraction.text import TfidfVectorizer
POS = ["kopinya enak dan wangi", "pengiriman cepat, kemasan rapi", "rasanya mantap, pasti beli lagi",
       "pelayanan ramah dan cepat", "aroma kopi sangat harum, puas", "barang sesuai, recommended",
       "enak banget, harga terjangkau", "kemasan aman, kopi segar", "seller responsif dan ramah",
       "rasa seimbang, tidak terlalu asam, suka", "mantap, pengiriman kilat", "kualitas bagus, wangi sekali"]
NEG = ["kopinya basi dan apek", "pengiriman lama sekali, kecewa", "kemasan bocor, kopi tumpah",
       "rasanya pahit dan gosong", "pelayanan lambat, tidak ramah", "barang tidak sesuai foto",
       "mahal tapi rasanya biasa", "kopi sudah kedaluwarsa, kecewa", "seller tidak membalas chat",
       "terlalu asam, tidak enak", "paket rusak dan lama", "aroma hilang, kopi tidak segar"]
vek = TfidfVectorizer(ngram_range=(1, 2))
Xt = vek.fit_transform(POS + NEG); yt = [1] * len(POS) + [0] * len(NEG)
sent = LogisticRegression(C=10, max_iter=2000).fit(Xt, yt)
kosakata = np.array(vek.get_feature_names_out())
print("\n=== C. Teks: kata yang mendorong sentimen ===")
for ulasan in ["kopinya wangi tapi pengiriman lama", "rasa enak, kemasan bocor, tetap puas"]:
    v = vek.transform([ulasan]).toarray()[0]
    kontrib = v * sent.coef_[0]
    peluang = sent.predict_proba(vek.transform([ulasan]))[0, 1]
    bagian = [f"{kosakata[i]} ({kontrib[i]:+.2f})" for i in np.argsort(-np.abs(kontrib)) if kontrib[i] != 0][:6]
    print(f'"{ulasan}" -> positif {peluang:.0%}')
    print("   kontribusi:", ", ".join(bagian))
