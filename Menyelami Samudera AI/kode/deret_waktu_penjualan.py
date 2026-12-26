"""Bab 10 - Meramal penjualan harian toko online (data sintetis yang realistis).

Pola di dalam data: tren naik, akhir pekan lebih ramai, efek gajian (tanggal 25-1),
lonjakan menjelang Lebaran (tanggalnya berpindah setiap tahun!), dan penjualan
anjlok saat hari raya.
Dibandingkan: naif, naif musiman, rata-rata bergerak, dan gradient boosting dengan fitur.
Evaluasi: walk-forward (meramal 7 hari ke depan, mundur-maju setiap minggu).
Butuh: numpy, pandas, scikit-learn, matplotlib. Waktu: ±10-30 detik.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

rng = np.random.default_rng(42)
LEBARAN = pd.to_datetime(["2022-05-02", "2023-04-22", "2024-04-10", "2025-03-31"])

# ------------------------------------------------------------------ 1. membuat data
tanggal = pd.date_range("2022-01-01", "2025-06-30", freq="D")
df = pd.DataFrame({"tanggal": tanggal})
t = np.arange(len(df))
hari = df.tanggal.dt.dayofweek                         # 0 = Senin ... 6 = Minggu
tgl = df.tanggal.dt.day

def hari_ke_lebaran(d):
    selisih = (LEBARAN.values[None, :] - d.values[:, None]).astype("timedelta64[D]").astype(int)
    selisih = np.where(selisih >= -3, selisih, 999)    # hanya lebaran yang akan datang (atau baru lewat ≤3 hari)
    return selisih.min(axis=1)

df["ke_lebaran"] = hari_ke_lebaran(df.tanggal)
dasar = 100 + 0.06 * t                                   # tren naik pelan
mingguan = np.select([hari == 5, hari == 6, hari == 0], [1.25, 1.30, 0.90], 1.0)
gajian = np.where((tgl >= 25) | (tgl <= 1), 1.15, 1.0)
lebaran = np.where(df.ke_lebaran.between(1, 21), 1 + 1.2 * (21 - df.ke_lebaran) / 21, 1.0)  # makin dekat makin ramai
lebaran = np.where(df.ke_lebaran.between(-3, 0), 0.35, lebaran)                            # hari raya: sepi
df["terjual"] = np.round(dasar * mingguan * gajian * lebaran * rng.normal(1, 0.08, len(df))).astype(int)

# ------------------------------------------------------------------ 2. fitur
def buat_fitur(d):
    f = pd.DataFrame(index=d.index)
    f["hari"] = d.tanggal.dt.dayofweek
    f["tgl"] = d.tanggal.dt.day
    f["bulan"] = d.tanggal.dt.month
    f["ke_lebaran"] = d.ke_lebaran.clip(-5, 60)         # kalender Lebaran diketahui jauh hari
    for lag in [7, 14, 21, 28]:                         # hanya lag >= 7: kita meramal 7 hari ke depan
        f[f"lag{lag}"] = d.terjual.shift(lag)
    f["rata7_lalu"] = d.terjual.shift(7).rolling(7).mean()
    f["rata28_lalu"] = d.terjual.shift(7).rolling(28).mean()
    return f

X = buat_fitur(df)
y = df.terjual
# Model pohon tidak bisa meramal angka di luar rentang yang pernah dilihat (tidak bisa "melanjutkan tren").
# Triknya: ramal RASIO terhadap rata-rata 28 hari terakhir yang sudah diketahui, lalu kalikan kembali.
skala = X["rata28_lalu"]
y_rasio = y / skala

# ------------------------------------------------------------------ 3. walk-forward
mulai_uji = df.index[df.tanggal == "2025-01-06"][0]       # Senin
hasil = {k: [] for k in ["naif", "naif_musiman", "rata_bergerak", "gradient_boosting"]}
indeks_uji = []
for awal in range(mulai_uji, len(df) - 6, 7):
    latih = slice(28 + 7, awal)                          # baris awal dibuang karena lag belum ada
    uji = np.arange(awal, awal + 7)
    terakhir = y.iloc[awal - 1]
    hasil["naif"] += [terakhir] * 7                                # "besok sama dengan hari ini"
    hasil["naif_musiman"] += list(y.iloc[uji - 7])                 # "sama dengan minggu lalu"
    hasil["rata_bergerak"] += [y.iloc[awal - 7:awal].mean()] * 7   # rata-rata 7 hari terakhir
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=5, random_state=0)
    model.fit(X.iloc[latih], y_rasio.iloc[latih])
    hasil["gradient_boosting"] += list(model.predict(X.iloc[uji]) * skala.iloc[uji])
    indeks_uji += list(uji)

aktual = y.iloc[indeks_uji].values
print("Evaluasi walk-forward, Januari-Juni 2025 (meramal 7 hari ke depan):")
print(f"{'Metode':20s}{'MAE':>8s}{'MAPE':>9s}")
for nama, pred in hasil.items():
    pred = np.array(pred)
    mae = np.mean(np.abs(aktual - pred)); mape = np.mean(np.abs(aktual - pred) / aktual) * 100
    print(f"{nama:20s}{mae:8.1f}{mape:8.1f}%")

# Masa menjelang Lebaran 2025 (21 hari sebelum)
jendela = (df.tanggal.iloc[indeks_uji] >= "2025-03-10") & (df.tanggal.iloc[indeks_uji] <= "2025-03-30")
print("\nKhusus 3 minggu menjelang Lebaran 2025:")
for nama in ["naif_musiman", "gradient_boosting"]:
    pred = np.array(hasil[nama])[jendela.values]
    print(f"  {nama:20s} MAE {np.mean(np.abs(aktual[jendela.values] - pred)):6.1f}")

# ------------------------------------------------------------------ 4. jebakan: data diacak
valid = X.dropna().index
kf = KFold(5, shuffle=True, random_state=0)
galat = []
for a, b in kf.split(valid):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=5, random_state=0)
    m.fit(X.loc[valid[a]], y_rasio.loc[valid[a]])
    galat.append(np.mean(np.abs(y.loc[valid[b]] - m.predict(X.loc[valid[b]]) * skala.loc[valid[b]])))
print(f"\nJebakan - validasi dengan data DIACAK: MAE {np.mean(galat):.1f} (terlihat lebih bagus, tetapi menipu)")

# ------------------------------------------------------------------ 5. pentingnya fitur & grafik
m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=5, random_state=0)
m.fit(X.iloc[35:mulai_uji], y_rasio.iloc[35:mulai_uji])
from sklearn.inspection import permutation_importance
pi = permutation_importance(m, X.iloc[mulai_uji:], y_rasio.iloc[mulai_uji:], n_repeats=5, random_state=0,
                            scoring="neg_mean_absolute_error")
urut = np.argsort(pi.importances_mean)[::-1][:5]
print("\nFitur paling berpengaruh (kenaikan galat rasio jika fitur diacak):",
      ", ".join(f"{X.columns[i]} (+{pi.importances_mean[i]:.3f})" for i in urut))

HASIL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contoh-hasil")
os.makedirs(HASIL, exist_ok=True)
tgl_uji = df.tanggal.iloc[indeks_uji]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(df.tanggal.iloc[mulai_uji - 120:], y.iloc[mulai_uji - 120:], color="#999999", lw=1, label="aktual")
ax.plot(tgl_uji, hasil["naif_musiman"], color="#d9822b", lw=1.3, label="naif musiman (minggu lalu)")
ax.plot(tgl_uji, hasil["gradient_boosting"], color="#1f3a5f", lw=1.6, label="gradient boosting + fitur")
ax.axvline(pd.Timestamp("2025-03-31"), color="#c0392b", ls="--", lw=1)
ax.text(pd.Timestamp("2025-04-02"), ax.get_ylim()[1] * 0.92, "Lebaran", color="#c0392b", fontsize=9)
ax.axvline(df.tanggal.iloc[mulai_uji], color="black", ls=":", lw=1)
ax.text(df.tanggal.iloc[mulai_uji], ax.get_ylim()[1] * 0.97, " mulai diuji", fontsize=9)
ax.set_ylabel("unit terjual per hari"); ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
ax.set_title("Ramalan 7 hari ke depan secara walk-forward")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(os.path.join(HASIL, "deret_waktu.png"), dpi=150)
print("Grafik disimpan di contoh-hasil/deret_waktu.png")
