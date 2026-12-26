"""
mlops_mini.py — Siklus Data & MLOps versi mini (Bab 44). Butuh: pandas, numpy, scikit-learn, joblib.

1. Membuat data "kotor" seperti di dunia nyata
2. Membersihkan data (duplikat, nilai kosong, salah ketik, outlier)
3. Validasi data otomatis (aturan yang harus dipenuhi)
4. Pipeline model yang menyatukan preprocessing + model
5. Menyimpan model beserta "kartu identitas" (versi, sidik jari data, metrik)
6. Memantau pergeseran data (drift) dengan PSI

Jalankan:  python mlops_mini.py
"""
import hashlib, json, os, datetime
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(42)

# ===================== 1. DATA KOTOR =====================
n = 600
kota = rng.choice(["Jakarta", "Bandung", "Surabaya", "Medan"], n, p=[.35, .25, .25, .15])
luas = rng.normal(110, 35, n).clip(30, 300).round()
kamar = (luas / 35 + rng.normal(0, .7, n)).clip(1, 7).round()
faktor = pd.Series(kota).map({"Jakarta": 18, "Bandung": 11, "Surabaya": 12, "Medan": 9}).values
harga = (luas * faktor + kamar * 60 + rng.normal(0, 150, n)).round()          # juta rupiah
df = pd.DataFrame({"kota": kota, "luas": luas, "kamar": kamar, "harga": harga})
# sisipkan masalah-masalah khas data nyata
df.loc[rng.choice(n, 25, replace=False), "luas"] = np.nan                  # nilai kosong
df.loc[rng.choice(n, 8, replace=False), "kota"] = "jakarta "               # salah ketik/spasi
df.loc[rng.choice(n, 4, replace=False), "luas"] = 9999                     # salah input (outlier)
df.loc[rng.choice(n, 3, replace=False), "harga"] = -1                      # nilai mustahil
df = pd.concat([df, df.sample(15, random_state=1)])                        # data dobel
print(f"Data mentah: {len(df)} baris | kosong: {df.isna().sum().sum()} sel | dobel: {df.duplicated().sum()} baris")

# ===================== 2. PEMBERSIHAN =====================
def bersihkan(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["kota"] = d["kota"].str.strip().str.title()                          # "jakarta " -> "Jakarta"
    d = d.drop_duplicates()
    d = d[(d["harga"] > 0)]                                                # buang harga mustahil
    d.loc[d["luas"] > 1000, "luas"] = np.nan                               # outlier jelas -> anggap kosong
    return d.reset_index(drop=True)

bersih = bersihkan(df)
print(f"Data bersih: {len(bersih)} baris | kota unik: {sorted(bersih['kota'].unique())}")

# ===================== 3. VALIDASI DATA =====================
ATURAN = {
    "kolom lengkap":        lambda d: set(["kota", "luas", "kamar", "harga"]) <= set(d.columns),
    "kota dikenal":         lambda d: d["kota"].isin(["Jakarta", "Bandung", "Surabaya", "Medan"]).all(),
    "harga positif":        lambda d: (d["harga"] > 0).all(),
    "luas wajar (≤1000)":   lambda d: (d["luas"].dropna() <= 1000).all(),
    "kosong < 10%":         lambda d: d.isna().mean().max() < 0.10,
    "tidak ada duplikat":   lambda d: not d.duplicated().any(),
}
def validasi(d):
    gagal = [nama for nama, cek in ATURAN.items() if not cek(d)]
    return gagal

print("Validasi data mentah gagal di:", validasi(df))
print("Validasi data bersih gagal di:", validasi(bersih) or "tidak ada (lolos)")

# ===================== 4. PIPELINE MODEL =====================
X, y = bersih[["kota", "luas", "kamar"]], bersih["harga"]
X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.2, random_state=0)
pra = ColumnTransformer([
    ("angka", Pipeline([("isi", SimpleImputer(strategy="median")), ("skala", StandardScaler())]), ["luas", "kamar"]),
    ("kategori", OneHotEncoder(handle_unknown="ignore"), ["kota"]),
])
pipeline = Pipeline([("pra", pra), ("model", GradientBoostingRegressor(random_state=0))])
pipeline.fit(X_latih, y_latih)
mae = mean_absolute_error(y_uji, pipeline.predict(X_uji))
print(f"MAE uji: {mae:.0f} juta rupiah")

# ===================== 5. SIMPAN MODEL + KARTU IDENTITAS =====================
sidik_jari = hashlib.sha256(pd.util.hash_pandas_object(bersih, index=False).values.tobytes()).hexdigest()[:12]
versi = "rumah-v1"
os.makedirs("registri_model", exist_ok=True)
joblib.dump(pipeline, f"registri_model/{versi}.joblib")
kartu = {"versi": versi, "dibuat": datetime.date.today().isoformat(), "algoritma": "GradientBoostingRegressor",
         "sidik_jari_data": sidik_jari, "jumlah_data_latih": len(X_latih),
         "metrik": {"MAE_juta": round(mae, 1)}, "fitur": list(X.columns),
         "catatan": "Harga dalam juta rupiah. Hanya untuk 4 kota."}
json.dump(kartu, open(f"registri_model/{versi}.json", "w"), indent=2, ensure_ascii=False)
print("Kartu model:", json.dumps(kartu, ensure_ascii=False))

# memuat kembali & memakai (seperti di server produksi)
model_dimuat = joblib.load(f"registri_model/{versi}.joblib")
contoh = pd.DataFrame([{"kota": "Bandung", "luas": 120, "kamar": 3}])
angka = f"{model_dimuat.predict(contoh)[0]:,.0f}".replace(",", ".")       # format ribuan Indonesia
print(f"Prediksi rumah Bandung 120 m², 3 kamar: Rp{angka} juta")

# ===================== 6. DETEKSI DRIFT (PSI) =====================
def psi(acuan, baru, bins=10):
    """Population Stability Index: seberapa jauh distribusi data baru bergeser dari data acuan."""
    batas = np.quantile(acuan, np.linspace(0, 1, bins + 1)); batas[0], batas[-1] = -np.inf, np.inf
    pa = np.histogram(acuan, batas)[0] / len(acuan); pb = np.histogram(baru, batas)[0] / len(baru)
    pa, pb = np.clip(pa, 1e-6, None), np.clip(pb, 1e-6, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))

acuan = X_latih["luas"].dropna().values
bulan_ini = rng.normal(112, 36, 300)            # pola masih mirip
tahun_depan = rng.normal(70, 20, 300)           # pasar bergeser ke rumah kecil
for nama, data in [("bulan ini", bulan_ini), ("tahun depan", tahun_depan)]:
    nilai = psi(acuan, data)
    status = "aman" if nilai < 0.1 else ("waspada" if nilai < 0.25 else "DRIFT! latih ulang model")
    print(f"PSI luas ({nama}): {nilai:.3f} -> {status}")
