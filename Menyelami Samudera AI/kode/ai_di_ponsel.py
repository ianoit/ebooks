"""Bab 44 - Menyiapkan model agar muat dan cepat di ponsel.

  A. Latih model kecil (angka tulisan tangan 8x8) dengan PyTorch.
  B. Ekspor ke ONNX: format yang bisa dibaca ONNX Runtime di Android, iOS, web, dan PC.
  C. Kuantisasi INT8: ukuran file turun ±4x, akurasi hampir sama.
  D. Ukur kecepatan per gambar (meniru pemakaian di aplikasi: satu gambar sekali jalan).
  E. Anggaran memori LLM di ponsel: model sebesar apa yang muat di HP 4-16 GB?

Butuh: torch, scikit-learn, onnx, onnxruntime (pip install onnx onnxruntime onnxscript)
Waktu: ±10-20 detik di CPU.
"""
import os, time, warnings, logging
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
logging.getLogger("torch").setLevel(logging.ERROR)
torch.manual_seed(0)
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contoh-hasil", "model_ponsel")
os.makedirs(FOLDER, exist_ok=True)

# ============================================================ A. LATIH MODEL KECIL
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
Xl, yl = torch.tensor(X_latih), torch.tensor(y_latih)
for epoch in range(60):
    for i in torch.randperm(len(Xl)).split(64):
        loss = nn.functional.cross_entropy(model(Xl[i]), yl[i])
        opt.zero_grad(); loss.backward(); opt.step()
model.eval()
with torch.no_grad():
    akurasi_torch = (model(torch.tensor(X_uji)).argmax(1).numpy() == y_uji).mean()
jumlah_param = sum(p.numel() for p in model.parameters())
print(f"A. Model PyTorch: {jumlah_param:,} parameter".replace(",", ".") + f", akurasi uji {akurasi_torch:.1%}")

# ============================================================ B. EKSPOR KE ONNX
jalur_fp32 = os.path.join(FOLDER, "angka_fp32.onnx")
contoh = torch.zeros(1, 64)
torch.onnx.export(model, (contoh,), jalur_fp32, input_names=["gambar"], output_names=["skor"],
                  dynamic_axes={"gambar": {0: "batch"}, "skor": {0: "batch"}}, dynamo=False)

import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

sesi_fp32 = ort.InferenceSession(jalur_fp32, providers=["CPUExecutionProvider"])
skor_onnx = sesi_fp32.run(None, {"gambar": X_uji})[0]
with torch.no_grad():
    skor_torch = model(torch.tensor(X_uji)).numpy()
print(f"B. Ekspor ONNX: selisih terbesar dengan PyTorch = {np.abs(skor_onnx - skor_torch).max():.1e}"
      f" (praktis sama)")

# ============================================================ C. KUANTISASI INT8
jalur_int8 = os.path.join(FOLDER, "angka_int8.onnx")
logging.getLogger().setLevel(logging.ERROR)          # sembunyikan saran pra-pemrosesan
quantize_dynamic(jalur_fp32, jalur_int8, weight_type=QuantType.QInt8)
sesi_int8 = ort.InferenceSession(jalur_int8, providers=["CPUExecutionProvider"])

def akurasi(sesi):
    return (sesi.run(None, {"gambar": X_uji})[0].argmax(1) == y_uji).mean()

# ============================================================ D. KECEPATAN PER GAMBAR
def waktu_per_gambar(fungsi, n=2000):
    for i in range(50):                      # pemanasan
        fungsi(X_uji[i % len(X_uji)][None])
    mulai = time.perf_counter()
    for i in range(n):
        fungsi(X_uji[i % len(X_uji)][None])
    return (time.perf_counter() - mulai) / n * 1e6   # mikrodetik

torch.set_num_threads(1)
with torch.no_grad():
    t_torch = waktu_per_gambar(lambda x: model(torch.from_numpy(x)))
opsi = ort.SessionOptions(); opsi.intra_op_num_threads = 1
sesi_fp32 = ort.InferenceSession(jalur_fp32, opsi, providers=["CPUExecutionProvider"])
sesi_int8 = ort.InferenceSession(jalur_int8, opsi, providers=["CPUExecutionProvider"])
t_fp32 = waktu_per_gambar(lambda x: sesi_fp32.run(None, {"gambar": x}))
t_int8 = waktu_per_gambar(lambda x: sesi_int8.run(None, {"gambar": x}))

print("\nC & D. Perbandingan (satu inti CPU, satu gambar per panggilan):")
print(f"  {'versi':<22}{'ukuran file':>12}{'akurasi':>10}{'waktu/gambar':>15}")
print(f"  {'PyTorch (float32)':<22}{jumlah_param * 4 / 1024:>9.0f} KB{akurasi_torch:>10.1%}{t_torch:>12.0f} µs")
for nama, jalur, sesi, t in [("ONNX float32", jalur_fp32, sesi_fp32, t_fp32), ("ONNX INT8", jalur_int8, sesi_int8, t_int8)]:
    print(f"  {nama:<22}{os.path.getsize(jalur) / 1024:>9.0f} KB{akurasi(sesi):>10.1%}{t:>12.0f} µs")

# ============================================================ E. ANGGARAN MEMORI LLM DI PONSEL
print("\nE. LLM sebesar apa yang wajar dijalankan di ponsel?")
print("   (aturan praktis: aplikasi AI sebaiknya memakai paling banyak ±1/3 RAM,")
print("    karena sistem operasi dan aplikasi lain juga butuh memori)")
BIT = {"4-bit": 4.5, "8-bit": 8.5}               # termasuk sedikit tambahan untuk skala kuantisasi
for ram in [4, 6, 8, 12, 16]:
    jatah = ram / 3
    terbesar = {k: jatah * 0.8 / (b / 8) for k, b in BIT.items()}   # 20% untuk KV cache & lain-lain
    print(f"   HP RAM {ram:>2} GB -> jatah ±{jatah:.1f} GB -> model 4-bit s.d. ±{terbesar['4-bit']:.1f} M param,"
          f" 8-bit s.d. ±{terbesar['8-bit']:.1f} M param")
