"""Bab 15 - Mengukur sendiri: mengapa AI butuh perangkat keras yang kuat.

Eksperimen:
  1. Perkalian matriks dengan loop Python vs NumPy vs PyTorch (CPU) vs GPU (jika ada).
  2. "Matriks x matriks" (banyak hitungan per data) vs "matriks x vektor"
     (sedikit hitungan per data) -> memperlihatkan bahwa membuat teks dengan LLM
     dibatasi oleh KECEPATAN MEMORI, bukan oleh kecepatan hitung.
Butuh: numpy, torch. Jalan di CPU; GPU (CUDA / Apple MPS) dipakai otomatis jika ada.
"""
import time
import numpy as np
import torch

def ukur(fungsi, ulang=3):
    fungsi()                                  # pemanasan (kali pertama sering lebih lambat)
    terbaik = float("inf")
    for _ in range(ulang):
        t0 = time.perf_counter(); fungsi(); terbaik = min(terbaik, time.perf_counter() - t0)
    return terbaik

def perangkat_gpu():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return None

def sinkron(dev):
    if dev == "cuda": torch.cuda.synchronize()
    elif dev == "mps": torch.mps.synchronize()

print("=== 1. Perkalian matriks: siapa paling cepat? ===")
n_kecil = 120                                   # loop Python sangat lambat, jadi pakai ukuran kecil
A = np.random.rand(n_kecil, n_kecil); B = np.random.rand(n_kecil, n_kecil)

def matmul_python():
    C = [[0.0] * n_kecil for _ in range(n_kecil)]
    for i in range(n_kecil):
        for j in range(n_kecil):
            s = 0.0
            for k in range(n_kecil):
                s += A[i, k] * B[k, j]
            C[i][j] = s
    return C

flop_kecil = 2 * n_kecil ** 3                   # tiap elemen hasil: n perkalian + n penjumlahan
t = ukur(matmul_python, ulang=1)
print(f"Loop Python   {n_kecil}x{n_kecil}: {t*1000:9.1f} ms  -> {flop_kecil/t/1e9:8.3f} GFLOPS")
t = ukur(lambda: A @ B)
print(f"NumPy         {n_kecil}x{n_kecil}: {t*1000:9.3f} ms  -> {flop_kecil/t/1e9:8.3f} GFLOPS")

n = 2048
flop = 2 * n ** 3
Xa = torch.rand(n, n); Xb = torch.rand(n, n)
t = ukur(lambda: Xa @ Xb)
print(f"PyTorch CPU   {n}x{n}: {t*1000:9.1f} ms  -> {flop/t/1e9:8.1f} GFLOPS  ({torch.get_num_threads()} thread)")
dev = perangkat_gpu()
if dev:
    Ga, Gb = Xa.to(dev), Xb.to(dev)
    def gpu():
        Ga @ Gb; sinkron(dev)
    t = ukur(gpu)
    print(f"PyTorch {dev:5s} {n}x{n}: {t*1000:9.1f} ms  -> {flop/t/1e9:8.1f} GFLOPS")
    if dev == "cuda":
        Ha, Hb = Ga.half(), Gb.half()
        def gpu16():
            Ha @ Hb; sinkron(dev)
        t = ukur(gpu16)
        print(f"PyTorch cuda FP16  : {t*1000:9.1f} ms  -> {flop/t/1e9:8.1f} GFLOPS  (Tensor Core)")
else:
    print("(Tidak ada GPU terdeteksi; bagian GPU dilewati.)")

print("\n=== 2. Dibatasi hitungan atau dibatasi memori? ===")
W = torch.rand(4096, 4096)                     # 'bobot' 64 MB (float32)
v = torch.rand(4096, 1)                        # satu token
M = torch.rand(4096, 512)                      # 512 token sekaligus (seperti membaca prompt)
byte_W = W.numel() * 4
t_vec = ukur(lambda: W @ v, ulang=20)
t_mat = ukur(lambda: W @ M, ulang=3)
print(f"Matriks x vektor (1 token)    : {2*4096*4096/t_vec/1e9:7.1f} GFLOPS, "
      f"membaca bobot {byte_W/t_vec/1e9:6.1f} GB/detik")
print(f"Matriks x matriks (512 token) : {2*4096*4096*512/t_mat/1e9:7.1f} GFLOPS")
print("-> Untuk 1 token, prosesor lebih banyak MENUNGGU data bobot daripada menghitung.")
print("   Itulah sebabnya kecepatan LLM saat menulis jawaban ditentukan oleh bandwidth memori.")
