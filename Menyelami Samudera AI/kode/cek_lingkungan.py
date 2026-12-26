"""Bab 2 - Memeriksa kesiapan komputer untuk praktik buku ini.

  python cek_lingkungan.py
Menampilkan: versi Python, paket yang sudah/belum terpasang (per kelompok), GPU, RAM,
dan program pendukung (Ollama, Tesseract, ffmpeg). Tidak mengubah apa pun di komputermu.
Tanpa pustaka tambahan.
"""
import importlib.util, os, platform, shutil, subprocess, sys

KELOMPOK = {
    "1-dasar (Bab 3-14)": ["numpy", "pandas", "matplotlib", "sklearn", "joblib", "torch", "jupyter"],
    "2-llm (Bab 15-26, 47)": ["ollama", "openai", "mcp", "transformers", "datasets", "sentence_transformers",
                             "chromadb", "tokenizers", "gradio", "fastapi"],
    "3-berkas & media (Bab 34, 39)": ["pypdf", "docx", "openpyxl", "pptx", "bs4", "PIL", "pytesseract", "faster_whisper"],
    "4-lanjutan/GPU (Bab 27-31, 33, 41, 43, 46)": ["peft", "trl", "bitsandbytes", "diffusers", "gymnasium", "stable_baselines3", "shap", "onnx", "onnxruntime", "safetensors"],
}
NAMA_PIP = {"sklearn": "scikit-learn", "docx": "python-docx", "pptx": "python-pptx", "bs4": "beautifulsoup4",
            "PIL": "pillow", "sentence_transformers": "sentence-transformers", "faster_whisper": "faster-whisper",
            "stable_baselines3": "stable-baselines3"}

def ada(modul):
    return importlib.util.find_spec(modul) is not None

def ram_gb():
    try:
        if sys.platform.startswith("linux"):
            for baris in open("/proc/meminfo"):
                if baris.startswith("MemTotal"):
                    return int(baris.split()[1]) / 1024 / 1024
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1024 ** 3
        if sys.platform == "win32":
            import ctypes
            class M(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong)] + [(f"x{i}", ctypes.c_ulonglong) for i in range(6)]
            m = M(); m.dwLength = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 1024 ** 3
    except Exception:
        return None

print("=" * 60)
print(f"Sistem operasi : {platform.system()} {platform.release()} ({platform.machine()})")
v = sys.version_info
status = "OK" if (3, 10) <= (v.major, v.minor) else "TERLALU LAMA (pakai 3.10 atau lebih baru)"
print(f"Python         : {v.major}.{v.minor}.{v.micro}  -> {status}")
print(f"Lokasi Python  : {sys.executable}")
dalam_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
print(f"Virtual env    : {'ya (' + sys.prefix + ')' if dalam_venv else 'tidak (disarankan memakai venv, lihat Bab 2.3)'}")
r = ram_gb()
print(f"RAM            : {r:.1f} GB" if r else "RAM            : tidak terdeteksi")

print("\nPaket Python:")
for kelompok, daftar in KELOMPOK.items():
    kurang = [m for m in daftar if not ada(m)]
    tanda = "lengkap" if not kurang else f"belum: {', '.join(NAMA_PIP.get(m, m) for m in kurang)}"
    print(f"  {kelompok:32s} {len(daftar) - len(kurang)}/{len(daftar)}  {tanda}")

print("\nGPU:")
if ada("torch"):
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  NVIDIA {p.name}, VRAM {p.total_memory / 1e9:.1f} GB (CUDA {torch.version.cuda})")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("  Apple Silicon (MPS) tersedia; memori GPU = RAM bersama")
    else:
        print("  Tidak ada GPU yang dipakai PyTorch -> semua berjalan di CPU (cukup untuk sebagian besar latihan)")
else:
    print("  (PyTorch belum terpasang, GPU belum bisa dicek)")
if shutil.which("nvidia-smi"):
    print("  nvidia-smi ditemukan (driver NVIDIA terpasang)")

print("\nProgram pendukung:")
for prog, guna in [("ollama", "menjalankan LLM lokal (Bab 16)"), ("tesseract", "OCR (Bab 39)"),
                   ("ffmpeg", "audio & video (Bab 34, 35, 39)"), ("git", "mengunduh kode/model")]:
    print(f"  {prog:10s} {'ditemukan' if shutil.which(prog) else 'BELUM ADA':10s} - {guna}")
if shutil.which("tesseract"):
    try:
        bahasa = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout
        print(f"  {'':10s} data bahasa Indonesia (ind): {'ada' if 'ind' in bahasa.split() else 'BELUM ADA'}")
    except Exception:
        pass
print("=" * 60)
print("Paket yang belum ada bisa dipasang dengan: pip install -r requirements/<nama-file>.txt")
