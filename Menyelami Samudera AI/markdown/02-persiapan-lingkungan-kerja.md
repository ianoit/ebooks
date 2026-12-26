# Bab 2 — Menyiapkan Lingkungan Kerja

> **Tingkat:** Pemula · **Prasyarat:** Bab 1 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** ya

Sebelum mulai praktik, komputermu perlu disiapkan: Python, paket-paket pustaka, editor, dan beberapa program pendukung. Banyak orang berhenti belajar AI bukan karena materinya sulit, tetapi karena **gagal memasang perangkat lunak**: muncul error yang membingungkan, paket tidak ditemukan, atau GPU tidak terdeteksi.

Bab ini memandu langkah demi langkah untuk Windows, macOS, dan Linux, plus alternatif tanpa memasang apa pun (Google Colab). Di akhir bab ada daftar error instalasi yang paling sering muncul beserta solusinya. Simpan bab ini sebagai rujukan; kamu akan sering kembali ke sini.

## 2.1 Apa saja yang dibutuhkan?

| Kebutuhan | Wajib? | Keterangan |
|---|---|---|
| Komputer dengan RAM 8 GB | Wajib (atau Colab) | Cukup untuk hampir semua latihan. RAM 16 GB lebih nyaman untuk LLM lokal (Bab 15, 25) |
| Python 3.10 atau lebih baru | Wajib | Bahasa pemrograman yang dipakai di seluruh buku |
| Editor kode | Sangat disarankan | Visual Studio Code (gratis) atau editor lain yang kamu suka |
| Ruang disk kosong 10–30 GB | Disarankan | PyTorch ±1–3 GB; setiap model LLM 1–10 GB |
| Koneksi internet | Saat memasang | Untuk mengunduh paket dan model; setelah itu banyak praktik bisa berjalan tanpa internet |
| GPU NVIDIA | Tidak wajib | Mempercepat training dan model besar (Bab 15). Bisa diganti GPU gratis di Google Colab |

**Jalan pintas:** jika ingin langsung mencoba tanpa memasang apa pun, lompat ke 2.7 (Google Colab). Kamu bisa menyiapkan komputer sendiri nanti.

## 2.2 Memasang Python

**Windows**

1. Buka situs resmi Python (python.org), bagian *Downloads*, unduh versi terbaru Python 3.
2. Jalankan installer. **Penting: centang "Add python.exe to PATH"** di halaman pertama sebelum menekan *Install Now*. Jika terlewat, perintah `python` tidak akan dikenali di terminal.
3. Buka *Command Prompt* atau *PowerShell*, ketik:
   ```
   python --version
   ```
   Jika muncul `Python 3.x.y`, berhasil.

**macOS**

- Unduh installer dari python.org, atau jika memakai Homebrew: `brew install python`.
- Di macOS, perintahnya biasanya `python3` (bukan `python`): `python3 --version`.

**Linux (Ubuntu/Debian)**
```
sudo apt update
sudo apt install python3 python3-venv python3-pip
python3 --version
```

> Di sepanjang buku, perintah ditulis `python`. Jika di komputermu yang berjalan adalah `python3`, pakai `python3` (dan `pip3` untuk `pip`). Setelah virtual environment aktif (2.3), biasanya `python` sudah bisa dipakai langsung.

## 2.3 Virtual environment: satu proyek, satu kotak perkakas

**Analogi:** bayangkan kamu punya beberapa proyek renovasi rumah. Jika semua perkakas dari semua proyek dicampur di satu kotak, lama-lama kacau: obeng proyek A tertukar dengan proyek B. Lebih rapi jika setiap proyek punya **kotak perkakasnya sendiri**.

**Virtual environment** (venv) adalah "kotak perkakas" Python untuk satu proyek. Paket yang dipasang di dalamnya tidak bercampur dengan proyek lain atau dengan Python sistem. Manfaatnya:

- Proyek A bisa memakai versi pustaka berbeda dengan proyek B tanpa bentrok.
- Jika lingkungannya rusak, cukup hapus foldernya dan buat ulang.
- Tidak perlu hak administrator untuk memasang paket.

Membuat dan mengaktifkan venv (jalankan di folder `Belajar-AI`):

| Langkah | Windows | macOS / Linux |
|---|---|---|
| Buat | `python -m venv .venv` | `python3 -m venv .venv` |
| Aktifkan | `.venv\Scripts\activate` | `source .venv/bin/activate` |
| Tanda aktif | Muncul `(.venv)` di awal baris terminal | Sama |
| Keluar | `deactivate` | `deactivate` |

Setiap kali membuka terminal baru untuk berlatih, **aktifkan lagi** venv-nya. Lupa mengaktifkan venv adalah penyebab paling umum error "paket tidak ditemukan" (2.12).

> Di Windows PowerShell, jika muncul error tentang *execution policy* saat mengaktifkan, jalankan sekali: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, lalu coba lagi.

Alternatif yang juga populer: **conda** (cocok jika banyak memakai paket ilmiah) dan **uv** (pengelola paket yang sangat cepat). Prinsipnya sama: satu lingkungan untuk satu proyek.

## 2.4 Memasang paket: cukup satu perintah per kelompok

Buku ini memakai puluhan pustaka. Agar tidak perlu memasang satu per satu, folder `kode/requirements/` berisi empat daftar paket:

| File | Isi | Untuk bab |
|---|---|---|
| `1-dasar.txt` | numpy, pandas, matplotlib, scikit-learn, PyTorch, Jupyter | 3–14 |
| `2-llm.txt` | ollama, openai, mcp, transformers, sentence-transformers, chromadb, gradio, dll. | 15–26, 47 |
| `3-berkas-dan-media.txt` | pypdf, python-docx, openpyxl, python-pptx, pytesseract, faster-whisper, dll. | 34, 39 |
| `4-lanjutan-gpu.txt` | peft, trl, bitsandbytes, diffusers, gymnasium, stable-baselines3, shap, onnxruntime, dll. | 27–31, 33, 41, 43, 46 |

Dengan venv aktif:
```
python -m pip install --upgrade pip
pip install -r kode/requirements/1-dasar.txt
```
Pasang kelompok berikutnya saat kamu sampai di bab-babnya. Tidak perlu memasang semuanya di awal.

**Tentang PyTorch.** PyTorch tersedia dalam versi CPU dan versi GPU (CUDA). Versi GPU berukuran beberapa GB.

- **Tanpa GPU NVIDIA** (laptop biasa, Mac): versi CPU lebih kecil dan cukup:
  ```
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```
  (Di Mac, perintah `pip install torch` biasa sudah mendukung GPU Apple lewat MPS.)
- **Dengan GPU NVIDIA:** buka halaman *Get Started* di situs resmi PyTorch, pilih sistem operasi, `pip`, dan versi CUDA, lalu salin perintah yang ditampilkan.

**Kebiasaan baik:** setelah proyekmu berjalan, catat versi paket yang terpasang:
```
pip freeze > requirements-proyekku.txt
```
Berbulan-bulan kemudian, lingkungan yang sama bisa dibuat ulang dengan `pip install -r requirements-proyekku.txt`.

## 2.5 Memeriksa kesiapan: `cek_lingkungan.py`

Program `kode/cek_lingkungan.py` memeriksa semuanya sekaligus tanpa mengubah apa pun:

```
python kode/cek_lingkungan.py
```

Contoh hasil (komputer penulis, Linux, tanpa GPU):

```
============================================================
Sistem operasi : Linux 6.18.44-fc-v3140 (x86_64)
Python         : 3.13.18  -> OK
Lokasi Python  : /usr/local/bin/python3
Virtual env    : tidak (disarankan memakai venv, lihat Bab 2.3)
RAM            : 7.8 GB

Paket Python:
  1-dasar (Bab 3-14)               6/7  belum: jupyter
  2-llm (Bab 15-26, 47)            4/10  belum: ollama, openai, transformers, datasets, sentence-transformers, chromadb
  3-berkas & media (Bab 34, 39)    7/8  belum: faster-whisper
  4-lanjutan/GPU (Bab 27-31, 33, 41, 43, 46) 5/10  belum: peft, trl, bitsandbytes, diffusers, shap

GPU:
  Tidak ada GPU yang dipakai PyTorch -> semua berjalan di CPU (cukup untuk sebagian besar latihan)

Program pendukung:
  ollama     BELUM ADA  - menjalankan LLM lokal (Bab 16)
  tesseract  ditemukan  - OCR (Bab 39)
  ffmpeg     ditemukan  - audio & video (Bab 34, 35, 39)
  git        ditemukan  - mengunduh kode/model
             data bahasa Indonesia (ind): ada
============================================================
```

Cara membaca:

- **Lokasi Python** menunjukkan Python mana yang sedang dipakai. Jika venv aktif, lokasinya ada di dalam folder `.venv`. Jika tidak, kemungkinan kamu lupa mengaktifkan venv.
- **Paket Python** menunjukkan kelompok mana yang sudah lengkap. Pasang yang kurang dengan file requirements yang sesuai.
- **GPU** menunjukkan apakah PyTorch bisa memakai GPU.

Cara program memeriksa paket tanpa benar-benar memuatnya:

```python
import importlib.util

def ada(modul):
    return importlib.util.find_spec(modul) is not None
```

`find_spec` hanya mencari lokasi paket. Ini jauh lebih cepat daripada `import`, yang bisa memakan beberapa detik untuk paket besar seperti PyTorch.

## 2.6 Editor, terminal, dan Jupyter

**Visual Studio Code (VS Code)** adalah editor gratis yang paling banyak dipakai:

1. Pasang VS Code, lalu pasang ekstensi **Python** (dari Microsoft).
2. Buka folder `Belajar-AI` lewat *File → Open Folder*.
3. Tekan `Ctrl+Shift+P` (macOS: `Cmd+Shift+P`), ketik *Python: Select Interpreter*, lalu pilih Python yang ada di `.venv`. VS Code akan otomatis memakai venv itu.
4. Buka terminal bawaan dengan *Terminal → New Terminal*.

**Menjalankan program buku.** Dari folder `Belajar-AI`:
```
python kode/deret_waktu_penjualan.py
```
Beberapa program menyimpan hasil (gambar, file) di folder tempat kamu menjalankannya atau di folder `contoh-hasil/`; program akan menyebutkan lokasinya.

**Jupyter Notebook** (Bab 4) cocok untuk bereksperimen sel demi sel:
```
jupyter notebook
```
Atau buka file `.ipynb` langsung di VS Code.

## 2.7 Google Colab: mulai tanpa memasang apa pun

Google Colab adalah layanan Jupyter Notebook gratis di browser, lengkap dengan GPU gratis (dengan batas waktu pemakaian).

1. Buka Google Colab dan masuk dengan akun Google.
2. Buat notebook baru.
3. Untuk memakai GPU: menu *Runtime → Change runtime type*, pilih GPU (misalnya T4), lalu *Save*.
4. Pasang paket yang belum ada dengan tanda seru di depan perintah:
   ```
   !pip install sentence-transformers chromadb
   ```
5. Unggah file dari folder `kode/` lewat ikon folder di sisi kiri, atau sambungkan Google Drive:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```
6. Jalankan program: `!python deret_waktu_penjualan.py`.

Hal yang perlu diingat:

- Sesi Colab **dihapus** setelah tidak dipakai beberapa saat atau setelah batas waktu tertentu. Simpan hasil penting ke Google Drive.
- Paket yang dipasang hilang saat sesi berakhir, jadi sel `!pip install` perlu dijalankan ulang.
- Ollama dan aplikasi yang butuh tampilan di komputer sendiri lebih cocok dijalankan secara lokal.

## 2.8 GPU di komputer sendiri

| Jenis | Yang perlu dilakukan | Cara mengecek |
|---|---|---|
| **NVIDIA** (Windows/Linux) | Pasang driver NVIDIA terbaru, lalu PyTorch versi CUDA dari situs PyTorch | `nvidia-smi` di terminal; di Python: `torch.cuda.is_available()` → `True` |
| **Apple Silicon** (M1/M2/M3/…) | Cukup `pip install torch` | `torch.backends.mps.is_available()` → `True`; di kode pakai `"mps"` |
| **AMD** | Dukungan PyTorch lewat ROCm, terutama di Linux dan untuk GPU tertentu | Lihat daftar GPU yang didukung di dokumentasi ROCm |
| **Tanpa GPU** | Tidak perlu apa-apa | Semua latihan Bab 4–14 dan banyak latihan lain tetap berjalan di CPU |

Satu hal yang sering membingungkan: **driver NVIDIA sudah terpasang (`nvidia-smi` jalan), tetapi `torch.cuda.is_available()` tetap `False`**. Hampir selalu penyebabnya adalah PyTorch yang terpasang adalah versi CPU. Hapus (`pip uninstall torch`), lalu pasang ulang dengan perintah versi CUDA dari situs PyTorch.

## 2.9 Ollama: LLM di komputer sendiri

Ollama dibahas lengkap di Bab 16. Cara memasangnya:

- **Windows dan macOS:** unduh installer dari situs resmi Ollama (ollama.com), lalu jalankan.
- **Linux:**
  ```
  curl -fsSL https://ollama.com/install.sh | sh
  ```

Uji:
```
ollama --version
ollama pull qwen2.5:3b        # unduh model kecil (±2 GB)
ollama run qwen2.5:3b         # ketik pertanyaan, keluar dengan /bye
```

Ollama berjalan sebagai layanan di latar belakang. Program Python di buku ini menghubunginya lewat paket `ollama` (dari `2-llm.txt`).

## 2.10 Program pendukung: Tesseract, ffmpeg, git

| Program | Untuk apa | Windows | macOS (Homebrew) | Linux (Ubuntu/Debian) |
|---|---|---|---|---|
| **Tesseract** + data bahasa Indonesia | Membaca tulisan di gambar/PDF pindaian (Bab 39) | `winget install UB-Mannheim.TesseractOCR` (pilih bahasa Indonesia saat instalasi) | `brew install tesseract tesseract-lang` | `sudo apt install tesseract-ocr tesseract-ocr-ind` |
| **ffmpeg** | Mengolah audio dan video (Bab 34, 35, 39) | `winget install Gyan.FFmpeg` | `brew install ffmpeg` | `sudo apt install ffmpeg` |
| **git** | Mengunduh kode dan model dari GitHub/Hugging Face | `winget install Git.Git` | `brew install git` | `sudo apt install git` |

Setelah memasang di Windows, **tutup lalu buka lagi** terminal agar programnya dikenali. Jalankan `cek_lingkungan.py` untuk memastikan.

## 2.11 Struktur folder buku

```
Belajar-AI/
├── Menyelami-Samudera-AI.pdf / .epub   ← buku
├── markdown/        ← isi buku per bab (bisa dibuka di editor)
├── kode/            ← semua program contoh
│   ├── requirements/       ← daftar paket per kelompok (2.4)
│   ├── cek_lingkungan.py   ← pemeriksa kesiapan (2.5)
│   ├── data/               ← data pendukung program
│   └── proyek_akhir/       ← proyek akhir (Bab 47)
├── gambar/          ← gambar dan diagram di buku
├── contoh-hasil/    ← contoh keluaran program
└── build/           ← skrip untuk membangun ulang PDF/EPUB
```

`README.md` di folder utama berisi daftar semua program beserta paket yang dibutuhkan dan statusnya (sudah diuji atau belum).

## 2.12 Mengatasi masalah instalasi

| Pesan / gejala | Penyebab umum | Solusi |
|---|---|---|
| `'python' is not recognized` / `command not found` | Python belum masuk PATH, atau namanya `python3` | Windows: instal ulang dan centang *Add to PATH*. macOS/Linux: pakai `python3` |
| `ModuleNotFoundError: No module named 'xxx'` | Paket belum dipasang, atau dipasang di Python lain | Aktifkan venv, lalu `pip install xxx`. Cek lokasi Python dengan `cek_lingkungan.py` |
| Paket sudah dipasang tetapi tetap "tidak ditemukan" di VS Code/Jupyter | Editor memakai interpreter yang berbeda | Pilih interpreter `.venv` di VS Code (2.6); untuk Jupyter, jalankan `jupyter` dari dalam venv |
| `pip: command not found` | pip tidak terpasang/tidak di PATH | Pakai `python -m pip install ...` |
| `Permission denied` / `Access is denied` saat pip install | Memasang ke Python sistem tanpa hak akses | Pakai venv (2.3); jangan pakai `sudo pip` |
| `error: externally-managed-environment` (Linux/macOS baru) | Sistem melarang pip memasang ke Python sistem | Pakai venv (2.3) |
| `Microsoft Visual C++ 14.0 or greater is required` (Windows) | Paket perlu dikompilasi | Pasang "Microsoft C++ Build Tools", atau pakai versi Python yang sudah punya paket siap pakai (wheel) |
| `torch.cuda.is_available()` = `False` padahal ada GPU NVIDIA | Terpasang PyTorch versi CPU, atau driver terlalu lama | Pasang ulang PyTorch versi CUDA (2.8); perbarui driver |
| `CUDA out of memory` | Model/batch terlalu besar untuk VRAM | Kecilkan batch, pakai model lebih kecil atau kuantisasi (Bab 15, 27) |
| Unduhan sangat lambat / `SSL` / `connection` error | Jaringan, proxy kantor, atau firewall | Coba jaringan lain; atur proxy untuk pip (`pip install --proxy ...`) |
| Disk penuh setelah mengunduh model | Model tersimpan di cache | Hapus model yang tidak dipakai (`ollama rm`, folder cache Hugging Face, Bab 17.12) |
| `ImportError` setelah memperbarui paket | Versi antarpaket tidak cocok | Buat venv baru dan pasang ulang dari file requirements |
| `cannot import name 'trainers' from 'tokenizers'` | Terpasang versi `tokenizers` yang tidak cocok | `pip install "tokenizers<1"` (Bab 26) |

**Tiga kebiasaan yang mencegah sebagian besar masalah:**

1. Selalu bekerja di dalam venv.
2. Baca baris **terakhir** pesan error terlebih dahulu; biasanya di situlah penyebab utamanya.
3. Saat bertanya kepada orang lain atau kepada AI (Bab 36), sertakan pesan error lengkap, sistem operasi, versi Python, dan perintah yang kamu jalankan.

## Latihan Bab 2

1. Pasang Python, buat venv di folder `Belajar-AI`, aktifkan, lalu pasang `kode/requirements/1-dasar.txt`.
2. Jalankan `python kode/cek_lingkungan.py`. Kelompok paket mana yang sudah lengkap?
3. Nonaktifkan venv (`deactivate`), lalu jalankan `cek_lingkungan.py` lagi. Apa yang berubah pada baris "Lokasi Python" dan "Paket Python"? Mengapa?
4. Buka Google Colab, aktifkan GPU, lalu jalankan `import torch; print(torch.cuda.is_available())`.
5. Jika punya waktu dan ruang disk: pasang Ollama, unduh `qwen2.5:3b`, dan ajukan satu pertanyaan dalam bahasa Indonesia.

**Intinya Bab 2:** Siapkan Python 3.10+, bekerja selalu di dalam virtual environment, pasang paket per kelompok dari folder `kode/requirements/`, dan periksa kesiapan dengan `cek_lingkungan.py`. GPU dan Ollama tidak wajib di awal; Google Colab bisa menjadi jalan pintas. Jika muncul error instalasi, cek dulu tabel 2.12.
