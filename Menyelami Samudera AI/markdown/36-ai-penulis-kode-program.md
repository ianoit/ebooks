# Bab 36 — AI Penulis Kode Program

> **Tingkat:** Pemula–Menengah · **Prasyarat:** Bab 18 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** tidak

Menulis kode adalah salah satu kemampuan AI yang paling cepat berkembang dan paling terasa manfaatnya. Bab ini menjelaskan cara AI belajar menulis kode, cara memakainya dengan benar, dan cara membuat sistem yang **menulis, menguji, dan memperbaiki kodenya sendiri**.

## 36.1 Mengapa LLM bisa menulis kode?

Kode program adalah **teks yang sangat terstruktur**. Dengan dilatih memakai miliaran baris kode dari repositori publik, dokumentasi, dan forum tanya-jawab, LLM mempelajari pola-pola seperti:

- sintaks berbagai bahasa (Python, JavaScript, SQL, Go, …);
- cara umum memakai pustaka populer (misalnya `pandas`, `requests`, `React`);
- hubungan antara **deskripsi** (komentar, docstring, pertanyaan) dan **implementasi**.

Kode juga punya keunggulan dibanding teks biasa: **kebenarannya bisa diuji secara otomatis** dengan menjalankannya. Inilah kunci pesatnya kemajuan AI di bidang pemrograman.

## 36.2 Teknik-teknik khusus dalam melatih model kode

### Fill-in-the-Middle (FIM)
Saat kamu mengetik di tengah file, editor tahu kode **sebelum** dan **sesudah** kursor. Model dilatih dengan format khusus agar bisa mengisi bagian tengah:

![Fill-in-the-Middle: model melengkapi bagian tengah berdasarkan kode sebelum dan sesudahnya](../gambar/21-fim.png)

Inilah teknologi di balik **autocomplete** di editor kode (misalnya fitur saran kode di VS Code).

### Reinforcement learning dengan test
Model diberi soal pemrograman, menulis solusi, lalu solusinya **dijalankan dengan unit test**. Jika lulus, model mendapat hadiah; jika gagal, tidak. Karena penilaiannya objektif dan otomatis, model bisa berlatih dengan jutaan soal (**RL dengan reward terverifikasi**, Bab 28).

### Konteks panjang dan pemahaman repositori
Model modern bisa membaca banyak file sekaligus untuk memahami struktur proyek, bukan hanya satu fungsi.

### Agen pemrograman (coding agents)
Model diberi **alat** (Bab 21): membaca file, menulis file, menjalankan perintah terminal, menjalankan test. Model bisa mengerjakan tugas yang terdiri dari banyak langkah, seperti "perbaiki bug ini dan tambahkan test-nya". Contoh: Claude Code, GitHub Copilot agent mode, Cursor, Aider, OpenHands, dan lainnya.

## 36.3 Cara memakai AI untuk menulis kode dengan efektif

### Prompt kode yang baik
```
Konteks: Saya membuat API toko online dengan FastAPI + SQLAlchemy 2.0, Python 3.11.

Tugas: buat endpoint POST /pesanan yang:
- menerima {produk_id: int, jumlah: int}
- menolak jika stok kurang (HTTP 409, pesan dalam bahasa Indonesia)
- mengurangi stok dan menyimpan pesanan dalam SATU transaksi database

Batasan:
- Ikuti gaya kode di file models.py berikut: <tempel isi file>
- Jangan menambah dependensi baru.
- Sertakan unit test dengan pytest untuk: sukses, stok kurang, produk tidak ada.
```

Prinsipnya sama dengan Bab 18, ditambah:

- **Sebutkan versi** bahasa dan pustaka yang dipakai (API sering berubah antar-versi).
- **Berikan kode yang sudah ada** agar gayanya konsisten.
- **Minta test** sekalian, atau tulis test-nya sendiri terlebih dahulu (*test-driven*).
- **Pecah tugas besar** menjadi langkah-langkah kecil.
- Untuk bug: berikan **pesan error lengkap**, kode yang relevan, dan apa saja yang sudah dicoba.

### Tugas-tugas yang sangat cocok untuk AI
- Membuat kerangka kode dasar (boilerplate), skrip otomasi kecil, regex, dan query (Bab 37).
- Menjelaskan kode yang tidak dikenal ("jelaskan fungsi ini baris per baris").
- Menulis unit test, dokumentasi, docstring.
- Merapikan struktur kode (refactoring) dan menerjemahkan kode ke bahasa pemrograman lain.
- Menganalisis pesan error.

## 36.4 Praktik 1: loop "tulis → uji → perbaiki" otomatis

Inilah pola utama di balik agen pemrograman. Kode lengkapnya ada di `kode/kode_otomatis.py`.

![Loop otomatis: LLM menulis kode, test dijalankan, error dikirim balik untuk diperbaiki](../gambar/21-loop-kode.png)

```python
def jalankan_test(kode):
    """Jalankan test di folder sementara, proses terpisah, dengan batas waktu."""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "solusi.py"), "w").write(kode)
        open(os.path.join(d, "test_solusi.py"), "w").write(TEST)
        try:
            r = subprocess.run([sys.executable, "-E", "-s", "test_solusi.py"], cwd=d,
                               capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False, "Timeout: kode berjalan lebih dari 10 detik."
        return r.returncode == 0, (r.stdout + r.stderr)[-1500:]

for percobaan in range(4):
    jawaban = minta_llm(pesan, percobaan)
    kode = ambil_kode(jawaban)
    lulus, keluaran = jalankan_test(kode)
    if lulus:
        break
    pesan += [{"role": "assistant", "content": jawaban},
              {"role": "user", "content": f"Test gagal:\n{keluaran}\nPerbaiki kodenya."}]
```

Coba jalankan tanpa LLM (mode demo, dengan jawaban pertama yang sengaja dibuat keliru):
```bash
python kode/kode_otomatis.py --demo
```
Hasil sebenarnya:
```
=== Percobaan 1 ===
def format_rupiah(angka: int) -> str:
    return "Rp" + f"{angka:,}".replace(",", ".")
--- hasil test ---
AssertionError: Rp-25.000

=== Percobaan 2 ===
def format_rupiah(angka: int) -> str:
    tanda = "-" if angka < 0 else ""
    return tanda + "Rp" + f"{abs(angka):,}".replace(",", ".")
--- hasil test ---
SEMUA TEST LULUS
```

Dengan LLM sungguhan (misalnya model kode lokal via Ollama):
```bash
ollama pull qwen2.5-coder:7b
python kode/kode_otomatis.py
```

> **Keamanan:** kode buatan AI adalah **kode yang belum dipercaya**. Contoh ini hanya memakai proses terpisah dan batas waktu, dan itu belum cukup untuk menahan kode berbahaya. Untuk sistem sungguhan, jalankan di **sandbox** terisolasi (container Docker tanpa akses jaringan dan tanpa akses file penting, atau layanan sandbox khusus).

## 36.5 Praktik 2: autocomplete FIM dengan model lokal

Model kode tertentu mendukung FIM dengan token khusus. Contoh untuk keluarga Qwen2.5-Coder lewat API Ollama (mode *raw*, tanpa chat template):

```python
import requests
prefix = "def luas_lingkaran(r):\n    "
suffix = "\n    return hasil\n"
prompt = f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>"
r = requests.post("http://localhost:11434/api/generate", json={
    "model": "qwen2.5-coder:7b", "prompt": prompt, "raw": True, "stream": False,
    "options": {"temperature": 0, "num_predict": 64}})
print(prefix + r.json()["response"] + suffix)
```

Token FIM **berbeda untuk setiap keluarga model**; lihat model card-nya. Ekstensi editor seperti Continue atau Twinny bisa memakai model lokal seperti ini untuk autocomplete gratis dan privat.

## 36.6 Mengukur kemampuan AI menulis kode: pass@k

**pass@k** adalah peluang setidaknya satu dari k jawaban yang dihasilkan lulus semua test. Rumus yang umum dipakai (dari makalah HumanEval) adalah sebagai berikut: hasilkan n jawaban, hitung c jawaban yang benar, lalu

```python
from math import comb
def pass_at_k(n, c, k):
    """n = jumlah sampel, c = jumlah yang lulus, k = jumlah percobaan yang diizinkan."""
    if n - c < k:
        return 1.0
    return 1 - comb(n - c, k) / comb(n, k)

print(pass_at_k(n=10, c=3, k=1))   # 0.3
print(pass_at_k(n=10, c=3, k=5))   # ≈ 0.917
```

Benchmark populer: HumanEval, MBPP (fungsi pendek), LiveCodeBench (soal kompetisi baru), **SWE-bench** (memperbaiki issue nyata di repositori GitHub). Untuk proyekmu sendiri, **kumpulan test milik proyekmu** adalah benchmark terbaik.

## 36.7 Risiko dan cara aman memakainya

| Risiko | Contoh | Pencegahan |
|---|---|---|
| Kode terlihat benar tapi salah | Salah menangani kasus tepi, off-by-one | **Test** + review manusia |
| Celah keamanan | SQL injection, password disimpan polos, `eval` input pengguna | Review keamanan, linter keamanan (bandit, semgrep) |
| Pustaka "halusinasi" | AI menyarankan paket yang tidak ada; penyerang bisa mendaftarkan nama itu (*slopsquatting*) | Cek paket di PyPI/npm sebelum `install` |
| API usang | Memakai fungsi versi lama | Sebutkan versi, cek dokumentasi resmi |
| Bocornya rahasia | Menempel API key/data pelanggan ke chatbot publik | Jangan pernah tempel rahasia; pakai model lokal untuk kode sensitif |
| Lisensi | Kode yang mirip kode berlisensi tertentu | Pahami kebijakan lisensi perusahaanmu |
| Agen terlalu berkuasa | Agen menghapus file, push ke produksi | Batasi izin, konfirmasi manusia, sandbox (Bab 21) |

**Prinsip utama:** kamu tetap **bertanggung jawab** atas setiap baris kode yang kamu pakai, siapa pun (atau apa pun) yang menulisnya. Pahami kodenya sebelum dipakai.

## 36.8 Belajar pemrograman di era AI

- Gunakan AI sebagai **guru privat**: minta penjelasan, dan minta petunjuk terlebih dahulu sebelum meminta jawaban lengkap.
- Tetap latih dasar-dasarnya: membaca kode, debugging, struktur data, desain sistem. Inilah yang membuatmu bisa **menilai** hasil AI.
- Biasakan **menulis test**, karena test adalah cara paling jelas untuk memberi tahu AI hasil seperti apa yang benar.

## 36.9 Studi kasus: menambah fitur dengan bantuan AI, langkah demi langkah

**Tugas:** menambahkan fitur "ekspor laporan penjualan ke Excel" pada aplikasi Flask yang sudah ada.

1. **Beri konteks, bukan hanya perintah.** Berikan struktur folder, model data (`models.py`), dan contoh route yang sudah ada. Jelaskan aturan proyek: "pakai pandas, ikuti gaya kode yang ada, jangan tambah dependensi lain selain openpyxl."
2. **Minta rencana dulu.** "Sebelum menulis kode, jelaskan file apa saja yang akan diubah dan alasannya." Koreksi rencananya jika keliru. Ini jauh lebih murah daripada mengoreksi kode.
3. **Minta tes lebih dulu atau bersamaan.** "Tulis tes pytest untuk route `/laporan/excel`: status 200, tipe file benar, jumlah baris sesuai data."
4. **Terapkan sedikit demi sedikit**, jalankan tes setiap kali.
5. **Tinjau seperti meninjau kode rekan:** apakah ada query yang lambat (memuat semua data ke memori)? Apakah hak akses diperiksa (hanya admin yang boleh mengekspor)? Apakah nama file aman?
6. **Minta AI meninjau kodenya sendiri** dengan peran berbeda: "Bertindaklah sebagai reviewer keamanan. Cari masalah pada kode ini."

## 36.10 Prompt yang efektif untuk debugging

Saat menemui error, berikan **empat hal** ini kepada AI:

```
1. Apa yang ingin saya lakukan: ...
2. Kode yang relevan (bukan seluruh proyek): ...
3. Pesan error LENGKAP (traceback utuh, jangan dipotong): ...
4. Yang sudah saya coba dan hasilnya: ...
Jelaskan PENYEBAB error ini terlebih dahulu, baru beri perbaikan seminimal mungkin.
```

Kalimat terakhir penting: tanpa itu, AI sering menulis ulang banyak kode sehingga muncul masalah baru. Jika perbaikan pertama gagal, jangan terus meminta "coba lagi". Tambahkan informasi baru (nilai variabel, versi pustaka, hasil `print`), karena tanpa informasi baru, AI cenderung menebak-nebak.

| Kebiasaan buruk | Kebiasaan baik |
|---|---|
| Menyalin kode AI tanpa membaca | Membaca setiap baris; bertanya jika tidak paham |
| "Perbaiki error ini" tanpa traceback | Memberikan traceback lengkap dan konteks |
| Meminta seluruh aplikasi sekaligus | Membangun bertahap dengan tes |
| Mempercayai nama pustaka/fungsi dari AI | Memeriksa di dokumentasi resmi (AI bisa mengarang nama paket) |

## Latihan Bab 36

1. Jalankan `kode_otomatis.py --demo`, lalu ganti `TUGAS` dan `TEST` dengan soal lain (misalnya validasi NIK 16 digit atau menghitung zakat) dan jalankan dengan LLM sungguhan.
2. Hitung pass@1 dan pass@5 jika dari 20 sampel ada 4 yang benar.
3. Minta AI menjelaskan sebuah file kode dari proyek open-source favoritmu, lalu periksa kebenaran penjelasannya dengan membaca kodenya sendiri.
4. Ambil satu error dari proyekmu. Tulis prompt debugging dengan format 36.10 dan bandingkan hasilnya dengan prompt "perbaiki error ini".

**Intinya Bab 36:** LLM bisa menulis kode karena kode adalah teks terstruktur yang bisa diuji. Kekuatan sebenarnya muncul saat digabungkan dengan test dan alat: tulis → uji → perbaiki. Selalu periksa, uji, dan jalankan kode buatan AI di lingkungan yang aman.
