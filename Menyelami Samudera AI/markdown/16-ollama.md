# Bab 16 — Ollama: Menjalankan LLM di Komputer Sendiri

> **Tingkat:** Pemula · **Prasyarat:** Bab 2, 13 · **Perkiraan waktu belajar:** ±3,5 jam · **Jalur Pemula:** ya

Sampai di sini kamu sudah memahami cara kerja LLM, sudah membangun Mini-GPT sendiri, dan tahu perangkat seperti apa yang dibutuhkan untuk menjalankannya (Bab 15). Kini saatnya **memakai** LLM sungguhan. Bab ini membuka bagian "Memakai LLM dengan Cerdas" dan membahas cara paling praktis untuk **memakai LLM terbuka di komputer sendiri**: **Ollama**. Hampir semua praktik di bab-bab berikutnya (prompt engineering, RAG, agen, MCP) bisa dijalankan dengan Ollama, gratis dan tanpa mengirim data ke internet.

> **Catatan pengujian:** lingkungan tempat buku ini disusun tidak bisa mengunduh Ollama maupun modelnya, jadi kode di bab ini **belum dijalankan langsung**. Kode ditulis mengikuti dokumentasi resmi Ollama. Jika ada perintah atau parameter yang berbeda di versimu, periksa dokumentasi di situs dan repositori GitHub Ollama.

## 16.1 Apa itu Ollama?

**Ollama** adalah aplikasi yang membuat menjalankan LLM di komputer sendiri **semudah memasang aplikasi biasa**. Di balik layar, Ollama memakai mesin inferensi **llama.cpp** (lihat juga Bab 29) yang sangat efisien, lalu membungkusnya dengan:

- **perintah sederhana** untuk mengunduh dan menjalankan model (`ollama run`),
- **katalog model** siap pakai yang sudah dikuantisasi, yaitu dikecilkan agar muat di memori (caranya dibahas di Bab 29.4),
- **server API** lokal yang bisa dipanggil dari program apa pun,
- **pengaturan otomatis** GPU/CPU dan memori.

**Analogi:** model GGUF itu seperti file lagu MP3, sedangkan llama.cpp seperti mesin pemutarnya. Ollama adalah **aplikasi pemutar musik lengkap**: ada katalog lagu, tombol putar, daftar putar, dan bisa dikendalikan dari aplikasi lain.

### Mengapa menjalankan LLM sendiri?

| Alasan | Penjelasan |
|---|---|
| **Privasi** | Data (dokumen kantor, data pelanggan) tidak pernah keluar dari komputermu |
| **Gratis** | Tidak ada biaya per token; hanya listrik dan perangkat keras |
| **Offline** | Tetap jalan tanpa internet setelah model diunduh |
| **Kontrol penuh** | Pilih model, versi, dan pengaturan sendiri; bisa memakai model hasil fine-tuning-mu |
| **Belajar** | Cara terbaik memahami perilaku LLM adalah bereksperimen langsung |

**Kekurangannya:** model yang bisa berjalan di laptop umumnya lebih kecil dan kurang pintar dibanding model besar lewat API, dan kecepatannya bergantung pada perangkat kerasmu.

![Cara kerja Ollama: aplikasi dan terminal berbicara dengan server Ollama, yang memuat model GGUF ke GPU atau CPU](../gambar/16-ollama-arsitektur.png)

## 16.2 Memasang Ollama

| Sistem | Cara memasang |
|---|---|
| **Windows** | Unduh installer dari situs resmi Ollama, jalankan seperti aplikasi biasa |
| **macOS** | Unduh aplikasi dari situs resmi, atau `brew install ollama` |
| **Linux** | Jalankan skrip pemasangan resmi dari situs Ollama: `curl -fsSL https://ollama.com/install.sh \| sh` |
| **Docker** | `docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama` |

Setelah terpasang, cek dengan:

```bash
ollama --version
```

Di Windows dan macOS, Ollama berjalan otomatis di latar belakang (ikon di taskbar/menu bar). Di Linux, biasanya berjalan sebagai layanan sistem. Jika belum berjalan, nyalakan manual dengan `ollama serve`.

## 16.3 Perintah-perintah dasar

```bash
ollama pull qwen2.5:7b          # unduh model (sekali saja)
ollama run qwen2.5:7b           # chat di terminal (otomatis pull jika belum ada)
ollama run qwen2.5:7b "Jelaskan fotosintesis dalam 2 kalimat."   # sekali tanya, langsung keluar
ollama list                     # daftar model yang sudah diunduh
ollama ps                       # model yang sedang dimuat di memori, dan di GPU atau CPU
ollama show qwen2.5:7b          # info model: ukuran, panjang konteks, kuantisasi, lisensi
ollama stop qwen2.5:7b          # keluarkan model dari memori
ollama rm qwen2.5:7b            # hapus model dari disk
ollama cp qwen2.5:7b kopi-cs    # salin model dengan nama lain
```

Di dalam mode chat (`ollama run`), ada beberapa perintah khusus:

| Perintah | Fungsi |
|---|---|
| `/?` | Bantuan |
| `/set system "Kamu guru SD yang sabar."` | Mengganti system prompt |
| `/set parameter temperature 0.2` | Mengubah parameter |
| `/show info` | Info model |
| `/clear` | Menghapus riwayat percakapan |
| `/bye` | Keluar |
| `"""` | Mulai/akhiri teks banyak baris |

## 16.4 Memilih model dan memahami nama model

Nama model di Ollama berformat `nama:tag`. Tag biasanya menunjukkan **ukuran** dan kadang **jenis kuantisasi**:

```
qwen2.5:7b                      → model 7 miliar parameter, kuantisasi default (biasanya 4-bit)
qwen2.5:7b-instruct-q8_0        → versi instruct dengan kuantisasi 8-bit (lebih bagus, lebih besar)
llama3.2:3b                     → model 3 miliar parameter
nomic-embed-text                → model embedding (Bab 19), bukan untuk chat
```

Jika tag tidak ditulis, Ollama memakai `:latest`.

### Berapa memori yang dibutuhkan?

Ingat rumus dari Bab 15.7 dan Bab 13.6. Untuk model 4-bit (Q4), kira-kira:

| Ukuran model | Perkiraan memori | Cocok untuk |
|---|---|---|
| 0,5B – 1,5B | 1–2 GB | Laptop lama, eksperimen, tugas sangat sederhana |
| 3B – 4B | 3–4 GB | Laptop biasa (RAM 8 GB) |
| 7B – 9B | 5–7 GB | Laptop/PC RAM 16 GB, atau GPU 8 GB |
| 12B – 14B | 9–11 GB | GPU 12–16 GB, atau Mac dengan memori 16–24 GB |
| 27B – 32B | 18–22 GB | GPU 24 GB, atau Mac 32 GB+ |
| 70B | 40–45 GB | Workstation atau beberapa GPU |

Tambahkan ruang untuk **konteks** (KV cache): makin panjang konteks, makin besar memorinya.

**Tips memilih:**

- Mulai dari model kecil (3B–8B) untuk mencoba alur kerja, lalu naikkan jika kualitas kurang.
- Untuk bahasa Indonesia, coba beberapa keluarga model (misalnya Qwen, Gemma, Llama) dengan pertanyaan-pertanyaanmu sendiri. Kemampuan berbahasa Indonesia antar model cukup berbeda.
- Pakai model khusus untuk tugas khusus: model **coder** untuk kode (Bab 36), model **vision** untuk gambar (Bab 38), model **embedding** untuk RAG (Bab 19).
- Model "reasoning" (yang berpikir dulu) lebih bagus untuk soal rumit, tetapi lebih lambat.

### GPU atau CPU?

Jalankan `ollama ps` saat model dimuat:

```
NAME          SIZE     PROCESSOR          UNTIL
qwen2.5:7b    6.0 GB   100% GPU           4 minutes from now
```

- `100% GPU` → semua lapisan model ada di GPU (paling cepat).
- `48%/52% CPU/GPU` → model tidak muat seluruhnya di GPU, sebagian dikerjakan CPU (jauh lebih lambat).
- `100% CPU` → tidak ada GPU yang terdeteksi atau memorinya tidak cukup.

Jika sebagian besar di CPU dan terasa lambat, pilih model yang lebih kecil atau kuantisasi yang lebih rendah. Mac dengan Apple Silicon memakai memori bersama (*unified memory*), sehingga model besar sering tetap berjalan cukup cepat.

## 16.5 Modelfile: meracik model sendiri

**Modelfile** adalah "resep" untuk membuat model kustom di Ollama: model dasar apa, system prompt apa, dan pengaturannya seperti apa. Mirip konsep Dockerfile.

```
# Modelfile
FROM qwen2.5:7b

# Pengaturan
PARAMETER temperature 0.3
PARAMETER num_ctx 8192
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1

# Kepribadian & aturan
SYSTEM """
Kamu adalah Sari, asisten virtual Toko Kopi Nusantara.
Jawab dalam bahasa Indonesia yang ramah dan singkat (maksimal 4 kalimat).
Jika tidak tahu jawabannya, katakan akan diteruskan ke petugas.
"""

# Contoh percakapan (few-shot) yang ikut tersimpan di model
MESSAGE user Jam berapa toko buka?
MESSAGE assistant Halo Kak! Kami buka setiap hari pukul 08.00–22.00 WIB. Ada yang bisa dibantu lagi?
```

Buat dan jalankan:

```bash
ollama create sari-kopi -f Modelfile
ollama run sari-kopi
```

Model `sari-kopi` kini muncul di `ollama list` dan bisa dipanggil lewat API seperti model lain. Perhatikan: **ini tidak melatih ulang model**. Ollama hanya menyimpan model dasar + pengaturan + system prompt sebagai satu paket.

### Instruksi-instruksi Modelfile

| Instruksi | Fungsi |
|---|---|
| `FROM` | Model dasar: nama model Ollama, file `.gguf`, atau folder model safetensors |
| `PARAMETER` | Pengaturan generasi (lihat tabel berikut) |
| `SYSTEM` | System prompt default |
| `TEMPLATE` | Chat template (Bab 13.5); biasanya tidak perlu diubah jika model sudah punya |
| `ADAPTER` | File LoRA (Bab 28) yang dipasang di atas model dasar |
| `MESSAGE` | Contoh percakapan bawaan |
| `LICENSE` | Teks lisensi |

### Parameter-parameter penting

| Parameter | Arti | Saran |
|---|---|---|
| `temperature` | Keacakan (Bab 13.2) | 0–0,3 untuk fakta/kode/ekstraksi; 0,7–1 untuk kreatif |
| `num_ctx` | **Panjang konteks** dalam token | Naikkan untuk RAG/dokumen panjang (misalnya 8192–32768), sesuaikan dengan memori |
| `num_predict` | Batas panjang jawaban | Misalnya 512; −1 berarti tanpa batas |
| `top_p`, `top_k` | Membatasi pilihan token | Bawaan biasanya sudah baik |
| `repeat_penalty` | Hukuman untuk pengulangan | 1,05–1,2 jika model sering mengulang |
| `stop` | Teks yang menghentikan generasi | Misalnya `PARAMETER stop "Pengguna:"` |
| `seed` | Angka acak tetap | Agar hasil bisa diulang saat eksperimen |

> **Jebakan yang sangat umum:** panjang konteks bawaan Ollama relatif kecil (beberapa ribu token; nilainya berbeda antar versi). Jika kamu memasukkan dokumen panjang untuk RAG, bagian awal prompt (termasuk instruksi penting!) bisa **terpotong diam-diam**, sehingga jawaban model terasa aneh. Atur `num_ctx` sesuai kebutuhan, baik di Modelfile maupun lewat `options` di API. Versi baru Ollama juga menyediakan pengaturan panjang konteks global (lihat 16.10).

### Memakai model dari Hugging Face atau hasil fine-tuning sendiri

**Langsung dari Hugging Face** (untuk repositori yang menyediakan file GGUF):

```bash
ollama run hf.co/NAMA_PENGGUNA/NAMA_REPO-GGUF:Q4_K_M
```

**Dari file GGUF milikmu** (misalnya model hasil fine-tuning milikmu sendiri; cara membuatnya dibahas di Bab 28, dan cara mengubahnya ke GGUF di Bab 29.4):

```
# Modelfile
FROM ./model-cs-kopi-Q4_K_M.gguf
PARAMETER temperature 0.3
SYSTEM "Kamu adalah Sari, asisten Toko Kopi Nusantara."
```

**Dari model dasar + adapter LoRA:**

```
FROM qwen2.5:7b
ADAPTER ./adapter-cs-kopi
```

Adapter harus berasal dari model dasar yang **sama persis**. Jika berbeda, hasilnya akan kacau.

## 16.6 REST API: Ollama sebagai server

Saat berjalan, Ollama membuka server di `http://localhost:11434`. Program apa pun, dalam bahasa apa pun, bisa memakainya.

### Chat

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "qwen2.5:7b",
  "messages": [
    {"role": "system", "content": "Jawab singkat dalam bahasa Indonesia."},
    {"role": "user", "content": "Apa beda RAM dan ROM?"}
  ],
  "stream": false,
  "options": {"temperature": 0.2, "num_ctx": 8192},
  "keep_alive": "10m"
}'
```

- `stream: false` → jawaban dikirim sekaligus. Jika `true` (bawaan), jawaban dikirim sepotong-sepotong (setiap baris satu objek JSON).
- `options` → parameter yang sama seperti di Modelfile, berlaku untuk permintaan ini saja.
- `keep_alive` → berapa lama model tetap di memori setelah dipakai (`"0"` = langsung keluarkan, `"-1"` = selamanya). Memuat model ke memori butuh beberapa detik, jadi untuk aplikasi interaktif biarkan model tetap dimuat.

### Endpoint penting lainnya

| Endpoint | Fungsi |
|---|---|
| `POST /api/chat` | Chat dengan riwayat pesan |
| `POST /api/generate` | Melanjutkan satu prompt (tanpa format percakapan) |
| `POST /api/embed` | Membuat embedding (Bab 19) |
| `GET /api/tags` | Daftar model yang tersedia |
| `GET /api/ps` | Model yang sedang dimuat |
| `POST /api/pull`, `DELETE /api/delete` | Mengunduh dan menghapus model |
| `/v1/chat/completions`, `/v1/embeddings` | **Kompatibel dengan format OpenAI** |

Endpoint `/v1/...` membuat semua kode yang ditulis untuk API bergaya OpenAI (Bab 18, 20, 21) bisa langsung memakai Ollama hanya dengan mengganti `base_url`.

## 16.7 Pustaka Python `ollama`

```bash
pip install ollama
```

### Chat biasa dan streaming

```python
from ollama import chat

# Sekali jawab
jawaban = chat(model="qwen2.5:7b", messages=[
    {"role": "user", "content": "Sebutkan 3 manfaat minum air putih."},
])
print(jawaban.message.content)

# Streaming: teks muncul sedikit demi sedikit
for potongan in chat(model="qwen2.5:7b", stream=True, messages=[
    {"role": "user", "content": "Ceritakan dongeng pendek tentang kancil."},
]):
    print(potongan.message.content, end="", flush=True)
```

### Chatbot terminal dengan ingatan percakapan

LLM tidak punya ingatan bawaan (Bab 13.3). "Ingatan" dibuat dengan menyimpan riwayat pesan dan mengirimkannya ulang setiap kali:

```python
from ollama import chat

MODEL = "qwen2.5:7b"
riwayat = [{"role": "system", "content": "Kamu teman belajar yang sabar. Jawab dalam bahasa Indonesia."}]

while True:
    pertanyaan = input("\nKamu: ").strip()
    if pertanyaan.lower() in ("keluar", "exit", ""):
        break
    riwayat.append({"role": "user", "content": pertanyaan})
    print("AI  : ", end="")
    jawaban = ""
    for potongan in chat(model=MODEL, messages=riwayat, stream=True, options={"num_ctx": 8192}):
        teks = potongan.message.content
        print(teks, end="", flush=True)
        jawaban += teks
    riwayat.append({"role": "assistant", "content": jawaban})
    riwayat = riwayat[:1] + riwayat[-20:]      # simpan system prompt + 20 pesan terakhir saja
```

Baris terakhir penting: tanpa pembatasan, riwayat terus bertambah sampai melebihi `num_ctx`.

### Output terstruktur (JSON sesuai skema)

Ollama bisa memaksa model menghasilkan JSON yang **sesuai skema**. Sangat berguna untuk ekstraksi data (Bab 18.4):

```python
from ollama import chat
from pydantic import BaseModel

class Pesanan(BaseModel):
    nama: str | None
    produk: str
    jumlah: int
    mendesak: bool

pesan = "Halo kak, saya Rina mau pesan 3 bungkus keripik balado, kirim hari ini ya buat acara!"
jawaban = chat(
    model="qwen2.5:7b",
    messages=[{"role": "user", "content": f"Ekstrak data pesanan dari pesan berikut:\n{pesan}"}],
    format=Pesanan.model_json_schema(),          # skema JSON dari Pydantic
    options={"temperature": 0},
)
data = Pesanan.model_validate_json(jawaban.message.content)   # tetap divalidasi
print(data)        # nama='Rina' produk='keripik balado' jumlah=3 mendesak=True (contoh hasil yang diharapkan)
```

### Tool calling (memanggil fungsi)

Model yang mendukung tool calling bisa meminta fungsi dijalankan (Bab 21). Pustaka `ollama` bisa langsung menerima fungsi Python; deskripsinya diambil dari docstring dan type hint:

```python
from ollama import chat

def cek_stok(produk: str) -> str:
    """Mengecek stok produk kopi di gudang.

    Args:
        produk: nama produk, misalnya "kopi gayo"
    """
    stok = {"kopi gayo": 12, "kopi toraja": 0}
    return f"Stok {produk}: {stok.get(produk.lower(), 'tidak dikenal')}"

pesan = [{"role": "user", "content": "Kopi toraja masih ada?"}]
jawaban = chat(model="qwen2.5:7b", messages=pesan, tools=[cek_stok])

for panggilan in jawaban.message.tool_calls or []:
    hasil = cek_stok(**panggilan.function.arguments)        # KODE KITA yang menjalankan
    pesan += [jawaban.message, {"role": "tool", "content": hasil, "tool_name": panggilan.function.name}]

akhir = chat(model="qwen2.5:7b", messages=pesan)
print(akhir.message.content)
```

### Gambar (model vision)

```python
from ollama import chat
jawaban = chat(model="qwen2.5vl:7b", messages=[{
    "role": "user",
    "content": "Apa isi gambar ini? Jawab dalam 2 kalimat.",
    "images": ["foto_pasar.jpg"],            # path file atau bytes
}])
print(jawaban.message.content)
```

### Embedding untuk RAG

```python
import ollama, numpy as np
hasil = ollama.embed(model="nomic-embed-text", input=[
    "Pesanan bisa dibatalkan sebelum dikirim.",
    "Toko buka pukul 08.00 sampai 22.00.",
])
vektor = np.array(hasil.embeddings)
print(vektor.shape)       # (2, dimensi_embedding)
```

Untuk teks berbahasa Indonesia, pilih model embedding **multibahasa** yang tersedia di katalog Ollama (misalnya keluarga `bge-m3`), lalu uji dengan pertanyaanmu sendiri (Bab 19.2).

## 16.8 Antarmuka grafis

Jika lebih nyaman memakai tampilan seperti ChatGPT:

- **Open WebUI**: antarmuka web lengkap (riwayat chat, unggah dokumen untuk RAG, banyak pengguna). Dijalankan dengan Docker dan terhubung ke Ollama.
- Aplikasi Ollama versi desktop terbaru juga menyediakan jendela chat sederhana.
- **Ekstensi editor** (misalnya Continue untuk VS Code) bisa memakai model Ollama untuk asisten kode (Bab 36).

## 16.9 Ollama dibandingkan alat lain

| Alat | Kelebihan | Cocok untuk |
|---|---|---|
| **Ollama** | Paling mudah, katalog model, API siap pakai | Belajar, prototipe, aplikasi pribadi/kantor kecil |
| **LM Studio** | Aplikasi desktop dengan tampilan grafis untuk mencari & mencoba model | Pengguna non-programmer |
| **llama.cpp** | Kontrol paling detail, sangat ringan | Pengguna mahir, perangkat terbatas |
| **vLLM / SGLang** | Sangat cepat melayani **banyak pengguna sekaligus** di GPU | Produksi skala besar (Bab 42) |
| **API penyedia (Claude, dll.)** | Model paling pintar, tanpa urus perangkat keras | Kualitas terbaik |

Pola yang umum: **kembangkan dengan Ollama** di laptop, lalu untuk produksi pilih antara API komersial atau server vLLM.

## 16.10 Pengaturan lanjutan lewat environment variable

| Variabel | Fungsi |
|---|---|
| `OLLAMA_HOST` | Alamat server, misalnya `0.0.0.0:11434` agar bisa diakses komputer lain di jaringan |
| `OLLAMA_MODELS` | Folder penyimpanan model (berguna jika disk utama penuh) |
| `OLLAMA_KEEP_ALIVE` | Lama model tetap di memori secara default |
| `OLLAMA_NUM_PARALLEL` | Jumlah permintaan yang dilayani bersamaan per model |
| `OLLAMA_MAX_LOADED_MODELS` | Jumlah model yang boleh dimuat bersamaan |
| `OLLAMA_CONTEXT_LENGTH` | Panjang konteks default (tersedia di versi baru) |

Cara mengaturnya berbeda tiap sistem: di Windows lewat *Environment Variables* lalu jalankan ulang Ollama; di macOS dengan `launchctl setenv`; di Linux lewat konfigurasi layanan systemd. Lihat bagian FAQ di dokumentasi Ollama.

## 16.11 Keamanan

- Secara default, Ollama hanya bisa diakses dari komputer itu sendiri (`127.0.0.1`). **Jangan** membuka port 11434 ke internet tanpa perlindungan: API Ollama **tidak punya autentikasi** bawaan, sehingga siapa pun bisa memakai (dan membebani) komputermu.
- Jika perlu diakses dari luar, letakkan di belakang *reverse proxy* dengan autentikasi, atau gunakan VPN.
- Unduh model hanya dari sumber yang tepercaya, dan baca lisensinya.

## 16.12 Mengatasi masalah umum

| Masalah | Kemungkinan penyebab | Solusi |
|---|---|---|
| Jawaban sangat lambat | Model sebagian/seluruhnya di CPU | Cek `ollama ps`; pakai model lebih kecil atau kuantisasi lebih rendah |
| Jawaban mengabaikan instruksi di awal dokumen panjang | Konteks terpotong | Naikkan `num_ctx` |
| Error "connection refused" | Server Ollama belum berjalan | Jalankan aplikasi Ollama atau `ollama serve` |
| Kehabisan memori / komputer macet | Model terlalu besar | Pilih model lebih kecil; tutup aplikasi lain |
| Jawaban pertama selalu lambat, berikutnya cepat | Model sedang dimuat ke memori | Normal; perpanjang `keep_alive` |
| Bahasa Indonesia kurang bagus | Model kurang terlatih bahasa Indonesia | Coba keluarga model lain, atau perjelas instruksi di system prompt |
| Tool calling tidak berjalan | Model tidak mendukung tools | Pilih model yang mendukung tool calling (lihat info di katalog) |

## Latihan Bab 16

1. Pasang Ollama, jalankan model 3B dan 7B. Ajukan 5 pertanyaan yang sama, bandingkan kualitas dan kecepatannya. Catat hasil `ollama ps`.
2. Buat Modelfile untuk asisten bertema bebas (misalnya guru matematika SMP), lengkap dengan `SYSTEM`, `PARAMETER`, dan dua `MESSAGE` contoh.
3. Buat chatbot terminal dengan ingatan (16.7). Uji apakah ia ingat namamu setelah 5 pertanyaan.
4. Ekstrak data dari 10 pesan pemesanan fiktif dengan output terstruktur. Berapa yang benar?
5. Ubah `rag_sederhana.py` (Bab 20) agar memakai embedding dari Ollama, sehingga seluruh sistem berjalan lokal tanpa internet.

**Intinya Bab 16:** Ollama membuat LLM terbuka bisa dijalankan di komputer sendiri dengan beberapa perintah. Pilih ukuran model sesuai memori, atur `num_ctx` dengan sadar, racik model kustom dengan Modelfile, dan panggil dari program lewat REST API, pustaka Python, atau endpoint kompatibel OpenAI. Jangan buka server Ollama ke internet tanpa pengamanan.
