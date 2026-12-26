# Bab 42 — Deployment: Membawa Model ke Dunia Nyata

> **Tingkat:** Menengah · **Prasyarat:** Bab 16 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak

Model yang hanya berjalan di notebook belum memberikan manfaat nyata. **Deployment** adalah proses membuat model bisa dipakai oleh aplikasi atau orang lain.

## 42.1 Pilihan cara deployment

| Cara | Cocok untuk | Contoh |
|---|---|---|
| **Pakai API penyedia LLM** | Paling cepat, tanpa urus server | Claude, GPT, Gemini API |
| **Model lokal di laptop/PC** | Privasi, offline, eksperimen | Ollama, LM Studio, llama.cpp |
| **Server inferensi sendiri (GPU)** | Skala produksi, kontrol penuh | vLLM, SGLang, TGI, TensorRT-LLM |
| **Endpoint terkelola** | Model sendiri tanpa urus infrastruktur | HF Inference Endpoints, layanan cloud |
| **Di perangkat (edge)** | HP, IoT, browser (dibahas lengkap di Bab 43) | GGUF/llama.cpp, MLC, ExecuTorch, LiteRT, ONNX Runtime, Transformers.js |
| **Model ML klasik** | Model scikit-learn/PyTorch kecil | FastAPI + joblib/torch, serverless |

## 42.2 Ollama: cara termudah menjalankan LLM di komputer sendiri

```bash
# Pasang dari https://ollama.com, lalu:
ollama pull qwen2.5:7b         # unduh model (contoh nama; lihat katalog Ollama)
ollama run qwen2.5:7b          # chat langsung di terminal
ollama list                    # lihat model terpasang
```

Ollama otomatis menyediakan API di `http://localhost:11434`, termasuk endpoint yang kompatibel dengan format OpenAI (`/v1/chat/completions`), sehingga kode di Bab 18–21 bisa langsung dipakai.

### Menjalankan model hasil fine-tuning-mu di Ollama
Setelah dikonversi ke GGUF (Bab 29.4), buat file `Modelfile`:

```
FROM ./model-Q4_K_M.gguf
PARAMETER temperature 0.3
SYSTEM "Kamu adalah Sari, asisten Toko Kopi Nusantara."
```
```bash
ollama create kopi-cs -f Modelfile
ollama run kopi-cs
```
(Jika model memakai chat template khusus, tambahkan `TEMPLATE` sesuai dokumentasi Ollama, atau gunakan GGUF yang sudah menyertakan template-nya.)

## 42.3 Membuat API sendiri dengan FastAPI

### A. Model ML klasik
```python
# app_ml.py  —  pip install fastapi uvicorn joblib scikit-learn
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="API Prediksi")
model = joblib.load("model_kanker.joblib")      # dari Bab 6

class Input(BaseModel):
    fitur: list[float]

@app.post("/prediksi")
def prediksi(data: Input):
    proba = model.predict_proba([data.fitur])[0]
    return {"kelas": int(proba.argmax()), "probabilitas": proba.tolist()}

# Jalankan: uvicorn app_ml:app --reload
# Dokumentasi otomatis: http://localhost:8000/docs
```

### B. Chatbot LLM dengan streaming
```python
# app_chat.py  —  pip install fastapi uvicorn openai
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()
llm = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
SYSTEM = "Kamu asisten Toko Kopi Nusantara. Jawab ramah dan singkat."

class Chat(BaseModel):
    pesan: list[dict]          # [{"role": "user", "content": "..."}]

@app.post("/chat")
def chat(req: Chat):
    def alir():
        stream = llm.chat.completions.create(
            model="qwen2.5:7b", stream=True, temperature=0.3,
            messages=[{"role": "system", "content": SYSTEM}] + req.pesan[-20:],   # batasi riwayat
        )
        for bagian in stream:
            teks = bagian.choices[0].delta.content
            if teks:
                yield teks
    return StreamingResponse(alir(), media_type="text/plain")
```

## 42.4 Membuat tampilan dengan cepat: Gradio dan Streamlit

```python
# pip install gradio openai
import gradio as gr
from openai import OpenAI
llm = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

def balas(pesan, riwayat):
    msgs = [{"role": "system", "content": "Kamu asisten yang ramah."}]
    msgs += riwayat + [{"role": "user", "content": pesan}]
    resp = llm.chat.completions.create(model="qwen2.5:7b", messages=msgs)
    return resp.choices[0].message.content

gr.ChatInterface(balas, type="messages", title="Chatbot Saya").launch()
```

Gradio sangat cocok untuk demo dan bisa dipasang secara gratis di **Hugging Face Spaces**.

## 42.5 Server inferensi untuk produksi: vLLM

Untuk melayani banyak pengguna sekaligus di GPU, gunakan server inferensi khusus. **vLLM** sangat populer berkat teknik **PagedAttention** dan **continuous batching**, yang membuatnya mampu melayani banyak permintaan secara efisien.

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192
# Server berjalan di http://localhost:8000/v1 (kompatibel format OpenAI)
# Dengan LoRA:  vllm serve <model_dasar> --enable-lora --lora-modules cs-kopi=./adapter-cs-kopi
```

Alternatif: **SGLang**, **Text Generation Inference (TGI)**, **TensorRT-LLM** (NVIDIA), **llama.cpp server** (CPU/GPU kecil).

## 42.6 Docker: membungkus aplikasi

```dockerfile
# Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app_chat:app", "--host", "0.0.0.0", "--port", "8000"]
```
```bash
docker build -t chatbot-kopi .
docker run -p 8000:8000 chatbot-kopi
```

## 42.7 Optimasi kecepatan dan biaya

| Teknik | Efek |
|---|---|
| **Quantization** (4/8-bit, FP8) | Memori lebih kecil, sering lebih cepat |
| **Batching** (continuous batching) | Melayani banyak pengguna sekaligus |
| **KV cache & prefix/prompt caching** | Tidak menghitung ulang bagian prompt yang sama (misalnya system prompt panjang) |
| **Speculative decoding** | Model kecil "menebak duluan", model besar memverifikasi → lebih cepat |
| **Model lebih kecil / distillation** | Jauh lebih murah untuk tugas sempit |
| **Routing** | Pertanyaan mudah → model kecil, pertanyaan sulit → model besar |
| **Caching jawaban** | Pertanyaan yang persis sama tidak perlu dihitung ulang |
| **Batasi panjang output** & ringkas riwayat chat | Lebih sedikit token = lebih murah |

### Menghitung biaya API (perkiraan)
```
biaya ≈ (token_input × harga_input + token_output × harga_output) × jumlah_permintaan
```
Contoh perhitungan: 10.000 percakapan per hari × (1.500 token input + 300 token output). Masukkan harga per satu juta token dari halaman harga penyedia yang kamu pakai, dan bandingkan dengan biaya sewa GPU untuk model sendiri.

## 42.8 Daftar periksa sebelum sistem dirilis

- [ ] Eval set lolos dengan skor yang disepakati (Bab 40).
- [ ] Batas panjang input/output dan batas jumlah permintaan (**rate limiting**) per pengguna.
- [ ] **Timeout** dan penanganan error (jika LLM gagal, tampilkan pesan yang ramah).
- [ ] API key disimpan dengan aman (environment variable / secret manager).
- [ ] Pencatatan (logging) dan pemantauan (latensi, error, biaya, kualitas).
- [ ] Penyaringan konten (moderasi) untuk input dan output, sesuai kebutuhan.
- [ ] Perlindungan data pribadi (anonimisasi log, kepatuhan regulasi seperti UU PDP di Indonesia).
- [ ] Mekanisme pengalihan ke petugas manusia.
- [ ] Pemberitahuan ke pengguna bahwa mereka berbicara dengan AI.
- [ ] Rencana kembali ke versi lama (rollback) jika versi baru bermasalah.

## 42.9 Hitungan kapasitas: memori, kecepatan, dan biaya

### Memori KV cache
Saat melayani LLM, selain bobot model, GPU juga harus menyimpan **KV cache** (Bab 13) untuk setiap percakapan aktif:
```
per token = 2 (K dan V) × jumlah_lapisan × jumlah_kv_head × dimensi_head × byte
```
Untuk model setara Llama 3 8B (32 lapisan, 8 KV head, dimensi head 128, FP16 = 2 byte):
2 × 32 × 8 × 128 × 2 = **131.072 byte ≈ 128 KB per token**.

Satu percakapan dengan konteks 8.192 token butuh ±**1 GB**. Jika GPU 24 GB sudah terpakai 16 GB untuk bobot, sisa ±8 GB hanya cukup untuk sekitar 8 percakapan sepanjang itu secara bersamaan. Inilah sebabnya server inferensi seperti vLLM mengelola memori KV cache dengan sangat hati-hati (PagedAttention), dan mengapa kuantisasi KV cache atau konteks yang lebih pendek bisa melipatgandakan jumlah pengguna.

### Latensi dan throughput
| Istilah | Arti | Yang memengaruhi |
|---|---|---|
| **TTFT** (time to first token) | Waktu sampai kata pertama muncul | Panjang prompt, antrean, ukuran model |
| **Token per detik (per pengguna)** | Kecepatan teks muncul | Ukuran model, kuantisasi, bandwidth memori GPU |
| **Throughput total** | Token per detik untuk semua pengguna | Batching, jumlah GPU |

Contoh: jawaban 500 token dengan kecepatan 30 token/detik butuh ±17 detik. Karena itu, **streaming** (menampilkan teks sambil dibuat) sangat penting untuk pengalaman pengguna: pengguna sudah bisa membaca setelah TTFT, misalnya 0,5 detik.

### Perkiraan biaya API
```
biaya_bulanan = jumlah_permintaan × (token_input × harga_input + token_output × harga_output)
```
Contoh: 1.000 pengguna × 20 pertanyaan/hari × 30 hari = 600.000 permintaan. Jika setiap permintaan rata-rata 1.500 token input (termasuk konteks RAG) dan 300 token output, totalnya **900 juta token input dan 180 juta token output** per bulan. Kalikan dengan harga per juta token dari penyedia yang kamu pilih (harga berubah-ubah, selalu cek halaman harga resminya).

Cara menghemat: kurangi konteks yang tidak perlu (ambil lebih sedikit potongan RAG), pakai model kecil untuk tugas mudah dan model besar hanya untuk tugas sulit (*routing*), manfaatkan *prompt caching* untuk system prompt yang panjang, dan simpan jawaban untuk pertanyaan yang sering diulang.

## 42.10 Studi kasus: dari laptop ke layanan untuk satu kantor

**Situasi:** asisten RAG internal untuk 50 karyawan, dokumen bersifat rahasia sehingga harus berjalan di server kantor.

| Keputusan | Pilihan | Alasan |
|---|---|---|
| Model | Model 7–8B instruct, kuantisasi 4-bit | Cukup untuk tanya-jawab dokumen; muat di 1 GPU |
| Server model | Ollama (awal) → vLLM jika pengguna bertambah | Ollama mudah; vLLM unggul untuk banyak pengguna bersamaan |
| Aplikasi | FastAPI + antarmuka web sederhana | Bab 42.3 |
| Vector database | Qdrant atau pgvector di server yang sama | Data tidak keluar kantor |
| Login | SSO kantor; dokumen difilter sesuai hak akses pengguna | Karyawan tidak boleh membaca dokumen yang bukan haknya |
| Pemantauan | Log pertanyaan (dengan izin), waktu respons, tombol suka/tidak suka | Bab 40.8, Bab 44 |
| Pembaruan dokumen | Job terjadwal setiap malam untuk mengindeks ulang dokumen baru/berubah | Data selalu terbaru |

**Perkiraan beban:** 50 karyawan, paling banyak ±10 orang bertanya bersamaan. Dengan konteks 4.000 token per percakapan (±0,5 GB KV cache untuk model di atas), satu GPU 24 GB sudah memadai.

**Yang sering terlupa:** hak akses dokumen. Jika semua dokumen dimasukkan ke satu indeks tanpa filter, karyawan bisa "bertanya" isi dokumen gaji atau dokumen direksi. Simpan hak akses sebagai metadata setiap potongan dan selalu filter saat pencarian.

## Latihan Bab 42

1. Pasang Ollama, jalankan satu model, lalu panggil lewat API dari Python.
2. Bungkus model scikit-learn dari Bab 6 dengan FastAPI, uji lewat `/docs`.
3. Buat chatbot Gradio yang terhubung dengan RAG dari Bab 20, lalu unggah ke Hugging Face Spaces (gunakan API LLM, karena Spaces gratis tidak punya GPU).
4. Hitung kebutuhan KV cache per token untuk model dengan 28 lapisan, 4 KV head, dimensi head 128, FP16. Berapa GB untuk 10 pengguna masing-masing 16.000 token?

**Intinya Bab 42:** Mulailah dengan API atau Ollama agar cepat. Gunakan FastAPI untuk membuat API sendiri, Gradio untuk demo, dan vLLM untuk melayani banyak pengguna di GPU. Optimalkan dengan quantization, caching, dan routing. Jangan lupakan keamanan, pemantauan, dan rencana cadangan.
