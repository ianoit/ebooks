# Menyelami Samudera AI

Buku panduan berbahasa Indonesia untuk mempelajari AI dari nol sampai mahir: dasar-dasar, matematika, Python, machine learning, neural network, PyTorch, computer vision, Transformer & LLM, GPU & perangkat keras, prediksi deret waktu, sistem rekomendasi, AI multibahasa, membuat model sendiri, training, Hugging Face, fine-tuning (LoRA/QLoRA/DPO), modifikasi model, reinforcement learning & RLHF, rahasia di balik model frontier, **Ollama**, prompt engineering, embedding, RAG, AI agent, memori AI, **MCP (Model Context Protocol)**, guardrails, AI generatif (gambar, video, suara & musik, kode program, query SQL, multimodal), cara AI membaca file/audio/video, evaluasi, explainable AI, deployment, AI di ponsel, data & MLOps, etika & keamanan, keamanan aplikasi AI dari sudut pandang penyerang, serta proyek akhir aplikasi AI utuh. Dilengkapi bab persiapan lingkungan kerja dan lampiran kunci jawaban untuk semua latihan.

Setiap konsep dijelaskan dengan analogi, contoh angka yang dihitung langkah demi langkah, penjelasan kode baris demi baris, dan daftar kesalahan umum.

## Isi folder

| Berkas / folder | Keterangan |
|---|---|
| `Menyelami-Samudera-AI.pdf` | Versi PDF (A4, dengan sampul) |
| `Menyelami-Samudera-AI.epub` | Versi EPUB untuk e-reader / aplikasi baca di ponsel |
| `markdown/` | Semua bab dalam format Markdown (satu file per bab) |
| `kode/` | Kode contoh siap jalan |
| `gambar/` | Sampul (`cover.png`) serta diagram & grafik (PNG) yang dipakai di buku |
| `contoh-hasil/` | Contoh keluaran program: gambar difusi, musik WAV, piano roll, hasil CNN |
| `build/` | Skrip untuk membangun ulang PDF & EPUB dari Markdown |

## Daftar bab

- Kata pengantar (termasuk pernyataan bahwa buku ini 100% dibuat dengan AI)

0. Pendahuluan: cara memakai buku ini

**Bagian 1 — Fondasi**

1. Dasar-dasar AI
2. **Menyiapkan lingkungan kerja** (Python, venv, requirements, Colab, GPU, Ollama)
3. **Python dari nol** (untuk yang belum pernah membuat program)
4. Python untuk AI
5. Matematika secukupnya

**Bagian 2 — Machine learning & deep learning**

6. Machine learning klasik
7. Neural network dari nol
8. Deep learning dengan PyTorch
9. Computer vision
10. Prediksi deret waktu (meramal penjualan, efek Lebaran, walk-forward)
11. Sistem rekomendasi (collaborative filtering, matrix factorization)

**Bagian 3 — Bahasa & Transformer**

12. NLP dan arsitektur Transformer
13. Cara kerja LLM
14. Membuat model AI sendiri (Mini-GPT dari nol)
15. GPU dan perangkat keras untuk AI

**Bagian 4 — Memakai LLM dengan cerdas**

16. Ollama
17. Hugging Face
18. Prompt engineering
19. Embedding dan vector database
20. RAG, termasuk context engineering
21. AI agent dan tool use
22. Memori AI: mengingat antar percakapan
23. MCP (Model Context Protocol)
24. Guardrails: pengaman aplikasi AI
25. AI di komputer spesifikasi rendah
26. Bagaimana AI memahami banyak bahasa (tokenisasi multibahasa, bahasa Indonesia & daerah)

**Bagian 5 — Melatih & mengubah model**

27. Teknik melatih model
28. Fine-tuning LLM
29. Memodifikasi model
30. Reinforcement learning dan RLHF
31. Membuat model semakin cerdas
32. **Rahasia di balik model frontier: mengapa Opus, Sonnet, dan Astra begitu cerdas**

**Bagian 6 — AI generatif & multimodal**

33. AI pembuat gambar
34. AI untuk suara dan musik
35. AI pembuat video
36. AI penulis kode program
37. AI pembuat query
38. AI multimodal
39. Bagaimana AI membaca file, audio, dan video

**Bagian 7 — Menuju produksi**

40. Evaluasi model dan sistem AI
41. Explainable AI
42. Deployment
43. **AI di ponsel dan perangkat kecil** (ONNX, kuantisasi INT8, LLM di HP)
44. Data dan MLOps

**Bagian 8 — Tanggung jawab**

45. Etika, keamanan, dan regulasi AI
46. **Keamanan aplikasi AI: berpikir seperti penyerang** (OWASP Top 10 LLM, red teaming)

**Bagian 9 — Penutup**

47. Proyek akhir: aplikasi AI utuh dari nol sampai jadi
48. Peta jalan belajar dan ide proyek
- Glosarium
- **Lampiran: kunci jawaban semua latihan** (jawaban hitungan beserta langkahnya, serta petunjuk dan hasil wajar untuk latihan praktik)

Urutannya disusun agar setiap bab memakai bekal dari bab sebelumnya: alat disiapkan lebih dulu (Bab 2), Python sebelum matematika (agar hitungan bisa langsung dicoba dengan kode), GPU setelah kamu melatih Mini-GPT sendiri, **memakai** LLM sebelum **melatih** LLM, multibahasa setelah tokenizer, embedding, dan RAG, serta suara sebelum video.

### Untuk pemula: mulai dari Jalur Pemula

Tidak perlu membaca 48 bab untuk membuat aplikasi AI pertama. **Jalur Pemula** berisi 16 bab inti (±46 jam belajar): Bab 1, 2, 3, 4, 5 (bagian wajib), 6, 7, 8, 13, 16, 18, 19, 20, 21, 24, dan 47. Penjelasan lengkapnya ada di Pendahuluan.

Setiap bab diawali label **tingkat** (Pemula / Menengah / Lanjut), **prasyarat**, **perkiraan waktu belajar**, dan keterangan apakah bab itu termasuk Jalur Pemula. Bagian pendalaman diberi kotak **"Boleh dilewati saat pertama membaca"**.

## Memasang paket

Paket dibagi menjadi empat kelompok di `kode/requirements/`, sehingga kamu cukup memasang yang dibutuhkan bab yang sedang dipelajari:

| File | Untuk bab | Isi utama |
|---|---|---|
| `1-dasar.txt` | 3–14 | numpy, pandas, matplotlib, scikit-learn, torch, jupyter |
| `2-llm.txt` | 15–26, 47 | ollama, openai, mcp, transformers, datasets, sentence-transformers, chromadb, gradio, fastapi |
| `3-berkas-dan-media.txt` | 34, 39 | pypdf, python-docx, openpyxl, python-pptx, beautifulsoup4, pytesseract, faster-whisper |
| `4-lanjutan-gpu.txt` | 27–31, 33, 41, 43, 46 | peft, trl, bitsandbytes, diffusers, stable-baselines3, shap, ultralytics, mlflow, onnx, onnxruntime |

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r kode/requirements/1-dasar.txt
python kode/cek_lingkungan.py          # periksa apa saja yang sudah siap
```

## Kode contoh (`kode/`)

| File | Bab | Butuh | Status |
|---|---|---|---|
| `cek_lingkungan.py` | 2 | tanpa pustaka tambahan | diuji ✔ |
| `proyek_kanker_sklearn.py` | 6 | `scikit-learn` | diuji ✔ |
| `xor_dari_nol.py` | 7 | `numpy` | diuji ✔ |
| `training_loop_pytorch.py` | 8 | `torch`, `scikit-learn` | diuji ✔ |
| `cv_cnn_angka.py` | 9 | `torch`, `scikit-learn`, `matplotlib` | diuji ✔ (akurasi ±99%) |
| `deret_waktu_penjualan.py` | 10 | `pandas`, `scikit-learn`, `matplotlib` | diuji ✔ |
| `rekomendasi_mini.py` | 11 | `numpy` | diuji ✔ |
| `mini_gpt.py` | 14 | `torch` (±3–4 menit di CPU) | diuji ✔ |
| `gpu_vs_cpu.py` | 15 | `numpy`, `torch` | diuji ✔ (bagian CPU; GPU dipakai otomatis jika ada) |
| `kalkulator_memori_ai.py` | 15, 25 | tanpa pustaka tambahan | diuji ✔ |
| `rag_sederhana.py` | 20 | `chromadb`, `sentence-transformers`, `openai`, `pypdf`, Ollama | butuh LLM |
| `agen_sederhana.py` | 21 | `openai`, Ollama | butuh LLM |
| `memori_chatbot.py` | 22 | `--demo`: `scikit-learn`; mode chat: + `ollama` & Ollama | demo diuji ✔; mode chat diuji dengan Ollama tiruan |
| `mcp_server_toko.py` | 23 | `mcp` (SDK Python versi 2.x) | diuji ✔ |
| `mcp_klien_uji.py` | 23 | `mcp` | diuji ✔ |
| `mcp_agen_ollama.py` | 23 | `--demo`: `mcp` saja; mode penuh: `ollama` + Ollama | demo diuji ✔ |
| `guardrails_mini.py` | 24 | tanpa pustaka tambahan | diuji ✔ |
| `uji_model_lokal.py` | 25 | `ollama` + aplikasi Ollama | logika diuji dengan Ollama tiruan; butuh Ollama asli |
| `multibahasa_token.py` (+ `data/korpus_indonesia.txt`) | 26 | `tokenizers<1`, `scikit-learn` | diuji ✔ |
| `rl_dan_rlhf_mini.py` | 30 | `numpy` | diuji ✔ |
| `model_makin_cerdas.py` | 31 | `scikit-learn`, `matplotlib` | diuji ✔ |
| `rahasia_model_frontier.py` | 32 | `numpy` | diuji ✔ |
| `difusi_mini.py` | 33 | `torch`, `matplotlib` (±1 menit di CPU) | diuji ✔ |
| `musik_dari_nol.py` | 34 | `numpy` (`matplotlib` opsional) | diuji ✔ |
| `kode_otomatis.py` | 36 | `--demo`: tanpa apa-apa; mode penuh: `openai` + Ollama | demo diuji ✔ |
| `text_to_sql.py` | 37 | `--demo`: tanpa apa-apa; mode penuh: `openai` + Ollama | demo diuji ✔ |
| `baca_berkas.py` | 39 | `pypdf`, `python-docx`, `openpyxl`, `python-pptx`, `beautifulsoup4`, `pandas`, `pytesseract` + Tesseract, ffmpeg; audio: `faster-whisper` | diuji ✔ (kecuali transkripsi audio) |
| `explainable_ai.py` | 41 | `scikit-learn`, `torch`, `matplotlib` | diuji ✔ |
| `ai_di_ponsel.py` | 43 | `torch`, `scikit-learn`, `onnx`, `onnxruntime`, `onnxscript` | diuji ✔ (bagian ONNX; kode Kotlin belum diuji di HP) |
| `mlops_mini.py` | 44 | `pandas`, `scikit-learn` | diuji ✔ |
| `keamanan_aplikasi_ai.py` | 46 | `numpy`, `scikit-learn`, `torch`, `safetensors` | diuji ✔ |
| `proyek_akhir/` (`inti.py`, `uji.py`, `app.py`) | 47 | `scikit-learn`, `gradio`; mode sungguhan: `ollama` & Ollama | `uji.py` diuji ✔ (10/10 dengan LLM tiruan); tampilan web diuji sebatas pembuatannya |

Yang **belum** bisa diuji di lingkungan pembuatan buku ini (karena butuh unduhan model besar, GPU, atau aplikasi Ollama yang sedang berjalan): contoh Ollama (Bab 16, 25, dan contoh yang memakai `ollama`), contoh Hugging Face/diffusers/MusicGen/Whisper/VLM, serta contoh Hugging Face dan fine-tuning di Bab 17 dan 28–29. Kode tersebut ditulis mengikuti dokumentasi resmi, tetapi jika ada nama parameter yang berubah, cek dokumentasi terbaru. Contoh PPO dengan Stable-Baselines3 (Bab 30) sudah diuji.

Catatan MCP: SDK Python `mcp` versi 2.x mengganti nama kelas `FastMCP` menjadi `MCPServer` (`from mcp.server.mcpserver import MCPServer`). Jika kamu memakai versi 1.x, gunakan `from mcp.server.fastmcp import FastMCP`.

## Membangun ulang PDF/EPUB

Setelah mengedit file di `markdown/`:

```bash
bash build/build.sh      # butuh pandoc + xelatex (TeX Live) + font DejaVu + graphviz + matplotlib
# Diagram dibuat ulang otomatis dari build/buat_gambar.py
```

## Tentang tampilan

Semua diagram berupa gambar yang menyesuaikan lebar: di PDF dibatasi selebar & setinggi halaman, di EPUB selebar layar. Blok kode dan teks panjang turun baris, tidak terpotong. Setiap bab EPUB sudah dicek muat di layar selebar 360 piksel.

## Catatan

Pustaka AI (transformers, peft, trl, dan lainnya) cepat berubah. Jika nama parameter dalam contoh kode tidak dikenali oleh versi yang kamu pakai, cek dokumentasi resmi pustaka tersebut. Di beberapa tempat, komentar kode sudah menyebutkan nama lama yang sering ditemui.
