# Bab 48 — Peta Jalan Belajar dan Ide Proyek

> **Tingkat:** Pemula · **Prasyarat:** tidak ada · **Perkiraan waktu belajar:** ±1,5 jam · **Jalur Pemula:** tidak

Kamu sudah menjelajahi seluruh bidang AI modern. Bab ini membantumu menyusun langkah selanjutnya.

## 48.1 Tahapan belajar

### Tahap 1 — Fondasi (± 1–2 bulan)
- [ ] Menyiapkan Python, virtual environment, dan paket (Bab 2)
- [ ] Python dari nol: variabel, if, perulangan, list, dictionary, fungsi, membaca error (Bab 3)
- [ ] Python, NumPy, pandas, matplotlib (Bab 4)
- [ ] Konsep dasar matematika: vektor, matriks, turunan, probabilitas (Bab 5)
- [ ] ML klasik dengan scikit-learn, evaluasi, overfitting (Bab 6)
- **Proyek:** prediksi harga rumah atau klasifikasi dengan dataset dari Kaggle.

### Tahap 2 — Deep Learning (± 1–2 bulan)
- [ ] Neural network dari nol (Bab 7)
- [ ] PyTorch: tensor, autograd, training loop, CNN (Bab 8)
- [ ] Transfer learning
- [ ] Computer vision: konvolusi, CNN, deteksi objek, IoU/NMS, segmentasi (Bab 9)
- [ ] Prediksi deret waktu dan sistem rekomendasi (Bab 10, 11)
- **Proyek:** pengenal gambar (misalnya jenis makanan Indonesia) dengan transfer learning.

### Tahap 3 — NLP & LLM (± 1–2 bulan)
- [ ] Tokenisasi, embedding, attention, Transformer (Bab 12)
- [ ] Cara kerja LLM (Bab 13)
- [ ] Mini-GPT dari nol (Bab 14)
- [ ] GPU & perangkat keras: VRAM, bandwidth, menghitung kebutuhan memori (Bab 15)
- **Proyek:** latih mini-GPT dengan teks sastra Indonesia (misalnya kumpulan pantun).

### Tahap 4 — Memakai LLM & membangun aplikasi (± 2 bulan)
- [ ] Menjalankan LLM lokal dengan Ollama (Bab 16)
- [ ] Hugging Face (Bab 17)
- [ ] Prompt engineering (Bab 18)
- [ ] Embedding & vector database (Bab 19)
- [ ] RAG & context engineering (Bab 20)
- [ ] Agen & tool use (Bab 21)
- [ ] Memori antar percakapan (Bab 22)
- [ ] MCP: membuat server dan klien, menghubungkan ke aplikasi AI (Bab 23)
- [ ] Guardrails: pengaman input, data pribadi, dan output (Bab 24)
- [ ] Menjalankan AI dengan hasil maksimal di perangkat terbatas (Bab 25)
- [ ] Cara AI memahami banyak bahasa, termasuk bahasa Indonesia dan daerah (Bab 26)
- [ ] Evaluasi (Bab 40)
- **Proyek:** chatbot tanya-jawab dokumen yang menyertakan sumber, lengkap dengan eval set, berjalan sepenuhnya lokal dengan Ollama; lalu server MCP untuk data milikmu sendiri.

### Tahap 5 — Melatih & mengubah model (± 2 bulan)
- [ ] Teknik training (Bab 27)
- [ ] Fine-tuning LoRA/QLoRA, DPO (Bab 28)
- [ ] Quantization, merging, distillation, ekspor GGUF (Bab 29)
- [ ] Reinforcement learning, RLHF, GRPO (Bab 30)
- [ ] Membuat model semakin cerdas: hukum skala, kurasi data, perbaikan terarah, penalaran (Bab 31)
- [ ] Rahasia model frontier: skala, data, pascapelatihan, RL penalaran dan agen (Bab 32)
- **Proyek:** fine-tune IndoBERT untuk klasifikasi sentimen; fine-tune LLM kecil dengan QLoRA, ubah ke GGUF, lalu jalankan di Ollama.

### Tahap 6 — AI generatif & multimodal (± 1–2 bulan)
- [ ] Model difusi dari nol & pembuat gambar (Bab 33)
- [ ] Suara & musik: TTS, ASR, musik generatif (Bab 34)
- [ ] Video: model video dan alur pembuatan konten (Bab 35)
- [ ] AI penulis kode & loop tulis-uji-perbaiki (Bab 36)
- [ ] Text-to-SQL & asisten analisis data (Bab 37)
- [ ] Vision-language, ekstraksi dokumen, deteksi objek (Bab 38)
- [ ] Membaca file, audio, dan video (Bab 39)
- **Proyek:** pembuat video edukasi otomatis (topik → video lengkap dengan narasi dan musik).

### Tahap 7 — Produksi & tanggung jawab (± 1–2 bulan)
- [ ] Evaluasi lanjutan (Bab 40), explainable AI (Bab 41), dan deployment (Bab 42)
- [ ] AI di ponsel dan perangkat kecil: ONNX, kuantisasi INT8, LLM di HP (Bab 43)
- [ ] Data & MLOps: validasi data, versi, registri model, pemantauan drift (Bab 44)
- [ ] Etika, keamanan, dan regulasi (Bab 45)
- [ ] Keamanan aplikasi AI: OWASP Top 10 LLM, prompt injection tidak langsung, file model aman, red teaming (Bab 46)
- **Proyek:** sediakan model hasil Tahap 5 lewat API, lengkap dengan pemantauan dan daftar periksa etika.
- **Proyek puncak:** kerjakan proyek akhir di Bab 47, lalu ubah menjadi aplikasi untuk kebutuhanmu sendiri.

> Jangka waktu di atas hanya perkiraan jika belajar beberapa jam per hari. Kecepatan setiap orang berbeda; yang penting konsisten.

## 48.2 Jalur spesialisasi

Setelah dasarnya kuat, pilih bidang yang paling menarik bagimu:

| Jalur | Fokus | Keterampilan tambahan |
|---|---|---|
| **AI Engineer / LLM Application Developer** | Membangun produk dengan LLM | RAG, agen, evaluasi, backend, cloud |
| **ML Engineer / MLOps** | Training & deployment skala besar | Docker, Kubernetes, distributed training, monitoring |
| **Data Scientist** | Analisis & model prediktif | Statistik, eksperimen, visualisasi, SQL |
| **Research Engineer / Scientist** | Arsitektur & metode baru | Matematika lebih dalam, membaca & mereplikasi paper |
| **Computer Vision** | Gambar & video | CNN, ViT, deteksi objek, segmentasi, diffusion |
| **Speech / Audio / Musik** | Suara & musik | ASR (Whisper), TTS, audio codec, musik generatif |
| **Creative AI / Generative Media** | Gambar, video, desain | Diffusion, ControlNet, LoRA gambar, ComfyUI, ffmpeg |
| **AI Safety / Interpretability** | Memahami & mengamankan model | Interpretability, evaluasi, red-teaming |
| **Reinforcement Learning** | Agen yang belajar dari reward; post-training LLM | RL klasik, PPO, RLHF/GRPO, simulasi |
| **AI Integration / Agent Platform** | Menghubungkan AI dengan sistem perusahaan | MCP, function calling, keamanan agen, API |

## 48.3 Ide-ide proyek (dari mudah ke sulit)

**Pemula**

1. Klasifikasi spam SMS berbahasa Indonesia (scikit-learn).
2. Prediksi harga mobil bekas dari data marketplace.
3. Pengelompokan pelanggan (K-Means) dari data transaksi.
4. Pengenal angka tulisan tangan (CNN di MNIST).
5. Pengenal jenis makanan Indonesia dengan transfer learning.

**Menengah**

6. Analisis sentimen ulasan aplikasi/e-commerce dengan IndoBERT.
7. Pencarian semantik untuk kumpulan artikel atau peraturan.
8. Chatbot FAQ kampus/kantor dengan RAG + kutipan sumber.
9. Peringkas berita otomatis + evaluasi kualitas ringkasan.
10. Ekstraksi data terstruktur (JSON) dari foto nota/invoice dengan model multimodal.
11. Transkripsi rapat (Whisper) → notulen & daftar tugas otomatis.
12. Mini-GPT yang menulis pantun (dilatih dengan kumpulan pantun).

**AI generatif**

- Asisten analis data: bertanya ke database toko dengan bahasa sehari-hari (Text-to-SQL), lengkap dengan grafik otomatis.
- LoRA gambar untuk produk/maskot usaha sendiri, lalu buat katalog foto produk.
- Narasi buku cerita anak: teks → gambar per halaman → narasi TTS → video.
- Notulen rapat otomatis: rekaman → Whisper → ringkasan & daftar tugas.
- Pembuat video edukasi otomatis (Bab 38.6) untuk satu mata pelajaran.
- Ekstraksi otomatis ribuan invoice/nota menjadi spreadsheet, dengan validasi dan antrean pemeriksaan oleh manusia.

**Lanjutan**

13. Fine-tune LLM kecil dengan QLoRA untuk gaya bahasa/merek tertentu.
14. Fine-tune model untuk menerjemahkan bahasa daerah ↔ Bahasa Indonesia.
15. Agen asisten riset: mencari web, membaca, dan menulis laporan dengan sumber.
16. Agen analis data: menerima file CSV, menulis dan menjalankan kode Python, lalu membuat grafik.
17. Distillation: buat model kecil yang meniru model besar untuk satu tugas klasifikasi.
18. Merge dua model hasil fine-tuning dengan mergekit, evaluasi hasilnya.
19. Sistem RAG lengkap: hybrid search, reranker, eval set, monitoring, deploy dengan Docker.
20. Ulangi (replikasi) satu makalah riset sederhana dan tulis artikel blog yang menjelaskannya.
21. Server MCP untuk sistem di kantormu (misalnya database inventaris atau tiket helpdesk), dengan alat baca-saja dan konfirmasi untuk alat yang mengubah data (Bab 23).
22. Agen PPO yang belajar bermain gim sederhana di Gymnasium, lalu ubah fungsi reward-nya dan amati perubahan perilakunya (Bab 30).
23. Detektor objek khusus (misalnya kendaraan atau jenis sampah) dengan fine-tuning YOLO pada foto yang kamu kumpulkan sendiri (Bab 9).
24. Pipeline MLOps lengkap untuk model prediksi: validasi data, pelacakan eksperimen, registri model, API, dan pemantauan drift mingguan (Bab 44).

**Tips proyek portofolio:** pilih masalah nyata (lebih baik lagi jika berasal dari lingkunganmu sendiri), dokumentasikan prosesnya di GitHub (README yang jelas, hasil evaluasi, keterbatasan), dan buat demo yang bisa dicoba (Hugging Face Spaces).

## 48.4 Sumber belajar lanjutan

**Kursus dan video (gratis)**

- Andrej Karpathy — *Neural Networks: Zero to Hero* (YouTube); proyek nanoGPT & nanochat.
- fast.ai — *Practical Deep Learning for Coders*.
- Hugging Face Learn — kursus NLP/LLM, Agents, Diffusion, dan lainnya.
- 3Blue1Brown — seri visual *Neural Networks* dan *Linear Algebra*.
- Stanford CS229 (ML), CS231n (Vision), CS224n (NLP) — materi kuliah terbuka.
- DeepLearning.AI — berbagai kursus singkat praktis.

**Buku**

- *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* — Aurélien Géron (juga ada edisi PyTorch).
- *Deep Learning* — Goodfellow, Bengio, Courville (teori, tersedia gratis online).
- *Dive into Deep Learning* (d2l.ai) — gratis, interaktif.
- *Build a Large Language Model (From Scratch)* — Sebastian Raschka.
- *AI Engineering* — Chip Huyen.

**Dokumentasi resmi (selalu jadi rujukan utama)**

- PyTorch, Hugging Face (transformers, peft, trl, datasets), scikit-learn.
- Dokumentasi penyedia LLM yang kamu pakai (misalnya docs.claude.com) — biasanya berisi panduan prompt engineering, tool use, dan RAG yang sangat bagus.

**Mengikuti perkembangan**

- Paper: arXiv, Hugging Face Papers.
- Komunitas: forum Hugging Face, Discord atau komunitas AI Indonesia, dan pertemuan komunitas lokal.
- Kompetisi: Kaggle.

## 48.5 Nasihat terakhir

1. **Belajar sambil membuat.** Membaca saja tidak cukup; untuk setiap konsep baru, buatlah versi kecilnya.
2. **Kuasai dasarnya dulu, framework menyusul.** Framework berganti setiap tahun, sedangkan konsep seperti gradient descent, attention, dan evaluasi akan tetap berguna dalam waktu lama.
3. **Periksa datamu dan ukur hasilmu.** Dua kebiasaan inilah yang membedakan praktisi hebat.
4. **Mulai dari yang sederhana.** Buat versi dasar (baseline) dulu, baru kemudian tambahkan kerumitan.
5. **Bagikan yang kamu pelajari.** Menulis blog atau mengajar orang lain adalah cara terbaik untuk memperdalam pemahaman.
6. **Tetap kritis dan bertanggung jawab.** AI adalah alat yang sangat kuat; gunakanlah untuk kebaikan.

Selamat belajar dan berkarya!
