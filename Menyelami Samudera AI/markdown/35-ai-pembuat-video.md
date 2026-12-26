# Bab 35 — AI Pembuat Video

> **Tingkat:** Menengah · **Prasyarat:** Bab 33 · **Perkiraan waktu belajar:** ±1,5 jam · **Jalur Pemula:** tidak

Setelah gambar (Bab 33) dan suara (Bab 34), kini giliran video: rangkaian gambar yang bergerak, sering kali lengkap dengan narasi dan musik. Bab ini menjelaskan cara kerjanya dan cara memakai model video terbuka. Karena model video membutuhkan GPU besar, bab ini juga menunjukkan cara membuat **video AI yang bisa langsung dipraktikkan, bahkan tanpa GPU**.

## 35.1 Mengapa video jauh lebih sulit daripada gambar?

Video adalah **rangkaian gambar (frame)**, biasanya 24–30 frame per detik. Video 5 detik terdiri dari sekitar 120–150 gambar yang harus:

- **Konsisten**: wajah, baju, dan latar tidak boleh berubah-ubah antar frame.
- **Bergerak wajar**: mengikuti hukum fisika (air mengalir ke bawah, orang berjalan tidak "melayang").
- **Sesuai prompt** sepanjang durasi video.

Semua itu membutuhkan komputasi berkali-kali lipat dibanding membuat satu gambar.

**Analogi:** membuat satu foto yang bagus saja sudah sulit. Membuat film animasi berarti membuat ratusan foto yang **saling bersambung dengan sempurna**.

## 35.2 Cara kerja model video modern

Kebanyakan model video terbaru adalah **difusi** (Bab 33) yang diperluas ke dimensi waktu:

![Cara kerja model video berbasis Diffusion Transformer](../gambar/19-video-diffusion.png)

1. **3D VAE** memadatkan video bukan hanya dari sisi ruang (tinggi × lebar), tetapi juga dari sisi **waktu** (misalnya 4 frame dipadatkan menjadi 1 laten).
2. Laten video dipotong menjadi **patch ruang-waktu**: kubus-kubus kecil yang berperan seperti **token** di LLM.
3. **Diffusion Transformer (DiT)** memproses semua patch dengan attention:
   - attention **spasial** (di dalam satu frame) → gambar di setiap frame bagus;
   - attention **temporal** (antar-frame) → gerakannya konsisten.
4. Sama seperti pada gambar: dimulai dari noise, noise dihapus berulang kali, lalu hasilnya **diubah kembali (decode)** menjadi frame.

Jenis tugas:

| Tugas | Masukan | Contoh pemakaian |
|---|---|---|
| **Text-to-video (T2V)** | Prompt teks | Klip pendek dari deskripsi |
| **Image-to-video (I2V)** | Gambar + prompt gerakan | Menghidupkan foto produk/ilustrasi — **paling bisa dikontrol** |
| **Video-to-video (V2V)** | Video + prompt | Ubah gaya (jadi kartun), ganti latar |
| **Interpolasi frame** | Dua gambar | Membuat transisi halus/slow motion |
| **Lip-sync / avatar** | Foto/video + audio | Avatar yang berbicara |

Sebagian model terbaru juga menghasilkan **audio** (suara dan efek suara) bersamaan dengan videonya, dan riset **world model** melatih model video untuk mensimulasikan dunia yang bisa "dijelajahi" secara interaktif.

## 35.3 Praktik 1: model video terbuka dengan diffusers

Beberapa keluarga model video terbuka yang bisa dipakai lewat diffusers: **Wan**, **HunyuanVideo**, **CogVideoX**, **LTX-Video**, dan lainnya. Model kecil (sekitar 1–2 miliar parameter) bisa berjalan di GPU 8–16 GB (dengan offload), sedangkan model besar butuh GPU 24–80 GB.

Contoh dengan model Wan 2.1 versi kecil (1,3B), sesuai pola di dokumentasi diffusers:

```python
# pip install -U diffusers transformers accelerate ftfy imageio imageio-ffmpeg
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()          # hemat VRAM

frames = pipe(
    prompt="A fishing boat sailing slowly across a calm sea at sunrise near a tropical island, "
           "gentle waves, cinematic drone shot",
    negative_prompt="blurry, distorted, low quality, static",
    height=480, width=832,
    num_frames=49,                       # ±3 detik di 16 fps
    guidance_scale=5.0,
).frames[0]
export_to_video(frames, "perahu.mp4", fps=16)
```

> Nama kelas dan parameter bisa berbeda antar model dan versi diffusers. Salin pola dari **model card** model yang kamu pilih. Proses ini bisa memakan waktu beberapa menit per klip, bahkan di GPU yang bagus.

Alternatif tanpa kode: **ComfyUI** dengan workflow video, atau layanan/API video komersial.

## 35.4 Praktik 2: video AI tanpa GPU besar (pipeline konten)

Kamu bisa membuat video yang bagus dengan **menggabungkan** kemampuan dari bab-bab lain. Cara ini banyak dipakai oleh kreator konten:

![Pipeline pembuatan video: naskah, gambar, narasi, musik, lalu dirakit](../gambar/19-pipeline-konten.png)

**Langkah 1 — Naskah dan daftar adegan (LLM, Bab 18):**
```
Buat naskah video edukasi 30 detik tentang "proses pembuatan kopi dari biji hingga cangkir".
Bagi menjadi 5 adegan. Untuk setiap adegan berikan dalam JSON:
{"narasi": "...(maks 15 kata)...", "prompt_gambar": "...(bahasa Inggris, detail visual)..."}
```

**Langkah 2 — Gambar tiap adegan (Bab 33)** → `adegan1.png`, `adegan2.png`, …

**Langkah 3 — Narasi suara (TTS, Bab 34)** → `narasi1.wav`, …

**Langkah 4 — Musik latar (Bab 34)** → `musik.wav`

**Langkah 5 — Rakit dengan ffmpeg.** Efek *zoom* pelan (**Ken Burns**) membuat gambar diam terasa hidup:

```bash
# Ubah satu gambar menjadi klip 6 detik dengan zoom pelan (1920x1080, 25 fps)
ffmpeg -y -loop 1 -i adegan1.png -i narasi1.wav \
  -vf "scale=3840:-2,zoompan=z='min(zoom+0.0008,1.15)':d=150:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1920x1080:fps=25" \
  -c:v libx264 -pix_fmt yuv420p -c:a aac -t 6 klip1.mp4

# Gabungkan semua klip (buat daftar.txt berisi baris: file 'klip1.mp4' dst.)
ffmpeg -y -f concat -safe 0 -i daftar.txt -c copy gabungan.mp4

# Tambahkan musik latar dengan volume 20%, di bawah narasi
ffmpeg -y -i gabungan.mp4 -i musik.wav \
  -filter_complex "[1:a]volume=0.2[m];[0:a][m]amix=inputs=2:duration=first[a]" \
  -map 0:v -map "[a]" -c:v copy -c:a aac video_final.mp4

# Tambahkan subtitle dari file .srt (opsional)
ffmpeg -y -i video_final.mp4 -vf subtitles=narasi.srt video_subtitle.mp4
```

Jika punya akses model image-to-video, ganti efek zoom di langkah 5 dengan **I2V** dari gambar adegan agar gerakannya lebih hidup.

## 35.5 Menulis prompt video

Prompt video perlu menjelaskan **gerakan** dan **pergerakan kamera**, bukan hanya isi adegannya:

| Unsur | Contoh |
|---|---|
| Subjek & aksi | seorang ibu menuang kopi dari teko, uapnya mengepul |
| Gerakan kamera | *slow dolly in*, *pan left*, *drone shot*, *handheld*, *static shot* |
| Kecepatan | perlahan, *slow motion*, *timelapse* |
| Suasana & cahaya | pagi berkabut, cahaya hangat dari jendela |
| Gaya | sinematik, dokumenter, animasi 3D, stop-motion |

Tips:

- **Satu aksi utama per klip.** Klip pendek (3–5 detik) jauh lebih konsisten daripada klip panjang.
- Agar karakter tetap konsisten antar-klip, gunakan **image-to-video** dengan gambar awal yang gayanya sama.
- Buat beberapa variasi (dengan seed berbeda), lalu pilih yang terbaik. Ini hal yang biasa dilakukan.

## 35.6 Keterbatasan dan etika

- Masih sering muncul **kejanggalan (artefak)**: bentuk tangan aneh, objek yang muncul lalu hilang, gerakan yang tidak masuk akal, dan teks yang rusak.
- Biaya komputasinya tinggi; video panjang biasanya dibuat dari gabungan banyak klip pendek.
- **Deepfake video** orang nyata untuk menipu, memfitnah, atau konten intim tanpa izin adalah penyalahgunaan serius dan dapat dijerat hukum. Selalu minta izin bila memakai wajah/suara seseorang, dan beri label konten AI.

## 35.7 Mengapa video jauh lebih berat daripada gambar? Hitungan sederhana

Video 5 detik pada 24 frame per detik berisi **120 gambar**. Satu frame 1080p berisi 1920 × 1080 × 3 ≈ **6,2 juta angka**. Jadi 120 frame ≈ 746 juta angka. Model tidak mungkin memproses data sebesar itu secara langsung.

Solusinya sama seperti pada gambar, yaitu **ruang laten** (Bab 33.5), tetapi kini dikompres di dua arah:

- **Ruang:** dikecilkan 8× lebar dan tinggi → 240 × 135 dengan 4 kanal = **129.600 angka** per frame.
- **Waktu:** VAE video juga menggabungkan beberapa frame (misalnya 4 frame menjadi 1 frame laten) → 120 frame menjadi ±30 frame laten.

Hasilnya ratusan kali lebih kecil, tetapi tetap jauh lebih besar daripada satu gambar. Selain itu, attention harus menghubungkan setiap potongan dengan potongan lain **di seluruh waktu**, agar wajah di detik ke-1 sama dengan wajah di detik ke-5. Jumlah hubungan ini tumbuh kuadratik terhadap panjang video. Inilah sebabnya video AI biasanya pendek (5–10 detik) dan butuh GPU besar.

## 35.8 Studi kasus: video promosi produk UMKM 30 detik

**Tujuan:** video Instagram Reels untuk kopi kemasan, 30 detik, format vertikal 9:16.

| Langkah | Alat | Catatan |
|---|---|---|
| 1. Naskah & storyboard 5 adegan | LLM (Bab 18) | Minta format tabel: adegan, durasi, visual, narasi |
| 2. Foto produk asli | Kamera HP | Produk **asli** lebih dipercaya daripada produk buatan AI |
| 3. Latar dan adegan suasana | Model gambar (Bab 33) | Biji kopi, kebun, cangkir mengepul |
| 4. Gerakan | Image-to-video, 5 detik per adegan | Pakai foto produk sebagai frame awal agar produk tidak berubah bentuk |
| 5. Narasi suara | TTS (Bab 34) | Pilih suara yang memang diizinkan untuk penggunaan komersial |
| 6. Musik latar | Musik AI berlisensi atau perpustakaan musik bebas royalti | Perhatikan lisensi |
| 7. Penyuntingan | Editor video (CapCut, DaVinci) atau `ffmpeg`/MoviePy (35.4) | Tambahkan teks, logo, dan subtitle secara manual |

**Pelajaran penting:**

- Bagian yang **harus akurat** (bentuk kemasan, logo, harga) jangan dibuat oleh AI; gunakan aset asli.
- AI paling berguna untuk **suasana dan transisi**.
- Buat 3–4 versi setiap adegan, lalu pilih yang terbaik. Video AI sering punya cacat kecil (tangan, teks, benda yang berubah bentuk).
- Beri label bahwa video memakai AI jika diwajibkan oleh platform.

## Latihan Bab 35

1. Buat video edukasi 30 detik dengan pipeline 35.4 (gambar bisa dari Bab 33 atau foto milikmu sendiri).
2. Jika punya akses GPU (misalnya Colab), jalankan contoh 35.3 dengan `num_frames` 17 dan 49. Bandingkan waktu dan kualitasnya.
3. Tulis 3 prompt video untuk adegan yang sama dengan gerakan kamera berbeda.
4. Hitung jumlah angka mentah untuk video 10 detik, 30 fps, resolusi 1280 × 720. Lalu hitung ukuran latennya jika dikompres 8× di ruang (4 kanal) dan 4× di waktu.

**Intinya Bab 35:** Model video adalah model difusi yang diperluas ke dimensi waktu, dengan patch ruang-waktu dan attention temporal agar gerakannya konsisten. Untuk praktik sehari-hari, gabungkan LLM, gambar, TTS, musik, dan ffmpeg untuk menghasilkan video yang utuh.
