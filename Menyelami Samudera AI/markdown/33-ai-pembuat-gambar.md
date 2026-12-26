# Bab 33 — AI Pembuat Gambar

> **Tingkat:** Menengah · **Prasyarat:** Bab 8 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak

Cukup ketik "kucing oranye naik becak di Malioboro, gaya lukisan cat air", dan beberapa detik kemudian gambarnya muncul. Bab ini menjelaskan **bagaimana hal itu bisa terjadi**, lalu mengajakmu **membuat model difusi sendiri dari nol** dan **memakai model pembuat gambar sungguhan**.

## 33.1 Gambar di mata komputer

Bagi komputer, gambar hanyalah **tensor angka** (Bab 5): tinggi × lebar × 3 warna (merah, hijau, biru). Gambar berukuran 512×512 piksel terdiri dari 786.432 angka, masing-masing bernilai 0–255.

Jadi, "membuat gambar" berarti **menghasilkan ratusan ribu angka** yang, jika disusun, membentuk gambar yang masuk akal dan sesuai perintah. Tugas ini jauh lebih sulit daripada menebak satu kata berikutnya.

## 33.2 Sejarah singkat pendekatan

| Pendekatan | Ide | Contoh | Status |
|---|---|---|---|
| **GAN** (2014) | Dua jaringan "bertanding": *generator* (pemalsu) vs *discriminator* (polisi). Pemalsu makin pintar memalsukan. | StyleGAN (wajah realistis) | Cepat, tapi sulit dilatih & kurang beragam |
| **VAE** (2013) | Memadatkan gambar menjadi kode kecil, lalu membangunnya kembali | — | Kini dipakai sebagai "kompresor" di dalam model difusi |
| **Diffusion** (2020–) | Belajar **menghapus noise** sedikit demi sedikit | Stable Diffusion, DALL·E 2/3, Imagen, Midjourney | **Standar utama saat ini** |
| **Diffusion Transformer / Flow matching** (2023–) | Diffusion yang memakai Transformer, dengan jalur dari noise ke gambar yang lebih langsung | SD3, FLUX, banyak model video | Generasi terbaru |
| **Autoregressive / native multimodal** | Gambar dipecah jadi token, LLM menebak token gambar berikutnya | Beberapa model multimodal terbaru | Berkembang pesat, unggul di mengikuti instruksi & teks dalam gambar |

## 33.3 Cara kerja difusi: seperti memahat patung

**Analogi:** seorang pemahat legendaris berkata, "Patungnya sudah ada di dalam batu; saya hanya membuang bagian yang tidak perlu." Model difusi bekerja dengan cara serupa: dimulai dari **noise acak** (seperti layar TV yang "bersemut"), lalu **noise dibuang** sedikit demi sedikit hingga tersisa sebuah gambar.

Bagaimana model belajar melakukannya? Justru dengan mempelajari kebalikannya:

1. **Proses maju (saat training):** ambil gambar asli, tambahkan noise sedikit demi sedikit sampai menjadi noise murni. Proses ini mudah dan tidak perlu dipelajari.
2. **Tugas model:** diberi gambar yang sudah tercampur noise dan informasi "ini langkah ke berapa", model harus **menebak noise apa yang ditambahkan**.
3. **Proses mundur (saat membuat gambar):** mulai dari noise murni, tebak noise-nya, kurangi sedikit, ulangi puluhan kali → muncul gambar baru.

![Proses maju menambah noise; proses mundur (yang dipelajari model) menghapusnya](../gambar/18-difusi-maju-mundur.png)

Mengapa hasilnya bisa berupa gambar **baru**, bukan sekadar salinan? Karena model belajar "seperti apa gambar yang wajar" dari jutaan contoh. Noise awal yang berbeda (ditentukan oleh **seed**) akan "dipahat" menjadi gambar yang berbeda.

## 33.4 Praktik 1: membuat model difusi dari nol

Agar bisa dilatih di laptop biasa dalam sekitar satu menit, "gambar" kita adalah titik-titik 2D yang membentuk **pola hati**. Prinsip, rumus, dan cara training-nya **sama persis** dengan Stable Diffusion; yang berbeda hanya ukuran datanya.

Kode lengkapnya ada di `kode/difusi_mini.py`. Berikut bagian terpentingnya:

```python
# Jadwal noise: berapa banyak noise di setiap langkah
T = 200
beta = torch.linspace(1e-4, 0.03, T)
alpha = 1 - beta
alpha_bar = torch.cumprod(alpha, 0)          # sisa sinyal asli setelah t langkah

def tambah_noise(x0, t):
    """Proses MAJU: x_t = √ᾱ·x0 + √(1-ᾱ)·noise"""
    noise = torch.randn_like(x0)
    ab = alpha_bar[t].unsqueeze(1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise, noise

# TRAINING — resepnya sangat sederhana:
for step in range(4001):
    x0 = data_hati(512)                       # data asli
    t = torch.randint(0, T, (512,))           # langkah acak
    xt, noise = tambah_noise(x0, t)           # beri noise
    loss = ((model(xt, t) - noise) ** 2).mean()   # model menebak noise-nya (MSE)
    opt.zero_grad(); loss.backward(); opt.step()

# SAMPLING (proses mundur): dari noise murni menjadi data
x = torch.randn(n, 2)
for t in reversed(range(T)):
    eps = model(x, torch.full((n,), t))                                  # tebak noise
    x = (x - beta[t] / (1 - alpha_bar[t]).sqrt() * eps) / alpha[t].sqrt()  # hapus sebagian
    if t > 0:
        x = x + beta[t].sqrt() * torch.randn_like(x)                     # sedikit acak
```

Jalankan:
```bash
python kode/difusi_mini.py
```

Hasilnya (dari menjalankan skrip ini):

![Model difusi buatan sendiri mengubah noise acak menjadi pola hati, langkah demi langkah](../gambar/18-difusi-mini-hasil.png)

Perhatikan: pada langkah 199, titik-titiknya benar-benar acak; menjelang langkah 0, pola hati mulai muncul. **Itulah yang terjadi pada setiap piksel** saat Stable Diffusion membuat gambar.

**Eksperimen:** ganti fungsi `data_hati` dengan pola lain (lingkaran, spiral, huruf), atau kurangi `T` menjadi 20. Apa yang terjadi pada kualitas hasilnya?

## 33.5 Dari contoh sederhana ke Stable Diffusion: komponen model sungguhan

![Alur latent diffusion: teks dipahami, noise dipahat di ruang laten, lalu diubah jadi piksel](../gambar/18-latent-diffusion.png)

| Komponen | Fungsi | Analogi |
|---|---|---|
| **Text encoder** (CLIP, T5) | Mengubah prompt menjadi vektor makna (Bab 12) | Penerjemah dari bahasa manusia ke bahasa model |
| **VAE** | Mengompres gambar 512×512×3 menjadi **laten** kecil, misalnya 64×64×4 (sekitar 48× lebih kecil), lalu mengembalikannya | Memahat di maket kecil dulu, baru diperbesar. Jauh lebih hemat. |
| **Denoiser** (U-Net atau DiT) | Menebak noise di ruang laten, **dipandu teks lewat cross-attention** | Si pemahat |
| **Scheduler / sampler** | Mengatur berapa banyak noise dihapus di setiap langkah (Euler, DPM++, dll.) | Ritme kerja pemahat |

Karena proses difusi terjadi di ruang laten yang kecil, pendekatan ini disebut **Latent Diffusion**. Inilah yang membuat Stable Diffusion bisa berjalan di GPU rumahan.

### Classifier-Free Guidance (CFG): seberapa patuh pada prompt
Saat sampling, model menebak noise **dua kali**: sekali dengan prompt, sekali tanpa prompt (atau dengan *negative prompt*). Selisih kedua tebakan itu lalu diperbesar:

```
noise_akhir = noise_tanpa_prompt + guidance_scale × (noise_dengan_prompt − noise_tanpa_prompt)
```

**Contoh angka** untuk satu nilai di ruang laten: tebakan tanpa prompt 0,2, tebakan dengan prompt 0,5, dan `guidance_scale` 7,5.
```
noise_akhir = 0,2 + 7,5 × (0,5 − 0,2) = 0,2 + 2,25 = 2,45
```
Selisih 0,3 adalah "arah yang dibawa prompt", dan CFG memperbesarnya 7,5 kali. Dengan skala 1, hasilnya 0,5 (sama dengan tebakan dengan prompt, tanpa penguatan). Karena model dijalankan dua kali di setiap langkah, CFG membuat generasi kira-kira dua kali lebih lambat.

- `guidance_scale` rendah (1–3): hasil lebih bebas dan alami, tetapi kurang patuh pada prompt.
- Sedang (5–8): seimbang (umum dipakai untuk SD 1.5/SDXL).
- Terlalu tinggi (>12): warna berlebihan dan gambar tampak "gosong".
- **Negative prompt** berisi hal-hal yang ingin dihindari ("buram, jari berlebih, teks, watermark").

Catatan: model "turbo/distilled" (misalnya SDXL-Turbo, FLUX.1-schnell) dilatih untuk 1–4 langkah dan biasanya dipakai **tanpa** CFG (`guidance_scale=0`).

## 33.6 Praktik 2: membuat gambar dengan model sungguhan (diffusers)

Pustaka **diffusers** dari Hugging Face adalah cara standar untuk memakai model gambar di Python.

```bash
pip install -U diffusers transformers accelerate safetensors
```

### Paling cepat: SDXL-Turbo (1 langkah)
```python
import torch
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16"
).to("cuda")                                  # GPU NVIDIA ~8 GB; Mac: .to("mps")

gambar = pipe(
    prompt="a ginger cat riding a becak in a busy Yogyakarta street, watercolor painting",
    num_inference_steps=1, guidance_scale=0.0,
).images[0]
gambar.save("kucing_becak.png")
```

### Kualitas lebih tinggi: model standar dengan pengaturan lengkap
```python
from diffusers import AutoPipelineForText2Image
import torch

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, variant="fp16"
).to("cuda")
pipe.enable_model_cpu_offload()               # hemat VRAM (opsional, sebagai pengganti .to("cuda"))

generator = torch.Generator("cuda").manual_seed(42)   # seed sama → gambar sama (bisa diulang)
gambar = pipe(
    prompt="traditional Indonesian wooden house in Toraja, golden hour, cinematic photo, 35mm",
    negative_prompt="blurry, low quality, text, watermark, deformed",
    num_inference_steps=30,                   # 20–40 umum
    guidance_scale=7.0,                       # CFG
    width=1024, height=1024,                  # SDXL dilatih di 1024×1024
    generator=generator,
).images[0]
gambar.save("rumah_toraja.png")
```

> **Pilihan model berubah cepat.** Selain keluarga Stable Diffusion, ada FLUX, SD3.x, dan banyak model terbuka lain. Periksa halaman model di Hugging Face untuk mengetahui ukuran, kebutuhan VRAM, kode contoh, dan **lisensi** (beberapa model melarang penggunaan komersial).

### Tanpa GPU?
- **Google Colab** (GPU T4 gratisnya cukup untuk SD 1.5 / SDXL-Turbo).
- **Aplikasi lokal tanpa kode:** ComfyUI (alur kerja berbentuk node), Stable Diffusion WebUI Forge, InvokeAI, Draw Things (Mac/iPhone).
- **API berbayar** dari berbagai penyedia model gambar.

## 33.7 Lebih dari text-to-image

| Teknik | Fungsi | Pipeline diffusers |
|---|---|---|
| **Image-to-image** | Ubah gambar yang ada sesuai prompt (sketsa → lukisan) | `AutoPipelineForImage2Image` (parameter `strength` 0–1: seberapa banyak diubah) |
| **Inpainting** | Ganti bagian tertentu saja (dengan *mask*) | `AutoPipelineForInpainting` |
| **Outpainting** | Memperluas gambar ke luar bingkai | inpainting dengan kanvas diperbesar |
| **ControlNet** | Mengunci **komposisi/pose/garis** dari gambar acuan (pose tubuh, tepi, kedalaman) | `ControlNetModel` + pipeline ControlNet |
| **IP-Adapter** | Memakai **gambar** sebagai "prompt" gaya/wajah | `pipe.load_ip_adapter(...)` |
| **LoRA gambar** | Menambah gaya/karakter/objek baru dengan file kecil (Bab 28, prinsip sama) | `pipe.load_lora_weights(...)` |
| **Upscaling** | Memperbesar resolusi | model super-resolution, misal Real-ESRGAN |
| **Editing dengan instruksi** | "Ubah langitnya jadi senja" | model edit berbasis instruksi |

Contoh image-to-image:
```python
from diffusers import AutoPipelineForImage2Image
from diffusers.utils import load_image

pipe = AutoPipelineForImage2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float16).to("cuda")
awal = load_image("sketsa_saya.png").resize((512, 512))
hasil = pipe("a colorful batik-style illustration of a hornbill bird",
             image=awal, strength=0.6, num_inference_steps=2, guidance_scale=0.0).images[0]
hasil.save("rangkong_batik.png")
```
(Untuk model turbo, `num_inference_steps × strength` harus ≥ 1.)

## 33.8 Melatih gaya atau objek sendiri (LoRA / DreamBooth)

Ingin model bisa menggambar **produkmu**, **maskot usahamu**, atau **gaya ilustrasimu sendiri**? Latih LoRA gambar dengan 10–30 foto.

Langkah umum:

1. Kumpulkan 10–30 gambar berkualitas dengan sudut dan latar yang beragam, serta ukuran yang seragam (misalnya 1024×1024).
2. Beri keterangan (caption) pada setiap gambar dan sertakan kata pemicu yang unik, misalnya `foto produk sks_kopiku di atas meja kayu`.
3. Latih dengan skrip resmi diffusers, yaitu `train_dreambooth_lora_sdxl.py` di folder `examples/dreambooth`, atau alat seperti kohya_ss / OneTrainer / layanan cloud.
4. Muat hasilnya:
```python
pipe.load_lora_weights("folder_lora_saya")
gambar = pipe("foto produk sks_kopiku di pantai Bali, cahaya pagi").images[0]
```

Gunakan hanya foto yang **kamu miliki haknya**, dan jangan melatih wajah orang tanpa izin mereka.

## 33.9 Cara menulis prompt gambar

Struktur yang efektif:

| Unsur | Contoh |
|---|---|
| **Subjek** | seorang penari Bali, secangkir kopi tubruk |
| **Aksi / pose** | sedang menari, mengepul hangat |
| **Lingkungan / latar** | di pura saat matahari terbenam, di meja warung kayu |
| **Gaya / medium** | foto sinematik, cat air, ilustrasi vektor datar, 3D render, wayang |
| **Komposisi & kamera** | close-up, wide shot, sudut rendah, lensa 85mm, bokeh |
| **Cahaya & warna** | golden hour, lampu neon, palet pastel |
| **Kualitas** | detail tinggi, tajam (lebih berpengaruh di model lama) |

Tips:

- Banyak model terbuka lebih paham **bahasa Inggris**. Jika hasil dari prompt berbahasa Indonesia kurang baik, minta LLM menerjemahkan sekaligus memperkaya prompt-mu.
- Ubah **satu hal setiap kali** dan gunakan seed yang sama agar hasilnya bisa dibandingkan.
- Teks di dalam gambar (tulisan di papan nama) masih sering salah pada model lama; model generasi baru jauh lebih baik.

## 33.10 Etika dan hukum gambar AI

- **Deepfake & orang nyata:** jangan membuat gambar yang menipu atau merugikan orang sungguhan (tokoh publik maupun pribadi), apalagi konten intim tanpa izin. Di banyak negara, termasuk Indonesia, perbuatan ini bisa melanggar hukum.
- **Hak cipta dan gaya seniman:** meniru karya tertentu atau karakter berhak cipta untuk tujuan komersial berisiko secara hukum. Hormati seniman.
- **Transparansi:** beri tanda pada gambar buatan AI jika dipakai dalam konteks yang bisa menyesatkan (berita, iklan). Standar seperti **C2PA (Content Credentials)** dan watermark tak terlihat mulai banyak dipakai.
- **Lisensi model:** cek apakah boleh untuk keperluan komersial.

## 33.11 Alur kerja praktis membuat gambar yang bagus

Profesional jarang mendapat gambar sempurna dalam sekali coba. Alur yang umum:

1. **Eksplorasi cepat:** resolusi kecil, langkah sedikit, buat 8–16 variasi dengan seed berbeda.
2. **Pilih komposisi terbaik**, catat seed-nya.
3. **Perhalus prompt** dengan seed yang sama, agar hanya detail yang berubah.
4. **Perbaiki bagian yang salah** (tangan, wajah, teks) dengan **inpainting** (33.7).
5. **Kendalikan pose/komposisi** dengan ControlNet bila perlu (33.7).
6. **Perbesar resolusi** dengan upscaler (misalnya img2img dengan strength rendah 0,2–0,35, atau model upscaler khusus).
7. **Sentuhan akhir** di aplikasi edit foto (warna, crop, teks). Teks dan logo sebaiknya ditambahkan manual karena model gambar sering salah eja.

| Masalah | Penyebab umum | Solusi |
|---|---|---|
| Gambar buram/kotor | Langkah terlalu sedikit | Tambah langkah atau ganti scheduler |
| Warna terlalu tajam, "gosong" | CFG terlalu tinggi | Turunkan ke 5–7 |
| Prompt diabaikan sebagian | Prompt terlalu panjang/bertentangan | Prioritaskan unsur utama di depan, kurangi detail |
| Tangan/jari aneh | Kelemahan umum model | Inpainting, ControlNet pose, model yang lebih baru |
| Hasil selalu mirip | Seed sama | Ubah atau acak seed |

## Latihan Bab 33

1. Jalankan `difusi_mini.py`. Ubah `T` menjadi 20 dan 1000. Bandingkan hasil dan waktunya.
2. Di Google Colab, buat gambar dengan SDXL-Turbo. Pakai seed yang sama, ubah hanya satu kata di prompt. Amati perubahannya.
3. Bandingkan `guidance_scale` 2, 7, dan 15 pada model SDXL base.
4. Gunakan image-to-image untuk mengubah sketsa tanganmu menjadi ilustrasi berwarna.
5. Hitung prediksi akhir CFG jika prediksi tanpa prompt 0,1, dengan prompt 0,3, dan skala 5. Bagaimana jika skalanya 1?

**Intinya Bab 33:** Model difusi belajar menghapus noise. Untuk membuat gambar, model "memahat" noise acak menjadi gambar, dipandu oleh teks melalui text encoder dan cross-attention, di ruang laten yang dikompres oleh VAE. Seed, jumlah langkah, dan guidance scale adalah pengaturan utama yang bisa kamu ubah.
