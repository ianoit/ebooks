# Bab 13 — Cara Kerja Large Language Model (LLM)

> **Tingkat:** Pemula–Menengah · **Prasyarat:** Bab 12 (gambaran umumnya bisa dibaca setelah Bab 1) · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** ya

## 13.1 LLM dalam satu kalimat

> LLM adalah model Transformer berukuran sangat besar yang dilatih untuk satu tugas sederhana: **menebak token berikutnya**.

Hanya itu. Namun, ketika tugas sederhana ini dilatih dengan **triliunan token** pada model dengan **miliaran parameter**, muncul kemampuan yang mengejutkan: menjawab pertanyaan, menulis kode, menerjemahkan, bernalar.

**Analogi:** bayangkan fitur *autocomplete* di keyboard ponselmu, tetapi dilatih dengan hampir semua buku, situs, dan kode yang ada. Agar bisa menebak kata berikutnya dengan tepat, ia "terpaksa" mempelajari tata bahasa, pengetahuan umum, logika, bahkan gaya penulisan.

## 13.2 Cara LLM menghasilkan teks (generasi autoregresif)

![LLM menghasilkan teks satu token per langkah](../gambar/08-generasi-token.png)

Model menghasilkan **satu token per langkah**, menambahkannya ke input, lalu mengulang. Itulah sebabnya jawaban chatbot muncul kata demi kata.

### Strategi memilih token (decoding / sampling)

| Parameter | Arti | Efek |
|---|---|---|
| **Greedy** | Selalu ambil probabilitas tertinggi | Konsisten, tetapi bisa membosankan atau berulang |
| **Temperature** | "Suhu", yaitu pengatur tingkat keacakan | 0 = sangat konsisten; 0.7 = seimbang; >1 = lebih acak dan kreatif |
| **Top-k** | Hanya pilih dari k token teratas | Membuang pilihan yang kurang masuk akal |
| **Top-p (nucleus)** | Pilih dari token teratas yang total probabilitasnya p (misal 0.9) | Lebih fleksibel daripada top-k |
| **Max tokens** | Batas panjang jawaban | — |
| **Repetition penalty** | Memberi penalti pada token yang sudah muncul | Mengurangi pengulangan |

**Temperature** sebenarnya membagi logits sebelum softmax: `softmax(logits / T)`. T kecil → peluang token teratas makin besar (pilihan makin pasti). T besar → peluang semua token makin merata (pilihan makin acak).

```python
import numpy as np
logits = np.array([3.0, 2.0, 0.5])
for T in [0.2, 1.0, 2.0]:
    p = np.exp(logits / T); p /= p.sum()
    print(T, np.round(p, 3))
```

**Panduan praktis:** pakai temperature rendah

### Contoh top-k dan top-p dengan angka

> **Boleh dilewati saat pertama membaca.** Cukup pahami ide temperature, top-k, dan top-p di atas.

Misalkan setelah softmax, 5 token teratas punya peluang: **0,50 · 0,20 · 0,15 · 0,10 · 0,05**.

- **Top-k = 2:** hanya token pertama dan kedua yang boleh dipilih. Peluangnya dinormalisasi ulang: 0,50 ÷ 0,70 ≈ 0,71 dan 0,20 ÷ 0,70 ≈ 0,29.
- **Top-p = 0,9:** ambil token teratas sampai total peluangnya mencapai 0,9. Jumlah kumulatifnya 0,50 → 0,70 → 0,85 → **0,95**, jadi 4 token pertama yang boleh dipilih. Jika distribusinya "tajam" (satu token sangat dominan), top-p otomatis memilih sedikit token; jika distribusinya rata, ia memilih lebih banyak. Itulah mengapa top-p disebut lebih adaptif.

Dalam praktik, kombinasi yang umum adalah `temperature` 0,7 dengan `top_p` 0,9 untuk percakapan, atau `temperature` 0 untuk hasil yang konsisten.
 (0–0.3) untuk tugas faktual, ekstraksi data, atau kode; temperature lebih tinggi (0.7–1.0) untuk menulis kreatif atau brainstorming.

## 13.3 Context window: "ingatan jangka pendek" LLM

LLM hanya bisa "melihat" sejumlah token tertentu sekaligus, disebut **context window** (misalnya 8 ribu, 128 ribu, sampai jutaan token pada model tertentu). Semua isi percakapan (instruksi sistem, riwayat chat, dokumen, jawaban) harus muat di sini.

- LLM **tidak punya ingatan** antar percakapan secara bawaan. Aplikasi chat bisa "mengingat" karena **mengirim ulang** seluruh riwayat percakapan setiap kali kamu mengirim pesan.
- Jika percakapan melebihi batas, bagian lama harus dipotong atau diringkas.
- Itulah salah satu alasan **RAG** (Bab 20) diperlukan: kita tidak bisa memasukkan seluruh dokumen perusahaan ke dalam konteks, jadi kita hanya mengambil bagian yang relevan.


### Berapa banyak teks yang muat di konteks?

Sebagai gambaran kasar untuk teks bahasa Indonesia (jumlah token per kata berbeda antar tokenizer):

| Panjang konteks | Kira-kira setara dengan |
|---|---|
| 4.000 token | ±5–8 halaman teks |
| 32.000 token | ±50 halaman (satu laporan panjang) |
| 128.000 token | ±200 halaman (satu buku tipis) |
| 1.000.000 token | ±1.500 halaman (beberapa buku) |

Konteks panjang memang praktis, tetapi ada harganya:

- **Biaya & kecepatan:** semakin panjang input, semakin mahal dan lambat (ingat, biaya attention tumbuh kuadrat terhadap panjang teks, Bab 12.8).
- **"Hilang di tengah" (lost in the middle):** banyak model lebih baik mengingat informasi di **awal dan akhir** konteks daripada di bagian tengah. Letakkan instruksi penting di awal atau akhir prompt.
- **Konteks ≠ ingatan permanen:** semua isi konteks hilang begitu percakapan baru dimulai.

## 13.4 Tiga tahap membuat LLM menjadi chatbot

![Tiga tahap membuat LLM menjadi chatbot](../gambar/08-tiga-tahap.png)

### Tahap 1: Pretraining
- Data: triliunan token dari web, buku, kode, dan artikel ilmiah yang sudah dibersihkan dan disaring.
- Tugas: menebak token berikutnya (self-supervised).
- Hasil: **base model**, yang tahu banyak hal tetapi belum terbiasa mengikuti instruksi. Jika kamu bertanya "Apa ibu kota Prancis?", base model mungkin malah melanjutkan dengan pertanyaan lain, seperti sedang menulis daftar soal kuis.
- Biaya: ribuan GPU selama berminggu-minggu sampai berbulan-bulan.

### Tahap 2: Supervised Fine-Tuning (SFT) / Instruction Tuning
- Data: puluhan ribu sampai jutaan contoh pasangan **instruksi → jawaban yang baik**, yang ditulis manusia atau dihasilkan model lain lalu diseleksi.
- Hasil: **instruct/chat model** yang paham format percakapan dan mengikuti perintah.

### Tahap 3: Preference tuning (penyelarasan / alignment)
- **RLHF (Reinforcement Learning from Human Feedback)**: manusia membandingkan beberapa jawaban ("A lebih baik dari B"). Dari data ini dilatih **reward model** (model penilai). Lalu LLM dilatih dengan reinforcement learning (misalnya PPO) agar mendapat skor tinggi dari reward model.
- **DPO (Direct Preference Optimization)**: cara lebih sederhana yang langsung belajar dari pasangan "jawaban dipilih vs ditolak" tanpa reward model terpisah.
- **RLAIF / Constitutional AI**: umpan balik diberikan oleh AI berdasarkan seperangkat prinsip tertulis.
- Hasil: model yang lebih membantu, jujur, dan menghindari jawaban berbahaya.

### Tambahan: model penalaran (reasoning models)
Generasi model terbaru dilatih (sering dengan reinforcement learning pada soal yang jawabannya bisa dicek, misalnya matematika & kode) untuk **"berpikir dulu"**, yaitu menuliskan langkah-langkah penalaran sebelum menjawab. Cara ini meningkatkan kemampuan pada soal sulit, dengan konsekuensi memakai lebih banyak token dan waktu.

## 13.5 Chat template: bagaimana percakapan dikirim ke model

Model hanya menerima satu deretan token. Percakapan yang melibatkan beberapa peran diubah menjadi teks dengan **token khusus**, misalnya (format bervariasi antar model):

```
<|system|>Kamu asisten yang ramah.<|end|>
<|user|>Halo, siapa namamu?<|end|>
<|assistant|>
```

Model lalu melanjutkan setelah `<|assistant|>`. Setiap keluarga model punya format sendiri. Di Hugging Face, ini ditangani otomatis oleh `tokenizer.apply_chat_template(...)` (lihat Bab 17). **Memakai template yang salah saat fine-tuning atau inferensi adalah penyebab bug yang sangat umum.**

Peran yang umum:

- **system**: instruksi umum, kepribadian, dan aturan.
- **user**: pesan pengguna.
- **assistant**: jawaban model.
- **tool**: hasil dari pemanggilan alat (Bab 21).

## 13.6 Ukuran model, memori, dan biaya

**Berapa memori yang dibutuhkan untuk menjalankan model?** Perkiraan kasarnya:

```
memori (GB) ≈ jumlah parameter (miliar) × byte per parameter
```

| Presisi | Byte/parameter | Model 7B | Model 70B |
|---|---|---|---|
| FP32 | 4 | ~28 GB | ~280 GB |
| FP16 / BF16 | 2 | ~14 GB | ~140 GB |
| INT8 | 1 | ~7 GB | ~70 GB |
| INT4 (4-bit) | 0.5 | ~3.5–4 GB | ~35–40 GB |

Tambahkan sekitar 10–30% untuk **KV cache** (memori untuk konteks) dan kebutuhan lainnya. Untuk **training penuh**, kebutuhan memori bisa 4–8 kali lebih besar (karena gradien dan state optimizer), itulah sebabnya teknik seperti **LoRA/QLoRA** (Bab 28) sangat populer.

### KV cache

> **Boleh dilewati saat pertama membaca.** Detail teknis ini dibahas lagi di Bab 15 dan 25 saat dibutuhkan.

Saat menghasilkan token baru, model tidak perlu menghitung ulang Key dan Value untuk token-token sebelumnya; hasilnya disimpan di **KV cache**. Cara ini mempercepat generasi, tetapi memakan memori yang terus bertambah seiring panjangnya konteks.

## 13.7 Mixture of Experts (MoE)

> **Boleh dilewati saat pertama membaca.** Pengetahuan arsitektur ini tidak dibutuhkan untuk memakai LLM.

Beberapa model besar (misalnya Mixtral, DeepSeek-V3, Qwen-MoE, dan banyak model terbaru) memakai **MoE**: lapisan feed-forward dipecah menjadi banyak "ahli" (experts), dan sebuah **router** memilih hanya beberapa ahli untuk setiap token.

**Analogi:** rumah sakit dengan banyak dokter spesialis; setiap pasien hanya ditangani 2 dokter yang relevan, bukan semua.

Akibatnya, model bisa memiliki total parameter yang sangat besar, tetapi biaya komputasi per token tetap kecil (hanya sebagian parameter yang "aktif"). Catatan: semua parameter tetap harus dimuat di memori.

## 13.8 Mengapa LLM berhalusinasi?

LLM dilatih untuk menghasilkan teks yang **terdengar masuk akal**, bukan teks yang **dijamin benar**. Ia tidak "mencari di database"; ia menebak token berikutnya berdasarkan pola. Jika polanya lemah (misalnya fakta langka, angka spesifik, atau kejadian setelah data training dikumpulkan), ia tetap akan menghasilkan jawaban yang terdengar meyakinkan.

**Cara mengurangi halusinasi:**

- **RAG**: sertakan dokumen sumber di dalam konteks (Bab 20).
- Minta model mengutip sumber dan berkata "tidak tahu" jika tidak ada di sumber.
- Gunakan temperature rendah untuk tugas faktual.
- Verifikasi dengan alat (pencarian, kalkulator, eksekusi kode) — Bab 21.
- Evaluasi sistematis (Bab 40).

## 13.9 Model tertutup vs terbuka

| | Model tertutup (API) | Model terbuka (open-weight) |
|---|---|---|
| Contoh | Claude, GPT, Gemini | Llama, Qwen, Mistral, Gemma, DeepSeek, Phi |
| Cara pakai | Lewat API berbayar | Unduh bobotnya, jalankan sendiri |
| Kelebihan | Biasanya paling pintar, tanpa urusan server | Kontrol penuh, privasi data, bisa di-fine-tune & dimodifikasi bebas |
| Kekurangan | Data dikirim ke penyedia, biaya per token, tidak bisa diubah bobotnya | Butuh GPU/server, perlu keahlian teknis |

Perhatikan **lisensi** model terbuka: ada yang sangat bebas (Apache 2.0, MIT), ada pula yang membatasi pemakaian komersial atau memiliki syarat tertentu. Selalu baca *model card* dan lisensinya.


## 13.10 Scaling laws: mengapa model terus diperbesar

> **Boleh dilewati saat pertama membaca.** Dibahas lebih lengkap di Bab 31 dan 32.

Para peneliti menemukan pola yang cukup konsisten: **loss turun secara teratur** ketika tiga hal diperbesar bersama-sama: **jumlah parameter**, **jumlah data**, dan **komputasi**. Pola ini disebut **scaling laws**.

Beberapa pelajaran penting dari scaling laws:

- Model besar yang dilatih dengan **data terlalu sedikit** itu boros. Riset terkenal (sering disebut "Chinchilla") menunjukkan bahwa untuk anggaran komputasi tertentu, jumlah token latihan sebaiknya kira-kira **20 kali** jumlah parameter. Model modern bahkan sering dilatih jauh melebihi rasio itu agar model kecil menjadi sangat kuat dan murah dijalankan.
- Beberapa kemampuan (misalnya mengikuti instruksi rumit atau penalaran bertahap) tampak "muncul" ketika model mencapai ukuran tertentu. Namun, sebagian peneliti berpendapat kemampuan itu sebenarnya membaik bertahap dan hanya terlihat "tiba-tiba" karena cara pengukurannya.
- Saat ini peningkatan tidak hanya datang dari memperbesar model saat training, tetapi juga dari **komputasi saat menjawab** (*test-time compute*): membiarkan model "berpikir" lebih lama sebelum menjawab (model penalaran, Bab 13.4).

## 13.11 Di mana LLM "menyimpan" pengetahuannya?

> **Boleh dilewati saat pertama membaca.** Pendalaman yang menarik; boleh dibaca nanti.

LLM tidak punya database fakta. Pengetahuannya **tersebar** dalam miliaran bobot, terutama di lapisan feed-forward. Penelitian interpretability menemukan bahwa:

- Beberapa neuron atau kombinasi neuron aktif untuk konsep tertentu (misalnya "kota di Indonesia" atau "kode Python").
- Satu neuron sering terlibat dalam **banyak** konsep sekaligus (*superposition*), sehingga sulit dibaca langsung.
- Teknik seperti *sparse autoencoder* mencoba "mengurai" aktivasi menjadi ribuan fitur yang lebih mudah dipahami manusia (Bab 29.10).

Konsekuensi praktisnya:

- Pengetahuan LLM **tidak bisa diperbarui** semudah mengedit database. Untuk informasi yang sering berubah, gunakan RAG (Bab 20).
- LLM lebih andal untuk pengetahuan yang **sering muncul** di data latihnya, dan lebih sering keliru untuk fakta yang langka, angka spesifik, atau kejadian lokal.

## 13.12 Hal-hal yang sering disalahpahami tentang LLM

| Salah paham | Yang sebenarnya |
|---|---|
| "LLM mencari jawaban di internet." | LLM biasa hanya memakai pengetahuan dari data latihnya. Ia baru bisa mengakses internet jika diberi **alat** pencarian (Bab 21). |
| "LLM mengingat percakapan kita kemarin." | Tidak secara bawaan. Aplikasi bisa menyimpan dan mengirim ulang riwayat atau ringkasan percakapan sebagai fitur "memori". |
| "Kalau saya bilang 'jangan berhalusinasi', masalah selesai." | Instruksi membantu, tetapi cara paling efektif adalah memberi sumber yang benar (RAG) dan memverifikasi hasilnya. |
| "Jawaban yang sama selalu keluar untuk pertanyaan yang sama." | Dengan temperature > 0, jawaban bisa berbeda setiap kali. |
| "Model tahu tanggal hari ini." | Model hanya tahu apa yang ada di data latihnya, kecuali aplikasi memberitahukan tanggal di prompt. |

## Latihan Bab 13

1. Jalankan kode temperature di 13.2 dengan T = 0.01. Apa yang terjadi? Mengapa hasilnya setara dengan greedy?
2. Hitung perkiraan memori untuk menjalankan model 13B di BF16 dan 4-bit.
3. Jelaskan perbedaan base model dan instruct model. Mengapa base model kurang cocok langsung dipakai sebagai chatbot?
4. Dengan peluang token 0,40 · 0,30 · 0,20 · 0,10, token mana saja yang boleh dipilih jika top-p = 0,8? Dan jika top-k = 3?
5. Sebuah model 8B dilatih dengan 15 triliun token. Berapa kali lipat rasio "20 token per parameter"?

**Intinya Bab 13:** LLM adalah model penebak token berikutnya yang berukuran sangat besar. LLM dibuat melalui tahap pretraining → SFT → preference tuning. Ia bekerja dalam batas context window dan bisa berhalusinasi, jadi perlu dibantu dengan RAG, alat, dan evaluasi.
