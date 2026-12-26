# Pendahuluan: Cara Memakai Buku Ini

Selamat datang! Buku ini adalah panduan untuk memahami **Kecerdasan Buatan (Artificial Intelligence / AI)** dari nol hingga mampu membuat, melatih, memodifikasi, dan memakai model AI sendiri.

Bahasanya sengaja dibuat sesederhana mungkin. Setiap istilah teknis dijelaskan dengan **analogi sehari-hari** terlebih dahulu, baru kemudian penjelasan teknisnya, lalu **contoh kode** yang bisa langsung dicoba.

## Untuk siapa buku ini?

- Kamu yang penasaran bagaimana sebenarnya AI bekerja, **termasuk yang belum pernah memrogram sama sekali**.
- Programmer yang ingin beralih ke bidang AI atau menambah keahlian di bidang ini.
- Mahasiswa yang ingin memiliki dasar yang kuat sebelum mempelajari materi kuliah yang lebih berat.
- Pembuat aplikasi yang ingin menambahkan fitur AI (chatbot, pencarian pintar, ringkasan dokumen, dan lain-lain).

## Bekal yang dibutuhkan

| Bekal | Wajib? | Keterangan |
|---|---|---|
| Bisa memakai komputer | Ya | Membuka aplikasi, menyimpan berkas, mengetik. Cara memakai terminal dijelaskan di Bab 2 |
| Dasar pemrograman | Tidak | Bab 3 mengajarkan Python dari nol, untuk yang belum pernah membuat program |
| Matematika SMA | Membantu | Bab 5 menjelaskan matematika yang dibutuhkan dengan bahasa sederhana, dan bagian yang berat boleh dilewati dulu |
| GPU (kartu grafis) | Tidak | Hampir semua contoh bisa dijalankan di CPU atau di Google Colab yang gratis |

## Peta isi buku

Buku ini terdiri dari 48 bab (ditambah pendahuluan ini, glosarium, dan lampiran kunci jawaban) yang dikelompokkan menjadi sembilan bagian. Ibaratnya menyelam: makin ke belakang, makin dalam materinya.

| Bagian | Bab | Isi |
|---|---|---|
| **1. Fondasi** | 1–5 | Apa itu AI, menyiapkan lingkungan kerja, Python dari nol, Python untuk AI, matematika yang dibutuhkan |
| **2. Machine Learning & Deep Learning** | 6–11 | ML klasik, jaringan saraf dari nol, PyTorch, computer vision, prediksi deret waktu, sistem rekomendasi |
| **3. Bahasa & Transformer** | 12–15 | NLP dan Transformer, cara kerja LLM, membuat Mini-GPT sendiri, GPU & perangkat keras |
| **4. Memakai LLM dengan Cerdas** | 16–26 | Ollama, Hugging Face, prompt engineering, embedding, RAG & context engineering, AI agent, memori AI, MCP, guardrails, AI di komputer spesifikasi rendah, AI multibahasa & bahasa Indonesia |
| **5. Melatih & Mengubah Model** | 27–32 | Teknik training, fine-tuning, modifikasi model, reinforcement learning & RLHF, membuat model semakin cerdas, rahasia di balik model frontier seperti Opus, Sonnet, dan Astra |
| **6. AI Generatif & Multimodal** | 33–39 | AI pembuat gambar, suara & musik, video, kode program, query, AI yang bisa melihat, dan cara AI membaca file, audio, serta video |
| **7. Menuju Produksi** | 40–44 | Evaluasi, explainable AI, deployment, AI di ponsel & perangkat kecil, data & MLOps |
| **8. Tanggung Jawab** | 45–46 | Etika, keamanan, dan regulasi; keamanan aplikasi AI dari sudut pandang penyerang |
| **9. Penutup** | 47–48 | Proyek akhir aplikasi AI utuh, peta jalan belajar, lalu glosarium dan lampiran kunci jawaban |

## Jalur Pemula: 16 bab inti

Buku ini tebal, tetapi kamu **tidak perlu membaca semuanya** untuk bisa membuat aplikasi AI pertamamu. Jika kamu pemula, ikuti 16 bab inti berikut secara berurutan. Totalnya sekitar 46 jam belajar, atau 6–8 minggu jika belajar sekitar satu jam sehari.

| Tahap | Bab | Setelah tahap ini kamu bisa... |
|--------|------|--------------|
| **1. Kenalan & persiapan** | 1, 2 | Menjelaskan apa itu AI, dan komputermu siap dipakai |
| **2. Bisa memrogram** | 3, 4 | Membuat program kasir sederhana dan mengolah data tabel dengan pandas |
| **3. Paham cara mesin belajar** | 5 (bagian wajib saja), 6, 7, 8 | Melatih model pertamamu dan memahami apa yang terjadi saat model "belajar" |
| **4. Paham dan memakai LLM** | 13, 16, 18 | Menjalankan chatbot di komputer sendiri dan menulis prompt yang baik |
| **5. Aplikasi AI pertama** | 19, 20, 21, 24 | Membuat chatbot yang menjawab dari dokumenmu sendiri, bisa memakai alat, dan dilengkapi pengaman |
| **6. Proyek akhir** | 47 | Menggabungkan semuanya menjadi satu aplikasi utuh |

Setelah menyelesaikan jalur ini, pilih bab lain sesuai minatmu memakai jalur di bawah, atau buka Bab 48 (peta jalan belajar).

**Mengapa urutannya begini?** Setiap bagian memakai bekal dari bagian sebelumnya. Python diajarkan dari nol (Bab 3) dan sebelum matematika, agar contoh hitungan bisa langsung kamu coba dengan kode. Bab 2 menyiapkan semua alat lebih dulu, agar setiap kode di bab berikutnya bisa langsung dijalankan. Bab GPU diletakkan setelah Mini-GPT: saat itu kamu sudah pernah melatih model sendiri dan sudah tahu isi sebuah LLM, sehingga lebih mudah memahami mengapa model butuh memori dan bandwidth sebesar itu. Bab multibahasa diletakkan di akhir bagian "Memakai LLM", karena pembahasannya memakai tokenizer, embedding, dan RAG yang sudah kamu pelajari. Setelah memahami cara kerja LLM, kamu belajar **memakai** LLM lebih dulu (Ollama, prompt, RAG, agen, MCP), karena cara ini paling cepat menghasilkan sesuatu yang berguna. Baru setelah itu kamu belajar **melatih dan mengubah** model, yang memang biasanya baru diperlukan jika prompt dan RAG belum cukup. Di bagian AI generatif, suara dibahas sebelum video karena video yang lengkap membutuhkan narasi dan musik.

Setiap konsep penting dilengkapi **analogi**, **contoh angka yang dihitung langkah demi langkah**, **diagram atau grafik**, **kode yang bisa langsung dijalankan** beserta penjelasan baris per baris, serta **kesalahan yang umum terjadi**. Banyak program praktik (Mini-GPT, ramalan penjualan menjelang Lebaran, sistem rekomendasi, chatbot dengan memori, pengaman aplikasi AI, pembaca berkas universal, explainable AI, proyek akhir aplikasi lengkap, pengukur kecepatan CPU vs GPU, kalkulator memori model, eksperimen "model makin cerdas", model difusi dari nol, CNN pengenal angka, Q-learning & RLHF mini, musik dari nol, AI penulis kode, Text-to-SQL, server MCP, pipeline MLOps) sengaja dibuat agar bisa berjalan di laptop biasa tanpa GPU.

### Jalur membaca yang disarankan

- **Pemula total:** ikuti **Jalur Pemula** di atas.
- **Sudah bisa Python dan ingin cepat membuat aplikasi LLM:** Bab 1 → 2 → 8 → 12–13 → 16–24 → 42 → 46 → 47, lalu kembali ke bab lain sesuai kebutuhan.
- **Hanya punya laptop biasa dan ingin menjalankan AI sendiri:** Bab 2 → 15 → 16 → 18 → 20 → 25 → 43.
- **Ingin melatih dan memodifikasi model:** Bab 5 → 6–8 → 12–14 → 17 → 27–32 → 40.
- **Ingin memakai AI untuk bisnis (data penjualan, rekomendasi, dokumen):** Bab 6 → 10 → 11 → 20 → 39 → 47.
- **Ingin fokus AI generatif (gambar, suara, video):** Bab 1 → 2 → 7–8 → 12 → 33–39.
- **Penasaran mengapa model seperti Claude atau GPT begitu cerdas:** Bab 12–14 → 30–32.

## Cara belajar yang disarankan

1. **Ikuti Jalur Pemula** jika kamu benar-benar pemula. Setiap bab di jalur itu dibangun di atas bab sebelumnya.
2. **Ketik ulang kodenya**, jangan hanya disalin-tempel. Mengetik sendiri membuat materi lebih mudah diingat.
3. **Bereksperimen dengan angka-angkanya.** Setelah kode berjalan, coba ganti nilai *learning rate*, jumlah data, atau ukuran model, lalu perhatikan apa yang berubah. Dari sinilah pemahaman yang sesungguhnya muncul.
4. **Kerjakan latihan di akhir bab.** Latihannya pendek tapi penting. Jawaban dan petunjuknya ada di **Lampiran — Kunci Jawaban Latihan** di akhir buku. Cocokkan setelah kamu mencoba sendiri.
5. **Jangan takut bingung.** Bingung adalah tanda kamu sedang belajar hal baru. Lanjutkan saja; biasanya bagian yang membingungkan akan menjadi jelas beberapa bab kemudian.


## Kalau macet, lakukan ini

Setiap orang yang belajar AI pasti pernah macet. Berikut urutan langkah yang biasa dilakukan para praktisi:

1. **Baca pesan error dari bawah ke atas.** Baris terakhir biasanya menyebut jenis kesalahannya (misalnya `ModuleNotFoundError`, `RuntimeError: shape mismatch`), sedangkan baris-baris di atasnya menunjukkan di mana kesalahan terjadi.
2. **Cetak bentuk (`.shape`) dan isi data** di titik yang bermasalah. Sebagian besar error di AI berasal dari bentuk data yang tidak sesuai.
3. **Perkecil masalahnya.** Coba dengan data sangat sedikit atau model sangat kecil sampai kodenya berjalan, lalu perbesar perlahan.
4. **Cari pesan error-nya** di dokumentasi resmi atau mesin pencari, atau tanyakan ke asisten AI dengan menyertakan kode dan pesan error lengkap.
5. **Istirahat sebentar.** Sering kali solusinya muncul justru setelah menjauh dari layar.

## Menyiapkan lingkungan kerja

Cara memasang Python, membuat virtual environment, memasang paket per kelompok dengan file `requirements`, memakai Google Colab, sampai memeriksa GPU dibahas lengkap di **Bab 2**. Jika ingin langsung mencoba tanpa memasang apa pun, buka <https://colab.research.google.com> dan buat notebook baru. Python dan sebagian besar pustaka AI sudah tersedia di sana.

> **Catatan penting tentang versi.** Dunia AI bergerak sangat cepat. Nama fungsi atau parameter di pustaka seperti `transformers`, `peft`, dan `trl` kadang berubah antar versi. Jika ada kode yang error, langkah pertama adalah membaca pesan error-nya, lalu memeriksa dokumentasi resmi pustaka tersebut untuk versi yang kamu pakai. Hal ini wajar dan dialami semua praktisi AI, bukan tanda kamu melakukan kesalahan.

## Konvensi di buku ini

- `teks seperti ini` = kode, nama fungsi, atau perintah.
- **Analogi:** paragraf yang diawali kata ini menjelaskan konsep dengan perumpamaan.
- **Intinya:** ringkasan singkat yang perlu diingat.
- **Label di awal setiap bab** menunjukkan **tingkat** (Pemula, Menengah, atau Lanjut), **prasyarat** (bab yang sebaiknya dibaca dulu), **perkiraan waktu belajar**, dan apakah bab itu termasuk **Jalur Pemula**.
- Kotak **"Boleh dilewati saat pertama membaca"** menandai bagian pendalaman. Kamu bisa melompatinya tanpa mengganggu bab-bab berikutnya, lalu kembali kapan saja.
- Kotak kutipan (`>`) berisi tips, peringatan, atau catatan tambahan.
- Folder `kode/` berisi berkas Python dari contoh-contoh penting yang bisa langsung dijalankan.
- Folder `gambar/` berisi semua diagram & grafik; folder `contoh-hasil/` berisi contoh keluaran program (gambar, suara, video).

Siap? Mari mulai dari pertanyaan paling dasar: **AI itu sebenarnya apa?**
