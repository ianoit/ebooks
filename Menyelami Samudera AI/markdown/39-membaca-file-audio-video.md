# Bab 39 — Bagaimana AI Membaca File, Audio, dan Video

> **Tingkat:** Menengah · **Prasyarat:** Bab 20 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak

Kamu mengunggah PDF laporan 50 halaman, rekaman rapat satu jam, atau video tutorial, lalu bertanya kepada AI: "Apa isi pentingnya?" Beberapa detik kemudian, jawabannya muncul. Apa yang sebenarnya terjadi di balik layar?

Bab ini menjelaskan bagaimana berbagai jenis berkas diubah menjadi sesuatu yang bisa "dibaca" model, mengapa sebagian berkas jauh lebih sulit daripada yang lain, berapa banyak token yang dihabiskan gambar, audio, dan video, dan cara membangun pembaca berkas sendiri yang mengubah PDF, Word, Excel, PowerPoint, HTML, gambar, audio, dan video menjadi teks siap pakai.

## 39.1 Prinsip dasar: model hanya membaca token

Ingat Bab 12 dan Bab 13: LLM hanya bekerja dengan **token**, yaitu potongan-potongan yang diubah menjadi vektor. Model tidak bisa "membuka" berkas PDF atau memutar video. Sesuatu harus mengubah berkas itu menjadi token terlebih dahulu.

Ada dua jalur:

![Dua jalur: ubah dulu menjadi teks, atau model multimodal membaca langsung](../gambar/36-dua-jalur.png)

| | Jalur A: ubah dulu menjadi teks | Jalur B: model multimodal membaca langsung |
|---|---|---|
| Cara kerja | Program terpisah mengekstrak teks (pembaca PDF, OCR, transkripsi suara), lalu teks dikirim ke LLM | Encoder khusus mengubah gambar/suara menjadi vektor yang "disisipkan" di antara token teks (Bab 38.2) |
| Kelebihan | Murah, cepat, bisa memakai LLM teks biasa (termasuk model kecil lokal), hasilnya bisa diperiksa dan dicari | Memahami hal yang bukan tulisan: grafik, foto, tata letak, nada suara, kejadian di video |
| Kekurangan | Informasi non-teks hilang (gambar, tata letak, intonasi) | Lebih mahal (banyak token), butuh model multimodal |

Dalam praktik, banyak aplikasi **menggabungkan keduanya**: teks diekstrak untuk pencarian dan tanya-jawab, sedangkan halaman atau bingkai video tertentu dikirim sebagai gambar ke model multimodal jika memang perlu dilihat.

## 39.2 Dokumen: PDF, Word, PowerPoint, HTML

### PDF: format yang paling menipu

PDF dirancang untuk **dicetak**, bukan untuk dibaca mesin. Di dalam PDF, teks tersimpan sebagai perintah "tulis huruf 'K' di koordinat (72, 750)". Akibatnya:

- **PDF digital** (dibuat dari Word atau aplikasi lain) punya **lapisan teks** yang bisa diekstrak, tetapi urutannya bisa kacau: dua kolom bisa tercampur, tabel menjadi deretan angka tanpa struktur, dan header/footer berulang di setiap halaman.
- **PDF hasil pindaian** (*scan*) hanyalah **gambar** setiap halaman. Tidak ada teks sama sekali, jadi harus dibaca dengan **OCR** (*Optical Character Recognition*).

Program `kode/baca_berkas.py` menangani kedua jenis secara otomatis:

```python
for no, hal in enumerate(PdfReader(path).pages, 1):
    teks = (hal.extract_text() or "").strip()
    if len(teks) < 20:                    # halaman hasil pindaian: tidak ada lapisan teks
        teks = ocr_halaman_pdf(path, no)
```

Jika sebuah halaman hampir tidak punya teks, halaman itu diubah menjadi gambar (`pdftoppm` pada 200 dpi) lalu dibaca dengan OCR. Hasil demo pada katalog yang halaman keduanya berupa pindaian:

```
[Halaman 1]
Katalog Toko Kopi Nusantara
Kopi Gayo 250 g - Rp95.000

[Halaman 2 - hasil OCR]
Kopi Toraja 250 g - Rp105.000
Teh Melati 100 g - Rp45.000
```

Perhatikan bahwa nomor halaman ikut dicatat. Ini penting agar jawaban AI bisa **menyebutkan sumbernya** ("lihat halaman 2").

Untuk PDF dengan tata letak rumit (banyak kolom, tabel, rumus), pustaka khusus seperti **pdfplumber**, **docling**, **marker**, atau **unstructured** memberi hasil yang lebih rapi, misalnya mengubah tabel menjadi Markdown. Alternatif lain: kirim gambar halaman langsung ke model multimodal (jalur B).

### Word dan PowerPoint

Berkas `.docx` dan `.pptx` sebenarnya adalah kumpulan file XML yang dibungkus ZIP, sehingga strukturnya jauh lebih jelas daripada PDF:

- **Word:** paragraf, judul, dan **tabel** bisa dibaca terpisah. Program menulis tabel sebagai baris yang dipisahkan `|`, agar strukturnya tetap terbaca LLM.
- **PowerPoint:** teks setiap slide, ditambah **catatan pembicara** (*speaker notes*), yang sering berisi penjelasan penting yang tidak tampil di slide.

```
[Slide 1] Rencana Promo Ramadan / Diskon 15% untuk paket hampers
  Catatan pembicara: Tekankan bahwa stok hampers terbatas.
```

### HTML: buang dulu "bungkusnya"

Halaman web berisi menu, iklan, skrip, dan footer yang tidak relevan. Program membuang tag `script`, `style`, `nav`, `header`, dan `footer` sebelum mengambil teks, sehingga yang tersisa hanya isi utama. Teks yang bersih menghemat token dan mengurangi kebingungan model (Bab 20.13).

## 39.3 Tabel dan spreadsheet: jangan kirim utuh

Kesalahan yang sangat umum: mengirim seluruh isi Excel 10.000 baris ke LLM. Selain memakan banyak token, **LLM buruk dalam berhitung** di atas data mentah yang besar: menjumlahkan ribuan angka "di kepala" hampir pasti salah.

Pendekatan yang benar:

1. Kirim **ringkasan struktur**: jumlah baris dan kolom, nama dan tipe kolom, beberapa contoh baris, statistik sederhana.
2. Untuk pertanyaan yang butuh hitungan ("produk apa yang paling laris bulan Maret?"), minta LLM **menulis kode atau query** (pandas atau SQL, Bab 37), lalu **jalankan kodenya** untuk mendapatkan angka yang pasti.

Ringkasan yang dibuat program untuk berkas penjualan:

```
Tabel 30 baris × 4 kolom.
Kolom: tanggal (str), produk (str), terjual (int64), harga (int64)
Contoh 3 baris pertama:
   tanggal      produk  terjual  harga
2025-03-01   Kopi Gayo       12  95000
...
Statistik kolom angka:
      terjual     harga
mean     10.8   81666.7
```

Dengan ringkasan seperti ini, LLM tahu persis kolom apa saja yang ada dan bisa menulis kode yang tepat, walaupun tabel aslinya berisi jutaan baris.

## 39.4 Gambar: OCR atau "melihat"?

Ada dua kebutuhan yang berbeda:

- **Membaca tulisan di gambar** (struk, foto dokumen, tangkapan layar): cukup **OCR**. Program memakai Tesseract dengan bahasa Indonesia dan Inggris (`lang="ind+eng"`).
- **Memahami isi gambar** (apa yang terjadi di foto, membaca grafik, membandingkan dua desain): butuh **model penglihatan-bahasa (VLM)** (Bab 38.2).

### Bagaimana VLM "membaca" gambar: potongan-potongan (patch)

VLM memotong gambar menjadi kotak-kotak kecil, misalnya 14×14 piksel, seperti Vision Transformer (Bab 9). Setiap kotak diubah menjadi satu vektor, lalu vektor-vektor itu diperlakukan seperti token.

**Contoh hitungan:** gambar 448×448 piksel dengan kotak 14×14 piksel:
```
(448 ÷ 14) × (448 ÷ 14) = 32 × 32 = 1.024 kotak
```
Banyak VLM menggabungkan setiap 2×2 kotak bertetangga menjadi satu token untuk menghemat tempat:
```
1.024 ÷ 4 = 256 token untuk satu gambar
```
256 token kira-kira setara dengan teks 150–200 kata. Gambar beresolusi lebih tinggi (misalnya dokumen penuh tulisan kecil) dipotong menjadi beberapa ubin dan bisa memakan **ribuan token**. Detail cara memotong dan menggabungkan berbeda di setiap model, tetapi prinsipnya sama: **lebih banyak piksel = lebih banyak token = lebih mahal dan lebih lambat**.

Pelajaran praktis: kecilkan gambar sampai ukuran yang masih cukup untuk tugasnya. Foto produk untuk ditanya "ini kopi apa?" tidak perlu resolusi 4.000 piksel; foto dokumen dengan tulisan kecil justru butuh resolusi yang cukup tinggi.

## 39.5 Audio: dari gelombang menjadi kata

Bab 34.10 menjelaskan bahwa audio diubah menjadi **mel spectrogram**, "gambar" yang menunjukkan kekuatan setiap nada dari waktu ke waktu. Dari sini ada dua jalur:

**Jalur A — transkripsi (ASR).** Model seperti Whisper (Bab 34.7) mengubah suara menjadi teks. Whisper memproses audio per potongan **30 detik**: 30 detik × 100 kolom per detik = 3.000 kolom mel spectrogram, yang diringkas encoder menjadi 1.500 vektor, lalu decoder menulis teksnya token demi token. Rekaman panjang dipotong-potong menjadi bagian 30 detik.

Hasil transkripsi sebaiknya menyertakan **waktu** (`[125,4 s] …`), agar bagian penting bisa dicari dan diputar ulang.

**Jalur B — model yang "mendengar" langsung.** Model audio-bahasa mengubah suara menjadi token audio (biasanya puluhan token per detik) dan bisa memahami hal yang hilang dalam transkrip: nada marah atau senang, siapa yang berbicara, musik latar, suara lingkungan. Konsekuensinya, rekaman 1 jam bisa menjadi puluhan ribu token.

**Siapa berbicara?** Transkrip rapat lebih berguna jika tahu pembicaranya ("Budi: …, Rina: …"). Teknik ini disebut **diarization**, tersedia di pustaka seperti pyannote atau WhisperX.

## 39.6 Video: suara + rangkaian gambar

Video adalah gabungan **audio** dan **rangkaian gambar** (biasanya 24–60 gambar per detik). Membaca semua gambar tidak mungkin:

```
Video 1 menit, 30 gambar per detik = 1.800 gambar
1.800 gambar × 256 token = 460.800 token, hanya untuk 1 menit!
```

Strategi yang dipakai:

1. **Ambil sedikit gambar:** misalnya 1 gambar per detik atau lebih jarang, atau hanya saat **adegan berubah**.
   1 menit dengan 1 gambar/detik: 60 × 256 = **15.360 token**. 1 jam: ±920.000 token, masih sangat besar.
2. **Kecilkan resolusi** gambar yang diambil.
3. **Mulai dari suara:** untuk video ceramah, tutorial, atau rapat, sebagian besar informasi ada di **transkrip**. Gambar hanya perlu dilihat untuk bagian tertentu.
4. **Baca teks di layar** (OCR pada gambar yang diambil), misalnya judul slide, harga, atau langkah-langkah.
5. **Potong dan ringkas bertahap:** ringkas setiap 5 menit, lalu ringkas gabungannya (*map-reduce*, Bab 25.6).
6. **Simpan dengan penanda waktu** agar bisa dicari ("di menit ke berapa ia menjelaskan cara menuang air?").

Program `baca_berkas.py` menerapkan strategi 3 dan 4:

```python
def baca_video(path, tiap_detik=2):
    # 1. ambil suara (mono, 16 kHz, format yang disukai Whisper) -> transkrip
    subprocess.run(["ffmpeg", "-i", path, "-vn", "-ac", "1", "-ar", "16000", audio])
    # 2. ambil 1 gambar setiap 2 detik -> OCR
    subprocess.run(["ffmpeg", "-i", path, "-vf", f"fps=1/{tiap_detik}", os.path.join(tmp, "f%03d.png")])
    # ... untuk setiap gambar: teks = baca_gambar(gambar) ...
    if teks and teks != sebelumnya:      # hanya catat jika tulisan di layar berubah
        hasil.append(f"{detik}s: {teks}")
```

- `-vn` berarti "tanpa video" (ambil suaranya saja); `-ac 1 -ar 16000` mengubahnya menjadi mono 16 kHz.
- `fps=1/2` berarti 1 gambar setiap 2 detik.
- Teks yang sama di beberapa gambar berturut-turut hanya dicatat sekali, sehingga hasilnya ringkas.

Hasil pada video tutorial 6 detik:

```
[Transkrip suara]
(transkripsi butuh: pip install faster-whisper)
[Teks di layar, dicek tiap 2 detik]
     0s: Langkah 1: Giling kopi
     2s: Langkah 2: Tuang air
     4s: Langkah 3: Sajikan
```

(Di lingkungan pembuatan buku ini, model Whisper tidak bisa diunduh, sehingga bagian transkripsi tidak diuji. Setelah `pip install faster-whisper`, model akan diunduh otomatis saat pertama kali dipakai.)

## 39.7 Praktik: pembaca berkas universal

```
python kode/baca_berkas.py --demo
```

Mode demo membuat tujuh contoh berkas di folder `kode/contoh_berkas/` (Word, Excel, PowerPoint, PDF dengan halaman pindaian, HTML, foto struk, dan video), lalu membaca semuanya. Untuk membaca berkasmu sendiri:

```
python kode/baca_berkas.py laporan_tahunan.pdf
```

Inti programnya adalah "peta" dari ekstensi berkas ke fungsi pembacanya:

```python
PEMBACA = {".pdf": baca_pdf, ".docx": baca_docx, ".pptx": baca_pptx, ".csv": baca_tabel, ".xlsx": baca_tabel,
           ".html": baca_html, ".png": baca_gambar, ".jpg": baca_gambar,
           ".mp3": baca_audio, ".wav": baca_audio, ".mp4": baca_video}   # ... dan seterusnya
```

Menambah format baru cukup dengan menulis satu fungsi dan mendaftarkannya di peta ini.

**Dari berkas ke tanya-jawab.** Hasil pembaca berkas adalah teks dengan penanda lokasi (halaman, slide, detik). Teks ini dipotong dengan `potong_teks` lalu dimasukkan ke sistem RAG (Bab 20). Simpan **lokasinya sebagai metadata** setiap potongan, agar jawaban bisa menyebutkan sumber: "Menurut SOP Retur halaman 2…" atau "Di video menit 03:20…".

## 39.8 Memilih jalur yang tepat

| Tugas | Jalur yang disarankan |
|---|---|
| Tanya-jawab dari ratusan dokumen teks | A: ekstrak teks → RAG |
| Merangkum PDF digital | A |
| Membaca PDF pindaian atau foto dokumen | A dengan OCR; atau B jika tata letaknya rumit |
| Memahami grafik, diagram, foto produk | B (VLM) |
| Analisis data Excel/CSV | Ringkasan struktur + LLM menulis kode/SQL yang dijalankan |
| Notulen rapat dari rekaman | A: transkripsi (+ diarization) → LLM |
| Menilai emosi atau nada bicara | B (model audio) |
| Mencari momen tertentu di video panjang | A: transkrip + OCR layar + penanda waktu; B untuk bagian yang perlu dilihat |

## 39.9 Kesalahan umum

| Kesalahan | Akibat | Solusi |
|---|---|---|
| Menganggap semua PDF punya teks | Halaman pindaian terbaca kosong; AI bilang "tidak ada informasi" | Deteksi halaman tanpa teks → OCR |
| Tidak memeriksa hasil ekstraksi | Tabel berantakan, kolom tercampur, jawaban salah | Selalu cetak dan baca hasil ekstraksi beberapa berkas |
| Mengirim seluruh tabel besar ke LLM | Mahal dan hitungannya salah | Ringkasan + kode/SQL yang dijalankan |
| Gambar resolusi sangat tinggi untuk tugas sederhana | Token boros, lambat | Kecilkan secukupnya |
| Mengambil terlalu banyak gambar dari video | Biaya meledak | Sampling jarang, deteksi perubahan adegan, mulai dari transkrip |
| Membuang penanda lokasi (halaman, detik) | Jawaban tidak bisa ditelusuri | Simpan lokasi sebagai metadata |
| OCR tanpa bahasa Indonesia | Huruf dan kata Indonesia salah dibaca | Pasang data bahasa `ind` untuk Tesseract |
| Mengunggah berkas rahasia ke layanan luar tanpa izin | Kebocoran data | Proses secara lokal (Bab 16, 25) atau samarkan data (Bab 24) |

## Latihan Bab 39

1. Jalankan `baca_berkas.py --demo`. Buka berkas-berkas di folder `contoh_berkas/` dan bandingkan dengan hasil bacaan program.
2. Coba program pada tiga PDF milikmu: satu PDF digital, satu PDF dua kolom, dan satu hasil pindaian. Di mana hasil ekstraksinya bermasalah?
3. Hitung jumlah token untuk gambar 896×896 piksel dengan kotak 14×14 piksel dan penggabungan 2×2. Lalu hitung token untuk video 10 menit dengan 1 gambar setiap 2 detik.
4. Pasang `faster-whisper`, lalu jalankan program pada rekaman suaramu sendiri (1–2 menit). Periksa akurasi transkrip bahasa Indonesianya.
5. Gabungkan `baca_berkas.py` dengan sistem RAG di Bab 20: indeks semua berkas di satu folder, simpan nama berkas dan halaman sebagai metadata, lalu tanyakan sesuatu dan periksa apakah sumbernya disebut dengan benar.
6. Tambahkan dukungan format baru ke `PEMBACA`, misalnya `.json` atau `.epub`.

**Intinya Bab 39:** Model hanya membaca token, jadi setiap berkas harus diubah dulu: diekstrak menjadi teks (jalur A), atau diubah encoder menjadi token gambar/suara (jalur B). PDF bisa berisi teks atau hanya gambar pindaian; tabel besar sebaiknya diringkas lalu dianalisis dengan kode; gambar dipotong menjadi kotak-kotak yang masing-masing menjadi token; audio diubah menjadi mel spectrogram lalu ditranskripsi atau didengar langsung; video ditangani dengan mengambil suara dan sebagian kecil gambarnya. Selalu periksa hasil ekstraksi, hemat token, dan simpan lokasi sumber agar jawaban bisa ditelusuri.
