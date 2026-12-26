# Bab 43 — AI di Ponsel dan Perangkat Kecil

> **Tingkat:** Menengah · **Prasyarat:** Bab 8, 15 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak

Di Indonesia, banyak orang lebih sering memakai ponsel daripada laptop. Jadi wajar jika muncul pertanyaan: **bisakah model AI berjalan langsung di HP, tanpa internet dan tanpa server?**

Jawabannya: bisa, asalkan modelnya disiapkan dengan benar. Bab ini menjelaskan cara memindahkan model dari komputer ke ponsel dan perangkat kecil lain (Raspberry Pi, kamera pintar, mesin kasir). Prinsipnya sama dengan Bab 25 (AI di komputer spesifikasi rendah), tetapi batasannya lebih ketat: memori lebih kecil, baterai terbatas, dan HP cepat panas.

Praktiknya memakai `kode/ai_di_ponsel.py`, yang bisa kamu jalankan di laptop untuk menyiapkan model sebelum dipasang di aplikasi.

## 43.1 Mengapa menjalankan AI di perangkat?

Menjalankan AI langsung di perangkat pengguna disebut **on-device AI** atau **edge AI**. Lawannya adalah **cloud AI**: data dikirim ke server, diproses di sana, lalu hasilnya dikirim kembali.

| Kelebihan on-device | Penjelasan |
|---|---|
| **Privasi** | Foto, suara, dan pesan tidak pernah meninggalkan HP |
| **Tetap jalan tanpa sinyal** | Cocok untuk daerah dengan internet lemah, di perjalanan, atau di gudang |
| **Respons cepat** | Tidak ada waktu tunggu jaringan; penting untuk kamera dan suara waktu nyata |
| **Tanpa biaya server** | Komputasi dikerjakan HP pengguna, bukan servermu |

| Keterbatasan | Penjelasan |
|---|---|
| **Memori kecil** | HP 4–8 GB RAM harus berbagi memori dengan sistem dan aplikasi lain |
| **Baterai dan panas** | Komputasi berat menguras baterai; HP yang panas akan memperlambat dirinya sendiri (*thermal throttling*) |
| **Ukuran aplikasi** | Model 2 GB tidak bisa begitu saja dimasukkan ke aplikasi yang diunduh lewat data seluler |
| **Perangkat beragam** | Model yang lancar di HP kelas atas bisa sangat lambat di HP kelas bawah |

Aturan sederhananya: **tugas kecil yang sering dan sensitif** (mengenali gambar, menyaring pesan, menerjemahkan kalimat pendek, mengetik suara) cocok di perangkat. **Tugas berat yang jarang** (analisis dokumen panjang, penalaran rumit) lebih cocok di server.

## 43.2 Kenali "mesin" di dalam ponsel

Ponsel modern punya tiga jenis prosesor yang bisa menjalankan AI:

| Prosesor | Kelebihan | Kekurangan |
|---|---|---|
| **CPU** (inti ARM) | Selalu ada, paling mudah diprogram | Paling lambat untuk perhitungan besar |
| **GPU** ponsel | Bagus untuk perkalian matriks besar | Lebih boros daya daripada NPU |
| **NPU** (*Neural Processing Unit*) | Dirancang khusus untuk AI; cepat dan hemat daya, terutama untuk angka INT8 | Tidak semua operasi didukung, dan cara memakainya berbeda antar-merek chip |

Satu hal penting: di ponsel, CPU, GPU, dan NPU **berbagi satu memori** yang sama (RAM). Tidak ada VRAM terpisah seperti di PC. Artinya, rumus kecepatan dari Bab 15 tetap berlaku: kecepatan menulis jawaban LLM dibatasi oleh **bandwidth memori**.

Contoh hitungan. Ponsel kelas atas dengan memori LPDDR5X punya bandwidth sekitar 60–85 GB/detik. Ambil 60 GB/detik dan efisiensi 60%:

```
Model 1B, 4-bit  (±0,6 GB)  → 60 × 0,6 / 0,6 ≈ 60 token/detik
Model 4B, 4-bit  (±2,3 GB)  → 60 × 0,6 / 2,3 ≈ 16 token/detik
Model 8B, 4-bit  (±4,6 GB)  → 60 × 0,6 / 4,6 ≈  8 token/detik (dan memorinya sudah sangat sempit)
```

HP kelas menengah dan bawah bandwidth-nya bisa setengahnya atau kurang, sehingga kecepatannya pun ikut turun setengahnya.

## 43.3 Jalur dari model di laptop ke aplikasi di ponsel

![Jalur menyiapkan model untuk ponsel: latih, kecilkan, ubah format, jalankan dengan runtime](../gambar/42-jalur-ponsel.png)

Ada empat langkah:

1. **Latih atau pilih model** di komputer (PyTorch, Hugging Face).
2. **Kecilkan model**: kuantisasi, distilasi, atau pruning (Bab 29). Untuk ponsel, langkah ini hampir selalu wajib.
3. **Ubah ke format perangkat**: PyTorch tidak dipakai langsung di aplikasi ponsel. Model diekspor ke format yang dibaca oleh *runtime* ponsel.
4. **Jalankan dengan runtime** di dalam aplikasi. Runtime memilih CPU, GPU, atau NPU yang tersedia.

Pilihan format dan runtime yang umum:

| Runtime | Format model | Platform | Cocok untuk |
|---|---|---|---|
| **ONNX Runtime** (Mobile) | `.onnx` | Android, iOS, web, PC | Model klasifikasi, deteksi, embedding; satu format untuk banyak platform |
| **LiteRT** (dulu TensorFlow Lite) dan **LiteRT-LM** | `.tflite`, `.litertlm` | Android, iOS, web, desktop, Raspberry Pi | Model visi dan suara; LiteRT-LM khusus untuk LLM di perangkat |
| **ExecuTorch** (dari PyTorch) | `.pte` | Android, iOS, perangkat tertanam | Jalur langsung dari PyTorch ke perangkat |
| **Core ML** | `.mlpackage` | iPhone, iPad, Mac | Memakai NPU Apple (*Neural Engine*) |
| **llama.cpp** | `.gguf` (Bab 25, 29) | Android, iOS, PC, Raspberry Pi | LLM terbuka; format yang sama dengan Ollama |
| **MLC LLM** | format khusus hasil kompilasi | Android, iOS, web | LLM dengan percepatan GPU ponsel |

Tidak perlu menguasai semuanya. Untuk pemula, dua jalur paling mudah: **ONNX Runtime** untuk model kecil buatan sendiri, dan **llama.cpp** atau **LiteRT-LM** untuk LLM.

## 43.4 Praktik: menyiapkan model untuk ponsel

Pasang paketnya, lalu jalankan programnya:

```bash
pip install onnx onnxruntime onnxscript
python kode/ai_di_ponsel.py
```

Program ini melatih jaringan saraf kecil untuk mengenali angka tulisan tangan (gambar 8×8 piksel, seperti di Bab 9), mengekspornya ke ONNX, lalu mengkuantisasinya ke INT8. Hasilnya di komputer penulis:

```
A. Model PyTorch: 85.002 parameter, akurasi uji 97.4%
B. Ekspor ONNX: selisih terbesar dengan PyTorch = 0.0e+00 (praktis sama)

C & D. Perbandingan (satu inti CPU, satu gambar per panggilan):
  versi                  ukuran file   akurasi   waktu/gambar
  PyTorch (float32)           332 KB     97.4%          26 µs
  ONNX float32                333 KB     97.4%          12 µs
  ONNX INT8                    88 KB     97.4%          14 µs
```

Cara membacanya:

- **Ekspor ke ONNX tidak mengubah hasil.** Selisihnya 0, jadi model ONNX menghitung persis sama dengan model PyTorch.
- **ONNX Runtime lebih cepat dari PyTorch** untuk satu gambar (12 dibanding 26 mikrodetik), karena runtime khusus inferensi tidak membawa "beban" untuk training.
- **INT8 membuat file ±4 kali lebih kecil** (332 KB → 88 KB) **tanpa menurunkan akurasi**. Untuk model yang lebih besar, ini bisa berarti selisih 400 MB vs 100 MB dalam ukuran unduhan aplikasi.
- **INT8 tidak otomatis lebih cepat.** Di laptop penulis (CPU x86, model sangat kecil), versi INT8 sedikit lebih lambat, karena ada biaya tambahan untuk mengubah angka masuk ke INT8. Di ponsel dengan NPU atau instruksi INT8 khusus, INT8 biasanya jauh lebih cepat dan hemat daya. Pelajarannya: **selalu ukur di perangkat sasaran**, jangan hanya di laptop.

Bagian penting kodenya:

```python
# Ekspor: model PyTorch → file ONNX
torch.onnx.export(model, (contoh,), jalur_fp32, input_names=["gambar"], output_names=["skor"],
                  dynamic_axes={"gambar": {0: "batch"}, "skor": {0: "batch"}}, dynamo=False)

# Kuantisasi dinamis: bobot disimpan sebagai INT8
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(jalur_fp32, jalur_int8, weight_type=QuantType.QInt8)

# Menjalankan model ONNX (kode yang sama konsepnya dipakai di Android/iOS)
import onnxruntime as ort
sesi = ort.InferenceSession(jalur_int8)
skor = sesi.run(None, {"gambar": X_uji})[0]
```

- `contoh` adalah input palsu berbentuk sama dengan input asli, dipakai untuk "menelusuri" jalannya model.
- `dynamic_axes` membuat ukuran batch boleh berubah-ubah (1 gambar atau 100 gambar).
- `input_names` penting: nama inilah yang dipakai aplikasi ponsel saat mengirim data ke model.

Ada dua jenis kuantisasi untuk model seperti ini:

| Jenis | Cara | Kapan dipakai |
|---|---|---|
| **Dinamis** | Bobot diubah ke INT8 sekali; nilai di tengah perhitungan diubah saat berjalan | Paling mudah, tanpa data tambahan; bagus untuk lapisan Linear dan Transformer |
| **Statis** | Butuh sedikit data contoh (kalibrasi) untuk menentukan skala setiap lapisan | Lebih cepat di NPU; umum untuk model gambar (CNN) |

## 43.5 Memakai model ONNX di aplikasi Android

Setelah file `angka_int8.onnx` jadi, aplikasi Android bisa memakainya dengan pustaka ONNX Runtime untuk Android. Tambahkan pustakanya di `build.gradle` (pakai versi terbaru dari dokumentasi resmi ONNX Runtime):

```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:<versi-terbaru>")
}
```

Taruh file model di folder `assets`, lalu panggil seperti ini (Kotlin):

```kotlin
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer

val env = OrtEnvironment.getEnvironment()
val bytes = assets.open("angka_int8.onnx").readBytes()
val sesi = env.createSession(bytes)               // buat sekali saja, simpan untuk dipakai ulang

fun tebakAngka(piksel: FloatArray): Int {          // 64 angka, nilai 0..1
    val input = OnnxTensor.createTensor(env, FloatBuffer.wrap(piksel), longArrayOf(1, 64))
    sesi.run(mapOf("gambar" to input)).use { hasil ->
        val skor = (hasil[0].value as Array<FloatArray>)[0]
        return skor.indices.maxBy { skor[it] }     // kelas dengan skor tertinggi
    }
}
```

Hal yang perlu diingat:

- **Buat sesi satu kali** saat aplikasi dibuka. Membuat sesi itu lambat, sedangkan memakainya cepat.
- **Langkah pra-pemrosesan harus sama persis** dengan saat training. Di contoh ini, piksel dibagi 16 agar bernilai 0..1. Jika di aplikasi lupa dibagi, model akan menebak asal-asalan. Ini kesalahan paling umum.
- **Jalankan di thread latar belakang**, bukan di thread tampilan, agar aplikasi tidak macet.

> Kode Kotlin di subbab ini mengikuti dokumentasi resmi ONNX Runtime, tetapi belum diuji di perangkat Android sungguhan dalam pembuatan buku ini. Sesuaikan dengan versi pustaka yang kamu pakai.

## 43.6 Menjalankan LLM di ponsel

Ada tiga cara, dari yang paling mudah:

**Cara 1: coba tanpa menulis kode.** Google menyediakan aplikasi percobaan **Google AI Edge Gallery** (Android dan iOS) yang menjalankan LLM kecil sepenuhnya offline dengan LiteRT-LM. Ini cara tercepat untuk merasakan seberapa cepat LLM di HP-mu.

**Cara 2: llama.cpp lewat Termux (Android), untuk bereksperimen.** Termux adalah aplikasi terminal Linux untuk Android. Di dalamnya kamu bisa mengompilasi llama.cpp dan menjalankan file GGUF yang sama dengan yang dipakai Ollama:

```bash
pkg install git cmake clang
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp && cmake -B build && cmake --build build -j 4
# salin file model .gguf kecil (misalnya model 1B Q4_K_M) ke HP, lalu:
./build/bin/llama-cli -m ~/model-1b-q4_k_m.gguf -p "Jelaskan fotosintesis dalam dua kalimat."
```

**Cara 3: di dalam aplikasimu sendiri.** Pakai LiteRT-LM (ada API Kotlin untuk Android dan Swift untuk iOS), llama.cpp (lewat pustaka pembungkus), atau MLC LLM. Polanya selalu sama: muat model sekali, kirim prompt, terima token satu per satu (*streaming*) agar pengguna langsung melihat jawabannya.

Model sebesar apa yang wajar? Bagian E program `ai_di_ponsel.py` menghitung batas kasarnya, dengan aturan praktis bahwa aplikasi AI sebaiknya memakai paling banyak sepertiga RAM:

```
   HP RAM  4 GB -> jatah ±1.3 GB -> model 4-bit s.d. ±1.9 M param, 8-bit s.d. ±1.0 M param
   HP RAM  6 GB -> jatah ±2.0 GB -> model 4-bit s.d. ±2.8 M param, 8-bit s.d. ±1.5 M param
   HP RAM  8 GB -> jatah ±2.7 GB -> model 4-bit s.d. ±3.8 M param, 8-bit s.d. ±2.0 M param
   HP RAM 12 GB -> jatah ±4.0 GB -> model 4-bit s.d. ±5.7 M param, 8-bit s.d. ±3.0 M param
   HP RAM 16 GB -> jatah ±5.3 GB -> model 4-bit s.d. ±7.6 M param, 8-bit s.d. ±4.0 M param
```

(M = miliar.) Dalam praktik, model **1–4 miliar parameter** dengan kuantisasi 4-bit adalah pilihan yang paling realistis untuk HP. Model sekecil ini bagus untuk tugas sempit (meringkas pesan, mengklasifikasi, menjawab dari dokumen pendek, membalas cepat), tetapi jangan berharap kemampuannya setara model frontier (Bab 32).

## 43.7 Strategi hibrida: HP dan server bekerja sama

Banyak aplikasi terbaik memakai keduanya sekaligus:

![Strategi hibrida: model kecil di HP menangani yang mudah dan sensitif, server menangani yang berat](../gambar/42-hibrida.png)

- **Di HP:** tugas yang sering, cepat, dan menyangkut data pribadi. Contohnya menyaring pesan, memotong dan mengenali foto, atau mengubah suara menjadi teks.
- **Di server:** tugas berat atau yang butuh pengetahuan terbaru. Hanya data yang diperlukan yang dikirim, misalnya teks hasil transkripsi dan bukan rekaman suaranya.
- **Saat tidak ada sinyal:** aplikasi tetap berfungsi dengan model kecil, lalu menyelesaikan sisanya ketika sinyal kembali.

Ini sama dengan ide routing di Bab 25 dan 32.10, hanya saja "model kecil"-nya berada di saku pengguna.

## 43.8 Merancang aplikasi AI di ponsel yang menyenangkan

| Masalah | Solusi |
|---|---|
| File model besar membuat aplikasi berat diunduh | Unduh model terpisah saat aplikasi pertama kali dibuka, sebaiknya lewat Wi-Fi, dan tampilkan ukurannya |
| Baterai cepat habis, HP panas | Pakai NPU/GPU jika ada; batasi panjang jawaban; jangan jalankan model terus-menerus di latar belakang |
| Aplikasi ditutup paksa sistem karena memori | Lepaskan model dari memori saat aplikasi tidak dipakai; pilih model yang lebih kecil |
| Lancar di HP developer, lambat di HP pengguna | Uji di HP kelas bawah dan menengah (RAM 4–6 GB), bukan hanya di HP terbaru |
| File model bisa diganti orang lain | Periksa *hash* file model sebelum dimuat; unduh hanya dari server sendiri lewat HTTPS (Bab 46) |
| Pengguna menunggu tanpa kepastian | Tampilkan jawaban token demi token; tampilkan indikator "sedang berpikir" |

## 43.9 Perangkat edge lain

- **Raspberry Pi dan komputer papan kecil:** bisa menjalankan llama.cpp, ONNX Runtime, dan LiteRT. Cocok untuk kamera penghitung pengunjung, pemantau gudang, atau kios informasi. Model 1B masih bisa berjalan, meskipun pelan.
- **Kamera pintar dan mesin kasir:** biasanya menjalankan model deteksi objek kecil (Bab 9) yang sudah dikuantisasi INT8.
- **Mikrokontroler (TinyML):** perangkat dengan memori hanya ratusan KB, misalnya untuk mendeteksi kata kunci suara ("Hai, asisten") atau getaran mesin yang tidak normal. Modelnya sangat kecil, sering kurang dari 100 KB, seperti model INT8 di praktik 43.4.

## 43.10 Kesalahan umum

- **Langsung memasukkan model besar ke aplikasi** tanpa kuantisasi. Mulailah dari model sekecil mungkin yang masih memenuhi kebutuhan.
- **Pra-pemrosesan berbeda** antara training dan aplikasi (skala piksel, urutan warna RGB/BGR, ukuran gambar).
- **Mengukur kecepatan hanya di laptop.** Ponsel punya CPU, memori, dan akselerator yang berbeda; ukur di perangkat sasaran.
- **Lupa soal panas.** Model yang cepat di menit pertama bisa melambat setelah HP panas. Uji juga penggunaan selama 10–15 menit.
- **Mengira on-device pasti privat.** Jika aplikasi tetap mengirim log atau data ke server, privasinya hilang. Periksa semua jalur data.

## Latihan Bab 43

1. Ponsel dengan bandwidth memori 40 GB/detik menjalankan model 3B 4-bit (±1,8 GB) dengan efisiensi 60%. Berapa perkiraan token per detik? Apakah cukup nyaman untuk dibaca (orang membaca ±5–8 token per detik)?
2. Ubah ukuran lapisan tersembunyi di `ai_di_ponsel.py` dari 256 menjadi 1024. Bandingkan lagi ukuran file float32 dan INT8, akurasi, serta waktu per gambar.
3. Model gambar butuh input 224×224 piksel RGB dalam float32. Berapa byte ukuran satu input? Bagaimana jika input disimpan sebagai uint8?
4. Rancang aplikasi "pembaca nota belanja offline" untuk pedagang pasar. Bagian mana yang dijalankan di HP dan mana yang di server? Data apa yang boleh dikirim ke server?
5. Jika kamu punya HP Android, pasang Google AI Edge Gallery atau llama.cpp lewat Termux. Catat token per detik untuk model terkecil, lalu bandingkan dengan perkiraan memakai rumus bandwidth.

**Intinya Bab 43:** AI bisa berjalan langsung di ponsel dan perangkat kecil. Keuntungannya privasi, tetap jalan tanpa sinyal, respons cepat, dan tanpa biaya server. Kuncinya ada di empat langkah: pilih model kecil, kecilkan dengan kuantisasi, ubah ke format perangkat (ONNX, LiteRT, GGUF, Core ML), lalu jalankan dengan runtime yang memanfaatkan CPU, GPU, atau NPU. Kecepatan LLM di HP tetap dibatasi bandwidth memori, sehingga model 1–4 miliar parameter 4-bit adalah pilihan yang realistis. Ukur selalu di perangkat sasaran, dan pertimbangkan strategi hibrida: yang ringan dan pribadi di HP, yang berat di server.
