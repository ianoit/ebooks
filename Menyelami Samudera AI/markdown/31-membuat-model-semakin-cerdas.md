# Bab 31 — Membuat Model Semakin Cerdas

> **Tingkat:** Lanjut · **Prasyarat:** Bab 27, 30 · **Perkiraan waktu belajar:** ±3,5 jam · **Jalur Pemula:** tidak
>
> Bab tingkat lanjut. Jika tujuanmu **memakai** AI (bukan melatih atau mengubah model), bab ini boleh dilewati dulu dan dibaca nanti.

Di bab-bab sebelumnya kamu sudah belajar **cara** melatih model: training loop, fine-tuning, modifikasi, dan reinforcement learning. Bab ini menjawab pertanyaan yang lebih besar: **apa yang sebenarnya membuat model menjadi lebih cerdas, dan bagaimana melakukannya secara terarah?**

Jawabannya tidak sesederhana "latih lebih lama" atau "pakai model lebih besar". Peningkatan kecerdasan model datang dari beberapa **tuas** yang berbeda, dan setiap tuas cocok untuk masalah yang berbeda. Bab ini membahas semuanya, lengkap dengan eksperimen yang bisa kamu jalankan di CPU: `kode/model_makin_cerdas.py`.

## 31.1 Apa artinya model "lebih cerdas"?

Model yang lebih cerdas adalah model yang **lebih sering benar pada data baru yang belum pernah dilihatnya**. Kata kuncinya adalah *data baru*. Model yang hanya hebat pada data latihannya sedang menghafal, bukan menjadi cerdas (Bab 6 dan 27.5).

Untuk LLM, "cerdas" punya beberapa dimensi yang bisa membaik secara terpisah:

| Dimensi | Contoh | Cara meningkatkan yang paling efektif |
|---|---|---|
| **Pengetahuan** | Tahu fakta, istilah, aturan | Data pretraining yang lebih banyak/baik, RAG |
| **Keterampilan** | Menulis kode, menerjemahkan, mengekstrak data | Data khusus keterampilan itu (SFT) |
| **Penalaran** | Matematika bertingkat, logika, perencanaan | Model lebih besar, data penalaran, RL dengan reward terverifikasi, berpikir lebih lama |
| **Mengikuti instruksi** | Format, panjang, gaya, batasan | SFT dan preference tuning |
| **Keandalan** | Konsisten, tidak berhalusinasi, tahu batas | Data berkualitas, evaluasi ketat, RAG, kalibrasi |

**Lima tuas utama** untuk membuat model lebih cerdas:

1. **Data:** jumlah, kualitas, dan keragamannya (31.2–31.5).
2. **Ukuran model dan komputasi training** (31.2).
3. **Cara melatih:** urutan data, SFT, preference tuning, RL (31.6–31.7).
4. **Komputasi saat menjawab:** membiarkan model berpikir lebih lama (31.8).
5. **Sistem di sekitar model:** RAG, alat, dan routing (31.9).

Satu hal yang wajib sebelum menarik tuas mana pun: **eval set yang terpisah dan tetap** (Bab 40). Tanpa itu, kamu tidak akan tahu apakah model benar-benar membaik.

## 31.2 Hukum skala: data, ukuran model, dan komputasi

Di Bab 13.10 kamu sudah berkenalan dengan **scaling laws**: galat model turun secara teratur ketika data, ukuran model, dan komputasi diperbesar bersama-sama. Mari buktikan dalam skala kecil.

Eksperimen A di `model_makin_cerdas.py` melatih jaringan saraf untuk mengenali angka tulisan tangan dengan jumlah data dan ukuran model yang berbeda-beda:

```
=== A. Lebih banyak data & model lebih besar ===
jumlah data:      40     80    160    320    640   1257
model   4 neuron: 55.9%  44.9%  39.5%  23.2%  18.2%  13.1%
model  16 neuron: 25.5%  14.4%   7.8%   6.7%   4.2%   2.5%
model  64 neuron: 27.8%  10.8%   8.0%   5.3%   3.4%   2.2%
```

![Galat turun teratur ketika data dan ukuran model bertambah](../gambar/24-skala-mini.png)

Angka di tabel adalah **galat** (persentase tebakan yang salah) pada data uji. Pelajaran dari tabel ini:

1. **Lebih banyak data hampir selalu membantu.** Model 16 neuron: galat turun dari 25,5% (40 data) menjadi 2,5% (1.257 data).
2. **Penurunannya berpola.** Pada grafik berskala log, garisnya kira-kira lurus: setiap kali data **digandakan**, galat turun dengan **proporsi** yang kurang lebih sama. Artinya, peningkatan berikutnya butuh data yang jauh lebih banyak: dari 640 ke 1.257 data hanya menurunkan galat dari 4,2% ke 2,5%.
3. **Model terlalu kecil punya "plafon".** Model 4 neuron masih salah 13,1% walaupun datanya paling banyak. Model ini tidak punya kapasitas untuk menangkap semua pola (*underfitting*).
4. **Model besar dengan data sedikit bisa lebih buruk.** Dengan 40 data, model 64 neuron (27,8%) justru kalah dari model 16 neuron (25,5%), karena terlalu mudah menghafal (*overfitting*). Ukuran model harus **seimbang** dengan jumlah data.

Pola yang sama terjadi pada LLM, dengan skala yang jauh lebih besar. Rumus praktis dari riset scaling laws:

```
komputasi training ≈ 6 × parameter × token   (Bab 15.1)
jumlah token "seimbang" ≈ 20 × parameter     (temuan "Chinchilla")
```

Contoh: model 8B "seimbang" dilatih dengan ±160 miliar token. Kenyataannya, model 8B modern sering dilatih dengan lebih dari 10 triliun token, hampir 100 kali lipat. Ini sengaja: training menjadi lebih mahal, tetapi model kecil yang dihasilkan menjadi **sangat kuat dan murah dijalankan** oleh jutaan pengguna (Bab 15 dan 25). Pelajarannya: jika modelmu akan dipakai sangat sering, lebih baik membayar lebih saat training agar model kecil menjadi lebih pintar.

**Apa artinya untuk proyekmu?**

- Jika kurva galat masih turun tajam saat data bertambah → **kumpulkan data lebih banyak**.
- Jika kurva sudah mendatar dan galat latih juga tinggi → **model terlalu kecil**; perbesar model.
- Jika galat latih sangat rendah tetapi galat uji tinggi → **overfitting**; tambah data, regularisasi, atau perkecil model (Bab 27.5).

## 31.3 Kualitas data: sedikit tetapi bersih sering mengalahkan banyak tetapi kotor

Data adalah "makanan" model. Data yang salah mengajari model hal yang salah.

Eksperimen B merusak 25% label data latih (misalnya gambar angka 3 diberi label 7):

```
=== B. Kualitas data: 25% label dirusak ===
Data bersih                 : akurasi 97.8%
Data dengan 25% label salah : akurasi 88.1%
Dibuang 336 contoh mencurigakan (302 di antaranya memang salah label)
Setelah dibersihkan         : akurasi 94.4%  (data lebih SEDIKIT, tetapi model lebih pintar)
```

Label yang salah menurunkan akurasi hampir 10 poin. Setelah 336 contoh mencurigakan dibuang, akurasi naik kembali ke 94,4%, walaupun datanya **lebih sedikit**.

Bagaimana cara menemukan label yang salah tanpa memeriksa satu per satu?

```python
peluang = cross_val_predict(LogisticRegression(max_iter=2000, C=0.5), X_latih, y_kotor,
                            cv=5, method="predict_proba")
yakin_label = peluang[np.arange(len(y_kotor)), y_kotor]
curiga = yakin_label < 0.2
```

- `cross_val_predict` dengan `cv=5` membagi data menjadi 5 bagian. Setiap bagian ditebak oleh model yang dilatih dengan **4 bagian lainnya**, sehingga setiap contoh ditebak oleh model yang **tidak pernah melihat contoh itu**.
- `yakin_label` adalah peluang yang diberikan model untuk **label yang tertulis** di data.
- Jika model sangat tidak yakin dengan label yang tertulis (di bawah 20%), labelnya patut dicurigai. Dari 336 yang dicurigai, 302 memang salah: tingkat ketepatan 90%.

Teknik ini (sering disebut *confident learning*) sangat berguna untuk dataset nyata yang dilabeli manusia. Dalam praktik, contoh yang dicurigai sebaiknya **diperiksa manusia** terlebih dahulu, bukan langsung dibuang, karena sebagian bisa jadi contoh sulit yang justru penting.

### Kurasi data untuk LLM

Pembuat LLM menghabiskan sangat banyak usaha untuk **menyaring** data dari internet. Langkah-langkah utamanya:

| Langkah | Tujuan | Contoh cara |
|---|---|---|
| **Deduplikasi** | Membuang teks yang sama atau hampir sama | Hash untuk yang identik; shingle + kemiripan Jaccard (atau MinHash) untuk yang mirip |
| **Filter bahasa** | Memastikan bahasa sesuai | Pendeteksi bahasa otomatis |
| **Filter kualitas** | Membuang spam, teks rusak, daftar kata kunci | Aturan sederhana (panjang, rasio simbol, kata yang berulang) dan model penilai kualitas |
| **Filter keamanan & privasi** | Membuang konten berbahaya dan data pribadi | Pendeteksi konten, penyamaran nomor telepon/email |
| **Dekontaminasi** | Memastikan soal ujian/benchmark tidak ada di data latih | Mencari kemiripan antara data latih dan eval set |
| **Pencampuran (*data mix*)** | Mengatur proporsi kode, matematika, percakapan, berbagai bahasa | Eksperimen dengan model kecil, lalu terapkan ke model besar |

Mengapa deduplikasi penting? Teks yang muncul ratusan kali (misalnya syarat dan ketentuan situs web) membuat model **menghafal** teks itu dan membuang kapasitasnya, sementara topik lain kurang terlatih. Berikut contoh deduplikasi sederhana:

```python
import re

def shingle(teks, n=3):
    kata = re.findall(r"\w+", teks.lower())
    return {" ".join(kata[i:i + n]) for i in range(max(1, len(kata) - n + 1))}

def jaccard(a, b):
    return len(a & b) / len(a | b)

def buang_duplikat(dokumen, ambang=0.5):
    disimpan, ciri = [], []
    for d in dokumen:
        s = shingle(d)
        if all(jaccard(s, c) < ambang for c in ciri):
            disimpan.append(d); ciri.append(s)
    return disimpan
```

Hasil untuk empat kalimat tentang kopi:
```
- Kopi gayo berasal dari dataran tinggi Aceh dan terkenal dengan aromanya yang kuat.
- Kopi toraja tumbuh di pegunungan Sulawesi Selatan dengan rasa yang seimbang.
kemiripan 1-2: 1.00, 1-3: 0.53
```

- `shingle` memotong kalimat menjadi potongan 3 kata yang saling tumpang-tindih ("kopi gayo berasal", "gayo berasal dari", ...). Huruf kecil dan tanda baca diabaikan, sehingga kalimat 1 dan 2 (yang hanya berbeda huruf besar dan tanda baca) dianggap identik: kemiripan 1,00.
- `jaccard` menghitung kemiripan: jumlah potongan yang sama dibagi jumlah semua potongan unik. Kalimat 3 hanya mengganti beberapa kata, sehingga kemiripannya 0,53, di atas ambang 0,5, dan dianggap duplikat.
- Untuk jutaan dokumen, membandingkan semua pasangan terlalu lambat. Teknik **MinHash + LSH** memperkirakan kemiripan Jaccard dengan sangat cepat (misalnya dengan pustaka `datasketch`).

## 31.4 Siklus perbaikan terarah: perbaiki kelemahan, bukan menambah secara acak

Cara paling efektif untuk membuat model lebih cerdas dalam proyek nyata bukanlah menambah data sebanyak-banyaknya, tetapi **menemukan di mana model gagal, lalu memperbaiki penyebabnya**.

![Siklus perbaikan terarah: ukur, analisis kesalahan, perbaiki, latih ulang](../gambar/24-siklus-perbaikan.png)

Eksperimen C mensimulasikan model yang datanya timpang: angka 3 dan 8 hanya punya 8 contoh, angka lain 60 contoh. Lalu kita punya "anggaran" untuk menambah 80 contoh.

```
=== C. Perbaikan terarah ===
Model awal: akurasi 92.2%. Kelas terlemah menurut analisis kesalahan: angka 8 (60%), angka 3 (84%)
+80 contoh ACAK                   : akurasi 95.4%
+80 contoh KHUSUS kelas terlemah  : akurasi 95.9% (angka 8: 60% -> 94%, angka 3: 84% -> 91%)
```

Perhatikan:

- **Analisis kesalahan per kelas** langsung menunjukkan masalahnya: akurasi total 92,2% terlihat lumayan, tetapi angka 8 hanya benar 60%. Angka rata-rata **menyembunyikan** kelemahan.
- Dengan jumlah data tambahan yang sama, menambah data **khusus** untuk kelas terlemah memberi akurasi total sedikit lebih tinggi, dan yang terpenting, memperbaiki kelemahan terbesar: angka 8 naik dari 60% ke 94%.
- Dalam proyek nyata, menambah data sering mahal (harus dikumpulkan dan dilabeli manusia). Perbaikan terarah membuat setiap rupiah lebih berdampak.

### Menerapkan siklus ini pada LLM

1. **Kumpulkan kegagalan** dari eval set dan dari penggunaan nyata (tombol suka/tidak suka, keluhan pengguna).
2. **Kelompokkan jenis kegagalannya.** Contoh untuk chatbot CS: (a) salah menyebut harga, (b) tidak tahu kebijakan retur terbaru, (c) bahasa terlalu kaku, (d) tidak menolak pertanyaan di luar topik.
3. **Hitung frekuensi setiap kelompok**, lalu perbaiki yang paling sering dan paling merugikan dulu.
4. **Pilih perbaikan yang sesuai penyebabnya:**
   - (a) dan (b) adalah masalah **pengetahuan** → perbaiki RAG atau dokumennya, bukan fine-tuning.
   - (c) adalah masalah **gaya** → 100–300 contoh SFT dengan gaya yang diinginkan.
   - (d) adalah masalah **perilaku** → tambahkan contoh penolakan ke data SFT, atau pasangan preferensi untuk DPO (Bab 28.7).
5. **Latih ulang dan ukur dengan eval set yang sama.** Periksa juga **regresi**: kemampuan lain yang tadinya bagus jangan sampai memburuk.

## 31.5 Data sintetis dan belajar dari model yang lebih kuat

Mengumpulkan dan melabeli data oleh manusia itu mahal. Solusi yang semakin populer adalah **data sintetis**: data yang dibuat oleh model AI.

| Teknik | Cara kerja | Contoh |
|---|---|---|
| **Distilasi lewat data** | Model besar (guru) menjawab ribuan pertanyaan; model kecil (murid) dilatih meniru jawabannya | Model 70B membuat 10.000 jawaban CS, model 3B di-fine-tune dengan jawaban itu (Bab 29.6) |
| **Self-instruct** | Model membuat variasi pertanyaan baru dari beberapa contoh awal | Dari 20 pertanyaan pelanggan, dibuat 2.000 variasi |
| **Rejection sampling** | Buat banyak jawaban, simpan hanya yang **terbukti benar** | Untuk soal matematika, simpan jawaban yang hasil akhirnya cocok dengan kunci; untuk kode, simpan yang lulus unit test |
| **Augmentasi** | Mengubah data yang ada tanpa mengubah maknanya | Parafrase, menambahkan salah ketik, menerjemahkan bolak-balik |

**Rejection sampling** sangat kuat karena ada **pemeriksa otomatis**. Model tidak hanya meniru, tetapi belajar dari jawabannya sendiri yang terbukti benar. Inilah salah satu cara model belajar bernalar lebih baik.

**Risiko data sintetis dan cara mengatasinya:**

- **Kesalahan ikut ditiru.** Jika model guru salah, murid ikut salah. → Verifikasi otomatis bila memungkinkan, dan periksa sampel secara manual.
- **Kurang beragam.** Model cenderung menghasilkan gaya dan pola yang mirip-mirip. → Variasikan prompt, topik, tingkat kesulitan, dan persona; buang yang mirip (deduplikasi, 31.3).
- **Penurunan kualitas berulang (*model collapse*).** Model yang dilatih berulang kali hanya dengan data sintetis buatannya sendiri bisa kehilangan keragaman. → Selalu campurkan dengan data asli.
- **Syarat penggunaan.** Beberapa penyedia API melarang memakai keluaran modelnya untuk melatih model pesaing, dan lisensi model terbuka juga punya aturan masing-masing. → Baca syarat dan lisensinya sebelum membuat data sintetis untuk training.

## 31.6 Urutan belajar: curriculum learning dan "pendinginan"

Manusia belajar dari yang mudah ke yang sulit: penjumlahan dulu, baru perkalian, lalu aljabar. **Curriculum learning** menerapkan ide yang sama pada model: urutkan data dari yang mudah ke yang sulit, atau tambahkan data sulit secara bertahap.

Dalam praktik, hasilnya bervariasi: untuk banyak tugas, mengacak data biasa sudah cukup baik. Namun ada beberapa bentuk "kurikulum" yang terbukti berguna:

- **Data berkualitas tinggi di akhir training.** Banyak LLM modern dilatih dengan data campuran yang sangat banyak, lalu pada tahap akhir (saat learning rate diturunkan, sering disebut *annealing*), proporsi data berkualitas tinggi seperti matematika, kode, dan teks pilihan dinaikkan.
- **Bertahap dalam panjang konteks.** Model dilatih dengan teks pendek dulu (lebih murah), lalu diperpanjang ke konteks panjang di tahap akhir.
- **Bertahap dalam tingkat kesulitan untuk RL.** Soal yang terlalu sulit tidak pernah terjawab benar, sehingga tidak ada hadiah untuk dipelajari. Soal yang terlalu mudah selalu benar, sehingga tidak ada yang bisa diperbaiki. Memilih soal yang kesulitannya "pas" (kadang benar, kadang salah) membuat RL jauh lebih efisien.

## 31.7 Melatih kemampuan bernalar

Penalaran (*reasoning*) adalah kemampuan memecahkan masalah dalam beberapa langkah. Tiga cara utama untuk meningkatkannya:

**1. Data dengan langkah-langkah (chain-of-thought).** Latih model dengan contoh yang menunjukkan **langkah berpikir**, bukan hanya jawaban akhir. Model yang melihat "3 × 85.000 = 255.000, jadi totalnya Rp255.000" belajar polanya lebih baik daripada model yang hanya melihat "Rp255.000".

**2. RL dengan hadiah yang bisa diverifikasi (RLVR).** Seperti dijelaskan di Bab 30.10: model mencoba menjawab, jawaban yang benar diberi hadiah, dan model belajar sendiri strategi berpikir yang lebih sering menghasilkan jawaban benar. Kuncinya adalah **fungsi hadiah yang baik**:

```python
import re

def hadiah(jawaban_model, jawaban_benar):
    """Reward yang bisa dicek otomatis: 1 jika jawaban akhir benar, plus sedikit untuk format yang rapi."""
    m = re.search(r"<jawaban>\s*(.+?)\s*</jawaban>", jawaban_model, flags=re.S)
    if not m:
        return 0.0                                   # tidak mengikuti format: tidak dapat apa-apa
    skor_format = 0.1
    angka = m.group(1).replace(".", "").replace(",", ".").strip()
    try:
        benar = abs(float(angka) - float(jawaban_benar)) < 1e-6
    except ValueError:
        benar = False
    return skor_format + (1.0 if benar else 0.0)
```

Hasil untuk tiga jawaban:
```
1.1  <- Harga 3 kg = 3 × 85.000 = 255.000. <jawaban>255.000</jawaban>
0.1  <- Mungkin sekitar 250 ribu. <jawaban>250.000</jawaban>
0.0  <- Jawabannya 255000
```

- Jawaban pertama benar dan formatnya rapi: hadiah tertinggi (1,1).
- Jawaban kedua mengikuti format tetapi salah: hanya hadiah format (0,1).
- Jawaban ketiga sebenarnya benar, tetapi tidak memakai tag `<jawaban>`, sehingga tidak bisa diperiksa otomatis: 0. Hadiah format kecil ini mengajari model agar jawabannya selalu bisa dicek.
- `replace(".", "").replace(",", ".")` mengubah penulisan angka Indonesia (titik sebagai pemisah ribuan, koma untuk desimal) menjadi format yang bisa dibaca Python.

**Waspadai *reward hacking*:** model sangat pandai mencari celah. Jika hadiahnya hanya "jawaban mengandung angka 255.000", model bisa belajar menuliskan banyak angka sekaligus. Jika hadiah kode hanya "program tidak error", model bisa belajar menulis program kosong. Periksa sampel jawaban secara berkala selama training, dan buat fungsi hadiah yang tidak bisa diakali dengan mudah.

**3. Model yang lebih besar dan data pretraining yang kaya matematika serta kode.** Kemampuan penalaran sangat terkait dengan kapasitas model dan jenis data yang dilihatnya saat pretraining. Fine-tuning dan RL mengasah kemampuan yang sudah ada, tetapi sulit menciptakan kemampuan yang sama sekali tidak ada di model dasar.

## 31.8 Berpikir lebih lama saat menjawab (test-time compute)

Selain membuat model lebih pintar saat training, kita juga bisa membuatnya menjawab lebih baik dengan memberinya **lebih banyak komputasi saat menjawab**.

| Teknik | Cara | Biaya |
|---|---|---|
| **Chain-of-thought** | Minta model menuliskan langkah-langkahnya sebelum menjawab (Bab 18.3) | Lebih banyak token |
| **Self-consistency** | Jawab beberapa kali dengan temperature > 0, lalu ambil jawaban terbanyak | N kali biaya |
| **Best-of-N dengan pemeriksa** | Buat N jawaban, pilih yang lolos pemeriksaan (unit test, reward model, aturan) | N kali biaya + pemeriksaan |
| **Model penalaran** | Model yang sudah dilatih untuk berpikir panjang sebelum menjawab (Bab 13.10) | Jawaban lebih lambat dan lebih mahal |

Eksperimen D menghitung manfaat self-consistency dengan rumus peluang (distribusi binomial):

```
Peluang benar sekali jawab 60%: 1 jawaban -> 60.0%, 5 jawaban -> 68.3%, 11 jawaban -> 75.3%, 21 jawaban -> 82.6%
Peluang benar sekali jawab 70%: 1 jawaban -> 70.0%, 5 jawaban -> 83.7%, 11 jawaban -> 92.2%, 21 jawaban -> 97.4%
```

![Akurasi self-consistency naik seiring jumlah jawaban yang divoting](../gambar/24-self-consistency.png)

Cara menghitungnya untuk 5 jawaban dengan peluang benar 60%: hasil voting benar jika minimal 3 dari 5 jawaban benar.
```
P(3 benar) = C(5,3) × 0,6³ × 0,4² = 10 × 0,216 × 0,16 = 0,3456
P(4 benar) = C(5,4) × 0,6⁴ × 0,4  =  5 × 0,1296 × 0,4 = 0,2592
P(5 benar) = 0,6⁵                                  = 0,0778
Total                                               ≈ 0,683 = 68,3%
```

Pelajaran:

- Teknik ini hanya membantu jika model **lebih sering benar daripada salah** untuk soal itu. Jika model biasanya salah, voting justru memperkuat kesalahannya.
- Angka di atas mengasumsikan setiap jawaban **independen**. Kenyataannya, jawaban model saling mirip dan sering salah dengan cara yang sama, sehingga peningkatan nyatanya lebih kecil. Tetap ukur dengan eval set.
- Biayanya naik sebanding jumlah jawaban. Gunakan untuk soal yang penting dan jawabannya bisa dibandingkan (angka, pilihan ganda, kategori).

## 31.9 Jangan lupa: kadang yang perlu dibuat cerdas adalah sistemnya

Tidak semua masalah perlu diselesaikan dengan melatih ulang model:

| Masalah | Solusi tanpa training | Bab |
|---|---|---|
| Tidak tahu fakta terbaru atau dokumen internal | RAG | 20 |
| Salah berhitung | Beri alat kalkulator atau eksekusi kode | 21 |
| Format jawaban tidak konsisten | Structured output | 16.7, 18.4 |
| Pertanyaan sulit jarang muncul | Routing ke model yang lebih besar | 25.5 |
| Salah memahami konteks panjang | Context engineering | 20.13 |

Sistem seperti ini sering membuat aplikasi "lebih cerdas" dengan biaya jauh lebih murah dan lebih cepat dicoba daripada training.

## 31.10 Peta keputusan: gejala → tuas yang tepat

| Gejala yang terlihat | Kemungkinan penyebab | Tuas yang paling tepat |
|---|---|---|
| Galat latih dan galat uji sama-sama tinggi | Model terlalu kecil / training terlalu singkat | Perbesar model, latih lebih lama, cek learning rate (Bab 27) |
| Galat latih rendah, galat uji tinggi | Overfitting | Tambah data, augmentasi, regularisasi (Bab 27.5) |
| Kurva galat masih turun saat data ditambah | Kekurangan data | Kumpulkan data, data sintetis terverifikasi (31.5) |
| Akurasi bagus rata-rata, tetapi buruk di kelompok tertentu | Data timpang | Perbaikan terarah (31.4) |
| Model "yakin" tetapi sering salah di contoh tertentu | Label salah / data kotor | Bersihkan data (31.3) |
| LLM tidak tahu fakta domainmu | Pengetahuan tidak ada di model | RAG (Bab 20); jika sangat luas, continued pretraining |
| LLM tahu, tetapi format/gaya salah | Perilaku | Prompt, structured output, SFT (Bab 28) |
| LLM lemah di soal bertingkat | Penalaran | Model penalaran, CoT, self-consistency, RLVR (31.7–31.8) |
| Skor benchmark tinggi, tetapi buruk di dunia nyata | Kontaminasi atau eval set tidak mewakili | Dekontaminasi, buat eval set dari kasus nyata (Bab 40) |

## 31.11 Praktik: menjalankan `model_makin_cerdas.py`

```
python kode/model_makin_cerdas.py
```

Program berjalan ±20 detik sampai 2 menit di CPU dan menampilkan hasil keempat eksperimen di atas, serta menyimpan grafik `contoh-hasil/skala_mini.png`. Bagian-bagian terpentingnya:

```python
idx = rng.choice(len(X_latih), n, replace=False)
akurasi = np.mean([accuracy_score(y_uji, latih_mlp(X_latih[idx], y_latih[idx], lebar, s).predict(X_uji))
                   for s in range(2)])
```

- Untuk setiap jumlah data `n`, diambil `n` contoh acak dari data latih.
- Setiap konfigurasi dilatih **dua kali dengan seed berbeda** (`s` = 0 dan 1), lalu akurasinya dirata-rata. Dengan data sangat sedikit, hasil satu kali training bisa sangat dipengaruhi keberuntungan; merata-ratakan beberapa percobaan membuat kesimpulan lebih bisa dipercaya.
- Semua model diuji pada **data uji yang sama** (`X_uji`), sehingga perbandingannya adil.

```python
y_kotor[rusak] = (y_kotor[rusak] + rng.integers(1, 10, len(rusak))) % 10
```

- Label dirusak dengan menambahkan angka acak 1–9 lalu mengambil sisa bagi 10. Karena yang ditambahkan tidak pernah 0 atau 10, label baru **pasti berbeda** dari label asli.

```python
terlemah = sorted(kelas0, key=kelas0.get)[:2]
khusus = rng.choice(cadangan_idx[np.isin(y_latih[cadangan_idx], terlemah)], tambah, replace=False)
```

- `kelas0` berisi akurasi setiap kelas. Diurutkan dari yang terendah, lalu diambil dua kelas terlemah. Inilah **analisis kesalahan** versi paling sederhana.
- Data tambahan diambil hanya dari kelas-kelas terlemah itu.

Coba ubah angka-angkanya: tingkat kerusakan label (25%), ambang kecurigaan (0,2), jumlah data tambahan (80), dan amati bagaimana hasilnya berubah.

## 31.12 Kesalahan umum

| Kesalahan | Akibat | Solusi |
|---|---|---|
| Data uji bocor ke data latih (kontaminasi) | Model terlihat cerdas, padahal menghafal | Pisahkan data sejak awal; cek kemiripan latih–uji |
| Menambah data tanpa analisis kesalahan | Biaya besar, peningkatan kecil | Perbaikan terarah (31.4) |
| Mengejar skor benchmark publik | Model bagus di benchmark, buruk di tugas nyata | Eval set dari kasus nyata milikmu |
| Fine-tuning untuk menambah pengetahuan yang sering berubah | Pengetahuan cepat basi, halusinasi | RAG untuk pengetahuan; fine-tuning untuk perilaku |
| Memakai data sintetis tanpa verifikasi | Kesalahan model guru ikut ditiru | Rejection sampling, cek sampel manual |
| Hanya melihat akurasi rata-rata | Kelemahan di kelompok tertentu tersembunyi | Analisis per kelas/kategori |
| Tidak memeriksa regresi | Perbaikan satu kemampuan merusak kemampuan lain | Eval set yang mencakup semua kemampuan penting |
| Reward RL yang mudah diakali | Model belajar "curang" | Periksa sampel; perbaiki fungsi hadiah (31.7) |

## Latihan Bab 31

1. Jalankan `model_makin_cerdas.py`. Tambahkan model 256 neuron ke daftar `ukuran_model`. Apakah galatnya masih turun? Pada jumlah data berapa model besar mulai unggul?
2. Ubah tingkat kerusakan label menjadi 10% dan 40%. Bagaimana pengaruhnya terhadap akurasi sebelum dan sesudah dibersihkan?
3. Hitung dengan tangan peluang self-consistency untuk 3 jawaban dengan peluang benar 70%. Cocokkan dengan grafik di 31.8.
4. Hitung jumlah token "seimbang" (aturan 20×) dan komputasi training (6 × parameter × token) untuk model 1B. Berapa lama di GPU 100 TFLOPS dengan efisiensi 40%?
5. Ambil 20 kegagalan dari chatbot atau sistem RAG milikmu. Kelompokkan jenis kegagalannya, lalu tentukan tuas yang tepat untuk setiap kelompok memakai tabel 31.10.
6. Tulis fungsi hadiah untuk soal "ubah kalimat menjadi JSON dengan kunci nama dan umur". Bagaimana model bisa mengakali fungsi hadiahmu, dan bagaimana mencegahnya?

**Intinya Bab 31:** Model menjadi lebih cerdas lewat lima tuas: data (jumlah, kualitas, keragaman), ukuran model dan komputasi, cara melatih (SFT, preference tuning, RL dengan hadiah terverifikasi), komputasi saat menjawab, dan sistem di sekitarnya (RAG, alat, routing). Galat turun berpola saat data dan model bertambah, tetapi data yang bersih dan perbaikan yang terarah pada kelemahan sering memberi peningkatan terbesar dengan biaya terkecil. Selalu ukur dengan eval set yang terpisah, dan pilih tuas berdasarkan gejala yang terlihat.
