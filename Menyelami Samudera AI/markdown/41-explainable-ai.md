# Bab 41 — Explainable AI: Memahami Mengapa Model Mengambil Keputusan

> **Tingkat:** Lanjut · **Prasyarat:** Bab 6, 8 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** tidak
>
> Bab tingkat lanjut. Jika tujuanmu **memakai** AI (bukan melatih atau mengubah model), bab ini boleh dilewati dulu dan dibaca nanti.

Model AI sering disebut **kotak hitam**: data masuk, jawaban keluar, tetapi alasannya tidak terlihat. Untuk tugas ringan seperti merekomendasikan lagu, mungkin itu tidak masalah. Tetapi bagaimana jika model menolak pengajuan kredit seseorang, menandai tumor sebagai ganas, atau menyaring lamaran kerja? Orang berhak tahu **mengapa**. Pengembang juga perlu tahu, untuk memastikan model benar-benar belajar hal yang masuk akal.

Bab ini membahas **Explainable AI (XAI)**: teknik-teknik untuk mengintip alasan di balik keputusan model, untuk data tabel, gambar, teks, dan LLM, lengkap dengan program yang bisa kamu jalankan.

## 41.1 Mengapa penjelasan penting?

| Alasan | Contoh |
|---|---|
| **Menemukan "jalan pintas" yang salah** | Model pendeteksi penyakit daun ternyata mengenali **meja putih** tempat foto daun sakit diambil, bukan penyakitnya (Bab 9.12) |
| **Membangun kepercayaan** | Dokter lebih percaya jika tahu bagian mana dari hasil pemeriksaan yang memengaruhi tebakan model |
| **Keadilan** | Memeriksa apakah model kredit diam-diam memakai faktor yang tidak adil, misalnya kode pos sebagai pengganti suku atau agama (Bab 45.1) |
| **Aturan dan hak pengguna** | Regulasi untuk sistem berisiko tinggi menuntut transparansi dan dokumentasi (Bab 45.10) |
| **Memperbaiki model** | Mengetahui fitur apa yang diandalkan model membantu memilih data dan fitur yang lebih baik (Bab 31) |

Dua jenis penjelasan:

- **Global:** bagaimana model bekerja **secara umum**. "Secara keseluruhan, ukuran tumor adalah faktor terpenting."
- **Lokal:** mengapa model mengambil **satu keputusan tertentu**. "Pasien ini diprediksi jinak terutama karena radius tumornya kecil."

## 41.2 Model yang mudah dijelaskan sejak awal

Cara paling jujur untuk mendapat penjelasan adalah memakai model yang **memang mudah dibaca**:

- **Regresi linear/logistik:** setiap fitur punya bobot. Bobot positif mendorong ke satu arah, negatif ke arah lain.
- **Decision tree kecil:** bisa digambar sebagai serangkaian pertanyaan "jika… maka…".

Masalahnya, model sederhana kadang kurang akurat. Pada data tumor di program bab ini:

- Gradient boosting (kotak hitam): akurasi **95,8%**.
- Regresi logistik dengan regularisasi L1, yang hanya memakai **8 dari 30 fitur**: akurasi **93,7%**.

Selisihnya hanya 2 poin. Untuk keputusan yang berdampak besar, model yang sedikit kurang akurat tetapi bisa dijelaskan sepenuhnya sering lebih tepat dipilih. Selalu coba model sederhana dulu sebelum menyimpulkan bahwa kotak hitam diperlukan.

**Regularisasi L1** (Bab 27.5) memberi "hukuman" pada setiap bobot yang tidak nol, sehingga model terdorong memakai sesedikit mungkin fitur. Hasilnya model yang lebih ringkas dan mudah dibaca.

## 41.3 Penjelasan global: permutation importance

**Ide:** acak nilai satu fitur di data uji (sehingga fitur itu kehilangan maknanya), lalu lihat seberapa besar akurasi model **turun**. Fitur yang penting akan membuat akurasi turun banyak; fitur yang tidak dipakai model tidak berpengaruh.

**Analogi:** untuk mengetahui pemain mana yang paling penting dalam tim sepak bola, ganti satu pemain dengan pemain acak, lalu lihat seberapa sering tim kalah.

**Contoh hitung tangan.** Model menebak benar 90 dari 100 pasien. Setelah kolom "radius" diacak, model hanya benar 84 kali. Pentingnya radius = 90% − 84% = **6 poin**. Ulangi pengacakan beberapa kali dan ambil rata-ratanya, karena hasil satu kali pengacakan dipengaruhi keberuntungan.

Hasil program untuk gradient boosting:

```
Fitur paling penting (akurasi turun berapa jika fitur diacak):
  worst radius           -3.8%
  worst concave points   -3.6%
  worst texture          -3.1%
  mean concave points    -2.8%
  area error             -2.0%
```

Ukuran tumor (radius), bentuk cekungan (*concave points*), dan tekstur adalah fitur terpenting, masuk akal secara medis.

**Hati-hati dengan fitur yang saling berkaitan.** Data ini punya *mean radius*, *worst radius*, *mean perimeter*, dan *mean area*, yang semuanya mengukur ukuran tumor. Jika satu diacak, model masih bisa memakai yang lain, sehingga kepentingan masing-masing terlihat lebih kecil dari yang sebenarnya. Kelompokkan fitur yang mirip sebelum menyimpulkan.

## 41.4 Penjelasan lokal: kontribusi setiap fitur

### Untuk model linear: tepat dan sederhana

Pada regresi logistik, skor = titik awal + jumlah (bobot × nilai fitur). Jika fitur sudah distandardisasi (0 = rata-rata), maka **bobot × nilai** adalah kontribusi persis setiap fitur dibanding pasien rata-rata:

```python
x = skala.transform(X_uji[pasien:pasien + 1])[0]     # nilai fitur dalam satuan simpangan baku dari rata-rata
kontribusi = lr.coef_[0] * x
logit = lr.intercept_[0] + kontribusi.sum()
```

Hasil untuk satu pasien:

```
Penjelasan untuk pasien #3 (label asli: jinak):
  titik awal (pasien rata-rata) : +0.36
  worst radius           +2.84 -> jinak   (nilai 10.7)
  worst texture          -1.41 -> ganas   (nilai 36.9)
  worst concave points   +0.94 -> jinak   (nilai 0.0487)
  mean concave points    +0.84 -> jinak   (nilai 0.0104)
  mean concavity         +0.29 -> jinak   (nilai 0.0154)
  ... 3 fitur lain         +0.35   (22 fitur berbobot 0 tidak berpengaruh)
  total skor = +4.20  -> peluang jinak = 98.5%  (dicek: 98.5%)
```

Cara membacanya:

- Mulai dari skor pasien rata-rata (+0,36).
- Radius tumor yang **kecil** (10,7) mendorong kuat ke arah jinak (+2,84).
- Tekstur yang **tinggi** (36,9) justru mendorong ke arah ganas (−1,41). Ini informasi penting: walaupun kesimpulannya jinak, ada satu tanda yang perlu diperhatikan dokter.
- Jumlah semua kontribusi = +4,20. Diubah dengan fungsi sigmoid (Bab 5): 1 ÷ (1 + e^−4,20) = **98,5%** jinak. Angka ini persis sama dengan hasil `predict_proba` model, bukti bahwa penjelasannya **lengkap**: tidak ada bagian keputusan yang tersembunyi.

### Untuk model apa pun: SHAP

Untuk model kotak hitam (gradient boosting, neural network), kontribusi fitur tidak bisa dibaca langsung dari bobot. Metode paling populer adalah **SHAP** (*SHapley Additive exPlanations*), yang berasal dari teori permainan.

**Analogi:** tiga teman patungan usaha dan mendapat untung. Bagaimana membagi untungnya dengan adil, jika kontribusi setiap orang bergantung pada siapa saja yang ikut? Jawaban teori permainan (nilai Shapley): rata-ratakan **tambahan untung** yang dibawa setiap orang di semua urutan bergabung yang mungkin.

**Contoh hitung tangan dengan 2 fitur** (A = radius, B = tekstur). Misalkan peluang "ganas" yang ditebak model:

| Fitur yang diketahui | Peluang ganas |
|---|---|
| Tidak ada (rata-rata semua pasien) | 0,20 |
| Hanya A | 0,50 |
| Hanya B | 0,40 |
| A dan B | 0,90 |

Ada dua urutan bergabung:

- **A dulu, lalu B:** A menambah 0,50 − 0,20 = 0,30; B menambah 0,90 − 0,50 = 0,40.
- **B dulu, lalu A:** B menambah 0,40 − 0,20 = 0,20; A menambah 0,90 − 0,40 = 0,50.

Nilai SHAP = rata-rata kedua urutan:
```
SHAP(A) = (0,30 + 0,50) ÷ 2 = 0,40
SHAP(B) = (0,40 + 0,20) ÷ 2 = 0,30
Jumlah  = 0,70 = 0,90 − 0,20   ✓ (selalu sama dengan selisih dari rata-rata)
```

Untuk banyak fitur, menghitung semua urutan sangat berat, sehingga pustaka `shap` memakai rumus cepat khusus untuk model pohon dan pendekatan sampling untuk model lain:

```python
# pip install shap
import shap
penjelas = shap.TreeExplainer(model_gradient_boosting)
nilai = penjelas(X_uji)                  # kontribusi setiap fitur untuk setiap pasien
shap.plots.waterfall(nilai[3])           # grafik penjelasan untuk pasien #3
shap.plots.beeswarm(nilai)               # ringkasan global
```

(Kode `shap` di atas tidak diuji di lingkungan pembuatan buku ini; nama fungsi bisa berubah antarversi.)

Untuk model linear dengan fitur yang dianggap saling bebas, nilai SHAP sama dengan kontribusi "bobot × nilai" seperti di atas. Metode lain yang juga populer adalah **LIME**, yang menjelaskan satu keputusan dengan membuat model linear kecil di sekitar data itu.

## 41.5 Menjelaskan model gambar

Untuk gambar, pertanyaannya: **bagian gambar mana** yang paling memengaruhi keputusan?

| Metode | Cara | Kelebihan / kekurangan |
|---|---|---|
| **Saliency (gradien)** | Hitung seberapa besar skor berubah jika setiap piksel diubah sedikit (gradien, Bab 5) | Cepat; hasilnya sering berbintik-bintik dan sensitif |
| **Occlusion** | Tutup sebagian gambar bergantian, lihat seberapa turun skornya | Mudah dipahami; lambat untuk gambar besar |
| **Grad-CAM** | Gabungkan peta fitur lapisan konvolusi terakhir dengan gradiennya | Peta halus dan terfokus; standar untuk CNN |

Program menerapkan saliency dan occlusion pada CNN pengenal angka (gambar 8×8 piksel, akurasi 98,2%):

```python
def occlusion(gbr, kelas, ukuran=2):
    dasar = cnn(gbr)[0, kelas].item()                       # skor awal untuk kelas yang benar
    for r in range(0, 8, ukuran):
        for c in range(0, 8, ukuran):
            t = gbr.clone(); t[0, 0, r:r + ukuran, c:c + ukuran] = 0     # tutup kotak 2×2
            peta[r:r + ukuran, c:c + ukuran] = dasar - cnn(t)[0, kelas].item()
```

- Yang diukur adalah **skor mentah (logit)**, bukan peluang. Untuk gambar yang sangat jelas, peluangnya ±100% dan hampir tidak berubah walaupun sebagian ditutup, sehingga perbedaannya tidak terlihat. Skor mentah lebih peka.

![Peta saliency dan occlusion untuk angka 0, 3, dan 7](../gambar/38-xai-gambar.png)

```
Angka 0: skor 18.8; menutup kotak baris 6-7, kolom 4-5 paling berpengaruh (skor turun 4.5)
Angka 3: skor 21.1; menutup kotak baris 0-1, kolom 2-3 paling berpengaruh (skor turun 6.3)
Angka 7: skor 13.0; menutup kotak baris 4-5, kolom 4-5 paling berpengaruh (skor turun 7.8)
```

Bagian terpenting untuk angka 0 adalah lengkung bawahnya, untuk angka 3 adalah garis atasnya, dan untuk angka 7 adalah garis miringnya. Pada gambar sungguhan yang lebih besar, peta seperti ini bisa memperlihatkan apakah model pengenal penyakit daun benar-benar melihat bercak di daun, atau malah melihat latar belakang.

**Penting:** peta-peta ini adalah **petunjuk**, bukan bukti. Metode yang berbeda bisa memberi peta yang berbeda (bandingkan kolom saliency dan occlusion). Gunakan beberapa metode dan cek dengan percobaan: misalnya, ganti latar belakang foto, lalu lihat apakah tebakan model berubah.

## 41.6 Menjelaskan model teks

Untuk model klasifikasi teks sederhana (TF-IDF + regresi logistik, Bab 6 dan 12), kontribusi setiap kata dihitung seperti pada data tabel: bobot kata × nilai TF-IDF-nya.

```
"kopinya wangi tapi pengiriman lama" -> positif 40%
   kontribusi: wangi (+0.48), lama (-0.47), pengiriman lama (-0.32), tapi (-0.28), pengiriman (+0.17), kopinya (-0.01)
"rasa enak, kemasan bocor, tetap puas" -> positif 57%
   kontribusi: bocor (-0.33), kemasan bocor (-0.33), rasa (+0.32), puas (+0.28), kemasan (+0.17), enak (+0.13)
```

Penjelasannya masuk akal: "wangi" dan "puas" mendorong ke positif, "lama" dan "bocor" ke negatif. Tetapi perhatikan **"tapi" (−0,28)**: kata "tapi" sendiri tidak negatif. Model belajar asosiasi ini karena di 24 contoh latihnya, "tapi" hanya muncul di ulasan negatif ("mahal **tapi** rasanya biasa"). Inilah gunanya XAI: memperlihatkan bahwa model belajar **kebetulan di data**, sehingga kita tahu perlu menambah contoh ulasan positif yang memakai kata "tapi".

## 41.7 Menjelaskan LLM

LLM jauh lebih sulit dijelaskan: miliaran parameter, puluhan lapisan, dan keputusan yang tersebar di seluruh jaringan. Beberapa pendekatan:

| Pendekatan | Cara | Catatan |
|---|---|---|
| **Meminta model menjelaskan** | "Jelaskan alasanmu" / chain-of-thought | Berguna, tetapi penjelasan yang ditulis model **belum tentu** mencerminkan proses sebenarnya di dalam model |
| **Sumber dan kutipan (RAG)** | Tampilkan dokumen yang dipakai untuk menjawab (Bab 20) | Penjelasan yang paling praktis dan bisa diperiksa pengguna |
| **Visualisasi attention** | Lihat token mana yang "diperhatikan" setiap head (Bab 12.4) | Menarik, tetapi attention bukan penjelasan yang lengkap |
| **Logit lens** | Ubah keadaan tersembunyi di lapisan tengah langsung menjadi tebakan token, untuk melihat bagaimana jawaban "terbentuk" lapis demi lapis | Teknik riset |
| **Probing** | Latih model kecil untuk membaca informasi tertentu (misalnya "kalimat ini bahasa apa?") dari keadaan tersembunyi | Menunjukkan informasi apa yang tersimpan di lapisan mana |
| **Sparse autoencoder & fitur** | Uraikan aktivasi menjadi ribuan "fitur" yang lebih mudah dimaknai (misalnya fitur untuk "kode Python" atau "kota di Indonesia"), lalu bisa dipakai untuk mengarahkan perilaku model (*steering*, Bab 29.10) | Bidang riset *mechanistic interpretability* yang berkembang pesat |

Untuk aplikasi sehari-hari, cara paling berguna untuk membuat jawaban LLM "bisa dijelaskan" adalah **mendasarkan jawaban pada sumber yang bisa dilihat pengguna** (RAG dengan kutipan) dan **menyimpan log** prompt, dokumen yang diambil, dan jawaban, agar setiap jawaban bisa ditelusuri.

## 41.8 Praktik: menjalankan `explainable_ai.py`

```
python kode/explainable_ai.py
```

Program berjalan ±10–40 detik di CPU, menjalankan ketiga eksperimen di atas, dan menyimpan peta gambar di `contoh-hasil/xai_gambar.png`.

Coba ubah:

- Nomor pasien (`pasien = 3`) untuk melihat penjelasan pasien lain, termasuk yang diprediksi ganas.
- `C=0.15` pada regresi logistik L1: nilai lebih kecil = lebih sedikit fitur dipakai, lebih mudah dijelaskan, tetapi mungkin kurang akurat.
- Ukuran kotak occlusion (`ukuran=2`).
- Ulasan yang dijelaskan, dan tambahkan ulasan positif berisi kata "tapi" ke data latih untuk melihat apakah kontribusi negatif "tapi" hilang.

## 41.9 Kesalahan umum

| Kesalahan | Akibat | Solusi |
|---|---|---|
| Menganggap penjelasan = kebenaran | Kesimpulan salah tentang cara kerja model | Bandingkan beberapa metode; uji dengan percobaan |
| Mengabaikan fitur yang saling berkaitan | Kepentingan fitur terlihat lebih kecil atau tersebar | Kelompokkan fitur yang mirip |
| Langsung memakai kotak hitam | Kehilangan kesempatan memakai model yang bisa dijelaskan penuh | Coba model sederhana dulu |
| Mempercayai penjelasan yang ditulis LLM tentang dirinya | Penjelasan terdengar meyakinkan tetapi bisa tidak sesuai proses sebenarnya | Utamakan sumber/kutipan dan log yang bisa diperiksa |
| Hanya melihat penjelasan global | Keputusan individu yang aneh tidak terdeteksi | Periksa juga penjelasan lokal, terutama untuk kasus yang salah |
| Menjelaskan dengan istilah teknis kepada pengguna awam | Penjelasan tidak dipahami | Terjemahkan ke bahasa sehari-hari: "Faktor terbesar adalah…" |

## Latihan Bab 41

1. Hitung nilai SHAP dengan tangan untuk contoh 2 fitur jika peluang "hanya A" diubah menjadi 0,30. Pastikan jumlahnya tetap 0,70.
2. Jalankan `explainable_ai.py`. Pilih satu pasien yang diprediksi ganas, lalu tuliskan penjelasannya dalam 2–3 kalimat bahasa sehari-hari untuk dokter.
3. Ubah `C` pada regresi logistik L1 menjadi 0,05 dan 1,0. Berapa fitur yang dipakai dan berapa akurasinya?
4. Tambahkan 3 ulasan positif yang mengandung kata "tapi" ke data latih teks. Apakah kontribusi "tapi" berubah?
5. Pasang pustaka `shap`, lalu buat grafik penjelasan untuk model gradient boosting. Bandingkan fitur terpentingnya dengan hasil permutation importance.
6. Ambil model CNN dari Bab 9 (`cv_cnn_angka.py`). Terapkan occlusion pada contoh yang **salah** ditebak. Bagian mana yang membuat model bingung?

**Intinya Bab 41:** Explainable AI membantu memahami mengapa model mengambil keputusan, untuk menemukan jalan pintas yang salah, membangun kepercayaan, memeriksa keadilan, dan memenuhi aturan. Pilih model yang mudah dijelaskan jika selisih akurasinya kecil. Untuk penjelasan global, gunakan permutation importance; untuk penjelasan lokal, gunakan kontribusi fitur atau SHAP; untuk gambar, gunakan saliency, occlusion, atau Grad-CAM. Untuk LLM, penjelasan paling praktis adalah sumber yang bisa diperiksa. Ingat, setiap metode penjelasan hanyalah petunjuk, jadi bandingkan dan uji.
