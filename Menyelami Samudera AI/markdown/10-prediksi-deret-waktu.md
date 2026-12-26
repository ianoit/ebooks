# Bab 10 — Prediksi Deret Waktu: Meramal Penjualan, Stok, dan Permintaan

> **Tingkat:** Menengah · **Prasyarat:** Bab 6 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak

"Berapa banyak kopi yang akan terjual minggu depan?" "Berapa stok yang perlu disiapkan menjelang Lebaran?" "Berapa pengunjung situs web besok?" Pertanyaan seperti ini dijawab dengan **prediksi deret waktu** (*time series forecasting*), salah satu penerapan AI yang paling sering dipakai di dunia bisnis.

Deret waktu berbeda dari data yang kita pakai di Bab 6. Di sana, setiap baris data berdiri sendiri: urutannya boleh diacak. Pada deret waktu, **urutan adalah segalanya**. Penjualan hari ini berkaitan dengan penjualan kemarin, minggu lalu, dan tahun lalu. Mengabaikan hal ini adalah sumber kesalahan paling umum.

Bab ini membahas cara berpikir tentang deret waktu, cara membuat fitur, cara menguji ramalan dengan jujur, dan sebuah proyek lengkap: meramal penjualan harian toko online yang dipengaruhi akhir pekan, tanggal gajian, dan Lebaran.

## 10.1 Bagian-bagian sebuah deret waktu

Hampir setiap deret waktu bisa dipandang sebagai gabungan beberapa komponen:

| Komponen | Arti | Contoh |
|---|---|---|
| **Tren** | Arah jangka panjang | Penjualan naik pelan karena toko makin dikenal |
| **Musiman (*seasonality*)** | Pola yang berulang dengan periode tetap | Ramai setiap akhir pekan; ramai setiap tanggal gajian |
| **Kejadian khusus** | Peristiwa yang tidak berulang dengan periode tetap | Lebaran (tanggalnya maju ±11 hari setiap tahun), promo 12.12, libur panjang |
| **Noise** | Variasi acak yang tidak bisa ditebak | Hujan deras, kurir terlambat |

**Analogi:** bayangkan suara di sebuah pasar. Ada dengung keramaian yang makin lama makin besar (tren), suara azan yang terdengar pada jam-jam tertentu setiap hari (musiman), suara arak-arakan pengantin yang lewat sesekali (kejadian khusus), dan obrolan acak orang-orang (noise). Tugas model adalah mengenali tiga yang pertama; noise memang tidak bisa diramal.

Data dalam proyek bab ini dibuat dengan rumus berikut (agar kita tahu "jawaban" sebenarnya):

```
penjualan = dasar(tren) × efek_hari × efek_gajian × efek_lebaran × noise
```

- **Dasar:** mulai dari 100 unit per hari, naik 0,06 unit setiap hari.
- **Efek hari:** Sabtu ×1,25, Minggu ×1,30, Senin ×0,90.
- **Efek gajian:** tanggal 25 sampai tanggal 1 ×1,15.
- **Efek Lebaran:** 21 hari sebelum Lebaran, penjualan naik bertahap sampai ±2,2× (orang membeli hampers dan stok). Pada hari raya dan 3 hari sesudahnya, penjualan anjlok ke ±35% karena kurir libur.
- **Noise:** ±8%.

## 10.2 Aturan emas: masa depan tidak boleh bocor ke masa lalu

Di Bab 6, kita membagi data latih dan uji secara acak. **Untuk deret waktu, ini salah besar.** Jika data diacak, model bisa "mengintip" hari Rabu saat meramal hari Selasa, sesuatu yang mustahil di dunia nyata.

Proyek ini membuktikannya:

```
Evaluasi walk-forward: gradient boosting MAE 22,8
Jebakan - validasi dengan data DIACAK: MAE 13,4 (terlihat lebih bagus, tetapi menipu)
```

Model yang sama terlihat **hampir dua kali lebih akurat** jika diuji dengan cara yang salah. Jika kamu melaporkan angka 13,4 kepada atasan, lalu model dipakai dan ternyata galatnya 22,8, kepercayaan pada proyek AI-mu akan runtuh.

Cara yang benar disebut **walk-forward validation** (validasi berjalan maju):

```
Latih: Jan 2022 ─────────────── 5 Jan 2025 │ Uji: 6–12 Jan
Latih: Jan 2022 ─────────────── 12 Jan 2025 │ Uji: 13–19 Jan
Latih: Jan 2022 ─────────────── 19 Jan 2025 │ Uji: 20–26 Jan
... dan seterusnya sampai Juni 2025
```

Setiap minggu, model dilatih ulang **hanya dengan data sampai hari itu**, lalu meramal 7 hari berikutnya. Persis seperti yang akan terjadi saat model dipakai sungguhan.

## 10.3 Mulai dari pembanding sederhana (baseline)

Sebelum membuat model canggih, selalu buat **baseline**. Jika model canggihmu tidak mengalahkan baseline, ada yang salah.

| Baseline | Aturan | Kapan bagus |
|---|---|---|
| **Naif** | Besok = hari ini | Data yang berubah pelan tanpa pola mingguan |
| **Naif musiman** | Senin depan = Senin ini | Data dengan pola mingguan yang kuat |
| **Rata-rata bergerak** | Besok = rata-rata 7 hari terakhir | Data yang naik-turun acak di sekitar rata-rata |

Hasil di data proyek (Januari–Juni 2025):

```
Metode                   MAE     MAPE
naif                    65.3    47.2%
naif_musiman            42.5    27.4%
rata_bergerak           45.9    30.5%
gradient_boosting       22.8    11.2%
```

**Cara membaca metrik:**

- **MAE** (*Mean Absolute Error*): rata-rata selisih ramalan dengan kenyataan, dalam satuan aslinya. MAE 22,8 berarti ramalan rata-rata meleset ±23 unit per hari.
- **MAPE** (*Mean Absolute Percentage Error*): rata-rata selisih dalam persen. MAPE 11,2% berarti ramalan rata-rata meleset ±11%. MAPE mudah dipahami orang bisnis, tetapi menyesatkan jika ada hari dengan penjualan mendekati nol (pembaginya sangat kecil).

**Contoh hitung tangan.** Penjualan sebenarnya 3 hari: 200, 150, 180. Ramalan: 190, 165, 180.
```
Selisih absolut : 10, 15, 0        → MAE  = 25 ÷ 3 = 8,3 unit
Selisih persen  : 5%, 10%, 0%      → MAPE = 15% ÷ 3 = 5,0%
```

Naif musiman jauh lebih baik daripada naif biasa (42,5 vs 65,3), karena pola mingguan sangat kuat: Sabtu tidak bisa diramal dari Jumat. Model gradient boosting mengalahkan semuanya.

## 10.4 Membuat fitur: mengubah deret waktu menjadi tabel

Model seperti gradient boosting (Bab 6) membutuhkan **tabel**: setiap baris = satu hari, setiap kolom = satu fitur. Kita harus membuat fitur yang menggambarkan "apa yang sudah diketahui saat meramal".

```python
def buat_fitur(d):
    f = pd.DataFrame(index=d.index)
    f["hari"] = d.tanggal.dt.dayofweek
    f["tgl"] = d.tanggal.dt.day
    f["bulan"] = d.tanggal.dt.month
    f["ke_lebaran"] = d.ke_lebaran.clip(-5, 60)
    for lag in [7, 14, 21, 28]:
        f[f"lag{lag}"] = d.terjual.shift(lag)
    f["rata7_lalu"] = d.terjual.shift(7).rolling(7).mean()
    f["rata28_lalu"] = d.terjual.shift(7).rolling(28).mean()
    return f
```

Penjelasan setiap fitur:

| Fitur | Arti | Menangkap |
|---|---|---|
| `hari` | 0 = Senin … 6 = Minggu | Pola mingguan |
| `tgl` | Tanggal 1–31 | Efek gajian |
| `bulan` | 1–12 | Pola tahunan |
| `ke_lebaran` | Berapa hari lagi menuju Lebaran (negatif = sudah lewat) | Lonjakan & penurunan sekitar Lebaran |
| `lag7`, `lag14`, … | Penjualan 7, 14, … hari yang lalu | Kondisi terbaru |
| `rata7_lalu`, `rata28_lalu` | Rata-rata penjualan seminggu/sebulan, dihitung sampai 7 hari lalu | Tingkat penjualan terkini |

**Mengapa lag-nya minimal 7?** Kita ingin meramal **7 hari ke depan**. Saat meramal Minggu depan, penjualan kemarin (lag 1) untuk Minggu depan itu belum terjadi. Jika kita memakai `lag1`, model akan bergantung pada informasi yang tidak akan tersedia. Aturannya: **lag terkecil harus ≥ jarak ramalan (horizon)**.

**Mengapa `ke_lebaran` boleh dipakai?** Karena tanggal Lebaran sudah diketahui jauh hari dari kalender. Fitur yang berasal dari kalender (hari libur nasional, tanggal gajian, jadwal promo yang sudah direncanakan) aman dipakai untuk masa depan.

**Mengapa Lebaran butuh fitur khusus?** Lebaran bergeser sekitar 11 hari lebih awal setiap tahun (mengikuti kalender Hijriah): 2 Mei 2022, 22 April 2023, 10 April 2024, 31 Maret 2025. Fitur `bulan` saja tidak akan bisa menangkapnya, karena "April" berarti menjelang Lebaran pada tahun 2023 dan 2024, tetapi sesudah Lebaran pada tahun 2025. Hal yang sama berlaku untuk Ramadan, Iduladha, Imlek, dan hari raya lain yang tanggal Masehinya berpindah-pindah.

## 10.5 Dua jebakan teknis dan cara mengatasinya

### Jebakan 1: model pohon tidak bisa "melanjutkan tren"

Model berbasis pohon (decision tree, random forest, gradient boosting) hanya bisa menebak angka **dalam rentang yang pernah dilihatnya**. Jika penjualan terus naik dan mencapai angka yang belum pernah ada di data latih, model pohon akan "mentok" di angka tertinggi yang pernah dilihatnya.

Solusinya: jangan meramal angka penjualan langsung, tetapi **rasionya** terhadap tingkat penjualan terkini yang sudah diketahui:

```python
skala = X["rata28_lalu"]
y_rasio = y / skala                 # misalnya 1,3 = 30% di atas rata-rata bulan lalu
model.fit(X_latih, y_rasio_latih)
ramalan = model.predict(X_uji) * skala_uji
```

Rasio seperti "Sabtu biasanya 1,25× rata-rata" tetap sama walaupun tokonya tumbuh, sehingga model bisa belajar dari tahun-tahun sebelumnya.

### Jebakan 2: kejadian langka butuh perhatian khusus

Lebaran hanya terjadi sekali setahun. Dalam 3 tahun data, hanya ada sekitar 12 hari "hari raya". Pengaturan bawaan `HistGradientBoostingRegressor` mewajibkan setiap "daun" pohon berisi minimal 20 contoh, sehingga model **tidak bisa** membuat aturan khusus untuk 12 hari itu.

Dalam percobaan penulis, dengan pengaturan bawaan, model meramal penjualan anjlok 3 hari **terlalu cepat**, dan galat 3 minggu menjelang Lebaran mencapai 86,3. Setelah `min_samples_leaf=5`:

```
Khusus 3 minggu menjelang Lebaran 2025:
  naif_musiman         MAE   83.5
  gradient_boosting    MAE   48.0
```

Pelajaran: **periksa kesalahan model khusus di periode penting**, bukan hanya rata-ratanya. Rata-rata yang bagus bisa menyembunyikan ramalan yang buruk tepat di saat yang paling penting bagi bisnis.

![Ramalan 7 hari ke depan secara walk-forward, termasuk periode Lebaran 2025](../gambar/09-deret-waktu.png)

Perhatikan grafiknya: ramalan naif musiman (oranye) selalu **terlambat seminggu**. Ia baru "tahu" penjualan sedang naik setelah kenaikan itu terjadi, dan meramal penjualan tinggi justru saat hari raya ketika penjualan anjlok. Model dengan fitur `ke_lebaran` (biru tua) mengantisipasi lonjakan dan penurunan sebelum terjadi.

## 10.6 Fitur apa yang paling berpengaruh?

Program juga mengukur **permutation importance**: seberapa besar galat naik jika satu fitur diacak (detailnya di Bab 41).

```
Fitur paling berpengaruh: ke_lebaran (+0.101), hari (+0.080), tgl (+0.014), lag14 (+0.007), lag21 (+0.006)
```

Hasil ini cocok dengan cara data dibuat: Lebaran dan hari dalam minggu adalah efek terbesar, disusul efek gajian (`tgl`). Memeriksa fitur penting adalah cara cepat untuk memastikan model belajar hal yang masuk akal, bukan kebetulan.

## 10.7 Menjalankan program dan membaca kodenya

```
python kode/deret_waktu_penjualan.py
```

Bagian inti walk-forward:

```python
for awal in range(mulai_uji, len(df) - 6, 7):
    latih = slice(28 + 7, awal)
    uji = np.arange(awal, awal + 7)
    ...
    model.fit(X.iloc[latih], y_rasio.iloc[latih])
    hasil["gradient_boosting"] += list(model.predict(X.iloc[uji]) * skala.iloc[uji])
```

- `range(mulai_uji, ..., 7)`: setiap putaran maju 7 hari (satu minggu).
- `latih = slice(28 + 7, awal)`: data latih dimulai dari baris ke-35, karena fitur `rata28_lalu` (rata-rata 28 hari yang berakhir 7 hari lalu) baru bisa dihitung setelah 35 hari. Data latih **berakhir tepat sebelum** minggu yang diuji.
- Model dilatih ulang setiap minggu dengan data terbaru, seperti dalam penggunaan nyata.

## 10.8 Pendekatan lain untuk deret waktu

| Pendekatan | Cara kerja | Kelebihan | Kekurangan |
|---|---|---|---|
| **Statistik klasik** (ETS, ARIMA, Prophet) | Memodelkan tren & musiman dengan rumus | Cepat, bagus untuk data sedikit, mudah dijelaskan | Sulit menangani banyak fitur dan kejadian kompleks |
| **Gradient boosting + fitur** (bab ini) | Ubah ke tabel, pakai fitur lag & kalender | Sangat kuat dalam praktik, mudah menambah fitur | Perlu merancang fitur; tidak bisa melanjutkan tren tanpa trik |
| **Deep learning** (LSTM, Transformer untuk deret waktu) | Membaca urutan langsung (Bab 8) | Bagus untuk ribuan deret sekaligus (misalnya ribuan produk) | Butuh data banyak; sering kalah dari gradient boosting pada data kecil |
| **Model fondasi deret waktu** | Model besar yang sudah dilatih dengan jutaan deret waktu, bisa meramal tanpa training (*zero-shot*) | Cepat dicoba, tidak perlu merancang fitur | Belum tentu tahu pola lokal seperti Lebaran; tetap harus diuji |

Pustaka yang berguna: `statsmodels` (ARIMA/ETS), `prophet`, `statsforecast`, `sktime`, serta pustaka model fondasi deret waktu yang tersedia di Hugging Face. Apa pun pilihannya, **cara mengujinya tetap sama**: walk-forward dan bandingkan dengan baseline.

## 10.9 Ramalan bukan satu angka: rentang ketidakpastian

Mengatakan "minggu depan terjual 1.500 unit" kurang berguna untuk keputusan stok. Lebih berguna: "kemungkinan besar 1.300–1.750 unit". Rentang ini disebut **interval prediksi**.

Cara sederhana membuatnya dengan gradient boosting: latih model dengan **quantile loss**:

```python
bawah = HistGradientBoostingRegressor(loss="quantile", quantile=0.1)   # 10% kemungkinan di bawah ini
atas  = HistGradientBoostingRegressor(loss="quantile", quantile=0.9)   # 10% kemungkinan di atas ini
```

Untuk keputusan stok, angka batas atas sering lebih penting daripada angka tengah: kehabisan stok saat menjelang Lebaran bisa lebih merugikan daripada kelebihan sedikit.

## 10.10 Kesalahan umum

| Kesalahan | Akibat | Solusi |
|---|---|---|
| Membagi data latih/uji secara acak | Hasil uji terlalu optimis | Walk-forward (10.2) |
| Memakai fitur yang belum tersedia saat meramal (lag < horizon, data bulan depan) | Model "curang" saat diuji, gagal saat dipakai | Tanyakan: "apakah angka ini sudah diketahui pada saat meramal?" |
| Tidak membuat baseline | Tidak tahu apakah model berguna | Selalu bandingkan dengan naif musiman |
| Hanya melihat rata-rata galat | Gagal di periode terpenting (Lebaran, promo) | Evaluasi per periode penting (10.5) |
| Lupa hari raya yang tanggalnya berpindah | Ramalan meleset jauh setiap tahun | Fitur "hari menuju hari raya" dari kalender |
| Data kosong saat stok habis dianggap "tidak ada permintaan" | Model meremehkan permintaan | Tandai hari stok habis; jangan perlakukan sebagai permintaan nol |
| Tidak pernah memperbarui model | Ramalan memburuk saat pola berubah | Latih ulang berkala, pantau drift (Bab 44) |

## Latihan Bab 10

1. Hitung MAE dan MAPE dengan tangan: penjualan sebenarnya 120, 80, 100, ramalan 110, 100, 100.
2. Jalankan `deret_waktu_penjualan.py`. Lalu tambahkan fitur `lag1` (ubah daftar lag menjadi `[1, 7, 14, 21, 28]`). Galat pada uji walk-forward akan terlihat turun. Mengapa hasil itu menipu jika kita ingin meramal 7 hari ke depan?
3. Hapus fitur `ke_lebaran`. Berapa MAE pada 3 minggu menjelang Lebaran sekarang?
4. Kembalikan `min_samples_leaf` ke nilai bawaan (hapus argumennya). Apa yang terjadi pada ramalan sekitar hari raya?
5. Tambahkan efek promo "12.12" (penjualan ×2 setiap 12 Desember) ke data, lalu buat fitur yang menangkapnya.
6. Buat interval prediksi 10%–90% dengan quantile loss (10.9). Berapa persen hari di periode uji yang benar-benar jatuh di dalam rentang itu? Idealnya ±80%.

**Intinya Bab 10:** Deret waktu terdiri dari tren, pola musiman, kejadian khusus, dan noise. Ujilah dengan walk-forward, jangan dengan data diacak, dan selalu bandingkan dengan baseline seperti naif musiman. Ubah deret waktu menjadi tabel dengan fitur kalender dan lag (minimal sejauh jarak ramalan), ramal rasio agar model pohon bisa mengikuti tren, dan berikan perhatian khusus pada kejadian langka yang penting seperti Lebaran.
