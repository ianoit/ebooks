# Bab 26 — Bagaimana AI Memahami Banyak Bahasa (dan Bahasa Indonesia)

> **Tingkat:** Menengah · **Prasyarat:** Bab 13, 19 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** tidak

Kamu bisa bertanya kepada LLM dalam bahasa Indonesia, meminta jawabannya dalam bahasa Inggris, lalu memintanya menerjemahkan ke bahasa Jawa. Padahal, tidak ada yang memprogram aturan tata bahasa ketiga bahasa itu ke dalam model. Bagaimana bisa?

Bab ini menjelaskan cara model belajar banyak bahasa sekaligus, mengapa kemampuannya berbeda-beda untuk setiap bahasa, mengapa teks berbahasa Indonesia sering "lebih mahal" daripada teks berbahasa Inggris, dan bagaimana membuat aplikasi AI yang benar-benar bagus untuk pengguna Indonesia, termasuk untuk bahasa gaul dan bahasa daerah. Bab ini sengaja diletakkan di akhir bagian "Memakai LLM", karena memakai hampir semua yang sudah kamu pelajari: tokenisasi, prompt, embedding, RAG, dan cara menguji model lokal.

## 26.1 Satu model, banyak bahasa: dari mana asalnya?

Ingat cara LLM dilatih (Bab 13.4): model membaca triliunan token teks dan belajar menebak token berikutnya. Teks itu diambil dari internet, buku, kode, dan sumber lain, **dalam ratusan bahasa sekaligus**.

**Analogi:** anak yang tumbuh di keluarga yang berbicara bahasa Indonesia, ayahnya berbahasa Jawa, menonton kartun berbahasa Inggris, dan bermain dengan tetangga yang berbahasa Sunda. Tidak ada yang mengajarinya tata bahasa secara resmi, tetapi ia bisa memahami keempat bahasa itu. Ia paling lancar dalam bahasa yang paling sering ia dengar.

Begitu pula LLM. Kemampuannya dalam setiap bahasa sangat dipengaruhi **berapa banyak teks bahasa itu** di data latihnya. Di internet, bahasa Inggris sangat dominan; bahasa Indonesia termasuk bahasa dengan data menengah; sebagian besar bahasa daerah datanya sangat sedikit.

| Kelompok | Contoh | Kemampuan LLM umumnya |
|---|---|---|
| Data sangat banyak | Inggris, Mandarin, Spanyol | Sangat baik |
| Data menengah | Indonesia, Vietnam, Thai | Baik sampai sangat baik pada model besar; model kecil bisa terasa kaku |
| Data sedikit | Jawa, Sunda, Melayu daerah | Bervariasi; sering tercampur dengan bahasa Indonesia |
| Data sangat sedikit | Banyak bahasa daerah lain | Lemah; sering salah atau mengarang |

Untuk memahami banyak bahasa, model melewati dua tahap penting: **tokenisasi** (memotong teks) dan **ruang makna bersama** (menghubungkan makna antarbahasa).

## 26.2 Langkah 1: tokenisasi multibahasa

Kamu sudah mengenal tokenisasi BPE di Bab 12.2 dan Bab 14.11. Tokenizer belajar **potongan-potongan teks yang paling sering muncul** di data latihnya. Konsekuensinya penting: jika data latih tokenizer didominasi bahasa Inggris, potongan yang dipelajari kebanyakan adalah potongan bahasa Inggris.

Agar bisa menerima bahasa apa pun (termasuk aksara Jawa, Arab, atau emoji), tokenizer modern bekerja di tingkat **byte** (*byte-level BPE*). Setiap karakter di dunia bisa ditulis sebagai beberapa byte, sehingga tidak ada teks yang "tidak dikenal". Bedanya hanya pada **berapa banyak potongan** yang dibutuhkan.

### Eksperimen: kalimat yang sama, jumlah token berbeda

Program `kode/multibahasa_token.py` melatih tiga tokenizer BPE dengan ukuran kosakata dan jumlah data latih yang **sama** (8.000 token, ±0,5 juta karakter). Yang berbeda hanya **campuran bahasanya**. Teks Inggris diambil dari dokumentasi Python di komputermu, dan teks Indonesia dari paragraf-paragraf buku ini (disimpan di `kode/data/korpus_indonesia.txt`). Lalu keempat kalimat uji yang sama artinya dihitung jumlah tokennya:

```
Tokenizer                       Inggris  Indonesia   Rasio
Didominasi Inggris (98:2)            92        112    1.22x
Seimbang (50:50)                     95         80    0.84x
Didominasi Indonesia (10:90)        101         72    0.71x
```

Contoh pemotongan kalimat *"Pelanggan kami senang dengan layanan pengiriman yang baru."* oleh tokenizer yang didominasi bahasa Inggris:

```
P | elang | gan | ▁k | ami | ▁sen | ang | ▁dengan | ▁layanan | ▁peng | iri | man | ▁yang | ▁bar | u | .
```

(Tanda `▁` menandai awal kata.) Kata umum seperti "dengan" dan "yang" masih utuh, tetapi "pelanggan", "kami", "senang", dan "pengiriman" terpecah menjadi banyak potongan yang tidak bermakna. Bahkan kata "baru" terpecah menjadi "bar" + "u", karena "bar" adalah potongan yang umum dalam bahasa Inggris.

Kesimpulan:

- Dengan tokenizer yang dilatih didominasi bahasa Inggris, teks Indonesia butuh **±20% lebih banyak token** untuk makna yang sama.
- Dengan tokenizer yang lebih seimbang, teks Indonesia justru lebih hemat token.
- Angka pastinya berbeda di setiap tokenizer dan setiap jenis teks, tetapi polanya sama: **bahasa yang lebih banyak di data latih tokenizer, lebih hemat token.**

> Hasil di komputermu bisa sedikit berbeda, karena teks dokumentasi Python berbeda antarversi Python.

### Mengapa jumlah token penting?

Lebih banyak token untuk makna yang sama berarti:

1. **Lebih mahal**, karena API LLM menghitung biaya per token.
2. **Lebih lambat**, karena setiap token butuh satu langkah decode (Bab 15.6).
3. **Konteks lebih cepat penuh**: dokumen yang sama memakan lebih banyak ruang konteks (Bab 13.3).
4. **Bisa sedikit menurunkan kualitas**: kata yang dipecah menjadi potongan-potongan tidak bermakna lebih sulit dipahami model.

**Imbuhan bahasa Indonesia** (me-, ber-, di-, -kan, -an, -nya, per-…-an) membuat satu kata dasar bisa muncul dalam puluhan bentuk: *kirim, mengirim, dikirim, kiriman, pengiriman, mengirimkan, terkirim*. Tokenizer yang cukup banyak melihat teks Indonesia akan belajar memotongnya secara wajar (misalnya `peng` + `iriman`); tokenizer yang jarang melihatnya memotong secara acak.

## 26.3 Langkah 2: ruang makna bersama

Token hanyalah potongan teks. Pemahaman terjadi di **embedding** dan lapisan-lapisan Transformer (Bab 12.3–12.6). Hal yang luar biasa: walaupun tidak pernah diajari secara langsung, model multibahasa cenderung menaruh kata dan kalimat yang **bermakna sama dari bahasa berbeda di posisi yang berdekatan**.

![Kata bermakna sama dari bahasa berbeda berdekatan di ruang makna](../gambar/14-ruang-makna.png)

Mengapa ini bisa terjadi?

- **Konteks yang mirip.** "Air" dan "water" sama-sama muncul di dekat kata-kata seperti minum, hujan, sungai, gelas. Karena model belajar makna dari konteks (Bab 12.3), keduanya berakhir di posisi yang mirip.
- **Jangkar bersama.** Angka, nama orang, nama tempat, istilah teknis, dan kode program ditulis sama di banyak bahasa. "Jakarta", "2024", dan "Python" menjadi titik tumpuan yang menghubungkan teks dari berbagai bahasa.
- **Data paralel dan campuran.** Internet berisi banyak terjemahan, subtitel, situs dwibahasa, dan teks yang mencampur bahasa ("meeting-nya di-reschedule ya"). Semua ini mengajari model bahwa kalimat dari dua bahasa bisa bermakna sama.
- **Tekanan efisiensi.** Model dengan kapasitas terbatas "lebih hemat" jika menyimpan satu konsep untuk semua bahasa daripada konsep terpisah per bahasa.

Akibatnya muncul **transfer lintas bahasa**: kemampuan yang dipelajari terutama dari teks bahasa Inggris (misalnya menyelesaikan soal matematika atau menulis kode) sebagian besar ikut bisa dipakai dalam bahasa Indonesia. Riset interpretability (Bab 41) juga menemukan bahwa lapisan tengah model multibahasa cenderung menyimpan representasi yang lebih "netral bahasa", sedangkan lapisan awal dan akhir lebih terkait dengan bahasa tertentu. Namun, transfer ini tidak sempurna: pengetahuan budaya lokal, ungkapan, dan gaya bahasa yang alami tetap butuh data dari bahasa itu sendiri.

### Bagaimana model bisa menerjemahkan?

Dengan ruang makna bersama, menerjemahkan bisa dipandang sebagai: **pahami maknanya**, lalu **tuliskan kembali** makna itu dengan token-token bahasa tujuan. Instruksi "terjemahkan ke bahasa Jawa" membuat model memilih token bahasa Jawa saat menulis. Karena itu, kualitas terjemahan ke sebuah bahasa sangat bergantung pada seberapa baik model **menulis** dalam bahasa tujuan, bukan hanya seberapa baik ia memahami bahasa asalnya.

## 26.4 Bahasa Indonesia sehari-hari: formal, gaul, dan campur kode

Bahasa Indonesia yang dipakai pengguna nyata jauh lebih beragam daripada bahasa buku:

| Ragam | Contoh |
|---|---|
| Formal | "Apakah pesanan saya sudah dikirim?" |
| Santai | "Pesananku udah dikirim belum ya?" |
| Singkatan chat | "psnn sy udh dkrm blm kak?" |
| Campur kode (Indonesia + Inggris) | "Kak, order-an aku udah on the way belum?" |
| Pengaruh daerah | "Pesenanku wis dikirim durung, Kak?" |

LLM besar umumnya memahami semua ragam ini dengan cukup baik. Model kecil (Bab 25) lebih mudah bingung dengan singkatan dan campur kode.

Tips praktis:

- **Untuk memahami input:** tidak perlu "membersihkan" bahasa gaul jika memakai LLM yang cukup besar. Untuk model kecil atau model klasifikasi klasik (Bab 6), normalisasi singkatan umum (`yg`→`yang`, `gk`/`ga`→`tidak`, `bgt`→`banget`) bisa membantu.
- **Untuk mengatur gaya jawaban:** sebutkan ragam yang diinginkan secara eksplisit di prompt (Bab 18), misalnya "Jawab dalam bahasa Indonesia santai yang sopan, sapa pelanggan dengan 'Kak', hindari istilah bahasa Inggris". Tanpa instruksi ini, model sering menjawab dengan bahasa yang terlalu formal atau terasa seperti terjemahan.
- **Ciri jawaban "rasa terjemahan"** yang perlu diwaspadai: struktur kalimat bahasa Inggris ("Ini adalah penting untuk…"), terlalu sering memakai "Anda" dan kalimat pasif, ungkapan yang diterjemahkan mentah ("di akhir hari" dari *at the end of the day*).

## 26.5 Bahasa daerah: tantangan khusus

Indonesia memiliki ratusan bahasa daerah. Membuat AI yang bagus untuk bahasa daerah menghadapi tantangan yang berbeda:

| Tantangan | Penjelasan |
|---|---|
| **Data sangat sedikit** | Teks digital berbahasa daerah jauh lebih sedikit daripada bahasa Indonesia |
| **Tingkat tutur** | Bahasa Jawa punya *ngoko* dan *krama*; bahasa Sunda punya ragam *loma* dan *lemes*. Memakai tingkat yang salah bisa dianggap tidak sopan |
| **Ejaan tidak seragam** | Satu kata bisa ditulis dengan beberapa cara ("dhewe"/"dewe", "piye"/"pie") |
| **Variasi wilayah** | Bahasa Jawa di Surabaya, Solo, dan Banyumas cukup berbeda |
| **Tercampur dengan bahasa Indonesia** | Model sering "menyelipkan" kata bahasa Indonesia saat diminta menulis bahasa daerah |
| **Kosakata budaya** | Istilah adat, makanan, dan upacara yang tidak punya padanan langsung |

Proyek riset seperti **NusaX** dan **NusaCrowd** mengumpulkan dataset untuk berbagai bahasa daerah Indonesia (Bab 17.10). Jika kamu membangun aplikasi untuk bahasa daerah, **libatkan penutur asli** sejak awal: untuk mengumpulkan data, menilai hasil, dan memastikan bahasa yang dipakai pantas.

## 26.6 Mendeteksi bahasa

Sebelum memproses teks, aplikasi sering perlu tahu bahasanya: untuk memilih model, memilih dokumen RAG yang sesuai, atau sekadar menjawab dalam bahasa yang sama dengan pengguna.

Cara sederhana dan efektif: **n-gram huruf**. Setiap bahasa punya pola huruf khas: bahasa Jawa banyak memakai "dh", "ng", "-ne"; bahasa Sunda banyak "eu"; bahasa Inggris banyak "th", "the", "ing".

```python
detektor = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4)),
                         MultinomialNB(alpha=0.1))
detektor.fit(X, y)
```

- `analyzer="char_wb"` dan `ngram_range=(1, 4)`: setiap kalimat dipotong menjadi potongan 1–4 huruf di dalam kata ("kow", "owe", "dh", "eu", …), lalu dihitung frekuensinya.
- `MultinomialNB` (Naive Bayes) mempelajari seberapa sering setiap potongan muncul di setiap bahasa, lalu memilih bahasa yang paling cocok dengan potongan-potongan di kalimat baru.

Hasil dengan hanya 12 kalimat latih per bahasa:

```
  ✗ Tolong bawakan buku itu ke kelas.             -> ms (66%)  [seharusnya id]
  ✓ Please bring that book to the class.          -> en (91%)  [seharusnya en]
  ✓ Tolong bawakan buku itu ke bilik darjah.      -> ms (79%)  [seharusnya ms]
  ✓ Tulung gawakna buku kuwi menyang kelas.       -> jv (70%)  [seharusnya jv]
  ✓ Punten candak buku eta ka kelas.              -> su (35%)  [seharusnya su]
  ✓ Kami sudah sampai di bandara.                 -> id (46%)  [seharusnya id]
  ✓ Kowe arep tuku apa?                           -> jv (85%)  [seharusnya jv]
  ✓ Abdi nuju diajar basa Inggris.                -> su (90%)  [seharusnya su]
Benar 7 dari 8
```

Satu-satunya kesalahan sangat menarik: kalimat bahasa Indonesia ditebak sebagai bahasa **Melayu**. Kedua bahasa ini sangat mirip; hanya beberapa kata kunci yang membedakan (*bilik darjah* vs *kelas*, *kerana* vs *karena*, *awak* vs *kamu*). Dengan data latih yang sangat sedikit, model belum cukup belajar perbedaannya. Perhatikan juga angka keyakinan yang rendah (35–46%) pada beberapa tebakan yang benar: tanda bahwa model belum yakin.

Untuk aplikasi nyata, pakai pustaka deteksi bahasa yang sudah dilatih dengan data besar (misalnya model identifikasi bahasa fastText, atau pustaka seperti `lingua`), dan tetap uji pada contoh teks penggunamu, terutama untuk kalimat pendek dan bahasa yang mirip.

## 26.7 Membuat aplikasi AI yang bagus untuk bahasa Indonesia

Urutkan dari yang termurah:

1. **Pilih model yang tepat.** Kemampuan berbahasa Indonesia antarmodel sangat berbeda. Uji beberapa model dengan 20–50 contoh dari pekerjaanmu sendiri (Bab 25.10 dan Bab 40) sebelum memutuskan. Model yang lebih besar biasanya jauh lebih alami.
2. **Instruksi bahasa yang jelas di prompt.** "Jawab dalam bahasa Indonesia yang baku" atau "…santai", ditambah 2–3 contoh jawaban dengan gaya yang diinginkan (few-shot).
3. **RAG dengan dokumen berbahasa Indonesia** (Bab 20). Gunakan **model embedding multibahasa** (Bab 19), agar pertanyaan bahasa Indonesia bisa menemukan dokumen berbahasa Inggris dan sebaliknya.
4. **Fine-tuning (SFT) dengan data berbahasa Indonesia** (Bab 28) untuk gaya, istilah, dan format yang khas.
5. **Continued pretraining** dengan banyak teks berbahasa Indonesia atau bahasa daerah, terkadang disertai **penambahan token** ke tokenizer (Bab 29.8). Cara ini mahal, tetapi memberi peningkatan terbesar untuk bahasa yang datanya sangat sedikit di model awal.

**Alternatif lain: terjemahkan dulu (*translate-test*).** Untuk model yang lemah dalam bahasa tertentu: terjemahkan input ke bahasa Inggris, proses, lalu terjemahkan jawaban kembali. Cara ini kadang membantu untuk tugas penalaran, tetapi bisa menghilangkan nuansa, nama lokal, dan konteks budaya. Uji dulu sebelum memakainya.

## 26.8 Mengevaluasi kemampuan bahasa

Kualitas jawaban dalam bahasa Indonesia punya beberapa dimensi:

| Dimensi | Pertanyaan |
|---|---|
| **Benar** | Apakah isinya tepat? |
| **Alami** | Apakah terdengar seperti ditulis penutur asli, bukan terjemahan? |
| **Register** | Apakah tingkat formalitasnya sesuai (baku, santai, krama/ngoko)? |
| **Konsisten bahasanya** | Apakah jawaban tidak tiba-tiba berpindah ke bahasa Inggris atau tercampur bahasa lain? |
| **Pengetahuan lokal** | Apakah paham konteks Indonesia (nama tempat, hari raya, istilah, aturan)? |

Tips:

- **Benchmark terjemahan mesin menyesatkan.** Banyak benchmark berbahasa Indonesia adalah terjemahan otomatis dari bahasa Inggris, sehingga tidak menguji pengetahuan lokal dan bahasa yang alami. Lengkapi dengan eval set buatan penutur asli.
- **Libatkan penutur asli** untuk menilai kealamian, terutama untuk bahasa daerah.
- **LLM-as-a-judge** (Bab 40) bisa membantu, tetapi kemampuan model penilai dalam bahasa itu juga harus dipastikan dulu.

## 26.9 Kesalahan umum

| Kesalahan | Akibat | Solusi |
|---|---|---|
| Menganggap model yang bagus dalam bahasa Inggris pasti bagus dalam bahasa Indonesia | Jawaban kaku, salah istilah | Uji dengan contoh berbahasa Indonesia |
| Tidak menyebutkan bahasa/ragam jawaban di prompt | Jawaban berpindah bahasa atau terlalu formal | Instruksi bahasa yang eksplisit + contoh |
| Memakai model embedding khusus bahasa Inggris untuk RAG berbahasa Indonesia | Pencarian dokumen buruk | Model embedding multibahasa |
| Menghitung biaya/konteks berdasarkan jumlah kata | Biaya dan panjang konteks meleset | Hitung dengan tokenizer model yang dipakai |
| Mengandalkan deteksi bahasa untuk kalimat sangat pendek | Salah deteksi, terutama Indonesia vs Melayu | Gunakan konteks percakapan; beri pilihan bahasa kepada pengguna |
| Membuat konten bahasa daerah tanpa penutur asli | Bahasa tidak pantas atau keliru | Libatkan penutur asli untuk data dan penilaian |

## Latihan Bab 26

1. Jalankan `multibahasa_token.py`. Tambahkan dua pasang kalimat Inggris–Indonesia milikmu ke daftar `UJI`. Apakah rasionya berubah?
2. Ubah ukuran kosakata tokenizer dari 8.000 menjadi 2.000 dan 30.000. Bagaimana pengaruhnya terhadap jumlah token kedua bahasa?
3. Tambahkan 10 kalimat bahasa Indonesia dan 10 kalimat bahasa Melayu ke data deteksi bahasa, terutama yang memakai kata pembeda (*kerana*, *awak*, *bilik*, *sedap*). Apakah kesalahan Indonesia–Melayu hilang?
4. Tanyakan pertanyaan yang sama kepada sebuah LLM dalam tiga ragam: formal, gaul, dan campur kode. Apakah jawabannya sama baiknya?
5. Minta LLM menerjemahkan lima kalimat ke bahasa daerah yang kamu kuasai. Nilai hasilnya dengan tabel 26.8.
6. Jelaskan dengan kata-katamu sendiri mengapa model yang dilatih sebagian besar dengan bahasa Inggris tetap bisa menyelesaikan soal matematika yang ditulis dalam bahasa Indonesia.

**Intinya Bab 26:** LLM belajar banyak bahasa dari data latih yang berisi ratusan bahasa sekaligus. Tokenizer memotong teks semua bahasa, tetapi bahasa yang jarang di data latihnya dipotong menjadi lebih banyak token, sehingga lebih mahal dan lebih lambat. Di dalam model, makna dari berbagai bahasa bertemu di ruang makna bersama, sehingga kemampuan bisa berpindah antarbahasa. Kualitas tetap bergantung pada jumlah data setiap bahasa: untuk bahasa Indonesia dan terutama bahasa daerah, pilih model dengan cermat, beri instruksi bahasa yang jelas, gunakan RAG dan fine-tuning, dan evaluasi bersama penutur asli.
