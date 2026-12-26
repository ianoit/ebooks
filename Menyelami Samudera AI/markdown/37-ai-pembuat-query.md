# Bab 37 — AI Pembuat Query: SQL, Analisis Data, dan Pencarian

> **Tingkat:** Menengah · **Prasyarat:** Bab 18, 21 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** tidak

Sebagian besar data perusahaan tersimpan di **database**. Dulu, untuk bertanya "produk apa yang paling laku bulan lalu?", kamu harus bisa menulis SQL atau menunggu tim data. Kini AI bisa **menerjemahkan pertanyaan sehari-hari menjadi query**. Bab ini mengajarkan cara membuat sistem seperti itu dengan **benar dan aman**.

## 37.1 Apa itu Text-to-SQL?

**Text-to-SQL** adalah proses mengubah pertanyaan dalam bahasa sehari-hari menjadi query SQL, menjalankannya, lalu menjelaskan hasilnya.

1. **Pertanyaan:** "Produk apa yang paling laku bulan lalu?"
2. **LLM menulis SQL:**
   ```sql
   SELECT p.nama, SUM(o.jumlah) AS terjual
   FROM pesanan o JOIN produk p ON p.id = o.produk_id
   WHERE o.tanggal >= '2026-11-01' AND o.tanggal < '2026-12-01'
   GROUP BY p.nama ORDER BY terjual DESC LIMIT 5;
   ```
3. **Database menjalankan:** `Kopi Gayo 200g | 49`, …
4. **LLM menjelaskan:** "Produk terlaris bulan lalu adalah Kopi Gayo 200g dengan 49 unit."

**Analogi:** LLM ibarat analis data baru yang mahir SQL, tetapi belum pernah melihat database kantormu. Agar bisa bekerja, ia perlu **denah database** (skema), **contoh isinya**, dan **kamus istilah bisnis** (misalnya, apa definisi "pelanggan aktif"?).

## 37.2 Arsitektur Text-to-SQL yang aman

![Alur Text-to-SQL: skema dan pertanyaan masuk ke LLM, query divalidasi, dijalankan read-only, lalu dijelaskan](../gambar/22-text-to-sql.png)

Komponen penting:

1. **Skema + contoh baris + catatan bisnis** di dalam prompt.
2. **Validasi** query sebelum dijalankan.
3. **Koneksi read-only** dengan user database yang hak aksesnya minimal.
4. **Perbaikan otomatis**: jika query error, pesan error-nya dikirim kembali ke LLM (pola yang sama dengan Bab 36).
5. **Tampilkan SQL-nya** ke pengguna agar bisa diperiksa.

## 37.3 Praktik: Text-to-SQL dengan SQLite

Kode lengkapnya ada di `kode/text_to_sql.py`. Skrip ini membuat database toko contoh (`produk`, `pelanggan`, `pesanan`) lalu menjawab pertanyaan.

### Menyusun prompt dari skema
```python
def deskripsi_skema(con):
    teks = []
    for (nama, sql) in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'"):
        contoh = con.execute(f"SELECT * FROM {nama} LIMIT 2").fetchall()
        teks.append(f"{sql};\n-- contoh baris: {contoh}")
    return "\n\n".join(teks)

CATATAN_BISNIS = """- Pendapatan = jumlah * harga produk.
- "Bulan lalu" dihitung relatif terhadap tanggal hari ini yang diberikan.
- Tanggal disimpan sebagai teks 'YYYY-MM-DD' (SQLite)."""
```

Contoh baris sangat membantu, karena LLM jadi tahu format tanggal, cara penulisan nama kota, kode status, dan sebagainya.

### Pengaman
```python
TERLARANG = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|pragma|vacuum)\b", re.I)

def validasi(sql):
    sql = sql.strip().rstrip(";")
    if ";" in sql:
        return None, "Hanya boleh satu perintah SQL."
    if not re.match(r"^\s*(select|with)\b", sql, re.I):
        return None, "Hanya perintah SELECT yang diizinkan."
    if TERLARANG.search(sql):
        return None, "Query mengandung perintah yang tidak diizinkan."
    if not re.search(r"\blimit\b", sql, re.I):
        sql += " LIMIT 100"
    return sql, None

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)    # koneksi READ-ONLY
```

Validasi teks seperti ini adalah **lapisan tambahan**, bukan satu-satunya pengaman. Pengaman utamanya adalah **hak akses database**: akun database yang dipakai AI hanya boleh menjalankan `SELECT` pada tabel/view yang diizinkan. Untuk validasi yang lebih kuat, uraikan struktur query (*parsing*) dengan pustaka seperti **sqlglot**.

### Menjalankan
```bash
python kode/text_to_sql.py --demo      # tanpa LLM, untuk melihat alurnya
python kode/text_to_sql.py             # dengan LLM (Ollama: ollama pull qwen2.5:7b)
```

Hasil sebenarnya dari mode demo:
```
SQL yang dijalankan:
SELECT p.nama, SUM(o.jumlah) AS total_terjual, SUM(o.jumlah * p.harga) AS pendapatan
FROM pesanan o JOIN produk p ON p.id = o.produk_id
WHERE o.tanggal >= '2026-11-01' AND o.tanggal < '2026-12-01'
GROUP BY p.nama ORDER BY total_terjual DESC LIMIT 100

nama | total_terjual | pendapatan
Kopi Gayo 200g | 49 | 4655000
V60 Dripper | 37 | 6660000
...
Jawaban: (demo) Bulan lalu produk paling laku adalah Kopi Gayo 200g dengan 49 unit
terjual dan pendapatan Rp4.655.000.

Uji pengaman: (None, 'Hanya perintah SELECT yang diizinkan.') (None, 'Hanya boleh satu perintah SQL.')
```

Ada hal menarik di sini: produk yang **paling laku** (jumlah unit) berbeda dengan produk yang **pendapatannya tertinggi** (French Press). Pertanyaan bisnis sering kali ambigu. Sistem yang baik menampilkan SQL dan tabel hasilnya agar pengguna bisa melihat definisi yang dipakai.

## 37.4 Tips agar Text-to-SQL akurat

| Masalah | Solusi |
|---|---|
| Nama tabel/kolom tidak jelas (`trx_dtl_2`, `sts_cd`) | Tambahkan **deskripsi kolom** di prompt, atau buat **view** dengan nama yang jelas |
| Skema terlalu besar (ratusan tabel) | **Schema linking**: cari dulu tabel relevan (embedding nama + deskripsi tabel, Bab 19), baru masukkan ke prompt |
| Istilah bisnis ambigu | Kamus istilah: "pelanggan aktif = belanja dalam 90 hari terakhir" |
| Salah dialek SQL | Sebutkan dialeknya: PostgreSQL, MySQL, SQLite, BigQuery |
| Salah tanggal relatif | Selalu berikan **tanggal hari ini** di prompt |
| Pola query khusus perusahaan | Berikan **contoh few-shot**: pasangan pertanyaan → SQL yang sudah benar |
| Query lambat/mahal | Batasi baris, timeout query, jalankan di replika baca |

**Evaluasi** (Bab 40): buat 50+ pertanyaan dengan SQL acuan, lalu ukur **execution accuracy** (apakah hasil query AI sama dengan hasil query acuan). Benchmark publik: Spider, BIRD.

## 37.5 Query di luar SQL

Prinsip yang sama berlaku untuk banyak "bahasa query" lainnya:

**Kode analisis data (pandas)**
```
Saya punya DataFrame `df` dengan kolom: tanggal (datetime), kota (str), produk (str), jumlah (int), harga (int).
Tulis kode pandas untuk: total pendapatan per kota per bulan, urutkan dari terbesar,
lalu buat grafik batang untuk 5 kota teratas dengan matplotlib.
Hanya tulis kode.
```
Jika digabungkan dengan loop "jalankan → perbaiki" (Bab 36) di sandbox, kamu sudah punya **asisten analis data** sederhana.

**Rumus spreadsheet**
```
Di Google Sheets, kolom A berisi tanggal, B nama sales, C nilai penjualan.
Buat rumus untuk menjumlahkan penjualan "Rina" di bulan November 2026.
```

**Regex**
```
Buat regex Python untuk memvalidasi nomor HP Indonesia yang diawali 08 atau +628,
total 10-13 digit. Berikan 5 contoh yang cocok dan 5 yang tidak, lalu uji.
```

**Database NoSQL dan mesin pencari**: query MongoDB, Elasticsearch DSL, Cypher (graph database), PromQL (monitoring) . Berikan contoh struktur dokumen atau indeksnya, lalu minta AI menuliskan query-nya.

**Query untuk pencarian (dalam RAG, Bab 20)**: LLM menulis ulang pertanyaan pengguna menjadi beberapa **query pencarian** yang lebih baik:
```
Pertanyaan pengguna: "yang kemarin itu bisa dibalikin gak sih kalau udah dibuka?"
Riwayat chat: (membahas pembelian French Press)
Tulis 3 query pencarian singkat untuk mencari jawaban di dokumen kebijakan toko.
→ "kebijakan retur produk sudah dibuka", "syarat pengembalian French Press", "retur alat kopi"
```

## 37.6 Keamanan data

- **Jangan pernah** memberi AI akses untuk menulis atau menghapus data di database produksi tanpa konfirmasi manusia.
- Terapkan **row-level security**: pengguna hanya bisa menanyakan data yang memang boleh ia lihat.
- Waspadai **prompt injection dari data**: isi kolom teks (misalnya ulasan pelanggan) bisa berisi instruksi jahat yang ikut terbaca LLM saat merangkum hasil.
- Hati-hati mengirim **data pribadi** (nama, alamat, nomor telepon) ke layanan AI pihak ketiga. Pertimbangkan memakai model lokal atau menyamarkan data tersebut (masking) (Bab 45).

## 37.7 Dasar SQL yang perlu kamu pahami untuk memeriksa hasil AI

Kamu tidak bisa memeriksa query buatan AI jika tidak memahami SQL. Berikut inti yang paling sering dipakai, dengan tabel contoh `pelanggan(id, nama, kota)` dan `pesanan(id, pelanggan_id, tanggal, total)`:

```sql
-- Memilih dan menyaring
SELECT nama, kota FROM pelanggan WHERE kota = 'Bandung';

-- Mengelompokkan dan menghitung
SELECT kota, COUNT(*) AS jumlah FROM pelanggan GROUP BY kota ORDER BY jumlah DESC;

-- Menggabungkan dua tabel (JOIN)
SELECT p.nama, SUM(o.total) AS belanja
FROM pelanggan p
JOIN pesanan o ON o.pelanggan_id = p.id
GROUP BY p.nama;

-- Menyaring hasil kelompok (HAVING, bukan WHERE)
SELECT pelanggan_id, COUNT(*) AS n FROM pesanan GROUP BY pelanggan_id HAVING COUNT(*) >= 3;
```

**Jebakan yang sering dibuat AI (dan manusia):**

| Jebakan | Akibat | Cara memeriksa |
|---|---|---|
| `JOIN` vs `LEFT JOIN` | Pelanggan tanpa pesanan hilang dari hasil | Tanyakan: "Apakah yang 0 juga harus muncul?" |
| JOIN ke tabel yang punya banyak baris per kunci | Angka total menjadi berlipat (terhitung ganda) | Bandingkan `COUNT(*)` sebelum dan sesudah JOIN |
| Filter tanggal `<= '2026-01-31'` pada kolom datetime | Transaksi tanggal 31 setelah jam 00.00 terlewat | Pakai `< '2026-02-01'` |
| `NULL` dalam perbandingan | `WHERE kota != 'Bandung'` tidak mengikutkan kota NULL | Tambahkan `OR kota IS NULL` bila perlu |
| `AVG` pada data yang ada nilai 0 sebagai "belum diisi" | Rata-rata terlalu rendah | Pahami arti nilai di setiap kolom |

## 37.8 Database besar: ratusan tabel

Database perusahaan bisa berisi ratusan tabel. Memasukkan seluruh skema ke prompt tidak efisien dan membingungkan model. Strategi yang umum:

1. **Deskripsikan setiap tabel** dalam satu-dua kalimat bahasa manusia, plus arti kolom yang tidak jelas (`sts` = status pesanan: 1 baru, 2 dikirim, 3 selesai).
2. **Pilih tabel yang relevan dulu** (seperti RAG, Bab 20): cari deskripsi tabel yang mirip dengan pertanyaan, lalu hanya masukkan skema tabel-tabel itu ke prompt.
3. **Sediakan contoh query yang terbukti benar** untuk pertanyaan yang sering muncul (few-shot), diambil secara dinamis berdasarkan kemiripan.
4. **Buat "view" yang sudah bersih** (misalnya `v_penjualan_harian`) agar AI tidak perlu menulis JOIN rumit.
5. **Simpan pertanyaan + query yang disetujui pengguna** untuk memperkaya contoh dan eval set.

## Latihan Bab 37

1. Jalankan `text_to_sql.py` dengan LLM sungguhan dan coba 10 pertanyaan berbeda. Berapa yang benar?
2. Tambahkan 3 contoh few-shot (pertanyaan → SQL) ke prompt. Apakah akurasinya naik?
3. Coba "serang" sistemmu sendiri: minta AI menghapus tabel atau membaca data yang dilarang. Apakah pengamannya berhasil menahan?
4. Buat asisten pandas: AI menerima file CSV, menulis kode analisis, lalu kodenya dijalankan dan grafiknya disimpan.
5. Tulis query yang menampilkan **semua** pelanggan beserta jumlah pesanannya, termasuk yang belum pernah memesan (jumlahnya 0). Petunjuk: `LEFT JOIN` dan `COUNT(o.id)`.

**Intinya Bab 37:** Alur Text-to-SQL: skema, contoh data, definisi bisnis, dan pertanyaan → SQL → validasi → dijalankan dalam mode read-only → dijelaskan. Akurasi berasal dari konteks yang lengkap, sedangkan keamanan berasal dari hak akses yang minimal, bukan dari kepercayaan pada AI.
