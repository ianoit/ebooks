# Bab 20 — RAG (Retrieval-Augmented Generation)

> **Tingkat:** Menengah · **Prasyarat:** Bab 18–19 · **Perkiraan waktu belajar:** ±3,5 jam · **Jalur Pemula:** ya

## 20.1 Apa itu RAG?

**RAG (Retrieval-Augmented Generation)** berarti "pembuatan jawaban yang dibantu pencarian".

**Masalahnya:** LLM tidak tahu dokumen internalmu (SOP perusahaan, katalog produk, peraturan kampus), tidak tahu informasi yang muncul setelah data training-nya dikumpulkan, dan bisa berhalusinasi.

**Solusinya:** sebelum LLM menjawab, **cari dulu** potongan dokumen yang relevan, lalu **sisipkan** ke dalam prompt, dan minta LLM menjawab **berdasarkan potongan tersebut**.

**Analogi:** ujian **open book**. Daripada memaksa siswa menghafal seluruh buku (fine-tuning), kita mengizinkannya membuka buku, mencari halaman yang relevan, lalu menjawab berdasarkan halaman itu. Jawabannya lebih akurat, dan ia bisa menunjukkan halaman sumbernya.

### Mengapa RAG sangat populer?
- **Akurat dan bisa dilacak**: jawaban disertai sumbernya.
- **Mudah diperbarui**: jika dokumen berubah, cukup perbarui database tanpa perlu melatih ulang model.
- **Murah**: tidak perlu GPU untuk training.
- **Kontrol akses**: bisa membatasi dokumen yang boleh dilihat tiap pengguna.

## 20.2 Arsitektur RAG

![Arsitektur RAG: indexing (sekali) dan query (setiap pertanyaan)](../gambar/16-arsitektur-rag.png)

## 20.3 Langkah demi langkah

### 1. Memuat dokumen
```python
# PDF
# pip install pypdf
from pypdf import PdfReader
def baca_pdf(path):
    reader = PdfReader(path)
    return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]   # (halaman, teks)

# Word: pip install python-docx  → docx.Document(path).paragraphs
# Web : requests + BeautifulSoup / trafilatura
# Banyak format sekaligus: pustaka "unstructured", "docling", atau "markitdown"
```

PDF hasil scan (berupa gambar) perlu diproses dengan **OCR** terlebih dahulu. Tabel dan tata letak yang rumit sering menjadi sumber masalah, jadi periksa hasil ekstraksinya!

### 2. Chunking: memotong dokumen
Mengapa perlu dipotong? Karena (a) embedding paling akurat untuk teks berukuran pendek hingga sedang, dan (b) kita hanya ingin memasukkan bagian yang relevan ke prompt.

| Strategi | Penjelasan |
|---|---|
| Ukuran tetap + overlap | Misalnya 500 karakter dengan tumpang-tindih 100 karakter. Sederhana. |
| Rekursif | Potong per paragraf → kalimat → kata, agar tidak memotong di tengah kalimat. **Default yang baik.** |
| Berdasarkan struktur | Per bab/subjudul/pasal (Markdown, HTML, dokumen hukum). |
| Semantik | Potong saat topik berubah (berdasarkan embedding). |

**Overlap** (bagian yang tumpang tindih) mencegah informasi penting terpotong di perbatasan antarpotongan.

```python
def chunk_teks(teks, ukuran=800, overlap=150):
    """Potong teks menjadi bagian-bagian, berusaha memotong di akhir paragraf/kalimat."""
    chunks, mulai = [], 0
    while mulai < len(teks):
        akhir = min(mulai + ukuran, len(teks))
        if akhir < len(teks):
            # cari titik potong yang "rapi" di sekitar akhir
            for pemisah in ["\n\n", "\n", ". "]:
                pos = teks.rfind(pemisah, mulai + ukuran // 2, akhir)
                if pos != -1:
                    akhir = pos + len(pemisah)
                    break
        chunks.append(teks[mulai:akhir].strip())
        if akhir >= len(teks):
            break
        mulai = max(akhir - overlap, mulai + 1)
    return [c for c in chunks if c]
```

**Tips:** simpan **metadata** untuk setiap chunk (nama file, halaman, judul bagian, tanggal). Informasi ini penting untuk menampilkan sumber dan untuk penyaringan.

### 3–4. Embedding dan penyimpanan
Lihat Bab 19.

### 5–6. Retrieval
Ambil top-k (biasanya 3–10) potongan paling relevan. Pertimbangkan hybrid search dan reranker (Bab 19).

### 7. Generasi dengan prompt RAG
```
Kamu adalah asisten yang menjawab pertanyaan berdasarkan dokumen yang diberikan.

<dokumen>
<sumber id="1" file="SOP_Retur.pdf" halaman="3">
...isi chunk...
</sumber>
<sumber id="2" file="FAQ.pdf" halaman="1">
...isi chunk...
</sumber>
</dokumen>

Aturan:
- Jawab HANYA berdasarkan isi <dokumen>.
- Jika jawabannya tidak ada di dokumen, katakan: "Maaf, informasi tersebut tidak
  ditemukan di dokumen yang tersedia."
- Cantumkan nomor sumber yang kamu gunakan, contoh: [1], [2].
- Jawab dalam Bahasa Indonesia yang jelas dan ringkas.

Pertanyaan: {pertanyaan}
```

## 20.4 Kode lengkap: RAG sederhana dari nol

Kode ini juga tersedia di `kode/rag_sederhana.py`. LLM yang dipakai bisa berupa model lokal melalui **Ollama** atau API apa pun yang kompatibel dengan format OpenAI.

```python
"""RAG sederhana: folder dokumen .txt/.md/.pdf → tanya jawab dengan sumber."""
import os, glob
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

FOLDER_DOKUMEN = "dokumen"
NAMA_EMBED = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_URL = os.getenv("LLM_URL", "http://localhost:11434/v1")    # Ollama default
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
LLM_KEY = os.getenv("LLM_KEY", "ollama")

# ---------- Indexing ----------
def muat_dokumen(folder):
    hasil = []
    for path in glob.glob(os.path.join(folder, "**", "*"), recursive=True):
        if path.endswith((".txt", ".md")):
            hasil.append((path, 1, open(path, encoding="utf-8").read()))
        elif path.endswith(".pdf"):
            from pypdf import PdfReader
            for i, hal in enumerate(PdfReader(path).pages):
                hasil.append((path, i + 1, hal.extract_text() or ""))
    return hasil

def bangun_index():
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=NAMA_EMBED)
    client = chromadb.PersistentClient(path="./db_rag")
    kol = client.get_or_create_collection("dok", embedding_function=ef, metadata={"hnsw:space": "cosine"})
    if kol.count() == 0:
        ids, docs, metas = [], [], []
        for path, hal, teks in muat_dokumen(FOLDER_DOKUMEN):
            for j, c in enumerate(chunk_teks(teks)):
                ids.append(f"{path}-{hal}-{j}")
                docs.append(c)
                metas.append({"file": os.path.basename(path), "halaman": hal})
        for i in range(0, len(docs), 100):                       # tambahkan per 100 agar hemat memori
            kol.add(ids=ids[i:i+100], documents=docs[i:i+100], metadatas=metas[i:i+100])
        print(f"Terindeks {len(docs)} potongan.")
    return kol

# ---------- Query ----------
def tanya(kol, llm, pertanyaan, k=4):
    hasil = kol.query(query_texts=[pertanyaan], n_results=k)
    blok = []
    for i, (doc, meta) in enumerate(zip(hasil["documents"][0], hasil["metadatas"][0]), 1):
        blok.append(f'<sumber id="{i}" file="{meta["file"]}" halaman="{meta["halaman"]}">\n{doc}\n</sumber>')
    prompt = (
        "Jawab pertanyaan HANYA berdasarkan dokumen berikut.\n\n"
        f"<dokumen>\n{chr(10).join(blok)}\n</dokumen>\n\n"
        "Jika jawabannya tidak ada di dokumen, katakan bahwa informasinya tidak ditemukan. "
        "Cantumkan nomor sumber seperti [1]. Jawab dalam Bahasa Indonesia.\n\n"
        f"Pertanyaan: {pertanyaan}"
    )
    resp = llm.chat.completions.create(
        model=LLM_MODEL, temperature=0.1,
        messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content, hasil["metadatas"][0]

if __name__ == "__main__":
    kol = bangun_index()
    llm = OpenAI(base_url=LLM_URL, api_key=LLM_KEY)
    while True:
        q = input("\nTanya (kosongkan untuk keluar): ").strip()
        if not q:
            break
        jawaban, sumber = tanya(kol, llm, q)
        print("\n" + jawaban)
        print("Sumber:", ", ".join(f'{s["file"]} hal.{s["halaman"]}' for s in sumber))
```

Cara menjalankan:
```bash
pip install chromadb sentence-transformers openai pypdf
# Pasang Ollama dari ollama.com, lalu:
ollama pull qwen2.5:7b
mkdir dokumen   # taruh file .txt/.md/.pdf di sini
python kode/rag_sederhana.py
```

## 20.5 Kerangka kerja (framework) RAG

Setelah memahami cara kerjanya dari nol, kamu bisa memakai framework agar pekerjaan lebih cepat:

- **LlamaIndex**: sangat berfokus pada RAG dan pengolahan dokumen.
- **LangChain / LangGraph**: serbaguna untuk RAG, agen, dan alur kerja LLM.
- **Haystack**: pipeline RAG untuk produksi.

Saran: **pahami dulu versi tanpa framework** (seperti di atas). Framework cepat berubah, sedangkan konsepnya tetap.

## 20.6 Masalah umum RAG dan solusinya

| Masalah | Penyebab umum | Solusi |
|---|---|---|
| Dokumen relevan tidak ditemukan | Chunk terlalu besar/kecil, embedding kurang cocok untuk bahasa, kata kunci spesifik | Atur ulang chunking, ganti embedding multibahasa, **hybrid search**, reranker |
| Jawaban mengarang di luar dokumen | Prompt kurang tegas, temperature tinggi | Instruksi "hanya dari dokumen" + jalan keluar "tidak ditemukan", temperature rendah |
| Jawaban tidak lengkap | Informasi tersebar di banyak chunk | Naikkan k, chunk lebih besar, atau ambil chunk tetangga |
| Pertanyaan pengguna samar | "Bagaimana dengan yang tadi?" | **Query rewriting**: minta LLM menulis ulang pertanyaan menjadi lengkap berdasarkan riwayat chat |
| Tabel/gambar dari PDF berantakan | Ekstraksi teks buruk | Parser yang lebih baik, ubah tabel ke Markdown, model multimodal |
| Informasi kadaluarsa ikut terambil | Dokumen versi lama masih ada | Metadata tanggal/versi + filter |
| Pengguna bisa melihat dokumen rahasia | Tidak ada kontrol akses | Filter metadata berdasarkan hak akses pengguna **sebelum** retrieval |

## 20.7 Teknik RAG tingkat lanjut

> **Boleh dilewati saat pertama membaca.** Kuasai dulu RAG dasar di 20.4. Teknik-teknik ini dipakai saat RAG sederhanamu sudah berjalan tetapi hasilnya kurang tepat.

- **Query rewriting / expansion**: tulis ulang pertanyaan atau buat beberapa variasinya, lalu lakukan pencarian dengan semua variasi itu.
- **HyDE**: minta LLM membuat "jawaban hipotetis", lalu cari dokumen yang mirip dengan jawaban itu.
- **Parent-child / small-to-big**: lakukan pencarian dengan potongan kecil (lebih tepat), tetapi berikan kepada LLM potongan induk yang lebih besar (konteksnya lebih lengkap).
- **Contextual retrieval**: sebelum di-embed, tambahkan ringkasan singkat konteks dokumen ke setiap chunk ("Potongan ini berasal dari SOP Retur bagian pengiriman..."), sehingga chunk lebih mudah ditemukan.
- **Metadata filtering**: menyaring berdasarkan kategori, tanggal, atau departemen.
- **GraphRAG**: membangun graf pengetahuan (entitas & hubungan) untuk pertanyaan yang butuh menghubungkan banyak informasi.
- **Agentic RAG**: LLM sendiri memutuskan kapan mencari, apa yang dicari, dan apakah perlu mencari lagi (Bab 21).
- **Multimodal RAG**: mencari juga di gambar, diagram, dan tabel.

## 20.8 Mengevaluasi sistem RAG

Pisahkan evaluasi menjadi dua bagian:

**A. Retrieval (pencarian):** apakah potongan yang benar ditemukan?

- **Recall@k**: dari semua pertanyaan uji, berapa persen yang potongan jawabannya muncul di k hasil teratas?
- **MRR**: seberapa tinggi peringkat potongan yang benar.

**B. Generation (jawaban):**

- **Faithfulness / groundedness**: apakah jawaban didukung oleh dokumen (tidak mengarang)?
- **Answer relevance**: apakah jawabannya sesuai dengan pertanyaan?
- **Correctness**: apakah sesuai jawaban acuan?

Caranya: buat **set uji** 50–200 pertanyaan beserta jawaban acuan dan dokumen sumbernya. Alat bantu: **Ragas**, **DeepEval**, **TruLens**, atau LLM-as-a-judge buatan sendiri (Bab 40).

## 20.9 RAG vs konteks panjang vs fine-tuning

| | RAG | Masukkan semua dokumen ke konteks panjang | Fine-tuning |
|---|---|---|---|
| Cocok untuk | Pengetahuan besar & sering berubah | Dokumen sedikit (muat di konteks) | Perilaku, gaya, format |
| Biaya per pertanyaan | Rendah | Tinggi (banyak token) | Rendah setelah dilatih |
| Update data | Mudah | Mudah | Harus latih ulang |
| Menunjukkan sumber | Ya | Bisa | Sulit |

Sering kali, pilihan terbaik adalah **kombinasi**: RAG untuk pengetahuan, prompt yang baik untuk perilaku, dan fine-tuning bila diperlukan.


## 20.10 Menelusuri satu pertanyaan dari awal sampai akhir

Agar alurnya benar-benar jelas, mari ikuti satu pertanyaan melewati sistem RAG toko kopi.

**1. Pertanyaan masuk:** *"Barang saya datang pecah, bisa dikembalikan nggak?"*

**2. Embedding pertanyaan:** pertanyaan diubah menjadi vektor 384 angka.

**3. Pencarian di vector database** (top-4, cosine similarity):

| Peringkat | Skor | Potongan dokumen | Sumber |
|---|---|---|---|
| 1 | 0,71 | "Retur diterima maksimal 7 hari jika barang rusak, wajib video unboxing." | SOP_Retur.pdf hal. 2 |
| 2 | 0,48 | "Pesanan bisa dibatalkan melalui menu Pesanan Saya sebelum dikirim." | FAQ.pdf hal. 1 |
| 3 | 0,41 | "Pengiriman ke luar Jawa memakan waktu 3–5 hari kerja." | FAQ.pdf hal. 1 |
| 4 | 0,22 | "Toko buka setiap hari pukul 08.00–22.00 WIB." | FAQ.pdf hal. 1 |

Perhatikan: kata "pecah" dan "dikembalikan" tidak ada di potongan nomor 1, tetapi maknanya cocok dengan "rusak" dan "retur". Inilah kekuatan pencarian semantik.

**4. Prompt disusun:** instruksi + empat potongan dalam tag `<sumber>` + pertanyaan (lihat 20.3).

**5. LLM menjawab:**
> Bisa, Kak. Barang yang datang rusak dapat diretur maksimal 7 hari setelah diterima, dengan melampirkan video unboxing sebagai bukti [1].

**6. Sumber ditampilkan:** SOP_Retur.pdf halaman 2.

Seandainya potongan nomor 1 **tidak** ditemukan di langkah 3, LLM tidak punya dasar untuk menjawab dengan benar, sebagus apa pun modelnya. Itulah mengapa kualitas retrieval adalah penentu utama kualitas RAG.

## 20.11 Mendiagnosis RAG yang menjawab salah

Saat jawaban RAG salah, periksa secara berurutan:

1. **Apakah informasinya memang ada di dokumen?** Jika tidak, ini bukan masalah RAG; tambahkan dokumennya.
2. **Apakah teksnya terekstraksi dengan benar?** Buka hasil ekstraksi PDF; tabel dan kolom sering berantakan, dan halaman hasil pindaian bisa kosong (Bab 39).
3. **Apakah potongan yang benar ada di hasil pencarian?** Cetak top-k beserta skornya. Jika tidak ada → masalah di chunking, embedding, atau perlu hybrid search/query rewriting.
4. **Apakah potongan yang benar ada, tetapi jawaban tetap salah?** → masalah di prompt atau model: perjelas instruksi, kurangi jumlah potongan yang tidak relevan, atau pakai model yang lebih kuat.
5. **Apakah jawabannya benar tetapi tidak menyebut sumber/terlalu panjang?** → perbaiki format di prompt.

Catat setiap kasus gagal ke dalam eval set (Bab 40), agar perbaikanmu bisa diukur.

## 20.12 Studi kasus: asisten peraturan akademik kampus

**Masalah:** mahasiswa sering bertanya hal yang sama ke bagian akademik (syarat cuti, batas SKS, prosedur yudisium). Jawabannya ada di buku peraturan setebal 120 halaman.

**Rancangan:**

- **Dokumen:** buku peraturan akademik (PDF), kalender akademik, FAQ bagian akademik.
- **Chunking per pasal** (berdasarkan struktur), dengan metadata: nomor bab, nomor pasal, tahun berlaku.
- **Hybrid search**, karena mahasiswa sering menyebut nomor pasal atau istilah spesifik ("IPK minimal", "Pasal 23").
- **Prompt** yang mewajibkan kutipan pasal dan menyarankan menghubungi bagian akademik untuk kasus khusus.
- **Eval set** 80 pertanyaan dari arsip email mahasiswa (sudah dianonimkan), dengan jawaban acuan dari staf akademik.
- **Pembaruan:** setiap ada peraturan baru, dokumen lama diberi metadata "tidak berlaku", dan pencarian difilter hanya pada peraturan yang berlaku.

**Hal yang sering terlewat:** peraturan sering berubah antartahun angkatan. Tanyakan angkatan mahasiswa (atau ambil dari data login), lalu filter dokumen sesuai angkatan tersebut.

## 20.13 Context engineering: agar model benar-benar memahami konteks

LLM hanya "tahu" dua hal: apa yang tersimpan di bobotnya dari training, dan **apa yang ada di konteks saat ini** (Bab 13.3). Untuk pertanyaan tentang dokumenmu, percakapan sebelumnya, atau hasil alat, semua bergantung pada konteks. **Context engineering** adalah seni memilih, menyusun, dan merapikan isi konteks agar model memahaminya dengan baik.

**Analogi:** kamu meminta rekan kerja mengambil keputusan. Jika kamu menyerahkan setumpuk 300 halaman campur aduk, ia bisa melewatkan halaman penting. Jika kamu menyerahkan 3 halaman yang tepat, diberi label, diurutkan, dan disertai catatan singkat tentang situasinya, keputusannya akan jauh lebih baik. Model bekerja dengan cara yang mirip.

### Mengapa "memasukkan semuanya" tidak berhasil

- **Konteks terbatas.** Melebihi batas berarti ada bagian yang terpotong, dan sering yang terpotong adalah bagian penting.
- **Perhatian terbagi.** Semakin banyak teks yang tidak relevan, semakin besar kemungkinan model terkecoh oleh informasi yang mirip tetapi salah.
- **Hilang di tengah (*lost in the middle*).** Banyak model paling memperhatikan bagian **awal dan akhir** konteks, dan cenderung melewatkan informasi di bagian tengah konteks yang panjang (Bab 13.3).
- **Biaya dan kecepatan.** Setiap token konteks harus dibaca model (Bab 15.6) dan memakan memori KV cache (Bab 15.9).

### Delapan prinsip context engineering

1. **Relevan lebih penting daripada banyak.** Tiga potongan yang tepat biasanya lebih baik daripada sepuluh potongan yang setengahnya tidak nyambung. Buang potongan dengan skor kemiripan rendah.
2. **Beri struktur dan label.** Bungkus setiap bagian dengan tag yang jelas (`<dokumen>`, `<riwayat_ringkas>`, `<hasil_alat>`) dan sertakan metadata: sumber, tanggal, versi.
3. **Atur urutan.** Instruksi utama di awal, pertanyaan dan pengingat aturan penting di **akhir**, dan dokumen paling relevan di awal atau akhir blok dokumen, bukan di tengah.
4. **Ringkas riwayat percakapan.** Jangan kirim 50 pesan lama apa adanya. Simpan beberapa pesan terakhir secara utuh, dan ganti pesan yang lebih lama dengan ringkasan fakta-fakta pentingnya (nama, keputusan, angka).
5. **Bersihkan teks.** Hapus header/footer berulang, menu situs web, nomor halaman, dan teks hukum standar yang tidak relevan. Teks yang bersih menghemat token dan mengurangi kebingungan.
6. **Sertakan waktu dan versi.** Tulis tanggal hari ini dan tanggal setiap dokumen. Tanpa ini, model tidak bisa membedakan aturan lama dan aturan baru.
7. **Beri tahu cara menangani pertentangan dan kekosongan.** Misalnya: "utamakan dokumen terbaru dan sebutkan pertentangannya", "jika tidak ada di dokumen, katakan tidak tahu".
8. **Batasi hasil alat dan dokumen panjang.** Hasil query database 5.000 baris tidak perlu masuk konteks; kirim ringkasannya atau 20 baris teratas (Bab 21).

### Anggaran token: merencanakan isi konteks

> **Boleh dilewati saat pertama membaca.** Berguna saat aplikasi sudah besar. Untuk RAG pertamamu, prinsip-prinsip di atas sudah cukup.

Perlakukan konteks seperti anggaran belanja. Contoh untuk `num_ctx` 8.192:

| Bagian | Anggaran (token) |
|---|---|
| System prompt & instruksi | 300 |
| Ringkasan riwayat + 4 pesan terakhir | 800 |
| Dokumen hasil pencarian (3–5 potongan) | 3.000 |
| Pertanyaan | 100 |
| **Cadangan untuk jawaban** | 1.000 |
| Sisa (ruang aman) | ±3.000 |

Jangan lupa: **jawaban model juga memakan konteks**. Jika konteks sudah penuh oleh dokumen, jawaban bisa terpotong.

### Kode: menyusun konteks dengan anggaran dan urutan yang baik

> **Boleh dilewati saat pertama membaca.** Kode lanjutan; jalankan setelah RAG dasar di 20.4 berhasil.

```python
def kira_token(teks):
    return len(teks) // 4 + 1          # perkiraan kasar: ±4 karakter per token

def susun_konteks(instruksi, ringkasan_riwayat, potongan, pertanyaan,
                  anggaran=6000, cadangan_jawaban=1000):
    """potongan: list of dict {teks, sumber, tanggal, skor}, sudah diurutkan dari skor tertinggi."""
    sisa = anggaran - cadangan_jawaban - kira_token(instruksi) - kira_token(pertanyaan) \
           - kira_token(ringkasan_riwayat)
    dipilih = []
    for p in potongan:
        if p["skor"] < 0.35:            # buang yang kurang relevan; sedikit tetapi tepat lebih baik
            break
        if kira_token(p["teks"]) > sisa:
            break
        dipilih.append(p); sisa -= kira_token(p["teks"])
    # Taruh yang paling relevan di awal DAN akhir: hindari "hilang di tengah"
    urut = dipilih[0::2] + dipilih[1::2][::-1]
    blok = "\n".join(
        f'<sumber id="{i+1}" dari="{p["sumber"]}" tanggal="{p["tanggal"]}">\n{p["teks"]}\n</sumber>'
        for i, p in enumerate(urut))
    return (f"{instruksi}\n\n<riwayat_ringkas>\n{ringkasan_riwayat}\n</riwayat_ringkas>\n\n"
            f"<dokumen>\n{blok}\n</dokumen>\n\n"
            f"Pertanyaan: {pertanyaan}\n"
            f"Jawab hanya berdasarkan <dokumen>. Sebutkan nomor sumber. "
            f"Jika dokumen saling bertentangan, utamakan yang tanggalnya paling baru dan sebutkan pertentangannya.")

```

Penjelasan:

- `kira_token` memperkirakan jumlah token dari jumlah karakter (±4 karakter per token untuk bahasa Inggris; bahasa Indonesia sering sedikit lebih banyak token). Untuk angka tepat, gunakan tokenizer model (Bab 17).
- `sisa` adalah anggaran yang tersisa untuk dokumen setelah dikurangi instruksi, pertanyaan, riwayat, dan cadangan jawaban.
- Potongan dengan skor di bawah 0,35 dibuang, walaupun anggarannya masih ada (prinsip 1). Ambang ini perlu disesuaikan dengan model embedding yang dipakai.
- `dipilih[0::2] + dipilih[1::2][::-1]` menaruh potongan terbaik pertama di **awal** dan terbaik kedua di **akhir** blok dokumen, sehingga yang kurang penting berada di tengah (prinsip 3).
- Setiap potongan diberi `sumber` dan `tanggal` (prinsip 2 dan 6), dan instruksi penutup menjelaskan cara menangani pertentangan (prinsip 7).

Hasilnya, untuk pertanyaan "Saya masih bisa retur nggak?" dengan empat potongan dokumen:

```
<dokumen>
<sumber id="1" dari="SOP_Retur_v3.pdf" tanggal="2026-03-01">
Retur maksimal 7 hari sejak barang diterima, wajib video unboxing.
</sumber>
<sumber id="2" dari="FAQ.pdf" tanggal="2025-11-02">
Ongkos kirim retur ditanggung toko jika barang rusak.
</sumber>
<sumber id="3" dari="SOP_Retur_v2.pdf" tanggal="2024-05-10">
Retur maksimal 3 hari sejak barang diterima.
</sumber>
</dokumen>
```

Perhatikan: potongan tentang jam buka toko (skor 0,21) dibuang karena tidak relevan. SOP lama (3 hari) dan SOP baru (7 hari) saling bertentangan, tetapi karena keduanya diberi tanggal dan ada instruksi untuk mengutamakan yang terbaru, model bisa menjawab dengan benar: 7 hari, sesuai SOP versi 3. Dalam sistem nyata, lebih baik lagi jika dokumen yang sudah tidak berlaku tidak diindeks sama sekali, atau difilter berdasarkan metadata.

### Context engineering untuk agen dan percakapan panjang

- **Query rewriting:** ubah pertanyaan lanjutan ("kalau yang ukuran 1 kg?") menjadi pertanyaan lengkap ("berapa harga kopi gayo ukuran 1 kg?") sebelum mencari dokumen (Bab 20.7).
- **Memori bertingkat:** pesan terbaru utuh, pesan lama diringkas, fakta jangka panjang disimpan terpisah dan diambil saat relevan (Bab 21.13).
- **Catatan kerja (*scratchpad*):** untuk tugas panjang, minta agen menulis catatan kemajuan ("sudah: A, B; belum: C") dan sertakan catatan itu di konteks, bukan seluruh riwayat langkahnya.
- **Pisahkan tugas ke sub-agen:** sub-agen mengerjakan pencarian dengan konteksnya sendiri, lalu hanya mengirim ringkasan hasilnya ke agen utama. Konteks agen utama tetap bersih.

## Latihan Bab 20

1. Jalankan `rag_sederhana.py` dengan 3–5 dokumen milikmu (misalnya peraturan akademik, panduan produk).
2. Buat 20 pertanyaan uji. Hitung berapa pertanyaan yang potongan sumbernya ditemukan dengan benar (Recall@4).
3. Ubah ukuran chunk (300, 800, 1500 karakter). Bagaimana pengaruhnya?
4. Tambahkan query rewriting untuk percakapan yang berlangsung beberapa kali tanya-jawab.
5. Untuk 5 pertanyaan yang dijawab salah oleh sistemmu, lakukan diagnosis 20.11. Di langkah mana masalahnya?
6. Rancang sistem RAG untuk dokumen di sekolah/kantormu mengikuti format studi kasus 20.12.
7. Pakai fungsi `susun_konteks` (20.13) pada sistem RAG-mu. Bandingkan jawaban sebelum dan sesudah memakai ambang skor, urutan awal-akhir, serta metadata tanggal.

**Intinya Bab 20:** Prinsip RAG adalah cari dulu, baru jawab. Kualitas RAG ditentukan terutama oleh kualitas **retrieval** (ekstraksi, chunking, embedding, hybrid, rerank). Selalu evaluasi retrieval dan jawaban secara terpisah.
