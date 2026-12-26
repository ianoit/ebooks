# Bab 19 — Embedding dan Vector Database

> **Tingkat:** Pemula–Menengah · **Prasyarat:** Bab 16 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** ya

Bab ini menjadi dasar untuk **RAG** (Bab 20), pencarian semantik, sistem rekomendasi, dan deteksi duplikat.

## 19.1 Pencarian kata kunci vs pencarian makna

**Pencarian kata kunci** (seperti `Ctrl+F`): mencari kata yang **persis sama**.

- Cari "cara membatalkan pesanan" → tidak menemukan dokumen berjudul "Prosedur pembatalan order", karena kata-katanya berbeda.

**Pencarian semantik (makna)**: mencari teks yang **maknanya mirip**, walaupun kata-katanya berbeda.

- Cari "cara membatalkan pesanan" → menemukan "Prosedur pembatalan order", "Bagaimana cancel transaksi?", dll.

Kuncinya adalah **embedding**.

## 19.2 Embedding teks

**Embedding model** mengubah sepotong teks (kalimat, paragraf) menjadi **satu vektor** (misalnya 384, 768, atau 1024 angka) yang mewakili maknanya. Teks yang maknanya mirip akan memiliki vektor yang berdekatan.

![Ilustrasi peta makna embedding](../gambar/15-peta-embedding.png)

```python
# pip install sentence-transformers
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")  # mendukung B. Indonesia

kalimat = [
    "Bagaimana cara membatalkan pesanan?",
    "Prosedur pembatalan order",
    "Jam berapa toko buka?",
    "Resep rendang padang",
]
emb = model.encode(kalimat, normalize_embeddings=True)
print(emb.shape)                # (4, 384)

# Karena sudah dinormalisasi, dot product = cosine similarity
sim = emb @ emb.T
print(np.round(sim, 2))
# "membatalkan pesanan" vs "pembatalan order" → tinggi
# "membatalkan pesanan" vs "resep rendang"   → rendah
```

### Memilih embedding model
- **Bahasa**: untuk Bahasa Indonesia, pilih model **multibahasa** (misalnya keluarga `multilingual-e5`, `bge-m3`, `paraphrase-multilingual-*`, atau embedding API dari penyedia LLM).
- **Dimensi**: makin besar biasanya makin akurat, tetapi lebih boros tempat penyimpanan.
- **Panjang input maksimal**: beberapa model hanya mampu menerima 256–512 token.
- **Benchmark**: lihat **MTEB Leaderboard** di Hugging Face, lalu saring berdasarkan bahasa Indonesia atau multibahasa.
- **Instruksi khusus**: beberapa model (misalnya keluarga E5) mengharuskan awalan seperti `"query: "` untuk pertanyaan dan `"passage: "` untuk dokumen. Baca model card!
- **Konsisten**: dokumen dan query **harus** di-embed dengan model yang sama.

## 19.3 Mencari yang paling mirip (nearest neighbor search)

Jika datanya sedikit, cukup hitung kemiripan pertanyaan dengan semua dokumen:

```python
dokumen = [
    "Pesanan bisa dibatalkan melalui menu Pesanan Saya sebelum dikirim.",
    "Toko buka setiap hari pukul 08.00 sampai 22.00 WIB.",
    "Pengiriman ke luar Jawa memakan waktu 3-5 hari kerja.",
    "Retur diterima maksimal 7 hari jika barang rusak, wajib video unboxing.",
]
emb_dok = model.encode(dokumen, normalize_embeddings=True)

def cari(pertanyaan, k=2):
    q = model.encode([pertanyaan], normalize_embeddings=True)[0]
    skor = emb_dok @ q
    urutan = np.argsort(-skor)[:k]
    return [(dokumen[i], float(skor[i])) for i in urutan]

for hasil in cari("barang saya datang pecah, bisa dikembalikan?"):
    print(f"{hasil[1]:.3f} | {hasil[0]}")
```

Jika dokumennya berjumlah jutaan, menghitung kemiripan dengan semuanya akan lambat. Di sinilah **vector database** dibutuhkan.

## 19.4 Vector database

**Vector database** menyimpan jutaan vektor dan bisa mencari yang paling mirip dalam milidetik dengan algoritma **ANN (Approximate Nearest Neighbor)**, misalnya **HNSW**.

**Analogi HNSW:** mencari sebuah rumah di kota besar. Kamu tidak mengetuk semua rumah satu per satu, tetapi mulai dari peta negara → provinsi → kota → kecamatan → jalan → rumah. Setiap tingkat mempersempit pencarian.

| Pilihan | Keterangan |
|---|---|
| **Chroma** | Sangat mudah, cocok untuk belajar & prototipe |
| **FAISS** (Meta) | Pustaka pencarian vektor sangat cepat, tanpa server |
| **Qdrant**, **Weaviate**, **Milvus** | Vector database lengkap untuk produksi |
| **pgvector** (PostgreSQL) | Tambahan untuk PostgreSQL — bagus jika sudah memakai Postgres |
| **LanceDB** | Embedded, berbasis file, efisien |
| **Pinecone** dan layanan terkelola lain | Cloud, tanpa urus server |
| **Elasticsearch / OpenSearch** | Mendukung pencarian kata kunci + vektor sekaligus |

### Contoh dengan Chroma

```python
# pip install chromadb sentence-transformers
import chromadb
from chromadb.utils import embedding_functions

ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

client = chromadb.PersistentClient(path="./db_toko")        # tersimpan di disk
koleksi = client.get_or_create_collection("faq", embedding_function=ef,
                                          metadata={"hnsw:space": "cosine"})

koleksi.add(
    ids=["faq1", "faq2", "faq3", "faq4"],
    documents=dokumen,
    metadatas=[{"kategori": "pesanan"}, {"kategori": "toko"},
               {"kategori": "pengiriman"}, {"kategori": "retur"}],
)

hasil = koleksi.query(query_texts=["kapan paket sampai ke Makassar?"], n_results=2)
print(hasil["documents"][0])
print(hasil["distances"][0])      # untuk cosine: makin kecil makin mirip

# Filter berdasarkan metadata
hasil = koleksi.query(query_texts=["bisa dikembalikan?"], n_results=1, where={"kategori": "retur"})
```

## 19.5 Pencarian hibrida (hybrid search)

Embedding unggul dalam memahami makna, tetapi kadang lemah untuk **kata kunci spesifik** seperti kode produk (`SKU-88123`), nama orang, atau nomor pasal. Untuk hal-hal ini, pencarian kata kunci (**BM25**) lebih unggul.

**Hybrid search** menggabungkan keduanya, lalu menyatukan hasil peringkatnya (misalnya dengan **Reciprocal Rank Fusion**). Dalam praktiknya, hybrid hampir selalu lebih baik daripada memakai salah satunya saja.

```python
# pip install rank_bm25
from rank_bm25 import BM25Okapi
bm25 = BM25Okapi([d.lower().split() for d in dokumen])
skor_bm25 = bm25.get_scores("video unboxing retur".split())

def rrf(daftar_peringkat, k=60):
    """Gabungkan beberapa daftar peringkat (list of list id)."""
    skor = {}
    for peringkat in daftar_peringkat:
        for posisi, doc_id in enumerate(peringkat):
            skor[doc_id] = skor.get(doc_id, 0) + 1 / (k + posisi + 1)
    return sorted(skor, key=skor.get, reverse=True)
```

## 19.6 Reranker: penyaring kedua yang lebih teliti

Alur dua tahap yang sangat efektif:

1. **Retrieval cepat** (embedding/hybrid) → ambil 20–50 kandidat.
2. **Reranking** dengan model **cross-encoder** → nilai ulang setiap pasangan (pertanyaan, dokumen) dengan lebih teliti → ambil 3–5 terbaik.

**Analogi:** seperti seleksi kerja. Tahap 1: HRD menyaring ratusan CV dengan cepat berdasarkan kata kunci (cepat, tetapi kasar). Tahap 2: manajer mewawancarai 10 kandidat terbaik secara mendalam (lambat, tetapi teliti).

```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")   # multibahasa
pertanyaan = "barang rusak bisa dikembalikan?"
pasangan = [(pertanyaan, d) for d in dokumen]
skor = reranker.predict(pasangan)
for s, d in sorted(zip(skor, dokumen), reverse=True):
    print(f"{s:.2f} | {d}")
```

## 19.7 Kegunaan embedding selain RAG

- **Rekomendasi**: "produk yang mirip dengan yang kamu lihat".
- **Deteksi duplikat**: menemukan tiket bantuan atau pertanyaan yang sama.
- **Clustering**: mengelompokkan ribuan ulasan pelanggan menjadi tema-tema.
- **Klasifikasi ringan**: embedding + regresi logistik (sering sudah cukup bagus!).
- **Deteksi anomali**: menemukan data yang letaknya jauh dari semua kelompok.
- **Embedding gambar** (misalnya CLIP): mencari gambar dengan teks, atau sebaliknya.


## 19.8 Bagaimana model embedding dilatih?

Model embedding biasanya dilatih dengan **contrastive learning** (belajar dengan membandingkan).

**Analogi:** permainan tebak pasangan. Model diberi banyak pasangan teks yang **seharusnya mirip** (pertanyaan dan jawabannya, judul dan isi artikel, kalimat dan parafrasenya). Dalam satu batch berisi, misalnya, 256 pasangan, model harus menebak: "untuk pertanyaan nomor 7, jawabannya yang mana di antara 256 jawaban ini?"

- Vektor pasangan yang benar **ditarik mendekat**.
- Vektor pasangan yang salah (255 lainnya) **didorong menjauh**.

Setelah jutaan kali latihan, teks yang maknanya mirip berkumpul berdekatan di ruang embedding. Inilah mengapa:

- Model embedding yang dilatih dengan pasangan **pertanyaan–dokumen** (dan memakai awalan seperti `"query: "`) bekerja lebih baik untuk pencarian.
- Model yang dilatih dengan data **multibahasa** bisa mencocokkan pertanyaan berbahasa Indonesia dengan dokumen berbahasa Inggris.
- Kamu bisa **fine-tune** model embedding dengan pasangan pertanyaan–dokumen dari domainmu sendiri (misalnya istilah hukum atau medis) untuk meningkatkan akurasi pencarian, memakai pustaka `sentence-transformers`.

## 19.9 Perhitungan praktis: ukuran, biaya, dan kecepatan

**Kebutuhan penyimpanan vektor:**
```
ukuran = jumlah_chunk × dimensi × 4 byte (float32)
```

- 1 juta chunk × 768 dimensi × 4 byte ≈ **3,1 GB**
- 1 juta chunk × 384 dimensi × 4 byte ≈ **1,5 GB**

Cara menghemat:

- Pilih model dengan dimensi lebih kecil jika kualitasnya masih cukup.
- **Kuantisasi vektor** (float32 → int8 atau biner) yang didukung banyak vector database: ukuran turun 4–32 kali dengan sedikit penurunan akurasi.
- Beberapa model mendukung **Matryoshka embedding**: vektor bisa dipotong (misalnya dari 1024 menjadi 256 angka pertama) dan tetap cukup bagus.

**Normalisasi:** jika vektor dinormalisasi (panjangnya 1), dot product sama dengan cosine similarity dan perhitungannya lebih cepat. Gunakan `normalize_embeddings=True` dan pastikan pengaturan jarak di vector database sesuai (cosine atau dot product).

**Konsistensi:** jika kamu mengganti model embedding, **semua dokumen harus di-embed ulang**. Vektor dari model berbeda tidak bisa dibandingkan.

## 19.10 Contoh lain: mengelompokkan ulasan pelanggan

Embedding juga sangat berguna tanpa LLM sama sekali. Misalnya, menemukan tema-tema keluhan dari ribuan ulasan:

```python
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

ulasan = ["Pengiriman lama sekali", "Kurirnya telat 5 hari", "Rasa kopinya enak banget",
          "Aromanya wangi, suka!", "Kemasan bocor", "Plastiknya sobek waktu datang"]
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
emb = model.encode(ulasan, normalize_embeddings=True)
kelompok = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(emb)
for k in range(3):
    print(f"Tema {k}:", [u for u, c in zip(ulasan, kelompok) if c == k])
```

Hasil yang diharapkan: tiga kelompok yang kira-kira sesuai tema **pengiriman**, **rasa**, dan **kemasan**. Kamu lalu bisa meminta LLM memberi nama setiap tema dengan memberikan beberapa contoh ulasan dari tiap kelompok.

## Latihan Bab 19

1. Buat embedding untuk 20 pertanyaan FAQ dan 5 pertanyaan baru. Untuk tiap pertanyaan baru, tampilkan 3 FAQ paling mirip.
2. Bandingkan dua embedding model berbeda untuk pertanyaan berbahasa Indonesia. Mana yang hasilnya lebih masuk akal?
3. Buat hybrid search (BM25 + embedding + RRF). Uji dengan pertanyaan yang mengandung kode produk.
4. Hitung kebutuhan penyimpanan untuk 250.000 chunk dengan model embedding berdimensi 1024.
5. Kelompokkan 50 ulasan nyata (misalnya dari toko online) dengan kode 19.10. Apakah tema yang ditemukan masuk akal?

**Intinya Bab 19:** Embedding mengubah teks menjadi vektor yang mewakili maknanya. Vector database mencari vektor yang paling mirip dengan cepat. Kombinasi hybrid search dan reranker memberikan hasil pencarian terbaik.
