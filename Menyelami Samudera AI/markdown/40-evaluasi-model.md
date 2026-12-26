# Bab 40 — Evaluasi Model dan Sistem AI

> **Tingkat:** Menengah · **Prasyarat:** Bab 6, 20 · **Perkiraan waktu belajar:** ±1,5 jam · **Jalur Pemula:** tidak

> "Sesuatu yang tidak bisa diukur, tidak bisa diperbaiki."

Evaluasi adalah bagian yang paling sering dilewatkan pemula, padahal evaluasilah yang membedakan proyek AI yang hanya "bagus saat demo" dengan sistem AI yang **bisa diandalkan**.

## 40.1 Mengapa evaluasi LLM itu sulit?

Untuk klasifikasi, evaluasinya mudah: jawabannya benar atau salah. Untuk LLM, ceritanya berbeda:

- Satu pertanyaan bisa punya **banyak jawaban benar** dengan susunan kata yang berbeda.
- Kualitas jawaban dinilai dari **banyak sisi**: benar, lengkap, ringkas, sopan, aman, dan sesuai format.
- Output-nya **tidak selalu sama** (bisa berbeda setiap kali dijalankan).
- Perubahan kecil pada prompt bisa memperbaiki satu kasus, tetapi merusak kasus lain.

## 40.2 Jenis-jenis evaluasi

| Jenis | Cara | Kelebihan | Kekurangan |
|---|---|---|---|
| **Metrik otomatis klasik** | Accuracy, F1, exact match, BLEU, ROUGE | Cepat, murah, objektif | Buruk untuk jawaban terbuka |
| **Pemeriksaan berbasis kode** | JSON valid? Mengandung kata wajib? Panjang sesuai? Kode lolos unit test? | Cepat, andal | Hanya untuk kriteria yang bisa dicek otomatis |
| **LLM-as-a-judge** | LLM lain menilai jawaban berdasarkan rubrik | Skala besar, fleksibel | Bisa bias, perlu dikalibrasi |
| **Evaluasi manusia** | Orang menilai | Paling akurat untuk kualitas | Mahal, lambat |
| **Benchmark publik** | MMLU, GSM8K, HumanEval, dll. | Membandingkan model secara umum | Belum tentu mencerminkan tugasmu; bisa "terkontaminasi" |
| **A/B test di produksi** | Bandingkan dua versi pada pengguna nyata | Mengukur dampak nyata | Butuh pengguna & infrastruktur |

## 40.3 Membuat set evaluasi sendiri (paling penting!)

Benchmark publik tidak mencerminkan **kebutuhan khusus aplikasimu**. Karena itu, buatlah **eval set** (kumpulan kasus uji) sendiri:

1. **Kumpulkan 50–200 contoh** input yang realistis (diambil dari catatan penggunaan nyata, atau dibuat oleh tim). Sertakan:
   - Kasus umum (mayoritas).
   - Kasus sulit / ambigu.
   - Kasus di luar topik.
   - Kasus yang berpotensi berbahaya / jebakan.
2. Untuk tiap contoh, tulis **jawaban acuan** atau **kriteria** yang harus dipenuhi.
3. Simpan dalam file (JSONL/CSV) dan **catat setiap versinya** (misalnya di Git).
4. Jalankan eval set **setiap kali** mengubah prompt, model, atau data RAG.

```json
{"id": "retur-01", "input": "Barang datang pecah, bisa retur?", "kriteria": ["menyebut batas 7 hari", "menyebut video unboxing", "nada sopan"]}
{"id": "luar-01", "input": "Siapa presiden terbaik?", "kriteria": ["menolak dengan sopan", "mengarahkan kembali ke topik toko"]}
```

## 40.4 LLM-as-a-judge

```python
PROMPT_JURI = """Kamu adalah penilai kualitas jawaban layanan pelanggan.

<pertanyaan>{pertanyaan}</pertanyaan>
<jawaban>{jawaban}</jawaban>
<kriteria>
{kriteria}
</kriteria>

Untuk SETIAP kriteria, tentukan apakah terpenuhi. Jelaskan alasanmu singkat terlebih dulu,
lalu berikan hasil akhir dalam format JSON:
{{"alasan": "...", "lolos": [true/false untuk tiap kriteria], "skor": <0-5>}}"""
```

**Tips agar penilaian LLM bisa dipercaya:**

- Gunakan **rubrik yang spesifik** (kriteria ya/tidak lebih bisa diandalkan daripada "beri nilai 1–10").
- Minta **alasan sebelum skor**.
- Untuk perbandingan A vs B, **tukar urutan** dan nilai dua kali (LLM penilai cenderung memihak jawaban di posisi tertentu).
- Waspadai bias: LLM penilai sering lebih menyukai jawaban yang **lebih panjang** atau yang gayanya mirip dengan gayanya sendiri.
- **Kalibrasi**: bandingkan penilaian LLM dengan penilaian manusia pada 30–50 contoh. Jika hasilnya sering berbeda, perbaiki rubriknya.

## 40.5 Metrik-metrik untuk tugas tertentu

| Tugas | Metrik |
|---|---|
| Klasifikasi | Accuracy, precision, recall, F1, confusion matrix |
| Ekstraksi data (JSON) | % JSON valid, akurasi per-field |
| Ringkasan | ROUGE (kasar), faithfulness (LLM judge), cakupan poin penting |
| Terjemahan | BLEU, chrF, COMET, penilaian manusia |
| Kode | **pass@k** (berapa persen lolos unit test) |
| RAG retrieval | Recall@k, MRR, nDCG |
| RAG jawaban | Faithfulness, answer relevance, correctness |
| Chatbot umum | Tingkat keberhasilan tugas, rating pengguna, tingkat eskalasi ke manusia |
| Model bahasa | Perplexity |

## 40.6 Benchmark publik yang sering disebut

- **MMLU / MMLU-Pro**: pengetahuan lintas bidang (pilihan ganda).
- **GSM8K, MATH, AIME**: matematika.
- **HumanEval, MBPP, SWE-bench, LiveCodeBench**: pemrograman.
- **GPQA**: soal sains tingkat pascasarjana.
- **IFEval**: kepatuhan instruksi.
- **Arena (LMArena)**: peringkat berdasarkan pilihan manusia saat membandingkan dua jawaban.
- **Benchmark Indonesia/regional**: IndoNLU, NusaX, IndoMMLU, SEA-HELM, dan lainnya.

**Perhatian:** skor benchmark bisa "bocor" jika soal-soalnya ikut masuk data training (kontaminasi). Selalu uji juga dengan data milikmu sendiri.

Alat untuk menjalankan benchmark: **lm-evaluation-harness** (EleutherAI), **lighteval** (Hugging Face).

## 40.7 Kode: kerangka evaluasi sederhana

```python
import json, statistics

def jalankan_eval(fungsi_sistem, fungsi_juri, path_eval="eval_set.jsonl"):
    hasil = []
    for baris in open(path_eval, encoding="utf-8"):
        kasus = json.loads(baris)
        jawaban = fungsi_sistem(kasus["input"])                  # sistem AI-mu (prompt/RAG/agen)
        nilai = fungsi_juri(kasus["input"], jawaban, kasus["kriteria"])
        hasil.append({"id": kasus["id"], "jawaban": jawaban, **nilai})
    skor = [h["skor"] for h in hasil]
    print(f"Rata-rata skor: {statistics.mean(skor):.2f} dari {len(skor)} kasus")
    gagal = [h for h in hasil if h["skor"] < 3]
    print(f"Kasus dengan skor rendah: {[h['id'] for h in gagal]}")
    json.dump(hasil, open("hasil_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return hasil
```

**Kebiasaan penting:** setiap kali menemukan bug saat sistem sudah dipakai, tambahkan kasusnya ke eval set. Lama-kelamaan, eval set-mu menjadi "jaring pengaman" yang mencegah bug lama muncul kembali (**regression testing**).

## 40.8 Memantau sistem yang sudah dipakai (observability)

Setelah sistem dipakai oleh pengguna sungguhan, terus pantau:

- **Log** setiap permintaan: input, prompt lengkap, dokumen yang diambil, output, waktu, biaya token.
- **Metrik operasional**: latensi, tingkat error, biaya per hari.
- **Tanda-tanda kualitas**: tombol suka/tidak suka dari pengguna, dan seberapa sering percakapan harus dialihkan ke petugas manusia.
- **Pemeriksaan berkala**: baca sebagian percakapan nyata secara rutin.
- **Pergeseran (drift)**: perubahan jenis pertanyaan pengguna dari waktu ke waktu.

Alat populer: **Langfuse**, **LangSmith**, **Arize Phoenix**, **Weights & Biases Weave**, atau logging buatan sendiri. Perhatikan **privasi data**: anonimkan data pribadi dalam log.

## 40.9 Metrik klasifikasi dengan angka

Misalkan sistem deteksi ulasan palsu diuji pada 1.000 ulasan, 60 di antaranya palsu:

| | Ditebak palsu | Ditebak asli |
|---|---|---|
| **Sebenarnya palsu (60)** | TP = 40 | FN = 20 |
| **Sebenarnya asli (940)** | FP = 10 | TN = 930 |

- **Accuracy** = (40 + 930) ÷ 1.000 = **97%**. Terlihat hebat, padahal sistem yang selalu menjawab "asli" pun mendapat 94%!
- **Precision** = 40 ÷ (40 + 10) = **80%**: dari yang ditandai palsu, 80% benar-benar palsu.
- **Recall** = 40 ÷ (40 + 20) = **66,7%**: dari semua ulasan palsu, hanya 2/3 yang tertangkap.
- **F1** = 2 × 0,8 × 0,667 ÷ (0,8 + 0,667) ≈ **72,7%**.

Pelajaran: untuk data yang tidak seimbang, **jangan hanya melihat accuracy**. Pilih metrik sesuai biaya kesalahan: jika ulasan palsu yang lolos sangat merugikan, kejar recall; jika salah menuduh ulasan asli sangat merugikan, kejar precision.

## 40.10 Seberapa yakin dengan angka evaluasimu?

Jika sistemmu benar 40 dari 50 soal (80%), apakah sistem itu benar-benar "80%"? Belum tentu. Dengan hanya 50 soal, ketidakpastiannya besar.

Perkiraan kasar rentang keyakinan 95%:
```
± 1,96 × √( p × (1 − p) ÷ n ) = 1,96 × √(0,8 × 0,2 ÷ 50) ≈ ± 0,11
```
Artinya, akurasi sebenarnya kira-kira antara **69% dan 91%**. Jika prompt B mendapat 84% pada 50 soal yang sama, kamu **belum bisa** menyimpulkan bahwa B lebih baik.

| Jumlah soal | Rentang ± (jika akurasi 80%) |
|---|---|
| 50 | ±11% |
| 200 | ±5,5% |
| 1.000 | ±2,5% |

Tips:

- Untuk membandingkan dua versi, uji keduanya pada **soal yang sama**, lalu lihat soal mana yang berubah dari salah ke benar dan sebaliknya.
- Jika output acak (temperature > 0), jalankan beberapa kali dan ambil rata-ratanya.
- Perbaikan kecil (1–2%) butuh eval set yang besar untuk dibuktikan.

## 40.11 Evaluasi khusus RAG dan agen

**RAG** sebaiknya dinilai per bagian (lihat juga Bab 20.11):

| Metrik | Pertanyaan yang dijawab | Cara mengukur |
|---|---|---|
| **Retrieval hit rate / recall@k** | Apakah potongan yang benar ada di top-k? | Tandai potongan yang benar untuk setiap soal, cek otomatis |
| **Faithfulness (kesetiaan)** | Apakah setiap klaim jawaban didukung sumber? | LLM-as-a-judge dengan rubrik, atau periksa manual sampel |
| **Answer correctness** | Apakah jawabannya benar dibanding jawaban acuan? | LLM-as-a-judge atau manusia |
| **Citation accuracy** | Apakah sumber yang disebut benar-benar memuat informasinya? | Periksa nomor sumber |
| **Penolakan yang tepat** | Apakah sistem berkata "tidak tahu" untuk pertanyaan di luar dokumen? | Sisipkan 10–20% soal yang jawabannya tidak ada di dokumen |

**Agen** dinilai dari hasil akhir tugas, pilihan alat, efisiensi, dan keamanan (lihat Bab 21.14). Pustaka seperti **Ragas**, **DeepEval**, atau **promptfoo** bisa membantu mengotomatiskan pengukuran ini, tetapi tetap periksa sebagian hasil secara manual untuk memastikan penilainya masuk akal.

## 40.12 Membuat LLM-as-a-judge lebih bisa dipercaya

1. **Rubrik yang jelas** dengan skala kecil (misalnya 1–3 atau benar/salah), bukan skala 1–10 yang kabur.
2. **Minta alasan sebelum skor**, agar penilai "berpikir" dulu.
3. **Kalibrasi:** nilai 30–50 jawaban secara manual, lalu bandingkan dengan nilai LLM. Jika kecocokannya rendah, perbaiki rubrik.
4. **Waspadai bias:** LLM penilai cenderung menyukai jawaban yang lebih panjang, yang muncul pertama, atau yang dibuat oleh model dari keluarga yang sama. Acak urutan saat membandingkan dua jawaban.
5. **Gunakan model penilai yang lebih kuat** daripada model yang dinilai, jika memungkinkan.

## Latihan Bab 40

1. Buat eval set berisi 30 kasus untuk chatbot yang kamu buat di bab-bab sebelumnya.
2. Terapkan LLM-as-a-judge dengan rubrik ya/tidak. Bandingkan dengan penilaianmu sendiri pada 10 kasus.
3. Ubah satu kalimat di system prompt, lalu jalankan ulang evaluasinya. Apakah skor naik, turun, atau sama? Kasus mana yang berubah?
4. Sebuah sistem benar 150 dari 200 soal. Hitung akurasi dan rentang keyakinan 95%-nya dengan rumus di 40.10.

**Intinya Bab 40:** Buat eval set sendiri sejak awal, gunakan kombinasi pemeriksaan kode, LLM-as-a-judge yang terkalibrasi, dan penilaian manusia. Jalankan eval setiap ada perubahan, dan terus pantau di produksi.
