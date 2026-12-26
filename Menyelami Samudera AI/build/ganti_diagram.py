import re, sys
def ganti(f, kunci, baru):
    p = "markdown/" + f
    t = open(p, encoding="utf-8").read()
    for m in re.finditer(r"```[a-z]*\n(.*?)```\n", t, re.S):
        if kunci in m.group(1):
            t = t[:m.start()] + baru.strip() + "\n" + t[m.end():]
            open(p, "w", encoding="utf-8").write(t); return
    sys.exit(f"TIDAK KETEMU: {f} :: {kunci}")
G = lambda nama, ket: f"![{ket}](../gambar/{nama}.png)\n"

ganti("01-dasar-dasar-ai.md", "Aturan (ditulis manusia) + Data", G("01-pemrograman-biasa", "Pemrograman biasa: manusia menulis aturannya"))
ganti("01-dasar-dasar-ai.md", "Data + Jawaban (contoh-contoh)", G("01-pemrograman-ml", "Machine learning: komputer menemukan aturannya sendiri dari contoh"))
ganti("01-dasar-dasar-ai.md", "┌──", G("01-ai-ml-dl", "AI, Machine Learning, Deep Learning, dan Generative AI/LLM saling bertumpuk"))
ganti("02-matematika-secukupnya.md", "[1 2]   [5 6]", G("02-perkalian-matriks", "Perkalian matriks: baris kiri dipasangkan dengan kolom kanan"))
ganti("02-matematika-secukupnya.md", "luas  kamar  km", """
| | luas | kamar | kamar mandi |
|---|---|---|---|
| rumah_A | 120 | 3 | 2 |
| rumah_B | 80 | 2 | 1 |
| rumah_C | 200 | 5 | 3 |
""")
ganti("04-machine-learning-klasik.md", "1. Rumuskan masalah", """
1. **Rumuskan masalah** → klasifikasi? regresi? clustering?
2. **Kumpulkan data**
3. **Jelajahi data** → lihat, cek nilai kosong, cek distribusi
4. **Siapkan data** → bersihkan, ubah teks jadi angka, standarisasi
5. **Bagi data** → latih / validasi / uji
6. **Pilih & latih model**
7. **Evaluasi**
8. **Perbaiki** → ganti fitur, ganti model, atur hyperparameter
9. **Pakai (deploy) & pantau**
""")
ganti("04-machine-learning-klasik.md", "Luas > 100?", G("04-pohon-keputusan", "Contoh pohon keputusan sederhana"))
ganti("04-machine-learning-klasik.md", "Prediksi: Positif", """
| | **Prediksi: Positif** | **Prediksi: Negatif** |
|---|---|---|
| **Asli: Positif** | TP (benar) | FN (terlewat) |
| **Asli: Negatif** | FP (alarm palsu) | TN (benar) |
""")
ganti("04-machine-learning-klasik.md", "Underfitting           Pas", G("04-under-overfitting", "Model yang sama pada data yang sama: terlalu sederhana, pas, dan terlalu menghafal") + """
| | Underfitting | Pas | Overfitting |
|---|---|---|---|
| Loss latih | tinggi | rendah | **sangat** rendah |
| Loss uji | tinggi | rendah | tinggi |
""")
ganti("05-neural-network-dari-nol.md", "x₁ ──w₁──┐", G("05-neuron", "Satu neuron: jumlah berbobot + bias, lalu aktivasi"))
ganti("05-neural-network-dari-nol.md", "Input layer      Hidden", G("05-jaringan-saraf", "Jaringan saraf dengan dua hidden layer"))
ganti("05-neural-network-dari-nol.md", "FORWARD PASS", G("05-siklus-training", "Empat langkah training yang diulang terus-menerus"))
ganti("05-neural-network-dari-nol.md", "x₁ x₂ | XOR", """
| x₁ | x₂ | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |
""")
ganti("07-nlp-dan-transformer.md", '"Saya suka kopi"', G("07-teks-ke-vektor", "Dari teks menjadi vektor: tokenisasi, ID, embedding"))
ganti("07-nlp-dan-transformer.md", "Saya  suka  kopi  hitam", G("07-causal-mask", "Causal mask: setiap kata hanya boleh melihat dirinya dan kata-kata sebelumnya"))
ganti("07-nlp-dan-transformer.md", "input x", G("07-blok-transformer", "Satu blok Transformer"))
ganti("08-cara-kerja-llm.md", 'Input : "Ibu kota', G("08-generasi-token", "LLM menghasilkan teks satu token per langkah"))
ganti("08-cara-kerja-llm.md", "PRETRAINING", G("08-tiga-tahap", "Tiga tahap membuat LLM menjadi chatbot"))
ganti("09-membuat-model-ai-sendiri.md", "1. Data         →", """
1. **Data** → teks (peribahasa Indonesia atau file teks pilihanmu)
2. **Tokenizer** → level karakter (paling sederhana: 1 huruf = 1 token)
3. **Model** → embedding + N blok Transformer + lapisan output
4. **Training** → tebak karakter berikutnya, loss cross-entropy, optimizer AdamW
5. **Generasi** → beri awalan, model melanjutkan
""")
ganti("09-membuat-model-ai-sendiri.md", "indeks token (B, T)", G("09-arsitektur-mini-gpt", "Arsitektur Mini-GPT"))
ganti("10-seni-training-model.md", "Loss                                   Loss", G("10-kurva-loss", "Kurva loss yang sehat (kiri) dan yang overfitting (kanan)"))
ganti("10-seni-training-model.md", "warmup        cosine decay", G("10-lr-schedule", "Jadwal learning rate: warmup lalu cosine decay"))
ganti("12-fine-tuning-llm.md", "1. Prompt engineering (Bab 15)", G("12-alur-keputusan", "Urutan yang disarankan sebelum memutuskan fine-tuning"))
ganti("12-fine-tuning-llm.md", "W (dibekukan", G("12-lora", "LoRA: bobot asli dibekukan, hanya dua matriks kecil A dan B yang dilatih"))
ganti("14-prompt-engineering.md", "PERAN / KONTEKS", G("14-anatomi-prompt", "Enam bagian prompt yang baik"))
ganti("15-embedding-dan-vector-database.md", '"Kucing tidur di sofa"', G("15-peta-embedding", "Ilustrasi peta makna embedding"))
ganti("16-rag.md", "TAHAP 1: INDEXING", G("16-arsitektur-rag", "Arsitektur RAG: indexing (sekali) dan query (setiap pertanyaan)"))
ganti("17-ai-agent-dan-tool-use.md", 'Pengguna: "Cuaca', G("17-alur-tool-use", "Alur tool use: model meminta, kode kita yang menjalankan"))
ganti("17-ai-agent-dan-tool-use.md", "AGEN", G("17-komponen-agen", "Komponen sebuah agen AI"))
print("semua diganti")
