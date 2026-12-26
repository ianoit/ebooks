# Glosarium: Kamus Istilah AI

| Istilah | Arti sederhana |
|---|---|
| **Activation function (fungsi aktivasi)** | Fungsi non-linear (ReLU, GELU, sigmoid) yang membuat jaringan bisa mempelajari pola rumit. |
| **Adam / AdamW** | Optimizer populer yang mengatur besar langkah tiap parameter secara otomatis. |
| **Agent (agen)** | Sistem LLM yang bisa memakai alat dan bertindak dalam beberapa langkah untuk mencapai tujuan. |
| **Alignment (penyelarasan)** | Upaya membuat perilaku model sesuai dengan niat & nilai manusia (membantu, jujur, aman). |
| **ANN (Approximate Nearest Neighbor)** | Pencarian vektor paling mirip secara cepat dengan sedikit kompromi akurasi. |
| **ASR (Automatic Speech Recognition)** | Mengubah suara menjadi teks (misalnya Whisper). |
| **Attention** | Mekanisme yang membuat setiap token "memperhatikan" token lain yang relevan. |
| **Audio codec (neural)** | Model yang memadatkan audio menjadi token diskret dan mengembalikannya (misalnya EnCodec). |
| **Autograd** | Fitur PyTorch yang menghitung gradien secara otomatis. |
| **Autoregressive** | Menghasilkan output satu per satu, setiap langkah memakai hasil sebelumnya. |
| **Backdoor (pintu belakang)** | Perilaku tersembunyi yang ditanam lewat data beracun: model normal, kecuali saat melihat kata pemicu tertentu (Bab 46). |
| **Backpropagation** | Algoritma menghitung gradien mundur dari output ke input menggunakan aturan rantai. |
| **Bandwidth memori** | Banyaknya data yang bisa dibaca dari memori per detik (GB/detik); penentu utama kecepatan LLM menulis jawaban (Bab 15). |
| **Base model** | Model hasil pretraining, belum dilatih mengikuti instruksi. |
| **Baseline** | Metode pembanding sederhana yang wajib dikalahkan model, misalnya "sama dengan minggu lalu" (Bab 10). |
| **Batch / mini-batch** | Sekelompok data yang diproses bersama dalam satu langkah update. |
| **Bayes (teorema)** | Rumus untuk memperbarui peluang setelah ada bukti baru (Bab 5). |
| **Benchmark** | Kumpulan tes standar untuk membandingkan model. |
| **Bias (dalam neuron)** | Angka tambahan pada neuron, seperti "titik awal". |
| **Bias (sosial)** | Kecenderungan model memperlakukan kelompok tertentu secara tidak adil. |
| **BPE (Byte-Pair Encoding)** | Metode tokenisasi subword dengan menggabungkan pasangan karakter yang sering muncul. |
| **BPR (Bayesian Personalized Ranking)** | Cara melatih sistem rekomendasi dari data implisit: item yang dibeli harus mendapat skor lebih tinggi daripada item acak (Bab 11). |
| **Campur kode (code-switching)** | Mencampur dua bahasa dalam satu kalimat, misalnya Indonesia dan Inggris (Bab 26). |
| **CFG (Classifier-Free Guidance)** | Pengaturan seberapa patuh model gambar/video pada prompt (guidance scale). |
| **Chain rule (aturan rantai)** | Cara menurunkan fungsi bersarang; dasar backpropagation (Bab 5). |
| **Chain-of-Thought (CoT)** | Teknik meminta model menuliskan langkah berpikir sebelum menjawab. |
| **Chat template** | Format teks khusus yang mengubah percakapan multi-peran menjadi input model. |
| **Checkpoint** | Simpanan kondisi model di tengah/akhir training. |
| **Chunking** | Memotong dokumen menjadi bagian kecil untuk RAG. |
| **Classification (klasifikasi)** | Menebak kategori. |
| **CLIP** | Model yang memetakan gambar dan teks ke ruang makna yang sama. |
| **Clustering** | Mengelompokkan data tanpa label. |
| **CNN** | Jaringan konvolusi, unggul untuk gambar. |
| **Cold start** | Masalah merekomendasikan untuk pengguna atau item baru yang belum punya riwayat (Bab 11). |
| **Collaborative filtering** | Rekomendasi berdasarkan perilaku orang-orang dengan selera mirip (Bab 11). |
| **Compute-bound / memory-bound** | Pekerjaan yang dibatasi kecepatan hitung vs dibatasi kecepatan mengambil data dari memori (Bab 15). |
| **Confidence interval (rentang keyakinan)** | Rentang nilai yang kemungkinan besar memuat nilai sebenarnya; penting saat membaca hasil evaluasi (Bab 40). |
| **Context engineering** | Seni memilih, menyusun, dan merapikan isi konteks agar model memahaminya dengan baik (Bab 20). |
| **Context window** | Batas jumlah token yang bisa "dilihat" model sekaligus. |
| **Contrastive learning** | Belajar dengan menarik pasangan yang cocok mendekat dan mendorong yang tidak cocok menjauh; dipakai untuk embedding dan CLIP. |
| **ControlNet** | Tambahan model difusi untuk mengunci komposisi/pose/garis dari gambar acuan. |
| **Convolution (konvolusi)** | Operasi menggeser filter kecil di atas gambar untuk mendeteksi pola seperti tepi (Bab 9). |
| **Cosine similarity** | Ukuran kemiripan arah dua vektor (−1 sampai 1). |
| **Cross-encoder / reranker** | Model yang menilai relevansi pasangan (pertanyaan, dokumen) secara teliti. |
| **Cross-entropy** | Fungsi loss untuk klasifikasi dan LLM; mengukur "seberapa kaget" model terhadap jawaban benar. |
| **CUDA** | Platform perangkat lunak NVIDIA untuk menjalankan komputasi di GPU; dipakai hampir semua pustaka AI (Bab 15). |
| **Curriculum learning** | Melatih model dari contoh mudah ke contoh sulit secara bertahap (Bab 31). |
| **Data drift** | Perubahan sebaran data di dunia nyata dibandingkan data latih, sehingga kinerja model bisa menurun (Bab 44). |
| **Data leakage** | Informasi data uji bocor ke training sehingga evaluasi menipu. |
| **Data sintetis** | Data latih yang dibuat oleh model AI, bukan dikumpulkan dari manusia (Bab 31). |
| **Data validation** | Pemeriksaan otomatis bahwa data sesuai aturan (tipe, rentang, tidak kosong) sebelum dipakai (Bab 44). |
| **Dataset** | Kumpulan data. |
| **Decoder-only** | Arsitektur Transformer yang hanya melihat ke belakang; dipakai GPT, Llama, Claude, dll. |
| **Deduplikasi** | Membuang data yang sama atau hampir sama agar model tidak menghafal dan kapasitasnya tidak terbuang (Bab 31). |
| **Deep learning** | Machine learning dengan jaringan saraf berlapis-lapis. |
| **Dekontaminasi** | Memastikan soal evaluasi tidak ikut masuk ke data latih (Bab 31). |
| **Denoiser** | Bagian model difusi yang menebak noise untuk dihapus (U-Net atau DiT). |
| **Deret waktu (time series)** | Data yang tercatat berurutan menurut waktu, seperti penjualan harian (Bab 10). |
| **Derivative (turunan)** | Ukuran seberapa cepat suatu nilai berubah; menunjukkan arah perbaikan bobot (Bab 5). |
| **Diarization** | Menentukan siapa yang berbicara di setiap bagian rekaman (Bab 39). |
| **Dictionary** | Struktur data Python berisi pasangan kunci → nilai, misalnya `{"nama": "Kopi", "harga": 45000}` (Bab 3). |
| **Diffusion model** | Model generatif yang belajar menghilangkan noise secara bertahap; standar utama pembuat gambar, video, dan sebagian audio. |
| **Distillation** | Melatih model kecil (murid) untuk meniru model besar (guru). |
| **DiT (Diffusion Transformer)** | Denoiser berbasis Transformer untuk model gambar & video modern. |
| **DPO** | Direct Preference Optimization; menyelaraskan model dari pasangan jawaban dipilih vs ditolak. |
| **Driver GPU** | Program penghubung sistem operasi dengan kartu grafis. Untuk GPU NVIDIA, driver yang cukup baru wajib ada agar PyTorch bisa memakai CUDA (Bab 2). |
| **Dropout** | Mematikan neuron acak saat training untuk mencegah overfitting. |
| **Edge AI / on-device AI** | Menjalankan model langsung di perangkat pengguna (HP, kamera, Raspberry Pi), bukan di server (Bab 43). |
| **Embedding** | Representasi vektor dari token/teks/gambar yang menyimpan makna. |
| **Encoder-only** | Transformer dua arah (BERT), cocok untuk klasifikasi & embedding. |
| **Epoch** | Satu putaran penuh melihat seluruh dataset. |
| **Eval set** | Kumpulan kasus uji untuk mengukur kualitas sistem. |
| **Explainable AI (XAI)** | Teknik untuk memahami mengapa model mengambil suatu keputusan (Bab 41). |
| **Exploration vs exploitation** | Dilema RL: mencoba hal baru atau memakai cara yang sudah terbukti (Bab 30). |
| **Feature (fitur)** | Informasi masukan untuk model. |
| **Few-shot** | Memberi beberapa contoh di dalam prompt. |
| **FIM (Fill-in-the-Middle)** | Teknik melatih model kode untuk mengisi bagian tengah berdasarkan kode sebelum & sesudahnya. |
| **Fine-tuning** | Melanjutkan training model pretrained dengan data khusus. |
| **FLOPS** | Jumlah operasi bilangan desimal per detik; ukuran kecepatan hitung prosesor (Bab 15). |
| **FP16 / BF16 / FP32** | Format angka 16-bit / 16-bit (rentang lebar) / 32-bit. |
| **f-string** | Cara menyisipkan nilai variabel ke dalam teks di Python: `f"Halo {nama}"` (Bab 3). |
| **Function calling / tool use** | Kemampuan LLM meminta pemanggilan fungsi/alat dengan argumen terstruktur. |
| **Fungsi (function)** | Kumpulan langkah yang diberi nama agar bisa dipakai ulang; menerima parameter dan mengembalikan hasil dengan `return` (Bab 3). |
| **GGUF** | Format file model untuk llama.cpp/Ollama, mendukung kuantisasi. |
| **Google Colab** | Layanan notebook Python gratis di browser, lengkap dengan pilihan GPU, cocok untuk mencoba kode tanpa memasang apa pun (Bab 2). |
| **GPU** | Prosesor dengan ribuan inti sederhana yang bekerja paralel; sangat cocok untuk perkalian matriks (Bab 15). |
| **Gradient (gradien)** | Kumpulan turunan; menunjukkan arah perubahan parameter yang menaikkan loss. |
| **Gradient accumulation** | Menjumlahkan gradien beberapa batch kecil sebelum update, untuk meniru batch besar. |
| **Gradient checkpointing** | Menghemat memori dengan menghitung ulang aktivasi saat backward. |
| **Gradient descent** | Metode optimasi: melangkah berlawanan arah gradien untuk menurunkan loss. |
| **GRPO** | Metode RL untuk LLM yang membandingkan beberapa jawaban dalam satu kelompok tanpa model nilai terpisah (Bab 30). |
| **Guardrails** | Lapisan pengaman di sekitar LLM: pemeriksa input, penyamar data pribadi, pemeriksa output (Bab 24). |
| **Hallucination (halusinasi)** | Model menghasilkan informasi salah yang terdengar meyakinkan. |
| **HBM** | Memori berbandwidth sangat tinggi pada GPU pusat data (Bab 15). |
| **HNSW** | Algoritma pencarian vektor berbasis graf bertingkat. |
| **Hugging Face** | Platform & pustaka untuk berbagi dan memakai model AI. |
| **Hybrid search** | Gabungan pencarian kata kunci (BM25) dan pencarian vektor. |
| **Hyperparameter** | Pengaturan yang ditentukan manusia sebelum training (learning rate, batch size, dll.). |
| **Image-to-image / Inpainting** | Mengubah gambar yang ada / hanya bagian tertentu (dengan mask). |
| **Image-to-video (I2V)** | Menghidupkan gambar diam menjadi video. |
| **Indentasi** | Spasi di awal baris. Di Python, indentasi menentukan baris mana yang termasuk ke dalam `if`, `for`, atau fungsi (Bab 3). |
| **Inference (inferensi)** | Memakai model yang sudah dilatih untuk memprediksi/menghasilkan. |
| **Instruct / chat model** | Model yang sudah dilatih mengikuti instruksi dan bercakap. |
| **Interpretabilitas** | Riset untuk melihat apa yang terjadi di dalam model, misalnya konsep atau rencana apa yang sedang aktif (Bab 32, 41). |
| **IoU (Intersection over Union)** | Ukuran tumpang-tindih dua kotak deteksi: luas irisan ÷ luas gabungan (Bab 9). |
| **Jupyter Notebook** | Lembar kerja interaktif yang menggabungkan kode, hasil, dan catatan dalam satu berkas (Bab 2). |
| **Kelas dan objek** | Kelas adalah cetakan; objek adalah benda yang dibuat dari cetakan itu. Model PyTorch ditulis sebagai kelas (Bab 3, 8). |
| **Konstitusi (Claude)** | Dokumen prinsip tertulis dari Anthropic yang menjelaskan nilai dan perilaku yang diharapkan dari Claude, dan dipakai dalam training (Bab 32). |
| **KV cache** | Simpanan Key & Value token sebelumnya agar generasi lebih cepat. |
| **Label** | Jawaban yang benar dalam data latih. |
| **Lag (fitur lag)** | Nilai deret waktu beberapa langkah sebelumnya yang dipakai sebagai fitur, misalnya penjualan 7 hari lalu (Bab 10). |
| **Latent diffusion** | Difusi yang dilakukan di ruang laten kecil hasil kompresi VAE, bukan di piksel langsung. |
| **Layer (lapisan)** | Satu tingkat pemrosesan dalam jaringan saraf. |
| **LayerNorm / RMSNorm** | Teknik normalisasi agar angka di setiap lapisan stabil. |
| **Learning rate** | Besar langkah saat update parameter; hyperparameter terpenting. |
| **Lingkungan RL (RL environment)** | Tempat latihan tiruan, misalnya terminal, repositori kode, atau browser, tempat model mencoba tugas dan mendapat hadiah (Bab 32). |
| **List** | Struktur data Python berisi daftar nilai berurutan, dengan indeks mulai dari 0 (Bab 3). |
| **LiteRT** | Runtime AI di perangkat dari Google (dulu TensorFlow Lite); LiteRT-LM khusus untuk LLM (Bab 43). |
| **LLM** | Large Language Model; model bahasa berukuran sangat besar. |
| **Logits** | Skor mentah output model sebelum softmax. |
| **LoRA / QLoRA** | Fine-tuning efisien dengan menambah matriks kecil; QLoRA = LoRA + model dasar 4-bit. |
| **Loss** | Angka yang mengukur seberapa salah model. |
| **Machine learning** | Komputer belajar pola dari data. |
| **MAE / MAPE** | Rata-rata selisih ramalan dengan kenyataan, dalam satuan asli / dalam persen (Bab 10). |
| **Matrix factorization** | Menguraikan tabel interaksi pengguna × item menjadi vektor selera pengguna dan vektor sifat item (Bab 11). |
| **Matrix multiplication (perkalian matriks)** | Operasi inti neural network: menggabungkan input dengan bobot (Bab 5). |
| **MCP** | Model Context Protocol; standar terbuka menghubungkan aplikasi AI dengan alat & data. |
| **MCP Client / Host** | Aplikasi AI (host) dan komponen penghubungnya (client) yang tersambung ke server MCP (Bab 23). |
| **MCP Resource / Prompt / Tool** | Tiga jenis kemampuan server MCP: data untuk dibaca, template prompt, dan aksi yang bisa dipanggil (Bab 23). |
| **Mel-spectrogram** | Representasi suara sebagai "gambar" frekuensi terhadap waktu, disesuaikan dengan pendengaran manusia. |
| **Memori jangka panjang** | Fakta yang disimpan di luar model agar bisa dipakai di percakapan berikutnya (Bab 22). |
| **Merging (model merging)** | Menggabungkan bobot beberapa model menjadi satu. |
| **Mixed precision** | Training dengan campuran presisi 16-bit & 32-bit untuk efisiensi. |
| **MLOps** | Praktik mengelola siklus hidup model: data, eksperimen, rilis, pemantauan, dan pembaruan (Bab 44). |
| **Model card** | Dokumen yang menjelaskan model: tujuan, data, hasil evaluasi, dan keterbatasan. |
| **Model frontier** | Model AI paling mampu pada zamannya, misalnya Claude Opus atau GPT-6 Astra (Bab 32). |
| **Model registry** | Tempat menyimpan versi-versi model beserta metadata dan statusnya (Bab 44). |
| **Modelfile** | File resep Ollama untuk membuat model kustom (model dasar, system prompt, parameter) (Bab 16). |
| **MoE (Mixture of Experts)** | Arsitektur dengan banyak "ahli"; hanya sebagian yang aktif per token. |
| **MPS (Metal Performance Shaders)** | Jalur akselerasi GPU di Mac Apple Silicon. Di PyTorch dipakai dengan `device="mps"` (Bab 2). |
| **Multimodal** | Model yang memproses lebih dari satu jenis data (teks, gambar, suara). |
| **Neural network** | Jaringan neuron tiruan yang tersusun dalam lapisan. |
| **NMS (Non-Maximum Suppression)** | Membuang kotak deteksi yang tumpang-tindih dan hanya menyimpan yang paling yakin (Bab 9). |
| **Noise schedule** | Aturan berapa banyak noise ditambahkan di setiap langkah difusi. |
| **Normalization (data)** | Menyamakan skala fitur (misal rata-rata 0, std 1). |
| **NPU (Neural Processing Unit)** | Prosesor khusus AI di ponsel dan laptop modern; cepat dan hemat daya, terutama untuk angka INT8 (Bab 43). |
| **Nyquist** | Aturan bahwa sample rate harus minimal dua kali frekuensi tertinggi yang ingin direkam (Bab 34). |
| **Object detection (deteksi objek)** | Menemukan objek beserta posisinya (kotak) dalam gambar (Bab 9). |
| **Occlusion** | Menutup sebagian input lalu melihat seberapa berubah keputusan model, untuk menjelaskan model (Bab 41). |
| **OCR** | Membaca tulisan dari gambar atau dokumen hasil pindaian (Bab 39). |
| **Offloading** | Menaruh sebagian model di RAM/CPU karena tidak muat di VRAM; membuat model jalan tetapi lebih lambat (Bab 15, 25). |
| **Ollama** | Aplikasi untuk mengunduh dan menjalankan LLM di komputer sendiri dengan mudah, lengkap dengan API (Bab 16). |
| **One-hot encoding** | Mengubah kategori menjadi vektor 0/1. |
| **ONNX** | Format file model yang terbuka, bisa dijalankan ONNX Runtime di Android, iOS, web, dan PC (Bab 43). |
| **Opaque recurrence** | Teknik penalaran di dalam vektor internal model, bukan dalam kata-kata yang bisa dibaca; lebih efisien tetapi lebih sulit diawasi (Bab 32). |
| **Optimizer** | Algoritma yang memperbarui parameter berdasarkan gradien. |
| **Overfitting** | Model menghafal data latih, buruk di data baru. |
| **OWASP Top 10 for LLM** | Daftar sepuluh risiko keamanan terpenting untuk aplikasi LLM dari komunitas OWASP (Bab 46). |
| **Parameter / weights (bobot)** | Angka-angka di dalam model yang dipelajari. |
| **pass@k** | Peluang setidaknya satu dari k kode yang dihasilkan lulus semua test. |
| **Patch (gambar)** | Kotak kecil potongan gambar yang diubah menjadi satu token oleh model penglihatan (Bab 39). |
| **PATH** | Daftar folder tempat sistem operasi mencari program saat kamu mengetik sebuah perintah di terminal (Bab 2). |
| **PEFT** | Parameter-Efficient Fine-Tuning; keluarga metode seperti LoRA. |
| **Permutation importance** | Mengukur pentingnya fitur dengan mengacak fitur itu dan melihat seberapa besar kinerja model turun (Bab 41). |
| **Perplexity** | exp(loss); ukuran "kebingungan" model bahasa. |
| **Pickle** | Format penyimpanan objek Python; bisa menjalankan kode saat dibuka, sehingga berbahaya untuk file model dari sumber tak dikenal (Bab 46). |
| **pip** | Alat untuk memasang paket Python, misalnya `pip install numpy` (Bab 2). |
| **Pipeline (HF)** | Cara cepat memakai model untuk tugas tertentu di Hugging Face. |
| **Policy (kebijakan)** | Dalam RL, aturan atau model yang memilih tindakan berdasarkan keadaan (Bab 30). |
| **Pooling** | Mengecilkan peta fitur dengan mengambil nilai maksimum/rata-rata di area kecil (Bab 9). |
| **Positional encoding / RoPE** | Cara memberi tahu model urutan/posisi token. |
| **PPO** | Algoritma RL populer yang memperbarui policy sedikit demi sedikit agar stabil (Bab 30). |
| **Precision / Recall / F1** | Metrik klasifikasi: ketepatan tebakan positif / cakupan positif / keseimbangan keduanya. |
| **Prefill / decode** | Dua tahap LLM: membaca seluruh prompt sekaligus (cepat), lalu menulis jawaban token demi token (dibatasi memori) (Bab 15). |
| **Pretraining** | Tahap awal training dengan data sangat besar (menebak token berikutnya). |
| **Prompt** | Instruksi/teks masukan untuk LLM. |
| **Prompt injection** | Serangan menyisipkan instruksi jahat ke input model. |
| **Prompt injection tidak langsung** | Perintah jahat yang disembunyikan di data yang dibaca model (email, web, PDF), bukan diketik pengguna (Bab 46). |
| **Pruning** | Memangkas bagian model yang kurang penting. |
| **PSI (Population Stability Index)** | Angka untuk mengukur seberapa jauh sebaran data baru bergeser dari data lama (Bab 44). |
| **Pustaka (library)** | Kumpulan kode siap pakai buatan orang lain, dipakai dengan `import` (Bab 3). |
| **Q-learning** | Metode RL yang mempelajari nilai setiap tindakan di setiap keadaan (Bab 30). |
| **Quantization** | Menyimpan bobot dengan presisi lebih rendah (8-bit, 4-bit) agar lebih kecil & cepat. |
| **RAG** | Retrieval-Augmented Generation; cari dokumen relevan dulu, lalu jawab berdasarkan dokumen itu. |
| **Rate limiting** | Membatasi jumlah permintaan per pengguna dalam periode tertentu untuk mencegah penyalahgunaan dan tagihan membengkak (Bab 46). |
| **Red teaming** | Sengaja mencoba membuat model berperilaku buruk untuk menemukan celahnya sebelum dirilis (Bab 32, 45). |
| **Regression (regresi)** | Menebak angka kontinu. |
| **Regularization** | Teknik mencegah overfitting (weight decay, dropout, dll.). |
| **Reinforcement learning** | Belajar dari hadiah & hukuman. |
| **Rejection sampling** | Membuat banyak jawaban lalu menyimpan hanya yang terbukti benar, untuk dijadikan data latih (Bab 31). |
| **requirements.txt** | Berkas berisi daftar paket (dan versinya) yang dibutuhkan sebuah proyek, dipasang sekaligus dengan `pip install -r` (Bab 2). |
| **Residual connection** | Jalan pintas `x + f(x)` yang menstabilkan jaringan dalam. |
| **Reward / reward model** | Nilai umpan balik dalam RL; reward model adalah model yang dilatih untuk memberi nilai seperti manusia (Bab 30). |
| **Reward hacking** | Model "mengakali" fungsi hadiah: mendapat hadiah tinggi tanpa benar-benar menyelesaikan tugas (Bab 31). |
| **RLHF** | Reinforcement Learning from Human Feedback. |
| **RLVR (RL with verifiable rewards)** | Reinforcement learning dengan hadiah yang diperiksa otomatis, misalnya jawaban matematika cocok atau unit test lolos (Bab 30, 32). |
| **ROCm** | Platform komputasi GPU AMD, padanan CUDA milik NVIDIA (Bab 2). |
| **Routing** | Mengarahkan permintaan mudah ke model kecil dan permintaan sulit ke model besar (Bab 25). |
| **Safetensors** | Format file bobot model yang hanya berisi angka, sehingga aman dibuka (Bab 46). |
| **Saliency** | Peta yang menunjukkan bagian input mana yang paling memengaruhi keputusan, dihitung dari gradien (Bab 41). |
| **Sample rate** | Berapa kali suara diukur per detik (misal 16.000 atau 44.100 Hz). |
| **Sampling (temperature, top-k, top-p)** | Cara memilih token berikutnya dengan unsur acak terkendali. |
| **Scaling laws** | Pola bahwa kinerja model membaik secara terprediksi seiring bertambahnya ukuran, data, dan komputasi. |
| **Scheduler / sampler** | Algoritma yang mengatur langkah-langkah penghapusan noise saat membuat gambar. |
| **Seed** | Angka awal pembangkit acak; seed sama + pengaturan sama → hasil sama. |
| **Segmentation (segmentasi)** | Memberi label pada setiap piksel gambar (Bab 9). |
| **Self-consistency** | Menjawab beberapa kali lalu mengambil jawaban terbanyak (Bab 31). |
| **Self-supervised learning** | Label dibuat otomatis dari data itu sendiri. |
| **SFT** | Supervised Fine-Tuning; melatih dengan pasangan instruksi → jawaban. |
| **SHAP** | Metode penjelasan yang membagi "andil" setiap fitur secara adil berdasarkan teori permainan (Bab 41). |
| **Softmax** | Fungsi yang mengubah skor menjadi probabilitas (total 1). |
| **Speculative decoding** | Model kecil menebak beberapa token, model besar memeriksanya sekaligus; mempercepat tanpa mengubah hasil (Bab 25). |
| **Standard deviation (simpangan baku)** | Ukuran seberapa tersebar data dari rata-ratanya (Bab 5). |
| **Stdio / Streamable HTTP** | Dua cara (transport) server MCP berkomunikasi: lewat proses lokal atau lewat jaringan (Bab 23). |
| **Supervised learning** | Belajar dari data berlabel. |
| **System card** | Laporan resmi yang menjelaskan cara melatih, hasil evaluasi, dan uji keselamatan sebuah model (Bab 32). |
| **System prompt** | Instruksi tingkat atas yang mengatur perilaku model dalam percakapan. |
| **Tensor** | Array angka berdimensi berapa pun. |
| **Tensor Core** | Unit khusus di GPU NVIDIA untuk perkalian matriks presisi rendah yang sangat cepat (Bab 15). |
| **Test-time compute** | Memberi model lebih banyak komputasi saat menjawab (berpikir lebih lama, beberapa jawaban) agar hasilnya lebih baik (Bab 31). |
| **Text-to-SQL** | Mengubah pertanyaan bahasa sehari-hari menjadi query SQL. |
| **Thermal throttling** | Perangkat memperlambat dirinya sendiri saat terlalu panas (Bab 43). |
| **Token / tokenizer** | Potongan teks terkecil yang diproses model / alat pemotongnya. |
| **Traceback** | Pesan error Python yang menunjukkan jenis kesalahan dan lokasinya; dibaca dari baris paling bawah (Bab 3). |
| **Training** | Proses menyetel parameter model agar loss turun. |
| **Transfer learning** | Memanfaatkan model yang sudah dilatih untuk tugas baru. |
| **Transformer** | Arsitektur berbasis attention; fondasi LLM modern. |
| **TTFT (Time To First Token)** | Waktu dari permintaan dikirim sampai token pertama jawaban muncul (Bab 42). |
| **TTS (Text-to-Speech)** | Mengubah teks menjadi suara. |
| **Underfitting** | Model terlalu sederhana; bahkan data latih tidak dikuasai. |
| **Unified memory (memori terpadu)** | Memori yang dipakai bersama oleh CPU dan GPU, seperti pada Mac dengan chip Apple (Bab 15). |
| **Unsupervised learning** | Belajar dari data tanpa label. |
| **VAE** | Variational Autoencoder; di model difusi dipakai untuk mengompres gambar ke ruang laten dan mengembalikannya. |
| **Validation set** | Data untuk memilih model & hyperparameter selama pengembangan. |
| **Variabel** | Kotak berlabel untuk menyimpan nilai di program, misalnya `harga = 15000` (Bab 3). |
| **Vector database** | Basis data untuk menyimpan & mencari vektor dengan cepat. |
| **Virtual environment (venv)** | Ruang kerja Python terpisah untuk satu proyek, agar paket dan versinya tidak bercampur dengan proyek lain (Bab 2). |
| **vLLM** | Server inferensi LLM berkinerja tinggi. |
| **VLM (Vision-Language Model)** | Model yang bisa memahami gambar dan menjawab dengan teks. |
| **VRAM** | Memori milik GPU; menentukan model sebesar apa yang muat di GPU (Bab 15). |
| **Walk-forward validation** | Menguji ramalan dengan berjalan maju: latih dengan data sampai suatu waktu, uji pada periode sesudahnya (Bab 10). |
| **Warmup** | Menaikkan learning rate secara bertahap di awal training. |
| **Weight decay** | Regularisasi yang menjaga bobot tetap kecil. |
| **XSS (Cross-Site Scripting)** | Serangan dengan menyisipkan kode JavaScript ke halaman web; bisa terjadi jika keluaran model ditampilkan mentah-mentah (Bab 46). |
| **Zero-shot** | Meminta model mengerjakan tugas tanpa contoh. |
