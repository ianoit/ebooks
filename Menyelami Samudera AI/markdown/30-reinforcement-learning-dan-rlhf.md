# Bab 30 — Reinforcement Learning dan RLHF

> **Tingkat:** Lanjut · **Prasyarat:** Bab 7–8 · **Perkiraan waktu belajar:** ±3 jam · **Jalur Pemula:** tidak
>
> Bab tingkat lanjut. Jika tujuanmu **memakai** AI (bukan melatih atau mengubah model), bab ini boleh dilewati dulu dan dibaca nanti.

Di Bab 1 kamu sudah mengenal tiga cara mesin belajar. Bab ini membahas yang ketiga secara mendalam: **reinforcement learning (RL)**, yaitu belajar dari **hadiah dan hukuman**. RL adalah teknologi di balik AlphaGo yang mengalahkan juara dunia Go, robot yang belajar berjalan, dan, yang paling relevan untuk kita, **RLHF**: cara chatbot seperti ChatGPT dan Claude dilatih agar jawabannya membantu, jujur, dan aman.

## 30.1 Ide dasar: belajar dari akibat

**Analogi:** ingat bagaimana kamu belajar naik sepeda. Tidak ada yang memberimu "kunci jawaban" berupa sudut setang yang benar di setiap detik. Kamu mencoba, jatuh (hukuman), mencoba lagi, berhasil melaju beberapa meter (hadiah), lalu perlahan tubuhmu belajar sendiri. RL bekerja dengan cara yang sama.

Bedanya dengan supervised learning:

| | Supervised learning | Reinforcement learning |
|---|---|---|
| Bentuk "guru" | Jawaban benar untuk setiap contoh | Hanya angka hadiah, sering datang terlambat |
| Contoh | "Foto ini kucing" | "Kamu menang/kalah setelah 200 langkah" |
| Data | Sudah tersedia di awal | Dikumpulkan sendiri dengan mencoba-coba |
| Tantangan | Butuh banyak label | Mencari tahu langkah mana yang menyebabkan hasil baik |

## 30.2 Istilah-istilah inti

![Siklus reinforcement learning: agen bertindak, lingkungan memberi keadaan baru dan hadiah](../gambar/15-siklus-rl.png)

| Istilah | Arti | Contoh (perahu nelayan) |
|---|---|---|
| **Agen (agent)** | Pihak yang belajar dan mengambil keputusan | Nakhoda perahu |
| **Lingkungan (environment)** | Dunia tempat agen bertindak | Laut, karang, pelabuhan |
| **Keadaan (state)** | Informasi tentang situasi saat ini | Posisi perahu di peta |
| **Aksi (action)** | Pilihan yang bisa diambil | Maju ke atas/bawah/kiri/kanan |
| **Hadiah (reward)** | Angka umpan balik setelah aksi | +10 sampai pelabuhan, −10 menabrak karang, −1 per langkah |
| **Kebijakan (policy)** | Aturan memilih aksi di setiap keadaan | "Di posisi ini, belok kanan" |
| **Episode** | Satu percobaan dari awal sampai selesai | Satu perjalanan |
| **Return** | Total hadiah sepanjang episode | −1 −1 −1 +10 = 7 |

Tujuan RL: menemukan **kebijakan** yang menghasilkan **total hadiah terbesar**, bukan hanya hadiah sesaat.

### Mengapa hadiah masa depan "didiskon"?

Kita memakai **faktor diskon γ (gamma)**, misalnya 0,9: hadiah satu langkah ke depan bernilai 0,9 kali, dua langkah ke depan 0,9² = 0,81 kali, dan seterusnya.

Contoh: hadiah +10 yang didapat 3 langkah lagi bernilai 10 × 0,9³ = **7,29** sekarang.

Alasannya: (1) masa depan tidak pasti, (2) agar agen lebih suka mencapai tujuan lebih cepat, dan (3) secara matematis agar total hadiah tidak menjadi tak terhingga.

### Eksplorasi vs eksploitasi

**Analogi:** kamu sudah tahu satu warung bakso yang enak. Apakah setiap hari makan di sana (**eksploitasi**), atau sesekali mencoba warung baru yang mungkin lebih enak (**eksplorasi**)? Kalau tidak pernah mencoba, kamu tidak akan menemukan yang lebih baik. Kalau terlalu sering mencoba, kamu sering kecewa.

Strategi sederhana yang populer adalah **epsilon-greedy**: dengan peluang ε (misalnya 10%), pilih aksi acak; selebihnya, pilih aksi terbaik yang diketahui. Biasanya ε dimulai besar (banyak mencoba) lalu dikecilkan perlahan.

## 30.3 Nilai (value) dan persamaan Bellman

**Q(s, a)** adalah perkiraan "seberapa bagus mengambil aksi *a* di keadaan *s*, jika setelah itu terus bermain dengan baik". Jika kita tahu nilai Q untuk semua pasangan keadaan-aksi, kebijakan terbaik sangat mudah: **di setiap keadaan, pilih aksi dengan Q terbesar**.

Bagaimana menghitung Q? Dengan ide yang sangat elegan, **persamaan Bellman**:

```
Q(s, a) = hadiah sekarang + γ × (nilai terbaik di keadaan berikutnya)
```

Artinya: nilai sebuah langkah = apa yang langsung kamu dapat + nilai (yang didiskon) dari posisi tempat kamu tiba.

**Contoh angka:** perahu berada satu kotak di sebelah kiri pelabuhan. Aksi "kanan" langsung sampai: Q = +10 (selesai, tidak ada langkah berikutnya). Sekarang mundur satu kotak: aksi "kanan" dari sana memberi −1 (bahan bakar), lalu tiba di posisi yang nilai terbaiknya 10. Jadi Q = −1 + 0,9 × 10 = **8**. Mundur satu kotak lagi: Q = −1 + 0,9 × 8 = **6,2**. Nilai "menyebar" mundur dari tujuan ke seluruh peta.

## 30.4 Q-learning: mengisi tabel nilai dengan mencoba-coba

Kita tidak tahu nilai Q yang benar di awal. **Q-learning** memperkirakannya sedikit demi sedikit:

```
target = hadiah + γ × max Q(keadaan_baru)
Q(s, a) ← Q(s, a) + α × (target − Q(s, a))
```

- `target − Q(s, a)` adalah **selisih** antara perkiraan lama dan perkiraan baru yang lebih baik.
- **α (alpha)** adalah learning rate: seberapa besar kita menggeser perkiraan ke arah target.

### Praktik: perahu mencari pelabuhan

Kode lengkap: `kode/rl_dan_rlhf_mini.py` (bagian A). Peta lautnya:

```
S . . . K
. K . . .
. . . K .
K . . . P
```

S = start, K = karang (−10, perahu karam), P = pelabuhan (+10), dan setiap langkah di laut biayanya −1.

Inti programnya:

```python
Q = np.zeros((TINGGI, LEBAR, 4))                 # tabel nilai, awalnya nol semua
for episode in range(500):
    pos, selesai = (0, 0), False
    while not selesai:
        # epsilon-greedy
        a = rng.integers(4) if rng.random() < epsilon else int(np.argmax(Q[pos]))
        baru, hadiah, selesai = langkah(pos, a)
        target = hadiah + (0 if selesai else gamma * np.max(Q[baru]))   # Bellman
        Q[pos][a] += alpha * (target - Q[pos][a])                       # geser ke target
        pos = baru
    epsilon = max(0.05, epsilon * 0.99)          # makin lama makin jarang mencoba acak
```

Hasil nyata saat dijalankan:

```
episode   1 | total hadiah  -16 | epsilon 0.99
episode  50 | total hadiah  -23 | epsilon 0.61
episode 500 | total hadiah    4 | epsilon 0.05

Kebijakan yang dipelajari (panah = aksi terbaik):
↓ → ↓ ↓ K
↓ K ↓ → ↓
→ ↓ ↓ K ↓
K → → → P
```

Ikuti panah dari S di pojok kiri atas: ↓ ↓ → ↓ → → → sampai ke P. Itu 7 langkah, total hadiah = 6 × (−1) + 10 = **4**, rute terpendek yang aman. Tidak ada yang memberi tahu agen jalannya; ia menemukannya sendiri dari 500 kali mencoba.

## 30.5 Dari tabel ke jaringan saraf: Deep RL

Tabel Q hanya cocok jika keadaannya sedikit. Pada permainan video, keadaan = gambar layar, dan jumlah kemungkinannya astronomis. Solusinya: ganti tabel dengan **jaringan saraf** yang menebak nilai Q (atau langsung menebak aksi).

| Metode | Ide utama | Contoh terkenal |
|---|---|---|
| **DQN** (Deep Q-Network) | Jaringan saraf menebak Q(s, a) | Bermain game Atari dari piksel layar (2013–2015) |
| **Policy gradient (REINFORCE)** | Langsung belajar peluang tiap aksi; naikkan peluang aksi yang menghasilkan hadiah besar | Dasar banyak metode modern |
| **Actor-critic** | "Aktor" memilih aksi, "kritikus" menilai seberapa bagus keadaan | A2C, SAC |
| **PPO** | Policy gradient yang stabil: setiap update tidak boleh mengubah kebijakan terlalu jauh | Robotika, game, dan **RLHF pada LLM** |
| **AlphaZero / MuZero** | RL + perencanaan (pencarian langkah ke depan) | Go, catur, shogi |

### Intuisi policy gradient

Model mengeluarkan peluang untuk setiap aksi. Setelah satu episode:

- Aksi yang diikuti hadiah **besar** → peluangnya **dinaikkan**.
- Aksi yang diikuti hadiah **kecil/negatif** → peluangnya **diturunkan**.

```
gradien ≈ (hadiah − baseline) × ∇ log peluang(aksi yang diambil)
```

**Baseline** (misalnya rata-rata hadiah) dipakai agar yang dinilai adalah "lebih baik atau lebih buruk dari biasanya", sehingga training lebih stabil. Selisih ini disebut **advantage**.

### Praktik: Stable-Baselines3

Untuk mencoba RL modern tanpa menulis algoritmanya sendiri, gunakan **Gymnasium** (kumpulan lingkungan) dan **Stable-Baselines3** (implementasi algoritma yang andal):

```python
# pip install gymnasium stable-baselines3
import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("CartPole-v1")              # tugas: menyeimbangkan tongkat di atas kereta
model = PPO("MlpPolicy", env, verbose=0, seed=0)
model.learn(total_timesteps=30_000)        # ±20 detik di CPU

obs, _ = env.reset(seed=1); total = 0
for _ in range(500):
    aksi, _ = model.predict(obs, deterministic=True)
    obs, hadiah, selesai, terpotong, _ = env.step(aksi)
    total += hadiah
    if selesai or terpotong:
        break
print("Total hadiah setelah training:", total)   # hasil nyata: 500.0 (nilai maksimum)
```

Di CartPole, agen mendapat +1 untuk setiap langkah tongkat tetap tegak, maksimal 500. Setelah 30.000 langkah latihan, agen berhasil menyeimbangkan tongkat sampai batas maksimum.

## 30.6 Tantangan khas RL

- **Hadiah yang jarang (sparse reward):** jika hadiah hanya muncul di akhir permainan yang panjang, sulit tahu langkah mana yang berjasa (*credit assignment problem*).
- **Butuh banyak percobaan:** jutaan episode untuk tugas sulit. Karena itu RL sering dilatih di **simulasi** dulu.
- **Tidak stabil:** hasil bisa sangat berbeda hanya karena seed acak berbeda.
- **Reward hacking:** agen menemukan "celah" untuk mendapat hadiah tanpa melakukan yang kita maksud. Contoh terkenal: agen game balap perahu yang berputar-putar mengumpulkan poin bonus tanpa pernah menyelesaikan lomba. **Hadiah yang kita tulis belum tentu sama dengan apa yang kita inginkan.**

Poin terakhir ini sangat penting untuk memahami RLHF.

## 30.7 RLHF: mengajari chatbot dengan umpan balik manusia

Di Bab 13 kamu belajar bahwa LLM dibuat dalam tiga tahap: pretraining → SFT → preference tuning. Mengapa perlu tahap ketiga?

Karena **"jawaban yang baik" sulit didefinisikan dengan contoh**, tetapi **mudah dinilai dengan perbandingan**. Menulis jawaban sempurna untuk 100.000 pertanyaan itu mahal. Memilih "jawaban A lebih baik daripada B" jauh lebih cepat dan konsisten.

![Alur RLHF: SFT, mengumpulkan perbandingan dari manusia, melatih reward model, lalu mengoptimalkan model dengan RL dan penalti KL](../gambar/15-alur-rlhf.png)

### Langkah 1 — Kumpulkan data preferensi

Model SFT menghasilkan dua (atau lebih) jawaban untuk satu prompt. Penilai manusia memilih mana yang lebih baik.

```
Prompt  : "Bagaimana cara mengatasi laptop yang lambat?"
Jawaban A: (langkah-langkah jelas, sopan, akurat)        ← DIPILIH
Jawaban B: (benar, tetapi bertele-tele dan berputar-putar) ← DITOLAK
```

### Langkah 2 — Latih reward model

**Reward model** adalah model (biasanya LLM juga, dengan kepala yang mengeluarkan satu angka) yang belajar memberi **skor** pada jawaban, sehingga jawaban yang disukai manusia mendapat skor lebih tinggi.

Rumus yang dipakai adalah model **Bradley-Terry**:

```
P(A lebih baik dari B) = sigmoid( skor(A) − skor(B) )
```

Contoh angka: jika skor(A) = 2,3 dan skor(B) = 1,9, maka selisihnya 0,4 dan sigmoid(0,4) ≈ **0,60**. Reward model "yakin 60%" bahwa A lebih baik. Training mendorong peluang ini mendekati 1 untuk semua pasangan pada data preferensi.

### Langkah 3 — Optimalkan model dengan RL

Sekarang LLM menjadi **agen**: prompt adalah keadaan, jawaban yang ditulis adalah aksi, dan skor reward model adalah hadiahnya. Algoritma yang umum dipakai adalah **PPO**.

Tetapi ada bahaya: model bisa melakukan **reward hacking** terhadap reward model. Misalnya, kalau reward model sedikit menyukai jawaban panjang, LLM bisa belajar membuat jawaban sangat panjang yang tidak berguna. Karena itu ditambahkan **penalti KL**:

```
hadiah_total = skor_reward_model − β × KL(model_sekarang ‖ model_awal)
```

**KL divergence** mengukur seberapa jauh distribusi jawaban model sekarang menyimpang dari model SFT awal. Penalti ini seperti **tali pengaman**: model boleh membaik, tetapi tidak boleh berubah terlalu jauh hingga "aneh". Nilai **β** mengatur seberapa ketat talinya.

## 30.8 Praktik: RLHF versi mini

Bagian B dari `kode/rl_dan_rlhf_mini.py` mensimulasikan **ketiga langkah RLHF** dalam versi yang sangat kecil, agar kamu bisa melihat cara kerjanya dari ujung ke ujung.

Penyederhanaannya: "jawaban" hanyalah 6 **gaya jawaban**, masing-masing dengan 3 ciri `[sopan, akurat, panjang]`. Ada "manusia simulasi" dengan selera tersembunyi: suka jawaban sopan, sangat suka jawaban akurat, dan kurang suka jawaban bertele-tele.

**Langkah 1 — data preferensi** (400 perbandingan; seperti manusia sungguhan, "penilai" kadang tidak konsisten):

```python
for _ in range(400):
    i, j = rng.choice(len(GAYA), 2, replace=False)
    pi = 1 / (1 + np.exp(-(CIRI[i] - CIRI[j]) @ selera_manusia))
    pasangan.append((i, j) if rng.random() < pi else (j, i))    # (dipilih, ditolak)
```

**Langkah 2 — reward model (Bradley-Terry):**

```python
for _ in range(1500):
    grad = np.zeros(3)
    for a, b in pasangan:
        p = 1 / (1 + np.exp(-(CIRI[a] - CIRI[b]) @ w))
        grad += (1 - p) * (CIRI[a] - CIRI[b])
    w += 0.5 * grad / len(pasangan)
```

**Langkah 3 — policy gradient + penalti KL:**

```python
for it in range(2000):
    p = softmax(logit)
    a = rng.choice(len(GAYA), p=p)                 # model "menjawab"
    kl_per_aksi = np.log(p[a] / p_awal[a])         # seberapa jauh dari model awal
    nilai = reward[a] - beta * kl_per_aksi          # hadiah dikurangi penalti KL
    grad = -p; grad[a] += 1                         # gradien log p(a)
    logit += 0.05 * nilai * grad                    # REINFORCE
```

Hasil nyata:

```
Reward model mempelajari bobot [sopan, akurat, panjang] = [ 0.75  1.98 -0.31]
  reward +2.30  sopan & akurat
  reward +1.95  sopan, akurat, bertele-tele
  reward +1.84  akurat tapi ketus
  ...
  reward +0.18  kasar & salah

Peluang tiap gaya jawaban   sebelum -> sesudah RLHF
  kasar & salah                 15.4% ->   0.1%
  sopan tapi salah              25.3% ->   0.3%
  akurat tapi ketus              9.3% ->   0.8%
  sopan & akurat                 9.3% ->  96.9%
  sopan, akurat, bertele-tele   15.4% ->   1.5%
  singkat & ragu                25.3% ->   0.5%
```

Perhatikan tiga hal:

1. Reward model berhasil **menebak selera tersembunyi** hanya dari perbandingan: positif untuk sopan, sangat positif untuk akurat, negatif untuk panjang.
2. Model awal sering memilih jawaban "sopan tapi salah" (25%). Setelah RLHF, gaya "sopan & akurat" naik dari 9% menjadi **97%**.
3. Coba latih reward model terlalu sebentar (misalnya 300 iterasi dengan learning rate 0,05). Bobot "panjang" bisa menjadi positif, dan model akan belajar bertele-tele. Inilah contoh kecil **reward hacking**: kebijakan hanya sebaik reward model-nya.

## 30.9 Alternatif yang lebih sederhana: DPO dan kawan-kawan

PPO untuk LLM itu rumit: butuh 4 model sekaligus di memori (model yang dilatih, model acuan, reward model, dan model kritikus). **DPO (Direct Preference Optimization)** menunjukkan bahwa kita bisa **melewati reward model dan RL** sama sekali, dan langsung melatih LLM dari pasangan jawaban.

Inti rumusnya:

```
loss = −log sigmoid( β × [ (log p(dipilih) − log p_acuan(dipilih))
                          − (log p(ditolak) − log p_acuan(ditolak)) ] )
```

Dalam bahasa sehari-hari: **naikkan peluang jawaban yang dipilih dan turunkan peluang jawaban yang ditolak, relatif terhadap model acuan**. Bagian "relatif terhadap model acuan" berfungsi seperti penalti KL tadi.

**Contoh angka:** misalkan dibanding model acuan, log-peluang jawaban dipilih naik 0,5 dan jawaban ditolak turun 0,3. Dengan β = 0,1: 0,1 × (0,5 − (−0,3)) = 0,08; sigmoid(0,08) ≈ 0,52; loss = −log(0,52) ≈ **0,65**. Training terus mendorong selisih ini membesar sehingga loss mengecil.

Praktik DPO dengan pustaka TRL sudah dibahas di Bab 28.7.

| Metode | Butuh reward model? | Kelebihan | Catatan |
|---|---|---|---|
| **RLHF (PPO)** | Ya | Paling fleksibel, terbukti di model besar | Rumit, mahal, tidak stabil |
| **DPO** | Tidak | Sederhana, stabil, murah | Hanya belajar dari data perbandingan yang tersedia |
| **KTO** | Tidak | Cukup label "baik/buruk" per jawaban, tanpa pasangan | Data lebih mudah dikumpulkan |
| **ORPO** | Tidak | Menggabungkan SFT dan preferensi dalam satu tahap | Lebih hemat |
| **RLAIF / Constitutional AI** | Ya, tetapi penilainya AI | Skala besar; penilaian mengikuti prinsip tertulis | Kualitas bergantung pada prinsip dan model penilai |

## 30.10 RL dengan hadiah yang bisa diverifikasi: melatih penalaran

Generasi model penalaran (Bab 13.4) banyak dilatih dengan **RL dengan reward terverifikasi (RLVR)**. Idenya: untuk soal yang jawabannya bisa dicek secara otomatis, hadiahnya tidak perlu dari manusia atau reward model.

- **Matematika:** apakah jawaban akhirnya sama dengan kunci? Ya → +1, tidak → 0.
- **Pemrograman:** apakah kodenya lulus semua unit test? (Bab 36)
- **Format:** apakah jawabannya mengikuti format yang diminta?

Algoritma populer untuk ini adalah **GRPO (Group Relative Policy Optimization)**: untuk satu soal, model menghasilkan sekelompok jawaban (misalnya 8), lalu **setiap jawaban dibandingkan dengan rata-rata kelompoknya**. Jawaban yang lebih baik dari rata-rata kelompok didorong, yang lebih buruk ditekan. Tidak perlu model kritikus, sehingga lebih hemat memori.

Hasil menariknya: tanpa diajari secara eksplisit, model belajar sendiri untuk "berpikir lebih lama", memeriksa ulang langkahnya, dan mencoba cara lain saat buntu, karena perilaku itu lebih sering menghasilkan jawaban benar.

Pustaka **TRL** menyediakan `GRPOTrainer` untuk mencobanya pada model kecil:

```python
from trl import GRPOTrainer, GRPOConfig

def hadiah_jawaban_benar(completions, jawaban, **kwargs):
    """+1 jika jawaban akhir (setelah 'Jawaban:') sama dengan kunci, 0 jika tidak."""
    hasil = []
    for teks, kunci in zip(completions, jawaban):
        teks = teks[-1]["content"] if isinstance(teks, list) else teks
        akhir = teks.split("Jawaban:")[-1].strip()
        hasil.append(1.0 if akhir.startswith(str(kunci)) else 0.0)
    return hasil

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=hadiah_jawaban_benar,
    args=GRPOConfig(output_dir="grpo-hitung", num_generations=8, max_completion_length=256),
    train_dataset=dataset_soal,       # kolom "prompt" dan "jawaban"
)
trainer.train()
```

> Nama parameter TRL bisa berubah antar versi; cek dokumentasi `GRPOTrainer` untuk versi yang kamu pakai. Butuh GPU.

## 30.11 Ringkasan: di mana RL dipakai sekarang

| Bidang | Contoh |
|---|---|
| Penyelarasan LLM | RLHF, RLAIF, DPO dan variannya |
| Penalaran & coding | RL dengan hadiah terverifikasi (GRPO) |
| Game | AlphaGo, AlphaZero, agen game strategi |
| Robotika | Belajar berjalan, menggenggam benda (sering dilatih di simulasi dulu) |
| Sistem rekomendasi & iklan | Mengoptimalkan keterlibatan jangka panjang |
| Pengendalian | Pendingin pusat data, lampu lalu lintas |

## Latihan Bab 30

1. Dengan γ = 0,9, berapa nilai sekarang dari hadiah +10 yang didapat 5 langkah lagi?
2. Jalankan bagian A `rl_dan_rlhf_mini.py`. Ubah hadiah karang dari −10 menjadi −1. Apakah agen masih menghindari karang? Mengapa?
3. Di bagian B, ubah `beta` menjadi 0 dan 2. Bagaimana pengaruhnya terhadap peluang akhir tiap gaya jawaban?
4. Jalankan contoh CartPole dengan `total_timesteps=5_000`. Berapa total hadiahnya?
5. Jelaskan dengan bahasamu sendiri mengapa RLHF memakai penalti KL.

**Intinya Bab 30:** RL melatih agen lewat hadiah, bukan kunci jawaban. Nilai Q menyebar mundur dari tujuan lewat persamaan Bellman, dan agen harus menyeimbangkan eksplorasi dan eksploitasi. RLHF memakai perbandingan manusia untuk melatih reward model, lalu mengoptimalkan LLM dengan RL plus penalti KL agar tidak melakukan reward hacking. DPO menyederhanakan proses itu, dan RL dengan hadiah terverifikasi melatih kemampuan penalaran.
