"""
Membuat semua gambar (diagram & grafik) untuk buku ke folder gambar/.
Butuh: graphviz (perintah `dot`), matplotlib, numpy.
Jalankan dari folder utama:  python build/buat_gambar.py
"""
import os, subprocess, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "gambar")
os.makedirs(OUT, exist_ok=True)
DPI = 200

BIRU, BIRU_M, HIJAU, ORANYE, UNGU, ABU, MERAH = "#dbe8f7", "#1f3a5f", "#dcefdc", "#fde7cc", "#e9e0f5", "#eeeeee", "#f8d7d7"

# ------------------------------------------------------------------ graphviz
GRAPH_DEFAULT = f'''
  graph [fontname="DejaVu Sans", fontsize=13, bgcolor="white", pad="0.25", nodesep="0.35", ranksep="0.45", dpi={DPI}];
  node  [fontname="DejaVu Sans", fontsize=13, shape=box, style="rounded,filled", fillcolor="{BIRU}", color="{BIRU_M}", penwidth=1.4, margin="0.18,0.10"];
  edge  [fontname="DejaVu Sans", fontsize=11, color="#444444", penwidth=1.3, arrowsize=0.8];
'''

def dot(nama, isi, rankdir="TB"):
    src = f"digraph G {{\n  rankdir={rankdir};\n{GRAPH_DEFAULT}\n{textwrap.dedent(isi)}\n}}"
    path = os.path.join(OUT, nama + ".png")
    subprocess.run(["dot", "-Tpng", "-o", path], input=src.encode("utf-8"), check=True)
    from PIL import Image
    Image.open(path).save(path, dpi=(DPI, DPI))      # simpan info DPI agar ukuran cetak benar
    print("  ", nama)

def simpan(fig, nama):
    fig.savefig(os.path.join(OUT, nama + ".png"), dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", nama)

# ================================================================== BAB 1
dot("01-pemrograman-biasa", f'''
  a [label="Aturan\\n(ditulis manusia)", fillcolor="{ORANYE}"];
  d [label="Data"];
  p [label="Program", shape=box, fillcolor="{ABU}"];
  j [label="Jawaban", fillcolor="{HIJAU}"];
  a -> p; d -> p; p -> j;
''', "LR")
dot("01-pemrograman-ml", f'''
  d [label="Data"];
  j [label="Jawaban\\n(contoh-contoh)", fillcolor="{HIJAU}"];
  p [label="Machine\\nLearning", fillcolor="{ABU}"];
  a [label="Aturan / Model\\n(ditemukan komputer)", fillcolor="{ORANYE}"];
  d -> p; j -> p; p -> a;
''', "LR")

fig, ax = plt.subplots(figsize=(7, 5.4))
lapis = [("AI (Kecerdasan Buatan)", "#dbe8f7"), ("Machine Learning", "#c6dbf2"),
         ("Deep Learning", "#a9c8ec"), ("Generative AI / LLM", "#7fa9dd")]
for i, (t_, c) in enumerate(lapis):
    mx, my = i * 0.7, i * 0.85
    ax.add_patch(FancyBboxPatch((mx, my * 0.5), 10 - 2 * mx, 7 - my * 1.5,
                                boxstyle="round,pad=0.02,rounding_size=0.3", fc=c, ec=BIRU_M, lw=1.5))
    ax.text(mx + 0.3, 7 - my - 0.42, t_, fontsize=13, weight="bold", color=BIRU_M if i < 3 else "white", va="center")
ax.text(5, 2.3, "ChatGPT, Claude, Gemini,\nLlama, Stable Diffusion, ...", ha="center", va="center", fontsize=11, color="white", weight="bold")
ax.set_xlim(-0.1, 10.1); ax.set_ylim(-0.1, 7.1); ax.axis("off")
simpan(fig, "01-ai-ml-dl")

# ================================================================== BAB 2
fig, ax = plt.subplots(figsize=(7, 4))
xs = np.linspace(-5.5, 5.5, 200); ax.plot(xs, xs ** 2, color=BIRU_M, lw=2, label="loss = x²")
x, jalur = 5.0, []
for _ in range(12):
    jalur.append(x); x = x - 0.2 * (2 * x)
jalur = np.array(jalur)
ax.plot(jalur, jalur ** 2, "o--", color="#d9822b", ms=7, label="langkah gradient descent (lr = 0.2)")
ax.annotate("mulai di x = 5", (5, 25), (1.2, 27), arrowprops=dict(arrowstyle="->"), fontsize=11)
ax.annotate("lembah (loss terkecil)", (0, 0), (-2.8, 19), arrowprops=dict(arrowstyle="->"), fontsize=11)
ax.set_xlabel("nilai parameter x"); ax.set_ylabel("loss"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2); ax.grid(alpha=.3)
ax.set_title("Gradient descent: turun gunung selangkah demi selangkah")
simpan(fig, "02-gradient-descent")

fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, lr, judul in zip(axs, [0.02, 0.3, 1.05], ["terlalu kecil (0.02)", "pas (0.3)", "terlalu besar (1.05)"]):
    x, jl = 5.0, []
    for _ in range(10):
        jl.append(x); x = x - lr * 2 * x
    jl = np.array(jl)
    ax.plot(xs, xs ** 2, color=BIRU_M); ax.plot(jl, jl ** 2, "o-", color="#d9822b", ms=5)
    ax.set_title("learning rate " + judul, fontsize=11); ax.set_ylim(-1, 40); ax.set_xlim(-7, 7); ax.grid(alpha=.3)
simpan(fig, "02-learning-rate")

# ================================================================== BAB 4
dot("04-pohon-keputusan", f'''
  q1 [label="Luas > 100 m²?", shape=diamond, style="filled", fillcolor="{ORANYE}"];
  q2 [label="Di Jakarta?", shape=diamond, style="filled", fillcolor="{ORANYE}"];
  m [label="MAHAL", fillcolor="{MERAH}"]; s [label="SEDANG", fillcolor="{ORANYE}"]; r [label="MURAH", fillcolor="{HIJAU}"];
  q1 -> q2 [label=" Ya"]; q1 -> r [label=" Tidak"]; q2 -> m [label=" Ya"]; q2 -> s [label=" Tidak"];
''')

rng = np.random.default_rng(3)
xd = np.sort(rng.uniform(0, 1, 18)); yd = np.sin(2 * np.pi * xd) + rng.normal(0, .25, 18)
xx = np.linspace(0, 1, 300)
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
for ax, deg, judul in zip(axs, [1, 4, 15], ["Underfitting\n(terlalu sederhana)", "Pas", "Overfitting\n(menghafal)"]):
    c = np.polyfit(xd, yd, deg); ax.scatter(xd, yd, color=BIRU_M, s=22, zorder=3)
    ax.plot(xx, np.clip(np.polyval(c, xx), -2.5, 2.5), color="#d9822b", lw=2)
    ax.set_title(judul, fontsize=12); ax.set_ylim(-2.2, 2.2); ax.set_xticks([]); ax.set_yticks([])
simpan(fig, "04-under-overfitting")

# ================================================================== BAB 5
dot("05-neuron", f'''
  x1 [label="x₁", shape=circle, fillcolor="{HIJAU}"]; x2 [label="x₂", shape=circle, fillcolor="{HIJAU}"]; x3 [label="x₃", shape=circle, fillcolor="{HIJAU}"];
  s [label="Σ (jumlah berbobot)\\n+ bias b", fillcolor="{ORANYE}"];
  a [label="fungsi\\naktivasi", fillcolor="{UNGU}"];
  o [label="output", shape=circle, fillcolor="{BIRU}"];
  x1 -> s [label="w₁"]; x2 -> s [label="w₂"]; x3 -> s [label="w₃"]; s -> a; a -> o;
''', "LR")

fig, ax = plt.subplots(figsize=(7.5, 4.4))
lap = [(3, "Input layer\n(fitur)", HIJAU), (5, "Hidden layer 1", ORANYE), (5, "Hidden layer 2", ORANYE), (2, "Output layer\n(jawaban)", BIRU)]
pos = []
for i, (n, judul, c) in enumerate(lap):
    ys = np.linspace(0.5, 4.5, n) if n > 1 else [2.5]
    ys = (np.arange(n) - (n - 1) / 2) * 0.9 + 2.5
    pos.append([(i * 2.4, y) for y in ys])
    ax.text(i * 2.4, -0.15, judul, ha="center", va="top", fontsize=11)
for a, b in zip(pos, pos[1:]):
    for p in a:
        for q in b:
            ax.plot([p[0], q[0]], [p[1], q[1]], color="#999", lw=.7, zorder=1)
for (n, _, c), ps in zip(lap, pos):
    for p in ps:
        ax.add_patch(plt.Circle(p, .27, fc=c, ec=BIRU_M, lw=1.4, zorder=2))
ax.set_xlim(-.6, 7.8); ax.set_ylim(-1.0, 4.9); ax.set_aspect("equal"); ax.axis("off")
simpan(fig, "05-jaringan-saraf")

dot("05-siklus-training", f'''
  f [label="1. FORWARD PASS\\nmasukkan data, hitung prediksi", fillcolor="{HIJAU}"];
  l [label="2. HITUNG LOSS\\nbandingkan prediksi vs jawaban", fillcolor="{ORANYE}"];
  b [label="3. BACKWARD PASS\\nhitung gradien (backpropagation)", fillcolor="{UNGU}"];
  u [label="4. UPDATE BOBOT\\nw = w − learning_rate × gradien", fillcolor="{BIRU}"];
  f -> l -> b -> u; u -> f [label="  ulangi ribuan kali", constraint=false, style=dashed];
''')

# ================================================================== BAB 7
dot("07-teks-ke-vektor", f'''
  t [label="\\"Saya suka kopi\\"", fillcolor="{ABU}"];
  k [label="[\\"Saya\\", \\" suka\\", \\" kopi\\"]", fillcolor="{HIJAU}"];
  i [label="[3421, 8812, 15003]", fillcolor="{ORANYE}"];
  e [label="[[0.12, −0.5, ...],\\n [0.33, 0.1, ...],\\n [−0.2, 0.8, ...]]", fillcolor="{UNGU}"];
  t -> k [label="  1. tokenisasi"]; k -> i [label="  2. ubah ke ID"]; i -> e [label="  3. embedding"];
''')

kata = ["Saya", "suka", "kopi", "hitam"]
fig, ax = plt.subplots(figsize=(5.2, 4.4))
M = np.tril(np.ones((4, 4)))
ax.imshow(M, cmap=matplotlib.colors.ListedColormap([MERAH, "#9fd39f"]), vmin=0, vmax=1)
for r in range(4):
    for c in range(4):
        ax.text(c, r, "✓ boleh" if M[r, c] else "✗", ha="center", va="center", fontsize=11)
ax.set_xticks(range(4), kata); ax.set_yticks(range(4), kata)
ax.set_xlabel("kata yang dilihat (Key)"); ax.set_ylabel("kata yang sedang diproses (Query)")
ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
simpan(fig, "07-causal-mask")

dot("07-blok-transformer", f'''
  x [label="input x", shape=plaintext, style=""];
  n1 [label="LayerNorm", fillcolor="{ABU}"];
  at [label="Multi-Head Attention\\n(token \\"berdiskusi\\")", fillcolor="{ORANYE}"];
  p1 [label="⊕", shape=circle, fillcolor="white", fontsize=18];
  n2 [label="LayerNorm", fillcolor="{ABU}"];
  ff [label="Feed-Forward (MLP)\\n(token \\"berpikir sendiri\\")", fillcolor="{UNGU}"];
  p2 [label="⊕", shape=circle, fillcolor="white", fontsize=18];
  y [label="output", shape=plaintext, style=""];
  x -> n1 -> at -> p1 -> n2 -> ff -> p2 -> y;
  x -> p1 [label=" residual", style=dashed, color="#d9822b"];
  p1 -> p2 [label=" residual", style=dashed, color="#d9822b"];
''')

# ================================================================== BAB 8
dot("08-generasi-token", f'''
  i [label="Input: \\"Ibu kota Indonesia adalah\\"", fillcolor="{ABU}"];
  m [label="LLM\\n(skor semua token → softmax)", fillcolor="{ORANYE}"];
  p [shape=record, fillcolor="{UNGU}", label="{{\\" Jakarta\\"  0.62|\\" Nusantara\\"  0.30|\\" kota\\"  0.03|...}}"];
  s [label="Pilih token (sampling)\\n→ \\" Jakarta\\"", fillcolor="{HIJAU}"];
  i -> m -> p -> s;
  s -> i [label=" tambahkan ke input,\\n ulangi untuk token berikutnya", style=dashed, constraint=false];
''')
dot("08-tiga-tahap", f'''
  a [label="1. PRETRAINING\\nbaca triliunan token internet\\n→ base model\\n(sangat mahal)", fillcolor="{BIRU}"];
  b [label="2. SUPERVISED FINE-TUNING (SFT)\\nbelajar format tanya-jawab dari contoh\\n→ instruct model\\n(relatif murah)", fillcolor="{HIJAU}"];
  c [label="3. PREFERENCE TUNING\\n(RLHF / DPO / dll.)\\nbelajar jawaban yang disukai manusia\\n(relatif murah)", fillcolor="{ORANYE}"];
  a -> b -> c;
''')

# ================================================================== BAB 9
dot("09-arsitektur-mini-gpt", f'''
  i [label="indeks token (B, T)", fillcolor="{ABU}"];
  te [label="Token Embedding\\n(vocab_size → n_embd)", fillcolor="{HIJAU}"];
  pe [label="Position Embedding\\n(block_size → n_embd)", fillcolor="{HIJAU}"];
  s [label="+", shape=circle, fillcolor="white", fontsize=18];
  b [label="Blok Transformer × n_layer\\nx = x + Attention(LayerNorm(x))\\nx = x + FeedForward(LayerNorm(x))", fillcolor="{ORANYE}"];
  ln [label="LayerNorm akhir", fillcolor="{ABU}"];
  h [label="Linear → logits (B, T, vocab_size)\\nskor untuk tiap token berikutnya", fillcolor="{UNGU}"];
  i -> te; i -> pe; te -> s; pe -> s; s -> b -> ln -> h;
''')

# ================================================================== BAB 10
ep = np.arange(1, 41)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
axs[0].plot(ep, 2.2 * np.exp(-ep / 8) + .25, label="loss latih", color=BIRU_M, lw=2)
axs[0].plot(ep, 2.2 * np.exp(-ep / 9) + .35, label="loss validasi", color="#d9822b", lw=2)
axs[0].set_title("SEHAT: keduanya turun")
axs[1].plot(ep, 2.2 * np.exp(-ep / 7) + .05, label="loss latih", color=BIRU_M, lw=2)
axs[1].plot(ep, 2.2 * np.exp(-ep / 7) + .4 + np.maximum(0, ep - 12) * .03, label="loss validasi", color="#d9822b", lw=2)
axs[1].axvline(12, ls=":", color="gray"); axs[1].text(13, 1.55, "titik terbaik\n(early stopping)", fontsize=10)
axs[1].set_title("OVERFITTING: validasi naik lagi")
for a in axs:
    a.set_xlabel("epoch"); a.set_ylabel("loss"); a.legend(loc="center right"); a.grid(alpha=.3)
simpan(fig, "10-kurva-loss")

langkah = np.arange(1000); warm = 80
lr = np.where(langkah < warm, langkah / warm, 0.5 * (1 + np.cos(np.pi * (langkah - warm) / (1000 - warm))))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(langkah, lr * 3e-4, color=BIRU_M, lw=2)
ax.axvspan(0, warm, color=ORANYE, alpha=.6); ax.text(8, 1.2e-4, "warm-\nup", fontsize=10)
ax.text(450, 2.3e-4, "cosine decay", fontsize=11)
ax.set_xlabel("langkah (step)"); ax.set_ylabel("learning rate"); ax.grid(alpha=.3)
simpan(fig, "10-lr-schedule")

# ================================================================== BAB 12
dot("12-alur-keputusan", f'''
  a [label="1. Prompt engineering (Bab 18)\\nmurah, cepat, coba dulu ini", fillcolor="{HIJAU}"];
  b [label="2. RAG (Bab 20)\\njika masalahnya PENGETAHUAN\\n(fakta, dokumen)", fillcolor="{BIRU}"];
  c [label="3. Fine-tuning\\njika masalahnya PERILAKU\\n(format, gaya, tugas khusus)", fillcolor="{ORANYE}"];
  a -> b [label="  belum cukup?"]; b -> c [label="  belum cukup?"];
''')
dot("12-lora", f'''
  x [label="input x", shape=plaintext, style=""];
  W [label="W  (dibekukan)\\nmisal 4096 × 4096\\n= 16,7 juta angka", fillcolor="{ABU}"];
  A [label="A  (4096 × 16)", fillcolor="{ORANYE}"];
  B [label="B  (16 × 4096)", fillcolor="{ORANYE}"];
  p [label="⊕", shape=circle, fillcolor="white", fontsize=18];
  y [label="output", shape=plaintext, style=""];
  note [label="hanya A dan B yang dilatih\\n≈ 131 ribu angka (~0,8%)", shape=note, fillcolor="{HIJAU}"];
  x -> W -> p; x -> A -> B -> p; p -> y; B -> note [style=dotted, arrowhead=none];
''')

# ================================================================== BAB 14
dot("14-anatomi-prompt", f'''
  node [width=5.2];
  a [label="1. PERAN / KONTEKS — siapa AI, untuk siapa, situasinya", fillcolor="{BIRU}"];
  b [label="2. TUGAS — apa yang harus dilakukan, jelas", fillcolor="{HIJAU}"];
  c [label="3. DATA / INPUT — bahan yang diolah", fillcolor="{ORANYE}"];
  d [label="4. ATURAN / BATASAN — yang boleh & tidak boleh", fillcolor="{UNGU}"];
  e [label="5. FORMAT OUTPUT — bentuk hasil yang diinginkan", fillcolor="{BIRU}"];
  f [label="6. CONTOH — opsional, tapi sangat membantu", fillcolor="{ABU}"];
  a -> b -> c -> d -> e -> f [arrowhead=none, style=invis];
''')

# ================================================================== BAB 15
fig, ax = plt.subplots(figsize=(6.5, 4.6))
titik = {"Kucing tidur di sofa": (0.7, 1.95), "Seekor kucing sedang tidur": (1.3, 2.6), "Anjing berlari di taman": (2.0, 1.4),
         "Harga saham naik 5%": (-2.2, -1.2), "Rupiah menguat hari ini": (-2.6, -0.7), "Resep rendang padang": (2.1, -2.1),
         "Cara memasak gulai": (2.6, -1.5)}
warna = {"Kucing": "#2e86c1", "Seekor": "#2e86c1", "Anjing": "#2e86c1", "Harga": "#c0392b", "Rupiah": "#c0392b", "Resep": "#27ae60", "Cara": "#27ae60"}
for t, (x, y) in titik.items():
    c = warna[t.split()[0]]; ax.scatter(x, y, s=90, color=c, zorder=3); ax.text(x + .1, y + .12, t, fontsize=10)
ax.text(.9, 3.0, "HEWAN", color="#2e86c1", weight="bold"); ax.text(-3.0, 0.0, "EKONOMI", color="#c0392b", weight="bold")
ax.text(2.0, -2.6, "MAKANAN", color="#27ae60", weight="bold")
ax.set_xlim(-3.4, 5.2); ax.set_ylim(-3, 3.5); ax.grid(alpha=.3); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Peta makna: teks bermakna mirip letaknya berdekatan\n(ilustrasi 2 dimensi; aslinya ratusan dimensi)", fontsize=11)
simpan(fig, "15-peta-embedding")

# ================================================================== BAB 16
dot("16-arsitektur-rag", f'''
  subgraph cluster_a {{ label="TAHAP 1: INDEXING (sekali / berkala)"; style="rounded,filled"; fillcolor="#f7f9fc"; color="{BIRU_M}"; fontsize=13;
    d [label="Dokumen\\n(PDF, DOCX, web, DB)", fillcolor="{ABU}"];
    c [label="Muat & potong\\n(chunking)", fillcolor="{HIJAU}"];
    e [label="Embedding", fillcolor="{ORANYE}"];
    v [label="Vector Database\\n(vektor + teks + metadata)", shape=cylinder, fillcolor="{UNGU}"];
    d -> c -> e -> v; }}
  subgraph cluster_b {{ label="TAHAP 2: QUERY (setiap pertanyaan)"; style="rounded,filled"; fillcolor="#fbf8f3"; color="#d9822b"; fontsize=13;
    q [label="Pertanyaan pengguna", fillcolor="{ABU}"];
    qe [label="Embedding pertanyaan", fillcolor="{ORANYE}"];
    r [label="Cari top-k potongan\\n(+ rerank)", fillcolor="{HIJAU}"];
    p [label="Susun prompt:\\ninstruksi + potongan + pertanyaan", fillcolor="{BIRU}"];
    l [label="LLM", fillcolor="{ORANYE}"];
    a [label="Jawaban + sumber", fillcolor="{HIJAU}"];
    q -> qe -> r -> p -> l -> a; }}
  v -> r [style=dashed, label=" pencarian"];
''')

# ================================================================== BAB 17
dot("17-alur-tool-use", f'''
  u [label="Pengguna:\\n\\"Cuaca di Bandung besok cocok buat hiking?\\"", fillcolor="{ABU}"];
  l1 [label="LLM: \\"Saya perlu data cuaca\\"\\n→ minta cek_cuaca(kota=\\"Bandung\\", hari=\\"besok\\")", fillcolor="{ORANYE}"];
  k [label="Kode kita menjalankan fungsi\\n→ {{\\"suhu\\": 22, \\"hujan\\": \\"70%\\"}}", fillcolor="{UNGU}"];
  l2 [label="LLM: \\"Besok kemungkinan hujan 70%,\\nsebaiknya tunda atau bawa jas hujan.\\"", fillcolor="{HIJAU}"];
  u -> l1 -> k -> l2;
''')
dot("17-komponen-agen", f'''
  graph [layout=neato, overlap=false];
  llm [label="LLM\\n(otak: bernalar & memutuskan)", fillcolor="{ORANYE}", pos="0,0!"];
  t [label="Alat (tools)\\nAPI, pencarian, kode, database", pos="-3.2,1.6!"];
  m [label="Memori\\npendek (konteks) & panjang (vector DB)", pos="3.4,1.6!"];
  p [label="Perencanaan\\nmemecah tujuan jadi langkah", pos="-3.2,-1.6!", fillcolor="{HIJAU}"];
  r [label="Refleksi\\nmemeriksa & memperbaiki", pos="3.4,-1.6!", fillcolor="{HIJAU}"];
  g [label="Pengaman: batas langkah, izin,\\nkonfirmasi manusia", pos="0,-2.9!", fillcolor="{MERAH}"];
  llm -> t; llm -> m; llm -> p; llm -> r; g -> llm [style=dashed];
''')

print("Gambar bab 1-17 selesai.")

# ================================================================== BAB 18 (gambar)
def gambar_contoh(n=64):
    yy, xx = np.mgrid[0:n, 0:n] / n
    img = np.zeros((n, n, 3))
    img[..., 0] = 0.55 + 0.4 * yy; img[..., 1] = 0.75 - 0.2 * yy; img[..., 2] = 0.95 - 0.1 * yy   # langit
    matahari = (xx - .72) ** 2 + (yy - .28) ** 2 < .012
    img[matahari] = [1, .85, .2]
    gunung = yy > 0.55 + 0.25 * np.abs(np.sin(xx * 3.2)) - 0.1
    img[gunung] = np.stack([.25 + .1 * xx, .5 + .1 * yy, .25 + 0 * xx], -1)[gunung]
    return img

img = gambar_contoh(); rng = np.random.default_rng(0)
noise = rng.normal(0, 1, img.shape)
langkah_t = [0, 0.15, 0.35, 0.6, 0.85, 1.0]
fig, axs = plt.subplots(1, 6, figsize=(11, 2.6))
for ax, t in zip(axs, langkah_t):
    ab = np.cos(t * np.pi / 2) ** 2
    ax.imshow(np.clip(np.sqrt(ab) * img + np.sqrt(1 - ab) * noise * .5 + (1 - np.sqrt(ab)) * .5, 0, 1))
    ax.set_title(f"t = {int(t*1000)}", fontsize=10); ax.axis("off")
fig.text(0.5, 0.02, "→ PROSES MAJU (training): tambahkan noise sedikit demi sedikit sampai jadi acak total →", ha="center", fontsize=11, color="#c0392b")
fig.text(0.5, 0.96, "← PROSES MUNDUR (membuat gambar): model menghapus noise selangkah demi selangkah ←", ha="center", fontsize=11, color="#1e8449")
simpan(fig, "18-difusi-maju-mundur")

dot("18-latent-diffusion", f'''
  p [label="Prompt teks\\n\\"kucing oranye di atas becak, gaya lukisan cat air\\"", fillcolor="{ABU}"];
  te [label="Text encoder\\n(CLIP / T5)\\n→ vektor makna teks", fillcolor="{HIJAU}"];
  n [label="Noise acak di ruang laten\\n(mis. 64×64×4, ditentukan oleh seed)", fillcolor="{ABU}"];
  d [label="Denoiser (U-Net atau DiT)\\nmenebak noise, dipandu teks lewat cross-attention\\ndiulang 1–50 langkah oleh scheduler/sampler", fillcolor="{ORANYE}"];
  l [label="Laten bersih", fillcolor="{UNGU}"];
  v [label="VAE decoder\\n(laten → piksel 512×512×3 atau lebih)", fillcolor="{BIRU}"];
  g [label="Gambar jadi", fillcolor="{HIJAU}"];
  p -> te -> d; n -> d; d -> l -> v -> g;
  d -> d [label=" ulangi"];
''')

dot("19-video-diffusion", f'''
  p [label="Prompt teks (+ gambar awal, opsional)", fillcolor="{ABU}"];
  n [label="Noise laten berbentuk 3D\\nwaktu × tinggi × lebar", fillcolor="{ABU}"];
  pt [label="Dipotong menjadi \\"patch ruang-waktu\\"\\n(seperti token pada LLM)", fillcolor="{HIJAU}"];
  dit [label="Diffusion Transformer (DiT)\\nattention antar-patch: di dalam frame (spasial)\\ndan antar-frame (temporal) → gerakan konsisten", fillcolor="{ORANYE}"];
  v [label="3D VAE decoder\\n→ rangkaian frame", fillcolor="{BIRU}"];
  o [label="Video (mis. 5 detik, 16–24 fps)", fillcolor="{HIJAU}"];
  p -> dit; n -> pt -> dit -> v -> o; dit -> dit [label=" ulangi\\n langkah denoise"];
''')

dot("19-pipeline-konten", f'''
  t [label="Topik / ide", fillcolor="{ABU}"];
  s [label="LLM menulis naskah\\n& daftar adegan (Bab 18)", fillcolor="{ORANYE}"];
  g [label="Gambar per adegan\\n(Bab 33)", fillcolor="{HIJAU}"];
  v [label="Animasikan: image-to-video\\natau efek zoom/geser", fillcolor="{HIJAU}"];
  n [label="Narasi TTS\\n(Bab 34)", fillcolor="{UNGU}"];
  m [label="Musik latar\\n(Bab 34)", fillcolor="{UNGU}"];
  f [label="Rakit dengan ffmpeg\\n→ video MP4 + subtitle", fillcolor="{BIRU}"];
  t -> s; s -> g -> v -> f; s -> n -> f; s -> m -> f;
''')

# ================================================================== BAB 20 (audio)
sr = 16000; tt = np.arange(int(sr * 1.5)) / sr
nada = [261.63, 329.63, 392.0]   # C, E, G
sinyal = np.zeros_like(tt)
for i, f in enumerate(nada):
    m = (tt >= i * .5) & (tt < (i + 1) * .5)
    sinyal[m] = np.sin(2 * np.pi * f * tt[m]) + .4 * np.sin(2 * np.pi * 2 * f * tt[m])
fig, axs = plt.subplots(2, 1, figsize=(9, 5.2))
axs[0].plot(tt[:2400] * 1000, sinyal[:2400], color=BIRU_M, lw=1)
axs[0].set_title("Gelombang suara (waveform) — 150 milidetik pertama, nada C"); axs[0].set_xlabel("waktu (ms)"); axs[0].set_ylabel("amplitudo")
axs[1].specgram(sinyal, NFFT=1024, Fs=sr, noverlap=768, cmap="magma")
axs[1].set_ylim(0, 1500); axs[1].set_title("Spektrogram: tiga nada berurutan (C → E → G) beserta harmoniknya")
axs[1].set_xlabel("waktu (detik)"); axs[1].set_ylabel("frekuensi (Hz)")
fig.tight_layout(); simpan(fig, "20-gelombang-spektrogram")

dot("20-musicgen", f'''
  p [label="Prompt teks\\n\\"lagu santai lo-fi dengan gamelan, 90 BPM\\"", fillcolor="{ABU}"];
  te [label="Text encoder (T5)", fillcolor="{HIJAU}"];
  lm [label="Transformer (mirip LLM)\\nmenebak TOKEN AUDIO berikutnya,\\nsatu per satu", fillcolor="{ORANYE}"];
  c [label="Audio codec decoder (EnCodec)\\ntoken → gelombang suara", fillcolor="{BIRU}"];
  o [label="File audio (WAV/MP3)", fillcolor="{HIJAU}"];
  p -> te -> lm -> c -> o; lm -> lm [label=" ulangi"];
''')

# ================================================================== BAB 21 (kode)
dot("21-fim", f'''
  a [label="PREFIX (kode sebelum kursor)\\l  def luas_lingkaran(r):\\l", fillcolor="{ABU}"];
  b [label="SUFFIX (kode setelah kursor)\\l      return hasil\\l", fillcolor="{ABU}"];
  m [label="Model menulis MIDDLE\\n(bagian yang hilang di tengah)", fillcolor="{ORANYE}"];
  c [label="HASIL\\l  def luas_lingkaran(r):\\l      hasil = 3.14159 * r * r\\l      return hasil\\l", fillcolor="{HIJAU}", fontname="DejaVu Sans Mono"];
  a -> m; b -> m; m -> c;
''')
dot("21-loop-kode", f'''
  s [label="Spesifikasi + unit test", fillcolor="{ABU}"];
  g [label="LLM menulis kode", fillcolor="{ORANYE}"];
  r [label="Jalankan test\\n(di sandbox, dengan batas waktu)", fillcolor="{UNGU}"];
  q [label="Semua lulus?", shape=diamond, style="filled", fillcolor="{BIRU}"];
  ok [label="Selesai → review manusia", fillcolor="{HIJAU}"];
  f [label="Kirim pesan error\\nke LLM untuk diperbaiki", fillcolor="{MERAH}"];
  s -> g -> r -> q; q -> ok [label=" ya"]; q -> f [label=" tidak"]; f -> g [label=" maks. N kali"];
''')

# ================================================================== BAB 22 (query)
dot("22-text-to-sql", f'''
  q [label="Pertanyaan:\\n\\"Produk apa yang paling laku bulan lalu?\\"", fillcolor="{ABU}"];
  s [label="Skema database + contoh baris\\n+ definisi istilah bisnis", fillcolor="{HIJAU}"];
  l [label="LLM menulis query SQL", fillcolor="{ORANYE}"];
  v [label="Validasi: hanya SELECT, satu perintah,\\ntabel dikenal, batas baris", fillcolor="{MERAH}"];
  e [label="Jalankan di koneksi READ-ONLY", fillcolor="{UNGU}"];
  a [label="LLM merangkum hasil\\n→ jawaban + tabel + SQL-nya", fillcolor="{BIRU}"];
  q -> l; s -> l; l -> v -> e -> a;
  v -> l [label=" gagal: perbaiki", style=dashed]; e -> l [label=" error: perbaiki", style=dashed];
''')

# ================================================================== BAB 23
dot("23-peta-multimodal", f'''
  graph [ranksep="0.6"];
  c [label="Ruang makna bersama\\n(embedding / token)", fillcolor="{ORANYE}", shape=ellipse];
  t1 [label="Teks", fillcolor="{BIRU}"]; i1 [label="Gambar", fillcolor="{HIJAU}"]; a1 [label="Suara", fillcolor="{UNGU}"]; v1 [label="Video", fillcolor="{ABU}"];
  t2 [label="Teks / kode / SQL", fillcolor="{BIRU}"]; i2 [label="Gambar", fillcolor="{HIJAU}"]; a2 [label="Suara / musik", fillcolor="{UNGU}"]; v2 [label="Video", fillcolor="{ABU}"];
  {{rank=same; t1; i1; a1; v1;}} {{rank=same; t2; i2; a2; v2;}}
  t1 -> c; i1 -> c; a1 -> c; v1 -> c; c -> t2; c -> i2; c -> a2; c -> v2;
''')
print("Semua gambar selesai.")

# ================================================================== tambahan: perkalian matriks
fig, ax = plt.subplots(figsize=(8, 2.2)); ax.axis("off")
def mat(x, y, isi, warna):
    ax.add_patch(FancyBboxPatch((x, y), 1.6, 1.4, boxstyle="round,pad=0.05,rounding_size=0.1", fc=warna, ec=BIRU_M))
    for r in range(2):
        for c in range(2):
            ax.text(x + .4 + c * .8, y + 1.05 - r * .7, isi[r][c], ha="center", va="center", fontsize=13)
mat(0, 0, [["1", "2"], ["3", "4"]], BIRU); ax.text(1.95, .7, "×", fontsize=20, va="center")
mat(2.4, 0, [["5", "6"], ["7", "8"]], HIJAU); ax.text(4.35, .7, "=", fontsize=20, va="center")
ax.add_patch(FancyBboxPatch((4.8, 0), 3.6, 1.4, boxstyle="round,pad=0.05,rounding_size=0.1", fc=ORANYE, ec=BIRU_M))
for r, baris in enumerate([["1×5 + 2×7", "1×6 + 2×8"], ["3×5 + 4×7", "3×6 + 4×8"]]):
    for c, v in enumerate(baris):
        ax.text(5.7 + c * 1.8, 1.05 - r * .7, v, ha="center", va="center", fontsize=12)
ax.text(8.75, .7, "=", fontsize=20, va="center")
mat(9.2, 0, [["19", "22"], ["43", "50"]], UNGU)
ax.set_xlim(-.2, 11); ax.set_ylim(-.2, 1.6)
simpan(fig, "02-perkalian-matriks")

# ================================================================== BAB BARU: 7, 15, 16, 21, 30
# --- Bab 9: konvolusi ---
img5 = np.array([[0,0,0,0,0],[0,9,9,9,0],[0,9,0,9,0],[0,9,9,9,0],[0,0,0,0,0]])
fil = np.array([[1,0,-1],[1,0,-1],[1,0,-1]])
out = np.array([[-9,0,9],[-18,0,18],[-9,0,9]])
fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), gridspec_kw={"width_ratios": [5, 3, 3], "wspace": 0.45})
for ax, M, judul, cmap in [(axs[0], img5, "gambar 5×5", "Greys"), (axs[1], fil, "filter 3×3\n(tepi vertikal)", "coolwarm"),
                            (axs[2], out, "feature map 3×3", "coolwarm")]:
    ax.imshow(M, cmap=cmap, vmin=-18 if cmap == "coolwarm" else 0, vmax=18 if cmap == "coolwarm" else 12)
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            ax.text(c, r, str(M[r, c]), ha="center", va="center", fontsize=12,
                    color="white" if (cmap == "Greys" and M[r, c] > 5) else "black")
    ax.set_title(judul, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
axs[0].add_patch(plt.Rectangle((-0.5, -0.5), 3, 3, fill=False, ec="#d9822b", lw=3))
axs[2].add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="#d9822b", lw=3))
fig.canvas.draw()
p0, p1, p2 = [a.get_position() for a in axs]
fig.text((p0.x1 + p1.x0) / 2, 0.5, "×", fontsize=26, ha="center", va="center")
fig.text((p1.x1 + p2.x0) / 2, 0.5, "=", fontsize=26, ha="center", va="center")
fig.text(0.5, 0.02, "Kotak oranye: jendela 3×3 di pojok kiri atas, dikalikan dengan filter lalu dijumlahkan → −9", ha="center", fontsize=10)
simpan(fig, "07-konvolusi")

# --- Bab 9: IoU & NMS ---
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
ax = axs[0]
ax.add_patch(plt.Rectangle((10, 10), 50, 50, fill=False, ec=BIRU_M, lw=2.5, label="kotak A"))
ax.add_patch(plt.Rectangle((12, 14), 50, 44, fill=False, ec="#d9822b", lw=2.5, ls="--", label="kotak B"))
ax.add_patch(plt.Rectangle((12, 14), 48, 44, fc="#9fd39f", alpha=.6, label="irisan"))
ax.set_xlim(0, 75); ax.set_ylim(70, 0); ax.set_aspect("equal"); ax.legend(loc="lower right", fontsize=9)
ax.set_title("IoU = irisan ÷ gabungan = 2112 ÷ 2588 = 0,816", fontsize=11)
ax = axs[1]
for (x1, y1, x2, y2), s, warna_, gaya in [((10, 10, 60, 60), .90, BIRU_M, "-"), ((12, 14, 62, 58), .75, "#c0392b", ":"), ((100, 100, 150, 140), .80, BIRU_M, "-")]:
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=warna_, lw=2.5, ls=gaya))
    if gaya == ":": ax.text(x2 - 2, y2 + 9, f"{s:.2f}", color=warna_, fontsize=10, ha="right")
    else: ax.text(x1 + 2, y1 - 3, f"{s:.2f}", color=warna_, fontsize=10)
ax.text(36, 88, "skor 0,75 dibuang\n(IoU 0,82 dengan kotak 0,90)", color="#c0392b", fontsize=9, ha="center")
ax.set_xlim(0, 160); ax.set_ylim(160, -5); ax.set_aspect("equal"); ax.set_title("NMS: kotak dobel dibuang, sisa 2 objek", fontsize=11)
for a in axs: a.set_xticks([]); a.set_yticks([])
simpan(fig, "07-iou-nms")

# --- Bab 30: siklus RL & RLHF ---
dot("15-siklus-rl", f'''
  a [label="AGEN\\n(kebijakan / policy)", fillcolor="{ORANYE}"];
  e [label="LINGKUNGAN\\n(dunia, permainan, simulasi)", fillcolor="{BIRU}"];
  a -> e [label="  aksi"];
  e -> a [label="  keadaan baru\\n  + hadiah"];
''', "LR")
dot("15-alur-rlhf", f'''
  s [label="1. Model SFT\\nmenulis beberapa jawaban\\nuntuk setiap prompt", fillcolor="{BIRU}"];
  h [label="2. Manusia memilih\\nmana yang lebih baik\\n(A lebih baik dari B)", fillcolor="{HIJAU}"];
  r [label="3. Latih REWARD MODEL\\nyang memberi skor\\nseperti selera manusia", fillcolor="{ORANYE}"];
  p [label="4. Latih LLM dengan RL (PPO)\\nhadiah = skor reward model\\n− β × KL(model ‖ model awal)", fillcolor="{UNGU}"];
  d [label="Alternatif: DPO\\nlangsung dari pasangan\\njawaban, tanpa reward model & RL", fillcolor="{ABU}", style="rounded,filled,dashed"];
  s -> h -> r -> p; h -> d [style=dashed];
''')

# --- Bab 16: arsitektur Ollama ---
dot("16-ollama-arsitektur", f'''
  subgraph cluster_k {{ label="Komputermu"; style="rounded,filled"; fillcolor="#f7f9fc"; color="{BIRU_M}"; fontsize=13;
    t [label="Terminal\\nollama run ...", fillcolor="{ABU}"];
    p [label="Programmu\\n(Python, JS, dll.)", fillcolor="{ABU}"];
    w [label="Aplikasi chat\\n(Open WebUI, editor)", fillcolor="{ABU}"];
    s [label="Server Ollama\\nlocalhost:11434\\n/api/chat · /api/embed · /v1/...", fillcolor="{ORANYE}"];
    m [label="Model GGUF di disk\\n(qwen2.5:7b, llama3.2:3b, ...)", shape=cylinder, fillcolor="{UNGU}"];
    g [label="llama.cpp\\n→ GPU / CPU", fillcolor="{HIJAU}"];
    t -> s; p -> s; w -> s; s -> g; m -> g [label=" dimuat"]; }}
''')

# --- Bab 23: MCP ---
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
apps = ["Aplikasi\nchat", "Editor\nkode", "Aplikasi\nbuatanmu"]; alat = ["Database", "GitHub", "Kalender", "File"]
for ax, pakai_mcp in zip(axs, [False, True]):
    ya = np.linspace(3.2, .8, 3); yt = np.linspace(3.5, .5, 4)
    for y, n in zip(ya, apps):
        ax.add_patch(FancyBboxPatch((0, y - .3), 1.5, .6, boxstyle="round,pad=0.03", fc=BIRU, ec=BIRU_M)); ax.text(.75, y, n, ha="center", va="center", fontsize=9)
    for y, n in zip(yt, alat):
        ax.add_patch(FancyBboxPatch((4.5, y - .25), 1.5, .5, boxstyle="round,pad=0.03", fc=HIJAU, ec="#2e7d32")); ax.text(5.25, y, n, ha="center", va="center", fontsize=9)
    if pakai_mcp:
        ax.add_patch(FancyBboxPatch((2.45, .6), 1.1, 2.8, boxstyle="round,pad=0.03", fc=ORANYE, ec="#d9822b"))
        ax.text(3.0, 2.0, "MCP", ha="center", va="center", fontsize=14, weight="bold")
        for y in ya: ax.plot([1.55, 2.45], [y, y], color="#555", lw=1.5)
        for y in yt: ax.plot([3.55, 4.45], [2.0 + (y - 2.0) * .7, y], color="#555", lw=1.5)
        ax.set_title("Dengan MCP: 3 + 4 = 7 sambungan standar", fontsize=11)
    else:
        for y in ya:
            for y2 in yt: ax.plot([1.55, 4.45], [y, y2], color="#c0392b", lw=1, alpha=.7)
        ax.set_title("Tanpa MCP: 3 × 4 = 12 integrasi khusus", fontsize=11)
    ax.set_xlim(-.1, 6.1); ax.set_ylim(0, 4); ax.axis("off")
simpan(fig, "21-mcp-masalah")

dot("21-mcp-arsitektur", f'''
  subgraph cluster_h {{ label="HOST (aplikasi AI)"; style="rounded,filled"; fillcolor="#fbf8f3"; color="#d9822b"; fontsize=13;
    llm [label="LLM\\n(memutuskan memakai tool)", fillcolor="{ORANYE}"];
    c1 [label="Klien MCP 1", fillcolor="{BIRU}"]; c2 [label="Klien MCP 2", fillcolor="{BIRU}"]; c3 [label="Klien MCP 3", fillcolor="{BIRU}"];
    llm -> c1 [dir=both]; llm -> c2 [dir=both]; llm -> c3 [dir=both]; }}
  s1 [label="Server MCP\\nToko Kopi", fillcolor="{HIJAU}"]; s2 [label="Server MCP\\nSistem File", fillcolor="{HIJAU}"]; s3 [label="Server MCP\\nGitHub (jarak jauh)", fillcolor="{HIJAU}"];
  d1 [label="SQLite", shape=cylinder, fillcolor="{UNGU}"]; d2 [label="Folder\\ndokumen", shape=folder, fillcolor="{UNGU}"]; d3 [label="API\\nGitHub", fillcolor="{UNGU}"];
  c1 -> s1 [label=" stdio", dir=both]; c2 -> s2 [label=" stdio", dir=both]; c3 -> s3 [label=" HTTP", dir=both];
  s1 -> d1; s2 -> d2; s3 -> d3;
''')
dot("21-mcp-alur", f'''
  node [width=4.6];
  a [label="1. initialize\\nklien & server berkenalan (versi, kemampuan)", fillcolor="{ABU}"];
  b [label="2. tools/list\\nserver mengirim daftar tools + skema input", fillcolor="{BIRU}"];
  c [label="3. LLM membaca daftar tools\\nlalu memutuskan: panggil cek_stok(\\"Kopi Toraja\\")", fillcolor="{ORANYE}"];
  d [label="4. tools/call\\nklien meminta server menjalankan tool", fillcolor="{BIRU}"];
  e [label="5. Server menjalankan fungsi\\n→ \\"Stok Kopi Toraja: 0 unit (HABIS)\\"", fillcolor="{HIJAU}"];
  f [label="6. Hasil dikirim ke LLM\\n→ jawaban untuk pengguna", fillcolor="{UNGU}"];
  a -> b -> c -> d -> e -> f;
''')

# --- Bab 44: siklus MLOps ---
dot("30-siklus-mlops", f'''
  graph [layout=circo];
  d [label="1. Data\\nkumpulkan, bersihkan,\\nvalidasi, versi", fillcolor="{BIRU}"];
  t [label="2. Training\\npipeline, eksperimen\\ntercatat", fillcolor="{HIJAU}"];
  e [label="3. Evaluasi\\nbandingkan dengan\\nmodel lama", fillcolor="{ORANYE}"];
  p [label="4. Deployment\\nrilis bertahap,\\nsiap rollback", fillcolor="{UNGU}"];
  m [label="5. Pemantauan\\nsistem, drift,\\nkualitas prediksi", fillcolor="{MERAH}"];
  d -> t -> e -> p -> m -> d [label=""];
''')
print("Gambar bab baru selesai.")

# ================================================================== BAB BARU: GPU (7), spesifikasi rendah (19), makin cerdas (24)
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
ax = axs[0]
ax.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 9.6, boxstyle="round,pad=0.02,rounding_size=0.3", fc=ABU, ec=BIRU_M, lw=1.5))
for i in range(4):
    for j in range(2):
        ax.add_patch(FancyBboxPatch((0.9 + j * 4.4, 5.6 - i * 1.6 + 0.9), 3.8, 1.25,
                     boxstyle="round,pad=0.02,rounding_size=0.15", fc=BIRU_M, ec="white"))
        ax.text(2.8 + j * 4.4, 7.12 - i * 1.6, "inti besar", ha="center", va="center", color="white", fontsize=9)
ax.add_patch(FancyBboxPatch((0.9, 0.6), 8.2, 1.0, boxstyle="round,pad=0.02,rounding_size=0.15", fc=ORANYE, ec=BIRU_M))
ax.text(5, 1.1, "cache besar + kontrol rumit", ha="center", va="center", fontsize=9)
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("CPU: sedikit inti yang sangat pintar\n(cocok untuk tugas berurutan & beragam)", fontsize=10.5)
ax = axs[1]
ax.add_patch(FancyBboxPatch((0.2, 0.2), 13.1, 9.6, boxstyle="round,pad=0.02,rounding_size=0.3", fc=ABU, ec=BIRU_M, lw=1.5))
for i in range(14):
    for j in range(24):
        ax.add_patch(plt.Rectangle((0.7 + j * 0.5, 2.0 + i * 0.52), 0.4, 0.42, fc="#4a90c2", ec="none"))
ax.add_patch(FancyBboxPatch((0.7, 0.6), 12.0, 0.95, boxstyle="round,pad=0.02,rounding_size=0.15", fc=HIJAU, ec=BIRU_M))
ax.text(6.7, 1.07, "memori VRAM sangat cepat (bandwidth tinggi)", ha="center", va="center", fontsize=9)
ax.set_xlim(0, 13.5); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("GPU: ribuan inti sederhana bekerja serentak\n(cocok untuk hitungan yang sama pada data sangat banyak)", fontsize=10.5)
fig.tight_layout(); simpan(fig, "gpu-cpu-vs-gpu")

dot("gpu-hierarki-memori", f'''
  ssd  [label="SSD / disk\\nmenyimpan file model\\n±3–7 GB/detik", fillcolor="{ABU}"];
  ram  [label="RAM komputer\\n8–64 GB\\n±50–100 GB/detik", fillcolor="{ORANYE}"];
  vram [label="VRAM GPU\\n8–32 GB (konsumen), 80+ GB (pusat data)\\n±250–1.800 GB/detik (HBM: 2.000–8.000)", fillcolor="{HIJAU}"];
  core [label="Inti GPU + cache\\nmenghitung", fillcolor="{BIRU}"];
  ssd -> ram [label="  memuat model\\n  (sekali)"];
  ram -> vram [label="  lewat PCIe\\n  ±16–64 GB/detik"];
  vram -> core [label="  dibaca terus-menerus\\n  setiap token"];
''', "TB")

fig, ax = plt.subplots(figsize=(8, 4.4))
perangkat = [("RAM DDR4\n2 kanal", 51), ("RAM DDR5\n2 kanal", 90), ("Mac M-series\ndasar", 120),
             ("GPU kelas\nmenengah", 300), ("Mac M-series\nMax", 450), ("GPU kelas\natas", 1000),
             ("GPU konsumen\nteratas", 1800), ("GPU pusat\ndata (HBM)", 3350)]
gb_model = 4.9          # model 8B, Q4_K_M
tps = [bw / gb_model * 0.6 for _, bw in perangkat]
bars = ax.bar(range(len(perangkat)), tps, color=["#d9822b"] * 3 + ["#4a90c2"] * 5)
for b_, v in zip(bars, tps):
    ax.text(b_.get_x() + b_.get_width() / 2, v * 1.08, f"±{v:.0f}", ha="center", fontsize=9)
ax.set_yscale("log"); ax.set_ylim(3, 900)
ax.set_xticks(range(len(perangkat))); ax.set_xticklabels([p for p, _ in perangkat], fontsize=8)
ax.set_ylabel("token per detik (skala log)")
ax.set_title("Perkiraan kecepatan menulis model 8B (Q4_K_M, 4,9 GB)\n= bandwidth memori ÷ ukuran model × 60%", fontsize=11)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); simpan(fig, "gpu-token-per-detik")

dot("19-pilih-model", f'''
  mulai [label="Berapa memori\\nyang kamu punya?", fillcolor="{ORANYE}"];
  a [label="RAM 8 GB, tanpa GPU", fillcolor="{ABU}"];
  b [label="RAM 16 GB, tanpa GPU\\natau GPU 6–8 GB", fillcolor="{ABU}"];
  c [label="GPU 12–16 GB\\natau Mac 32 GB", fillcolor="{ABU}"];
  d [label="GPU 24 GB ke atas\\natau Mac 64 GB+", fillcolor="{ABU}"];
  ma [label="Model 1,5–4B, Q4_K_M\\n+ RAG untuk pengetahuan", fillcolor="{HIJAU}"];
  mb [label="Model 7–8B, Q4_K_M", fillcolor="{HIJAU}"];
  mc [label="Model 12–14B, Q4–Q5", fillcolor="{HIJAU}"];
  md [label="Model 24–32B, Q4\\n(atau 70B dengan offload/Mac)", fillcolor="{HIJAU}"];
  mulai -> a; mulai -> b; mulai -> c; mulai -> d;
  a -> ma; b -> mb; c -> mc; d -> md;
''')

dot("24-siklus-perbaikan", f'''
  e [label="1. Ukur\\n(eval set)", fillcolor="{BIRU}"];
  k [label="2. Analisis kesalahan\\nkelompokkan jenis gagal", fillcolor="{ORANYE}"];
  p [label="3. Perbaiki penyebab\\ndata khusus, bersihkan label,\\nubah prompt/arsitektur", fillcolor="{HIJAU}"];
  l [label="4. Latih ulang", fillcolor="{UNGU}"];
  e -> k -> p -> l; l -> e [label="  ulangi"];
''', "LR")

from math import comb
fig, ax = plt.subplots(figsize=(7, 4))
ns = [1, 3, 5, 7, 11, 15, 21, 31]
for p, warna in [(0.6, "#d9822b"), (0.7, "#4a90c2"), (0.8, "#1f3a5f")]:
    ys = [sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1)) * 100 for n in ns]
    ax.plot(ns, ys, "o-", color=warna, lw=2, label=f"benar {p:.0%} sekali jawab")
ax.set_xlabel("jumlah jawaban yang divoting"); ax.set_ylabel("peluang hasil voting benar (%)")
ax.set_title("Self-consistency: menjawab beberapa kali, ambil suara terbanyak\n(dengan asumsi jawaban saling independen)", fontsize=11)
ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.tight_layout(); simpan(fig, "24-self-consistency")

# ================================================================== BAB BARU: multibahasa (14)
fig, ax = plt.subplots(figsize=(7.5, 5))
konsep = {"AIR": (1.0, 4.0), "RUMAH": (4.6, 4.3), "MAKAN": (2.6, 1.2)}
kata = {"AIR": [("air", "id"), ("water", "en"), ("banyu", "jv"), ("cai", "su")],
        "RUMAH": [("rumah", "id"), ("house", "en"), ("omah", "jv"), ("imah", "su")],
        "MAKAN": [("makan", "id"), ("eat", "en"), ("mangan", "jv"), ("tuang", "su")]}
warna_bhs = {"id": "#c0392b", "en": "#1f3a5f", "jv": "#d9822b", "su": "#2e8b57"}
geser = [(-0.2, 0.3), (0.2, 0.25), (-0.15, -0.3), (0.2, -0.3)]
for k, (cx, cy) in konsep.items():
    ax.add_patch(plt.Circle((cx, cy), 0.95, fc="#f3f6fa", ec="#9fb3c8", lw=1.2, ls="--"))
    ax.text(cx, cy + 1.08, f"konsep {k}", ha="center", fontsize=10, color="#555555")
    for (w, b), (dx, dy) in zip(kata[k], geser):
        ax.plot(cx + dx, cy + dy, "o", color=warna_bhs[b], ms=9)
        kiri = dx < 0
        ax.text(cx + dx + (-0.12 if kiri else 0.12), cy + dy, w, fontsize=10, color=warna_bhs[b], weight="bold",
                ha="right" if kiri else "left", va="center")
for b, nama in [("id", "Indonesia"), ("en", "Inggris"), ("jv", "Jawa"), ("su", "Sunda")]:
    ax.plot([], [], "o", color=warna_bhs[b], label=nama)
ax.legend(loc="lower right", fontsize=9, title="bahasa")
ax.set_xlim(-0.5, 6.2); ax.set_ylim(-0.1, 5.7); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Ruang makna bersama (ilustrasi 2D dari ribuan dimensi):\nkata bermakna sama dari bahasa berbeda berdekatan", fontsize=11)
simpan(fig, "14-ruang-makna")

# ================================================================== BAB BARU: memori (21)
dot("21-siklus-memori", f'''
  p  [label="Pesan pengguna", fillcolor="{ORANYE}"];
  a  [label="1. Ambil memori relevan\\n(profil inti + pencarian)", fillcolor="{BIRU}"];
  s  [label="2. Susun prompt\\ninstruksi + memori + pesan terakhir", fillcolor="{BIRU}"];
  l  [label="3. LLM menjawab", fillcolor="{HIJAU}"];
  e  [label="4. Ekstrak fakta baru\\nyang layak diingat", fillcolor="{UNGU}"];
  db [label="Penyimpanan memori\\n(file / database)\\ntetap ada walau program ditutup", shape=cylinder, fillcolor="{ABU}"];
  p -> a -> s -> l; p -> e [style=dashed];
  db -> a [label=" baca"]; e -> db [label=" simpan /\\n perbarui"];
''')

# ================================================================== BAB BARU: membaca berkas (36)
dot("36-dua-jalur", f'''
  f [label="Berkas\\nPDF, Word, Excel, gambar,\\naudio, video", fillcolor="{ORANYE}"];
  subgraph cluster_a {{ label="Jalur A: ubah dulu menjadi teks"; fontname="DejaVu Sans"; color="#999999"; style="rounded,dashed";
    e1 [label="Ekstraktor\\npypdf, python-docx, pandas,\\nOCR, Whisper, ffmpeg", fillcolor="{ABU}"];
    t  [label="Teks\\n(+ lokasi: halaman, slide, detik)", fillcolor="{BIRU}"]; }}
  subgraph cluster_b {{ label="Jalur B: model multimodal membaca langsung"; fontname="DejaVu Sans"; color="#999999"; style="rounded,dashed";
    e2 [label="Encoder gambar / audio\\n(potongan → vektor)", fillcolor="{ABU}"];
    v  [label="Token-token gambar/suara\\nberdampingan dengan token teks", fillcolor="{UNGU}"]; }}
  llm [label="LLM", fillcolor="{HIJAU}"];
  f -> e1 -> t -> llm; f -> e2 -> v -> llm;
''')

# ================================================================== BAB BARU: proyek akhir (42)
dot("42-arsitektur", f'''
  u   [label="Pengguna\\n(tampilan web Gradio)", fillcolor="{ORANYE}"];
  g1  [label="Guardrail input\\n+ samarkan data pribadi\\n(Bab 24)", fillcolor="{MERAH}"];
  m   [label="Memori pengguna\\n(Bab 22)", fillcolor="{UNGU}"];
  r   [label="Pencarian dokumen\\nRAG (Bab 20)", fillcolor="{BIRU}"];
  t   [label="Alat: cek stok\\n(Bab 21)", fillcolor="{BIRU}"];
  p   [label="Susun konteks\\n(Bab 20.13)", fillcolor="{ABU}"];
  l   [label="LLM\\nOllama / tiruan (Bab 16)", fillcolor="{HIJAU}"];
  g2  [label="Guardrail output\\n(Bab 24)", fillcolor="{MERAH}"];
  log [label="Log + uji otomatis\\n(Bab 40, 44)", shape=note, fillcolor="{ABU}"];
  d   [label="Dokumen toko\\n(dibaca Bab 39)", shape=folder, fillcolor="{ABU}"];
  u -> g1; g1 -> m [label=" ambil &\n simpan fakta"]; g1 -> r; g1 -> t; d -> r;
  m -> p; r -> p; t -> p; p -> l; l -> g2; g2 -> u [label=" jawaban"];
  g2 -> log [style=dashed];
''')

# ================================================================== Bab 32: rahasia model frontier
dot("31-resep-frontier", f'''
  subgraph cluster_pre {{ label="Pretraining"; fontname="DejaVu Sans"; color="#999999"; style="rounded,dashed";
    k [label="1. Komputasi raksasa\\nratusan ribu GPU", fillcolor="{ORANYE}"];
    d [label="2. Data disaring berlapis\\n+ data sintetis diperiksa", fillcolor="{ORANYE}"];
    a [label="3. Arsitektur efisien\\nTransformer + MoE, dsb.", fillcolor="{ORANYE}"];
    s [label="4. Hukum skala\\nbesar model ↔ jumlah data", fillcolor="{ORANYE}"];
    b [label="Model dasar\\n(peniru teks yang sangat pandai)", fillcolor="{BIRU}"];
    k -> b; d -> b; a -> b; s -> b; }}
  subgraph cluster_post {{ label="Pascapelatihan"; fontname="DejaVu Sans"; color="#999999"; style="rounded,dashed";
    p [label="5. SFT + preferensi\\n+ prinsip tertulis (konstitusi)", fillcolor="{UNGU}"];
    r [label="6. RL penalaran\\nhadiah: jawaban benar/salah", fillcolor="{UNGU}"];
    g [label="7. RL agen\\nterminal, kode, browser", fillcolor="{UNGU}"]; }}
  f [label="8. Keluarga model\\nbesar · menengah · kecil", fillcolor="{HIJAU}"];
  e [label="9. Evaluasi, red teaming,\\n& keselamatan", fillcolor="{MERAH}"];
  b -> p -> r -> g -> f;
  f -> e; e -> d [label="  kelemahan →\\n  data & latihan baru", style=dashed];
''')

E_, A_, B_, AL, BE = 1.82, 482.01, 2085.43, 0.3478, 0.3658
Cs = np.logspace(19, 27.2, 60)
def _terbaik(C):
    N = np.logspace(6, 14, 3000); D = C / (6 * N)
    L = E_ + A_ / N**AL + B_ / D**BE
    i = np.argmin(L); return N[i], L[i]
Ls = [_terbaik(C)[1] for C in Cs]
fig, ax = plt.subplots(figsize=(8, 4.3))
ax.plot(Cs, Ls, color=BIRU_M, lw=2.2, label="loss terbaik (alokasi seimbang)")
ax.axhline(E_, color="#999999", ls="--", lw=1.2)
ax.text(1.3e19, E_ + 0.012, "batas bawah E = 1,82 (ketidakpastian alami bahasa)", fontsize=9, color="#555555")
for C, nama in [(1e21, "1e21"), (1e23, "1e23"), (1e25, "1e25"), (9.4e26, "±Astra 9,4e26")]:
    N, L = _terbaik(C)
    ax.scatter([C], [L], color="#d9822b", zorder=3, s=40)
    ukuran = f"±{N/1e12:.1f} T param" if N >= 1e12 else f"±{N/1e9:.0f} M param"
    ax.annotate(f"{nama}\n{ukuran}".replace(".", ","), (C, L), textcoords="offset points",
                xytext=(12, 8), ha="left", fontsize=8.5)
ax.set_xscale("log"); ax.set_ylim(1.75, 2.75); ax.set_xlim(3e18, 3e28)
ax.set_xlabel("komputasi training (operasi, skala log)"); ax.set_ylabel("loss")
ax.set_title("Hukum skala gaya Chinchilla: setiap tambahan 100× komputasi\nmenurunkan loss makin sedikit, tetapi tetap turun", fontsize=10.5)
ax.legend(fontsize=9, loc="upper right"); ax.grid(alpha=0.3)
fig.tight_layout(); simpan(fig, "31-skala-frontier")

fig, axs = plt.subplots(1, 2, figsize=(9, 3.9))
kondisi = ["sebelum\nRL", "denda\nkecil", "tanpa\ndenda", "denda\nbesar"]
token_mudah = [0.79 * 5 + 0.11 * 100 + 0.11 * 600, 0.85 * 5 + 0.13 * 100 + 0.02 * 600,
               0.18 * 5 + 0.56 * 100 + 0.26 * 600, 0.99 * 5 + 0.01 * 100]
token_sulit = [0.79 * 5 + 0.11 * 100 + 0.11 * 600, 0.01 * 100 + 0.99 * 600, 0.99 * 600, 0.01 * 5 + 0.98 * 100]
x = np.arange(4)
axs[0].bar(x - 0.2, token_mudah, 0.4, color="#7fb3d5", label="soal mudah")
axs[0].bar(x + 0.2, token_sulit, 0.4, color="#d9822b", label="soal sulit")
axs[0].set_xticks(x); axs[0].set_xticklabels(kondisi, fontsize=9)
axs[0].set_ylabel("rata-rata token berpikir"); axs[0].legend(fontsize=9)
axs[0].set_title("Berapa lama model berpikir?", fontsize=10.5)
akurasi = [58.6, 89.9, 90.8, 69.8]
bar = axs[1].bar(x, akurasi, color=["#bbbbbb", "#4a90c2", "#4a90c2", "#c0504d"])
for b_, v in zip(bar, akurasi):
    axs[1].text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.1f}%".replace(".", ","), ha="center", fontsize=9)
axs[1].set_xticks(x); axs[1].set_xticklabels(kondisi, fontsize=9); axs[1].set_ylim(0, 105)
axs[1].set_ylabel("akurasi rata-rata (%)"); axs[1].set_title("Seberapa sering benar?", fontsize=10.5)
fig.tight_layout(); simpan(fig, "31-berpikir-adaptif")

dot("31-alur-data", f'''
  w  [label="Halaman web mentah\\n(miliaran)", fillcolor="{ABU}"];
  t  [label="Ambil teks\\nbuang menu & iklan", fillcolor="{BIRU}"];
  l  [label="Kenali bahasa", fillcolor="{BIRU}"];
  dd [label="Hapus duplikat\\npersis & mirip", fillcolor="{BIRU}"];
  q  [label="Saring kualitas\\n(pengklasifikasi)", fillcolor="{BIRU}"];
  sf [label="Saring keamanan\\n& data pribadi", fillcolor="{BIRU}"];
  x  [label="Campuran data\\nweb · buku · kode · matematika\\n+ data sintetis yang diperiksa", fillcolor="{HIJAU}"];
  w -> t -> l -> dd -> q -> sf -> x;
''', "TB")

# ================================================================== Bab 43: AI di ponsel
dot("42-jalur-ponsel", f'''
  a [label="1. Latih / pilih model\\nPyTorch, Hugging Face", fillcolor="{BIRU}"];
  b [label="2. Kecilkan\\nkuantisasi INT8 / 4-bit,\\ndistilasi, pruning", fillcolor="{ORANYE}"];
  c [label="3. Ubah format\\nONNX · LiteRT · GGUF ·\\nCore ML · ExecuTorch", fillcolor="{UNGU}"];
  d [label="4. Runtime di aplikasi\\nONNX Runtime, LiteRT-LM,\\nllama.cpp, Core ML", fillcolor="{HIJAU}"];
  e [label="CPU · GPU · NPU ponsel\\n(berbagi satu RAM)", fillcolor="{ABU}"];
  a -> b -> c -> d -> e;
''', "TB")

dot("42-hibrida", f'''
  u  [label="Pengguna", fillcolor="{ORANYE}"];
  subgraph cluster_hp {{ label="Di HP (offline, privat)"; fontname="DejaVu Sans"; color="#999999"; style="rounded,dashed";
    k [label="Model kecil\\nsuara → teks, foto, saring pesan,\\njawaban singkat", fillcolor="{HIJAU}"];
    r [label="Router\\nmudah? sensitif? ada sinyal?", fillcolor="{BIRU}"]; }}
  s  [label="Server / model besar\\ntugas berat & pengetahuan terbaru", fillcolor="{UNGU}"];
  u -> r; r -> k [label=" mudah /\\n pribadi"]; r -> s [label=" berat\\n (hanya data\\n yang perlu)"];
  j [label="Jawaban ke pengguna", fillcolor="{ORANYE}"]; k -> j; s -> j;
''', "TB")

# ================================================================== Bab 46: keamanan aplikasi AI
dot("45-peta-serangan", f'''
  p  [label="Pengguna / penyerang\\n① prompt injection langsung\\n⑥ banjir permintaan", fillcolor="{ORANYE}"];
  luar [label="Konten luar: email, web, PDF\\n② prompt injection tidak langsung", fillcolor="{MERAH}"];
  data [label="Data latih & model unduhan\\n③ keracunan data\\n④ file model berbahaya", fillcolor="{MERAH}"];
  app [label="Aplikasi + LLM\\n(LLM bukan batas keamanan)", fillcolor="{BIRU}"];
  rag [label="RAG & memori\\n⑤ dokumen orang lain bocor", fillcolor="{UNGU}"];
  alat [label="Alat: email, database, kode\\n⑦ wewenang berlebihan", fillcolor="{UNGU}"];
  out [label="Keluaran: HTML, SQL, tautan\\n⑧ XSS, kebocoran lewat URL", fillcolor="{ABU}"];
  p -> app; luar -> app; data -> app; rag -> app; app -> alat; app -> out;
''', "TB")
