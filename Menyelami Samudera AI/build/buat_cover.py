"""
Membuat sampul buku "Menyelami Samudera AI" (gambar/cover.png, rasio A4).
Konsep: laut dalam. Makin ke bawah, makin dalam materinya; partikel bercahaya
di kedalaman membentuk jaringan saraf. Penanda kedalaman di kiri = tahapan belajar.
Butuh: pip install cairocffi
"""
import math, random, os
import cairocffi as cairo

W, H = 1654, 2339                     # A4 pada 200 dpi
OUT = os.path.join(os.path.dirname(__file__), "..", "gambar", "cover.png")
random.seed(11)

s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
c = cairo.Context(s)

# ---------- 1. Air laut: gradasi dari permukaan ke palung ----------
g = cairo.LinearGradient(0, 0, 0, H)
for pos, (r, gr, b) in [(0.00, (0.16, 0.62, 0.74)), (0.12, (0.06, 0.42, 0.60)), (0.33, (0.03, 0.22, 0.40)),
                        (0.58, (0.01, 0.09, 0.20)), (0.82, (0.005, 0.035, 0.09)), (1.00, (0.0, 0.012, 0.04))]:
    g.add_color_stop_rgb(pos, r, gr, b)
c.set_source(g); c.paint()

# ---------- 2. Berkas cahaya matahari dari permukaan ----------
for _ in range(9):
    x0 = random.uniform(0.05, 0.95) * W
    lebar_atas = random.uniform(30, 90)
    lebar_bawah = lebar_atas * random.uniform(4, 7)
    miring = random.uniform(-0.25, 0.15) * W
    panjang = random.uniform(0.45, 0.75) * H
    c.move_to(x0 - lebar_atas / 2, 0); c.line_to(x0 + lebar_atas / 2, 0)
    c.line_to(x0 + miring + lebar_bawah / 2, panjang); c.line_to(x0 + miring - lebar_bawah / 2, panjang)
    c.close_path()
    rg = cairo.LinearGradient(0, 0, 0, panjang)
    a = random.uniform(0.05, 0.11)
    rg.add_color_stop_rgba(0, 0.85, 0.97, 1, a); rg.add_color_stop_rgba(1, 0.85, 0.97, 1, 0)
    c.set_source(rg); c.fill()

# riak permukaan
for i in range(5):
    y = 18 + i * 14
    c.move_to(0, y)
    for x in range(0, W + 20, 20):
        c.line_to(x, y + 5 * math.sin(x / 70 + i * 1.7))
    c.set_source_rgba(1, 1, 1, 0.10 - i * 0.015); c.set_line_width(3); c.stroke()

# ---------- 3. Salju laut (partikel kecil melayang) ----------
for _ in range(700):
    x, y = random.uniform(0, W), random.uniform(0, H)
    r = random.uniform(0.6, 2.2)
    c.arc(x, y, r, 0, 2 * math.pi)
    c.set_source_rgba(0.75, 0.92, 1, random.uniform(0.08, 0.35) * (0.5 + y / H)); c.fill()

# ---------- 4. Gelembung naik di bagian atas ----------
for _ in range(38):
    x = random.uniform(0.08, 0.92) * W
    y = random.uniform(0.04, 0.42) * H
    r = random.uniform(3, 15)
    c.arc(x, y, r, 0, 2 * math.pi)
    c.set_source_rgba(1, 1, 1, 0.22); c.set_line_width(1.6); c.stroke()
    c.arc(x - r * 0.35, y - r * 0.35, r * 0.25, 0, 2 * math.pi)
    c.set_source_rgba(1, 1, 1, 0.35); c.fill()

# ---------- 5. Jaringan saraf bercahaya di kedalaman ----------
baris_y = [1190, 1410, 1630, 1850, 2065]
jumlah = [3, 5, 6, 5, 3]
x_min, x_max = 470, 1530
lapisan = []
for y, n in zip(baris_y, jumlah):
    xs = [x_min + (x_max - x_min) * (i + 0.5) / n + random.uniform(-25, 25) for i in range(n)]
    lapisan.append([(x, y + random.uniform(-30, 30)) for x in xs])

def warna(k):            # makin dalam: dari toska ke ungu bioluminesens
    t = k / (len(lapisan) - 1)
    return (0.25 + 0.45 * t, 0.95 - 0.35 * t, 1.0)

for k, (a, b) in enumerate(zip(lapisan, lapisan[1:])):
    for p in a:
        for q in b:
            lg = cairo.LinearGradient(p[0], p[1], q[0], q[1])
            r1, g1, b1 = warna(k); r2, g2, b2 = warna(k + 1)
            lg.add_color_stop_rgba(0, r1, g1, b1, 0.30); lg.add_color_stop_rgba(1, r2, g2, b2, 0.30)
            c.move_to(*p)
            c.curve_to(p[0], (p[1] + q[1]) / 2, q[0], (p[1] + q[1]) / 2, q[0], q[1])
            c.set_source(lg); c.set_line_width(1.6); c.stroke()

for k, lap in enumerate(lapisan):
    r_, g_, b_ = warna(k)
    for (x, y) in lap:
        for rad, alpha in [(70, 0.10), (38, 0.20)]:           # cahaya pendar
            rg = cairo.RadialGradient(x, y, 0, x, y, rad)
            rg.add_color_stop_rgba(0, r_, g_, b_, alpha); rg.add_color_stop_rgba(1, r_, g_, b_, 0)
            c.set_source(rg); c.arc(x, y, rad, 0, 2 * math.pi); c.fill()
        rg = cairo.RadialGradient(x, y, 0, x, y, 13)
        rg.add_color_stop_rgba(0, 1, 1, 1, 1); rg.add_color_stop_rgba(0.5, r_, g_, b_, 1); rg.add_color_stop_rgba(1, r_, g_, b_, 0.0)
        c.set_source(rg); c.arc(x, y, 13, 0, 2 * math.pi); c.fill()

# ---------- 6. Penanda kedalaman (tahapan belajar) ----------
gx = 92
c.set_source_rgba(1, 1, 1, 0.35); c.set_line_width(2)
c.move_to(gx, 1120); c.line_to(gx, 2140); c.stroke()
for y in range(1120, 2141, 30):
    c.move_to(gx - 8, y); c.line_to(gx, y); c.set_line_width(1); c.stroke()
label = [("200 m", "Dasar & ML"), ("1.000 m", "Deep Learning"), ("4.000 m", "Transformer & LLM"),
         ("8.000 m", "Fine-tuning & RAG"), ("11.000 m", "AI Generatif")]
for (y, (kd, teks)), lap in zip(zip([l[0][1] for l in lapisan], label), lapisan):
    y = baris_y[label.index((kd, teks))]
    c.set_source_rgba(1, 1, 1, 0.75); c.set_line_width(2)
    c.move_to(gx - 16, y); c.line_to(gx + 16, y); c.stroke()
    c.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); c.set_font_size(27)
    c.set_source_rgba(0.6, 0.95, 1, 0.9); c.move_to(gx + 28, y - 6); c.show_text(kd)
    c.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); c.set_font_size(25)
    c.set_source_rgba(1, 1, 1, 0.72); c.move_to(gx + 28, y + 26); c.show_text(teks)

# ---------- 7. Judul ----------
def teks_tengah(t, y, keluarga, ukuran, rgba, tebal=False, spasi=0, maks=None):
    c.select_font_face(keluarga, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if tebal else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(ukuran)
    lebar = sum(c.text_extents(ch)[4] for ch in t) + spasi * (len(t) - 1)
    if maks and lebar > maks:
        return teks_tengah(t, y, keluarga, ukuran * maks / lebar, rgba, tebal, spasi * maks / lebar)
    x = (W - lebar) / 2
    for ch in t:
        # bayangan lembut agar terbaca di atas cahaya
        c.set_source_rgba(0, 0.05, 0.12, 0.35); c.move_to(x + 3, y + 4); c.show_text(ch)
        c.set_source_rgba(*rgba); c.move_to(x, y); c.show_text(ch)
        x += c.text_extents(ch)[4] + spasi
    return ukuran

teks_tengah("MENYELAMI", 330, "Inter Display Light", 96, (1, 1, 1, 0.95), spasi=26, maks=1300)
teks_tengah("SAMUDERA", 560, "Inter Display Black", 250, (1, 1, 1, 1), maks=1400)
# "AI" besar dengan gradasi cahaya
c.select_font_face("Inter Display Black", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL); c.set_font_size(330)
ext = c.text_extents("AI"); x = (W - ext[4]) / 2; y = 870
c.set_source_rgba(0, 0.05, 0.12, 0.35); c.move_to(x + 4, y + 6); c.show_text("AI")
c.move_to(x, y); c.text_path("AI")
gg = cairo.LinearGradient(0, y - ext[3], 0, y)
gg.add_color_stop_rgb(0, 0.85, 1, 1); gg.add_color_stop_rgb(1, 0.30, 0.85, 1)
c.set_source(gg); c.fill()

# garis pemisah tipis
c.set_source_rgba(1, 1, 1, 0.5); c.set_line_width(2)
c.move_to(W / 2 - 110, 935); c.line_to(W / 2 + 110, 935); c.stroke()

# subjudul (dua baris)
for i, baris in enumerate(["Panduan belajar AI secara mendalam, dari dasar hingga mahir",
                           "Membuat model · Fine-tuning · RAG · AI Agent · AI Generatif"]):
    teks_tengah(baris, 1000 + i * 52, "Inter Light" if i == 0 else "Inter", 36 if i == 0 else 31,
                (1, 1, 1, 0.92 if i == 0 else 0.75), maks=1350)

# ---------- 8. Kaki sampul ----------
c.set_source_rgba(1, 1, 1, 0.25); c.set_line_width(1.5)
c.move_to(140, 2190); c.line_to(W - 140, 2190); c.stroke()
teks_tengah("Disusun bersama Claude  ·  Edisi Desember 2026", 2250, "Inter", 32, (1, 1, 1, 0.8), spasi=1)

s.write_to_png(OUT)
print("Sampul tersimpan:", OUT)
