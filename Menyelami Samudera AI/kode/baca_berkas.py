"""Bab 39 - Pembaca berkas universal: mengubah PDF, Word, Excel, PowerPoint, HTML, gambar,
audio, dan video menjadi teks yang siap dibaca LLM (untuk RAG, ringkasan, tanya-jawab).

  python baca_berkas.py --demo            # buat contoh berkas di folder contoh_berkas/, lalu baca semuanya
  python baca_berkas.py laporan.pdf       # baca satu berkas

Butuh (pasang sesuai kebutuhan):
  pip install pypdf python-docx openpyxl python-pptx beautifulsoup4 pandas pillow pytesseract
  OCR   : program Tesseract + data bahasa Indonesia (ind)
  Audio : pip install faster-whisper ; Video: program ffmpeg
"""
import os, sys, subprocess, tempfile, shutil

def potong_teks(teks, ukuran=800, tumpang=100):
    """Potong teks panjang menjadi bagian-bagian (untuk RAG, Bab 20)."""
    bagian, i = [], 0
    while i < len(teks):
        bagian.append(teks[i:i + ukuran]); i += ukuran - tumpang
    return bagian

# ------------------------------------------------------------------ teks & dokumen kantor
def baca_pdf(path):
    from pypdf import PdfReader
    hasil = []
    for no, hal in enumerate(PdfReader(path).pages, 1):
        teks = (hal.extract_text() or "").strip()
        if len(teks) < 20:                                   # halaman hasil pindaian: tidak ada lapisan teks
            teks = ocr_halaman_pdf(path, no)
            hasil.append(f"[Halaman {no} - hasil OCR]\n{teks}")
        else:
            hasil.append(f"[Halaman {no}]\n{teks}")
    return "\n\n".join(hasil)

def ocr_halaman_pdf(path, no):
    if not shutil.which("pdftoppm"):
        return "(halaman berupa gambar; pasang poppler + Tesseract untuk OCR)"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-r", "200", "-f", str(no), "-l", str(no), "-png", path, f"{tmp}/h"], check=True)
        gambar = sorted(os.listdir(tmp))[0]
        return baca_gambar(os.path.join(tmp, gambar))

def baca_docx(path):
    import docx
    d = docx.Document(path)
    bagian = [p.text for p in d.paragraphs if p.text.strip()]
    for t, tabel in enumerate(d.tables, 1):
        baris = [" | ".join(sel.text.strip() for sel in r.cells) for r in tabel.rows]
        bagian.append(f"[Tabel {t}]\n" + "\n".join(baris))
    return "\n".join(bagian)

def baca_pptx(path):
    from pptx import Presentation
    hasil = []
    for no, slide in enumerate(Presentation(path).slides, 1):
        teks = [s.text_frame.text for s in slide.shapes if s.has_text_frame and s.text_frame.text.strip()]
        catatan = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        hasil.append(f"[Slide {no}] " + " / ".join(teks) + (f"\n  Catatan pembicara: {catatan}" if catatan else ""))
    return "\n".join(hasil)

def baca_tabel(path):
    """Tabel besar TIDAK dikirim utuh ke LLM: kirim skema, ringkasan, dan contoh baris."""
    import pandas as pd
    df = pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)
    ringkas = [f"Tabel {len(df)} baris × {len(df.columns)} kolom.",
               "Kolom: " + ", ".join(f"{k} ({t})" for k, t in df.dtypes.astype(str).items()),
               "Contoh 3 baris pertama:\n" + df.head(3).to_string(index=False)]
    angka = df.select_dtypes("number")
    if not angka.empty:
        ringkas.append("Statistik kolom angka:\n" + angka.describe().loc[["mean", "min", "max"]].round(1).to_string())
    return "\n".join(ringkas)

def baca_html(path):
    from bs4 import BeautifulSoup
    sup = BeautifulSoup(open(path, encoding="utf-8").read(), "html.parser")
    for tag in sup(["script", "style", "nav", "footer", "header"]):     # buang bagian yang bukan isi
        tag.decompose()
    return "\n".join(baris.strip() for baris in sup.get_text("\n").splitlines() if baris.strip())

# ------------------------------------------------------------------ gambar, audio, video
def baca_gambar(path):
    """OCR: membaca TULISAN di gambar. Untuk memahami ISI gambar (bukan tulisan), pakai VLM (Bab 38)."""
    try:
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(path), lang="ind+eng").strip()
    except Exception as e:
        return f"(OCR tidak tersedia: {e.__class__.__name__}; pasang Tesseract + data bahasa 'ind')"

def baca_audio(path, model="small"):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return "(transkripsi butuh: pip install faster-whisper)"
    segmen, _ = WhisperModel(model, device="cpu", compute_type="int8").transcribe(path, language="id", vad_filter=True)
    return "\n".join(f"[{s.start:6.1f}s] {s.text.strip()}" for s in segmen)

def baca_video(path, tiap_detik=2):
    """Video = suara + gambar. Ambil suara -> transkrip; ambil 1 frame tiap N detik -> OCR teks di layar."""
    if not shutil.which("ffmpeg"):
        return "(butuh program ffmpeg)"
    hasil = []
    with tempfile.TemporaryDirectory() as tmp:
        audio = os.path.join(tmp, "suara.wav")
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", audio])
        if r.returncode == 0 and os.path.exists(audio):
            hasil.append("[Transkrip suara]\n" + baca_audio(audio))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"fps=1/{tiap_detik}",
                        os.path.join(tmp, "f%03d.png")], check=True)
        sebelumnya = None
        hasil.append(f"[Teks di layar, dicek tiap {tiap_detik} detik]")
        for i, f in enumerate(sorted(x for x in os.listdir(tmp) if x.endswith(".png"))):
            teks = " ".join(baca_gambar(os.path.join(tmp, f)).split())
            if teks and teks != sebelumnya:                       # hanya catat jika tulisan di layar berubah
                hasil.append(f"  {i * tiap_detik:4d}s: {teks}")
                sebelumnya = teks
    return "\n".join(hasil)

PEMBACA = {".pdf": baca_pdf, ".docx": baca_docx, ".pptx": baca_pptx, ".csv": baca_tabel, ".xlsx": baca_tabel,
           ".html": baca_html, ".htm": baca_html, ".png": baca_gambar, ".jpg": baca_gambar, ".jpeg": baca_gambar,
           ".mp3": baca_audio, ".wav": baca_audio, ".m4a": baca_audio, ".mp4": baca_video, ".mkv": baca_video,
           ".txt": lambda p: open(p, encoding="utf-8").read(), ".md": lambda p: open(p, encoding="utf-8").read()}

def baca(path):
    ext = os.path.splitext(path)[1].lower()
    if ext not in PEMBACA:
        return f"(format {ext} belum didukung)"
    return PEMBACA[ext](path)

# ------------------------------------------------------------------ demo: buat contoh berkas
def buat_contoh(folder):
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(folder, exist_ok=True)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    def gambar_teks(baris, path, ukuran=(1000, 300)):
        img = Image.new("RGB", ukuran, "white"); d = ImageDraw.Draw(img)
        for i, b in enumerate(baris):
            d.text((40, 40 + i * 60), b, fill="black", font=font)
        img.save(path); return img

    import docx
    dok = docx.Document(); dok.add_heading("SOP Retur Barang", 1)
    dok.add_paragraph("Retur diterima maksimal 7 hari setelah barang diterima, wajib menyertakan video unboxing.")
    t = dok.add_table(rows=3, cols=2)
    for r, (a, b) in enumerate([("Kondisi", "Ongkir retur"), ("Barang rusak", "Ditanggung toko"), ("Salah pesan", "Ditanggung pembeli")]):
        t.cell(r, 0).text, t.cell(r, 1).text = a, b
    dok.save(f"{folder}/sop_retur.docx")

    import pandas as pd
    pd.DataFrame({"tanggal": pd.date_range("2025-03-01", periods=30).astype(str),
                  "produk": ["Kopi Gayo", "Kopi Toraja", "Teh Melati"] * 10,
                  "terjual": [12, 8, 5, 15, 9, 4, 20, 11, 6, 18] * 3,
                  "harga": [95000, 105000, 45000] * 10}).to_excel(f"{folder}/penjualan.xlsx", index=False)

    from pptx import Presentation
    pr = Presentation()
    for judul, isi in [("Rencana Promo Ramadan", "Diskon 15% untuk paket hampers"), ("Target", "Penjualan naik 40%")]:
        s = pr.slides.add_slide(pr.slide_layouts[1]); s.shapes.title.text = judul; s.placeholders[1].text = isi
    pr.slides[0].notes_slide.notes_text_frame.text = "Tekankan bahwa stok hampers terbatas."
    pr.save(f"{folder}/promo.pptx")

    from reportlab.pdfgen import canvas
    c = canvas.Canvas(f"{folder}/katalog.pdf")
    c.drawString(72, 750, "Katalog Toko Kopi Nusantara"); c.drawString(72, 730, "Kopi Gayo 250 g - Rp95.000")
    c.showPage()                                                   # halaman 2: hanya gambar (seperti hasil pindaian)
    gambar_teks(["Kopi Toraja 250 g - Rp105.000", "Teh Melati 100 g - Rp45.000"], f"{folder}/_pindaian.png")
    c.drawImage(f"{folder}/_pindaian.png", 40, 500, width=500, height=150); c.save()
    os.remove(f"{folder}/_pindaian.png")

    open(f"{folder}/halaman_web.html", "w", encoding="utf-8").write(
        "<html><head><style>p{color:red}</style><script>var iklan=1;</script></head><body>"
        "<nav>Beranda | Produk | Kontak</nav><h1>Cara Menyeduh V60</h1><p>Gunakan air 92 derajat Celsius.</p>"
        "<p>Rasio kopi dan air 1:15.</p><footer>Hak cipta 2025</footer></body></html>")

    gambar_teks(["STRUK BELANJA", "Kopi Gayo x2  Rp190.000", "TOTAL Rp190.000"], f"{folder}/struk.png", (1000, 260))

    if shutil.which("ffmpeg"):                                    # video 6 detik: 3 "slide" @2 detik + nada
        with tempfile.TemporaryDirectory() as tmp:
            for i, teks in enumerate(["Langkah 1: Giling kopi", "Langkah 2: Tuang air", "Langkah 3: Sajikan"]):
                gambar_teks([teks], f"{tmp}/s{i}.png", (960, 540))
                for k in range(2):
                    shutil.copy(f"{tmp}/s{i}.png", f"{tmp}/f{i*2+k:03d}.png")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "1", "-i", f"{tmp}/f%03d.png",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-shortest",
                            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", "10",
                            f"{folder}/tutorial.mp4"], check=True)

if __name__ == "__main__":
    if "--demo" in sys.argv:
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contoh_berkas")
        buat_contoh(folder)
        for nama in sorted(os.listdir(folder)):
            print(f"\n==================== {nama} ====================")
            print(baca(os.path.join(folder, nama)))
    elif len(sys.argv) > 1:
        teks = baca(sys.argv[1])
        print(teks)
        print(f"\n({len(teks)} karakter, {len(potong_teks(teks))} potongan untuk RAG)")
    else:
        print(__doc__)
