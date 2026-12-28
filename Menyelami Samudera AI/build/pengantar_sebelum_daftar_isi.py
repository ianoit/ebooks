"""Memindahkan halaman daftar isi (nav) EPUB ke setelah kata pengantar (bab pertama)."""
import sys, zipfile, shutil, os

jalur = sys.argv[1]
sementara = jalur + ".tmp"
with zipfile.ZipFile(jalur) as zin, zipfile.ZipFile(sementara, "w") as zout:
    for info in zin.infolist():
        data = zin.read(info.filename)
        if info.filename.endswith("content.opf"):
            teks = data.decode("utf-8")
            nav = '    <itemref idref="nav" />\n'
            pertama = '    <itemref idref="ch001_xhtml" />\n'
            assert nav in teks and pertama in teks, "struktur spine tidak dikenali"
            teks = teks.replace(nav, "").replace(pertama, pertama + nav)
            data = teks.encode("utf-8")
        tipe = zipfile.ZIP_STORED if info.filename == "mimetype" else zipfile.ZIP_DEFLATED
        zout.writestr(info, data, compress_type=tipe)
shutil.move(sementara, jalur)
