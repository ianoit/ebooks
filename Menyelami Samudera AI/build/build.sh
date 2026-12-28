#!/usr/bin/env bash
# Membangun PDF & EPUB dari semua bab Markdown.
# Butuh: pandoc, xelatex (TeX Live), font DejaVu, graphviz + matplotlib (untuk gambar).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="Menyelami-Samudera-AI"
PENGANTAR="markdown/00-0-kata-pengantar.md"
FILES=$(ls markdown/*.md | sort | grep -v "00-0-kata-pengantar")

# 1. Buat ulang semua diagram & grafik (opsional: lewati dengan SKIP_GAMBAR=1)
[ "${SKIP_GAMBAR:-0}" = "1" ] || { python3 build/buat_gambar.py > /dev/null; python3 build/buat_cover.py > /dev/null; }

# 2. EPUB — gambar otomatis menyesuaikan lebar layar
pandoc build/metadata.yaml "$PENGANTAR" $FILES -o "$OUT.epub" \
  --resource-path=markdown:. --toc --toc-depth=2 --split-level=1 \
  --highlight-style=tango --css=build/epub.css \
  --epub-cover-image=gambar/cover.png
# Kata pengantar diletakkan sebelum halaman daftar isi
python3 build/pengantar_sebelum_daftar_isi.py "$OUT.epub"

# 3. PDF — gambar dibatasi maksimal selebar & setinggi halaman
#    Kata pengantar disisipkan sebelum daftar isi
pandoc "$PENGANTAR" -t latex --top-level-division=chapter -o build/pengantar.tex
pandoc build/metadata.yaml $FILES -o "isi.pdf" -B build/pengantar.tex \
  --resource-path=markdown:. --pdf-engine=xelatex --toc --toc-depth=2 \
  --highlight-style=tango -H build/header.tex \
  -V documentclass=report -V papersize=a4 -V fontsize=11pt \
  -V geometry:margin=2.3cm -V mainfont="DejaVu Serif" -V sansfont="DejaVu Sans" \
  -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.82" \
  -V colorlinks=true -V linkcolor=blue -V urlcolor=blue -V toccolor=black
# 4. Sampul sebagai halaman pertama PDF (ukuran A4)
img2pdf --pagesize A4 --imgsize A4 gambar/cover.png -o sampul.pdf
pdfunite sampul.pdf isi.pdf "$OUT.pdf" && rm -f sampul.pdf isi.pdf build/pengantar.tex
echo "Selesai: $OUT.pdf dan $OUT.epub"
