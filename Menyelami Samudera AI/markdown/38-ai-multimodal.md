# Bab 38 — AI Multimodal: Melihat, Membaca Dokumen, dan Merangkai Semuanya

> **Tingkat:** Menengah · **Prasyarat:** Bab 9, 33 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** tidak

**Multimodal** berarti AI yang bisa bekerja dengan lebih dari satu jenis data: teks, gambar, suara, video, bahkan model 3D. Bab ini melengkapi bab-bab sebelumnya dengan kemampuan **memahami** gambar dan dokumen, lalu diakhiri dengan proyek yang **menggabungkan semua kemampuan generatif** menjadi satu sistem.

## 38.1 Gambaran besar: satu ruang makna untuk semua

![Model multimodal memetakan berbagai jenis data ke ruang makna bersama, lalu bisa menghasilkan jenis data apa pun](../gambar/23-peta-multimodal.png)

Ide utamanya: setiap jenis data diubah menjadi **vektor/token** di ruang makna yang sama (Bab 12, 19). Gambar kucing dan kata "kucing" letaknya saling berdekatan. Contoh terkenal adalah **CLIP**, yang dilatih dengan ratusan juta pasangan gambar + keterangan, sehingga bisa mencocokkan gambar dengan teks.

Ringkasan semua kemampuan yang telah dibahas:

| Masukan → Keluaran | Nama tugas | Bab |
|---|---|---|
| Teks → teks | Chat, ringkasan, terjemahan | 13, 18 |
| Teks → gambar | Text-to-image | 33 |
| Teks → suara/musik | TTS, musik generatif | 34 |
| Suara → teks | ASR | 34 |
| Teks/gambar → video | Text/image-to-video | 35 |
| Teks → kode / query | Code generation, Text-to-SQL | 36, 37 |
| **Gambar/dokumen → teks** | Vision-language, OCR, ekstraksi dokumen | **38 (bab ini)** |
| **Gambar → kotak/area objek** | Deteksi & segmentasi | **9, 38** |
| **Teks/gambar → 3D** | Generasi 3D | **38** |

## 38.2 Vision-Language Model (VLM): AI yang bisa "melihat"

VLM menggabungkan **vision encoder** (yang mengubah gambar menjadi token-token visual) dengan **LLM**. Hasilnya, kamu bisa mengirim gambar dan bertanya tentangnya.

Kegunaan praktis:

- Membaca nota, kuitansi, dan formulir. (Untuk verifikasi identitas atau keaslian dokumen resmi, gunakan sistem khusus, jangan hanya VLM.)
- Menjelaskan grafik, diagram, dan tangkapan layar pesan error.
- Mendeskripsikan foto untuk penyandang tunanetra (*alt text*).
- Memeriksa kualitas produk dari foto, membaca meteran, menghitung stok di rak.
- Mengubah foto papan tulis atau catatan tangan menjadi teks yang rapi.

### Praktik: bertanya tentang gambar
Dengan model lokal via Ollama (misalnya keluarga `qwen2.5vl`, `llama3.2-vision`, `gemma3`, atau model vision lain yang tersedia) dengan format API yang kompatibel dengan OpenAI:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
b64 = base64.b64encode(open("nota_belanja.jpg", "rb").read()).decode()

resp = client.chat.completions.create(
    model="qwen2.5vl:7b",                  # pilih model vision yang sudah kamu pull
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "Apa saja barang di nota ini beserta harganya? Berapa totalnya?"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]}],
    temperature=0,
)
print(resp.choices[0].message.content)
```

Format yang sama (pesan berisi teks + gambar) dipakai oleh banyak API LLM komersial, dengan sedikit perbedaan pada nama kolomnya (field). Lihat dokumentasi penyedia yang kamu pakai.

## 38.3 Praktik: ekstraksi dokumen menjadi data terstruktur

Gabungkan VLM dengan teknik output JSON (Bab 18):

```python
import json
PROMPT = """Ekstrak data dari gambar invoice ini ke JSON dengan skema:
{"nomor_invoice": str, "tanggal": "YYYY-MM-DD", "nama_penjual": str,
 "item": [{"nama": str, "jumlah": int, "harga_satuan": int}], "total": int}
Gunakan null jika tidak terbaca. Keluarkan HANYA JSON."""

resp = client.chat.completions.create(model="qwen2.5vl:7b", temperature=0, messages=[{"role": "user", "content": [
    {"type": "text", "text": PROMPT},
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
data = json.loads(resp.choices[0].message.content.strip().strip("`").removeprefix("json"))

# VALIDASI: jangan percaya begitu saja — cek apakah total cocok dengan jumlah item
hitung = sum(i["jumlah"] * i["harga_satuan"] for i in data["item"])
if hitung != data["total"]:
    print(f"PERINGATAN: total {data['total']} ≠ hasil hitung {hitung}. Perlu dicek manusia.")
```

Pola **ekstrak → validasi otomatis → antrean pemeriksaan manusia untuk yang meragukan** adalah cara standar untuk memproses ribuan dokumen dengan aman.

Alternatif khusus untuk dokumen: alat OCR dan pengurai dokumen seperti **Tesseract**, **PaddleOCR**, **docling**, **marker** (PDF → Markdown), yang hasilnya bisa diteruskan ke LLM teks biasa atau ke RAG (Bab 20).

## 38.4 Deteksi dan segmentasi objek

Untuk tugas "di mana posisi objeknya?" yang membutuhkan kecepatan tinggi (kamera CCTV, robot, penghitung kendaraan), model visi khusus masih lebih cocok daripada VLM.

```python
# pip install ultralytics
from ultralytics import YOLO
model = YOLO("yolo11n.pt")                 # model kecil, cepat, bisa di CPU (nama versi bisa berbeda)
hasil = model("jalan_raya.jpg")
for kotak in hasil[0].boxes:
    print(model.names[int(kotak.cls)], f"{float(kotak.conf):.2f}", kotak.xyxy.tolist())
hasil[0].save("hasil_deteksi.jpg")         # gambar dengan kotak-kotak objek
```

- **Deteksi** (YOLO, RT-DETR): kotak penanda + label ("mobil 0.92").
- **Segmentasi** (SAM / Segment Anything): batas objek hingga tingkat piksel; berguna untuk memotong latar belakang atau inpainting (Bab 33).
- **Open-vocabulary detection** (Grounding DINO, OWL-ViT): mendeteksi objek berdasarkan deskripsi teks bebas ("helm kuning").
- Fine-tuning YOLO untuk objekmu sendiri (misalnya jenis kerusakan jalan) cukup dengan beberapa ratus gambar berlabel.

## 38.5 Generasi 3D dan lainnya

- **Gambar/teks → model 3D**: beberapa model terbuka bisa membuat mesh 3D dari satu foto, berguna untuk prototipe game, e-commerce, dan cetak 3D.
- **Gaussian splatting / NeRF**: merekonstruksi adegan 3D dari kumpulan foto/video ponsel.
- **Data sintetis**: memakai AI generatif untuk membuat data latih tambahan (gambar cacat produk yang langka, percakapan pelanggan fiktif). Selalu campur dengan data nyata dan periksa kualitasnya.
- **Robotika dan model aksi**: model yang menerima gambar kamera dan instruksi, lalu menghasilkan gerakan robot (*vision-language-action*).

## 38.6 Proyek penutup: pembuat video edukasi otomatis

Gabungkan semua kemampuan generatif menjadi satu sistem: dari satu **topik**, hasilkan **video edukasi yang lengkap** dengan narasi, gambar, musik, dan subtitle.

![Alur pembuat video edukasi otomatis: naskah, gambar, narasi, dan musik dirakit menjadi video](../gambar/19-pipeline-konten.png)

Kerangka kode (setiap fungsi memakai teknik dari bab yang disebutkan):

```python
import json, subprocess

def tulis_naskah(topik):                       # Bab 18 — LLM + output JSON
    prompt = f"""Buat naskah video edukasi 45 detik tentang "{topik}" untuk siswa SMP.
    Keluarkan JSON: {{"judul": str, "adegan": [{{"narasi": str, "prompt_gambar": str}}]}}
    5 adegan, narasi maks 20 kata, prompt_gambar dalam bahasa Inggris, gaya ilustrasi flat yang konsisten."""
    return json.loads(panggil_llm(prompt))

def buat_gambar(prompt, path):                 # Bab 33 — diffusers
    pipe(prompt=prompt, num_inference_steps=1, guidance_scale=0.0).images[0].save(path)

def buat_narasi(teks, path):                   # Bab 34 — MMS-TTS bahasa Indonesia
    ...  # lihat Bab 34.6

def buat_klip(gambar, suara, path):            # Bab 35 — ffmpeg zoompan
    durasi = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                            "-of", "csv=p=0", suara]).decode())
    subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", gambar, "-i", suara, "-vf",
                    "scale=3840:-2,zoompan=z='min(zoom+0.0008,1.15)':d=1000:s=1920x1080:fps=25",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", str(durasi + 0.5), path], check=True)

naskah = tulis_naskah("bagaimana gunung berapi terbentuk")
klip = []
for i, a in enumerate(naskah["adegan"]):
    buat_gambar(a["prompt_gambar"], f"g{i}.png")
    buat_narasi(a["narasi"], f"n{i}.wav")
    buat_klip(f"g{i}.png", f"n{i}.wav", f"k{i}.mp4"); klip.append(f"k{i}.mp4")
open("daftar.txt", "w").write("".join(f"file '{k}'\n" for k in klip))
subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "daftar.txt", "-c", "copy", "video.mp4"], check=True)
# + musik latar & subtitle: lihat Bab 35.4
```

Tambahkan **evaluasi** (Bab 40): minta VLM memeriksa apakah setiap gambar sesuai narasinya, dan minta LLM memeriksa kebenaran fakta naskah, lalu tandai yang perlu dicek manusia.

## 38.7 Memilih alat yang tepat

| Kebutuhan | Pilihan praktis |
|---|---|
| Kualitas terbaik, cepat jadi | API model komersial (teks, gambar, video, suara) |
| Privasi / offline / gratis | Model terbuka lokal: Ollama (teks & vision), diffusers (gambar & video), Whisper & MMS (suara) |
| Tanpa coding | ComfyUI (gambar/video), aplikasi chat AI dengan unggah gambar/dokumen |
| Skala besar & stabil | Server inferensi (vLLM, Bab 42) + antrean pekerjaan + monitoring |

## 38.8 Bagaimana CLIP belajar menghubungkan gambar dan teks?

CLIP (dan banyak model penglihatan-bahasa lain) dilatih dengan **contrastive learning**, cara yang sama seperti model embedding teks (Bab 19.8), tetapi kini pasangannya adalah **gambar dan keterangannya**.

1. Kumpulkan ratusan juta pasangan (gambar, keterangan) dari internet. Misalnya foto kucing dengan keterangan "kucing oranye tidur di sofa".
2. Ada dua encoder: **encoder gambar** (CNN atau Vision Transformer) dan **encoder teks** (Transformer). Keduanya menghasilkan vektor dengan panjang yang sama.
3. Dalam satu batch berisi N pasangan, hitung kemiripan setiap gambar dengan **setiap** teks → tabel N × N.
4. Latih agar angka di **diagonal** (pasangan yang benar) tinggi, dan angka lainnya rendah.

```
               teks1   teks2   teks3
   gambar1   [ 0,92    0,10    0,05 ]   ← tinggi di diagonal
   gambar2   [ 0,08    0,88    0,12 ]
   gambar3   [ 0,03    0,15    0,90 ]
```

Hasilnya, gambar dan teks bermakna sama berada berdekatan di satu ruang vektor. Dari sinilah muncul kemampuan **zero-shot**: mengklasifikasikan gambar ke kategori yang tidak pernah dilatih secara khusus, cukup dengan menuliskan nama kategorinya.

```python
# pip install transformers pillow torch
from transformers import pipeline
klasifikasi = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
hasil = klasifikasi("foto_makanan.jpg",
                    candidate_labels=["a photo of rendang", "a photo of fried rice",
                                      "a photo of satay", "a photo of meatball soup"])
for h in hasil:
    print(f"{h['label']:30s} {h['score']:.1%}")
```

Catatan:

- Kalimat seperti `"a photo of ..."` biasanya memberi hasil lebih baik daripada nama kategori saja, karena mirip dengan keterangan foto yang dipakai saat training.
- Model CLIP asli dilatih terutama dengan teks bahasa Inggris. Untuk label berbahasa Indonesia, gunakan model CLIP multibahasa.
- Selain klasifikasi, embedding CLIP bisa dipakai untuk **mencari gambar dengan kalimat** (simpan embedding semua foto di vector database, Bab 19).

## 38.9 Studi kasus: membaca struk belanja menjadi data

**Tujuan:** foto struk belanja → data JSON (nama toko, tanggal, daftar barang, total) untuk aplikasi pencatat pengeluaran.

**Pendekatan 1 — VLM langsung** (Bab 38.2): kirim foto ke model penglihatan-bahasa dengan prompt dan skema JSON.
```
Baca struk ini. Keluarkan JSON dengan skema:
{"toko": str, "tanggal": "YYYY-MM-DD", "barang": [{"nama": str, "jumlah": int, "harga": int}], "total": int}
Jika sebuah nilai tidak terbaca, isi null. Jangan menebak.
```

**Pendekatan 2 — OCR + LLM:** OCR (misalnya Tesseract atau PaddleOCR) mengambil teks, lalu LLM menyusunnya menjadi JSON. Lebih ringan dan cocok untuk model lokal kecil, tetapi tata letak bisa hilang.

**Validasi otomatis (wajib):**

- Jumlah `harga × jumlah` semua barang harus mendekati `total` (toleransi diskon/pajak).
- Tanggal harus valid dan tidak di masa depan.
- Jika validasi gagal, tandai untuk diperiksa manusia, jangan disimpan diam-diam.

**Evaluasi:** siapkan 50 foto struk dengan data yang diketik manual. Ukur akurasi **per kolom** (toko, tanggal, total), karena biasanya yang paling penting adalah total dan tanggal.

**Privasi:** struk bisa berisi nomor kartu (sebagian) atau nama. Jika memakai layanan cloud, pastikan pengguna setuju; jika bisa, jalankan model secara lokal (Bab 16).

## Latihan Bab 38

1. Foto 5 nota belanja, ekstrak ke JSON dengan VLM, lalu hitung berapa yang total-nya lolos validasi.
2. Jalankan YOLO pada foto jalan di sekitarmu. Hitung jumlah kendaraan per jenis.
3. Bangun pembuat video edukasi otomatis (38.6) untuk satu topik pelajaran sekolah. Catat bagian mana yang paling sering perlu diperbaiki manusia.
4. Jalankan kode zero-shot 36.8 dengan 10 foto makanan. Bandingkan hasil label `"rendang"` dengan `"a photo of rendang"`.

**Intinya Bab 38:** AI multimodal memetakan teks, gambar, suara, dan video ke ruang makna yang sama. VLM membuat AI bisa membaca gambar dan dokumen, sedangkan model visi khusus menangani deteksi yang cepat. Manfaat terbesar muncul saat kemampuan-kemampuan ini digabungkan menjadi satu alur kerja (pipeline) yang dilengkapi validasi dan pengawasan manusia.
