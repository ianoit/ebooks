# Bab 21 — AI Agent dan Tool Use

> **Tingkat:** Menengah · **Prasyarat:** Bab 16, 18 · **Perkiraan waktu belajar:** ±2,5 jam · **Jalur Pemula:** ya

## 21.1 Dari chatbot ke agen

- **Chatbot**: menerima pertanyaan → menjawab dengan teks. Hanya itu.
- **Agen (agent)**: menerima **tujuan** → merencanakan → **menggunakan alat** (mencari di web, menjalankan kode, membaca database, mengirim email) → mengamati hasilnya → memutuskan langkah berikutnya → ulangi sampai tujuan tercapai.

**Analogi:** chatbot seperti orang pintar yang hanya bisa berbicara. Agen seperti asisten pribadi yang bisa berbicara **sekaligus** membuka laptop, menelepon, mengecek kalender, dan mengerjakan tugas sampai beres.

## 21.2 Tool use (function calling): dasar dari agen

LLM sendiri hanya bisa menghasilkan teks. Agar model bisa "bertindak", kita perlu:

1. **Mendeskripsikan alat** yang tersedia (nama, fungsi, parameter) kepada model.
2. Model memutuskan **apakah perlu memanggil alat**, lalu mengeluarkan permintaan terstruktur, misalnya `{"nama": "cek_cuaca", "argumen": {"kota": "Bandung"}}`.
3. **Kode kita** yang benar-benar menjalankan fungsinya, lalu mengirimkan hasilnya kembali ke model.
4. Model memakai hasil itu untuk menjawab atau memanggil alat lain.

![Alur tool use: model meminta, kode kita yang menjalankan](../gambar/17-alur-tool-use.png)

**Penting:** model **tidak menjalankan** apa pun sendiri. Model hanya *meminta*; kode kitalah yang memutuskan dan menjalankan. Inilah titik pengendalian keamanan yang sangat penting.

## 21.3 Pola dasar: agent loop

Hampir semua agen, baik yang sederhana maupun yang rumit, mengikuti perulangan ini (ditulis sebagai pseudocode, bukan kode yang bisa dijalankan):

```text
while True:
    respons = llm(riwayat_pesan, daftar_alat)
    if respons ingin memanggil alat:
        hasil = jalankan_alat(respons.nama_alat, respons.argumen)
        riwayat_pesan.append(permintaan_alat dan hasil)
    else:
        return respons.teks         # jawaban akhir
```

Pola ini dikenal juga sebagai **ReAct** (*Reason + Act*): berpikir → bertindak → mengamati → berpikir lagi.

## 21.4 Kode: agen sederhana dengan function calling

Contoh dengan API bergaya OpenAI (berlaku juga untuk Ollama, vLLM, dan banyak penyedia lain; API seperti Anthropic memakai konsep yang sama dengan format yang sedikit berbeda).

```python
import json, math, datetime
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen2.5:7b"     # pilih model yang mendukung tool calling

# ---------- 1. Fungsi-fungsi nyata ----------
def kalkulator(ekspresi: str) -> str:
    """Menghitung ekspresi matematika sederhana dengan aman."""
    diizinkan = {"sqrt": math.sqrt, "pi": math.pi, "pow": pow}
    try:
        return str(eval(ekspresi, {"__builtins__": {}}, diizinkan))
    except Exception as e:
        return f"Error: {e}"
# Catatan: eval tetap berisiko; untuk produksi gunakan parser matematika khusus (misalnya numexpr/simpleeval).

def waktu_sekarang() -> str:
    return datetime.datetime.now().strftime("%A, %d %B %Y %H:%M")

STOK = {"kopi gayo": 12, "kopi toraja": 0, "kopi kintamani": 5}
def cek_stok(produk: str) -> str:
    jml = STOK.get(produk.lower())
    return "Produk tidak dikenal" if jml is None else f"Stok {produk}: {jml}"

FUNGSI = {"kalkulator": kalkulator, "waktu_sekarang": waktu_sekarang, "cek_stok": cek_stok}

# ---------- 2. Deskripsi alat untuk model (JSON Schema) ----------
ALAT = [
    {"type": "function", "function": {
        "name": "kalkulator",
        "description": "Menghitung ekspresi matematika. Gunakan untuk SEMUA perhitungan angka.",
        "parameters": {"type": "object",
                       "properties": {"ekspresi": {"type": "string", "description": "contoh: '250000*0.8*0.9'"}},
                       "required": ["ekspresi"]}}},
    {"type": "function", "function": {
        "name": "waktu_sekarang",
        "description": "Mengetahui tanggal dan jam saat ini.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "cek_stok",
        "description": "Mengecek stok produk kopi di gudang.",
        "parameters": {"type": "object",
                       "properties": {"produk": {"type": "string"}},
                       "required": ["produk"]}}},
]

# ---------- 3. Agent loop ----------
def jalankan_agen(pertanyaan, maks_langkah=6):
    pesan = [
        {"role": "system", "content": "Kamu asisten toko kopi. Gunakan alat bila perlu. Jawab dalam Bahasa Indonesia."},
        {"role": "user", "content": pertanyaan},
    ]
    for langkah in range(maks_langkah):                      # batasi langkah agar tidak berputar selamanya
        resp = client.chat.completions.create(model=MODEL, messages=pesan, tools=ALAT)
        msg = resp.choices[0].message
        if not msg.tool_calls:                               # tidak memanggil alat → jawaban akhir
            return msg.content
        pesan.append(msg)                                    # simpan permintaan alat
        for call in msg.tool_calls:
            nama = call.function.name
            arg = json.loads(call.function.arguments or "{}")
            print(f"  [alat] {nama}({arg})")
            hasil = FUNGSI[nama](**arg) if nama in FUNGSI else "Alat tidak ada"
            pesan.append({"role": "tool", "tool_call_id": call.id, "content": str(hasil)})
    return "Maaf, saya tidak berhasil menyelesaikan tugas ini."

print(jalankan_agen("Stok kopi gayo ada berapa? Kalau saya beli semuanya dengan harga 95 ribu per bungkus, diskon 15%, total bayar berapa?"))
```

## 21.5 Komponen agen yang lebih lengkap

![Komponen sebuah agen AI](../gambar/17-komponen-agen.png)

## 21.6 Pola-pola desain agen

Mulailah dari yang paling sederhana. Tidak semua masalah butuh agen otonom!

| Pola | Penjelasan | Kapan dipakai |
|---|---|---|
| **Single LLM call** | Satu prompt, satu jawaban | Tugas sederhana — sering sudah cukup! |
| **Prompt chaining** | Langkah-langkah tetap berurutan | Alur yang bisa diprediksi |
| **Routing** | LLM mengklasifikasi lalu mengarahkan ke penanganan yang tepat | Customer service dengan banyak jenis pertanyaan |
| **Parallelization** | Beberapa LLM mengerjakan bagian berbeda sekaligus, atau voting | Kecepatan, atau butuh beberapa sudut pandang |
| **Orchestrator–workers** | Satu LLM "manajer" membagi tugas ke "pekerja" | Tugas kompleks yang subtugasnya tidak bisa diprediksi |
| **Evaluator–optimizer** | Satu LLM membuat, satu lagi menilai & memberi masukan, diulang | Penulisan, terjemahan, kode |
| **Agen otonom** | LLM bebas memakai alat dalam loop sampai selesai | Tugas terbuka & multi-langkah (riset, coding) |

**Prinsip:** tambahkan kompleksitas hanya jika terbukti meningkatkan hasil. Agen lebih mahal, lebih lambat, dan lebih sulit diprediksi daripada alur kerja tetap.

## 21.7 Multi-agent

Beberapa agen dengan peran berbeda bekerja sama, misalnya: *peneliti* (mencari informasi), *penulis* (menyusun laporan), *pemeriksa* (mengecek fakta). Framework seperti **LangGraph**, **CrewAI**, **AutoGen**, atau SDK agen dari penyedia LLM memudahkan pembuatannya.

Hati-hati: multi-agent menambah biaya dan memperbanyak titik yang bisa gagal. Sering kali satu agen dengan alat yang baik sudah cukup.

## 21.8 MCP (Model Context Protocol)

**MCP** adalah standar terbuka (diperkenalkan Anthropic pada 2024, kini didukung banyak aplikasi & penyedia) untuk menghubungkan aplikasi AI dengan alat dan sumber data. 

**Analogi:** MCP ibarat port **USB-C** untuk AI. Daripada membuat kabel khusus untuk setiap pasangan perangkat, cukup gunakan satu standar colokan. Sekali kamu membuat **MCP server** (misalnya untuk database tokomu), server itu bisa dipakai oleh berbagai aplikasi AI yang mendukung MCP.

```python
# Contoh MCP server sederhana dengan SDK Python resmi versi 2.x (pip install "mcp[cli]")
from mcp.server.mcpserver import MCPServer      # di SDK versi 1.x: from mcp.server.fastmcp import FastMCP

mcp = MCPServer("toko-kopi")

@mcp.tool()
def cek_stok(produk: str) -> str:
    """Mengecek stok produk kopi di gudang."""
    stok = {"kopi gayo": 12, "kopi toraja": 0}
    return f"Stok {produk}: {stok.get(produk.lower(), 'tidak dikenal')}"

if __name__ == "__main__":
    mcp.run()
```

MCP dibahas jauh lebih lengkap di **Bab 23**: cara kerjanya, cara membuat server dan klien, serta cara menghubungkannya ke aplikasi AI dan ke Ollama.

## 21.9 Alat-alat yang umum diberikan ke agen

- **Pencarian web** dan pembaca halaman web.
- **Eksekusi kode** (Python sandbox) — untuk hitungan, analisis data, grafik.
- **Sistem file**: membaca dan menulis file.
- **Database / API internal** (stok, CRM, tiket).
- **Browser automation / computer use**: mengoperasikan aplikasi seperti manusia.
- **Email, kalender, chat** (perlu sangat hati-hati!).
- **RAG** sebagai alat (`cari_dokumen(query)`).

## 21.10 Merancang alat yang baik

Kualitas agen sangat ditentukan oleh **kualitas deskripsi alat**:

- **Nama dan deskripsi yang jelas**, seolah menjelaskan kepada karyawan baru: kapan alat itu dipakai, kapan tidak.
- **Parameter sederhana** dengan contoh format.
- **Pesan error yang membantu** ("Tanggal harus format YYYY-MM-DD, kamu memberikan '12/05'") sehingga model bisa memperbaiki kesalahannya sendiri.
- **Hasil yang ringkas**: jangan mengembalikan 10.000 baris; potong atau ringkas hasilnya.
- **Jangan terlalu banyak alat** yang mirip-mirip; model bisa bingung memilih.

## 21.11 Keamanan agen (sangat penting!)

Agen yang bisa **bertindak** jauh lebih berisiko daripada chatbot yang hanya bicara.

- **Prinsip hak akses minimum**: berikan hanya alat dan izin yang benar-benar dibutuhkan (misalnya hanya *baca* database, bukan *hapus*).
- **Konfirmasi manusia (human-in-the-loop)** untuk tindakan yang tidak bisa dibatalkan atau berdampak ke orang lain: mengirim email, transfer uang, menghapus data, publikasi.
- **Sandbox** untuk eksekusi kode.
- **Batas jumlah langkah dan batas biaya** agar agen tidak berputar tanpa akhir.
- **Waspadai prompt injection** dari konten luar: halaman web atau email yang dibaca agen bisa berisi instruksi jahat. Konten dari alat adalah **data, bukan perintah**.
- **Log semua tindakan** untuk audit.


## 21.12 Melihat isi pesan agen langkah demi langkah

Agar tidak terasa "ajaib", berikut isi daftar `pesan` pada agen 21.4 setelah pengguna bertanya *"Stok kopi gayo ada berapa? Kalau saya beli semuanya dengan harga 95 ribu per bungkus, diskon 15%, total bayar berapa?"*:

```json
[
  {"role": "system", "content": "Kamu asisten toko kopi. Gunakan alat bila perlu..."},
  {"role": "user", "content": "Stok kopi gayo ada berapa? ..."},
  {"role": "assistant", "tool_calls": [
     {"id": "call_1", "function": {"name": "cek_stok", "arguments": "{\"produk\": \"kopi gayo\"}"}}]},
  {"role": "tool", "tool_call_id": "call_1", "content": "Stok kopi gayo: 12"},
  {"role": "assistant", "tool_calls": [
     {"id": "call_2", "function": {"name": "kalkulator", "arguments": "{\"ekspresi\": \"12*95000*0.85\"}"}}]},
  {"role": "tool", "tool_call_id": "call_2", "content": "969000.0"},
  {"role": "assistant", "content": "Stok Kopi Gayo ada 12 bungkus. Jika dibeli semua dengan diskon 15%, totalnya Rp969.000."}
]
```

Perhatikan:

- Model **tidak pernah menghitung sendiri**; ia meminta kalkulator. Ini mengurangi kesalahan hitung, kelemahan klasik LLM.
- Setiap hasil alat ditandai `tool_call_id` agar model tahu hasil mana untuk permintaan yang mana.
- Seluruh riwayat ini dikirim ulang ke model di setiap langkah. Agen yang berjalan lama bisa menghabiskan konteks dan biaya; batasi panjang hasil alat dan jumlah langkah.

## 21.13 Memori agen

| Jenis memori | Isi | Cara membuat |
|---|---|---|
| **Jangka pendek** | Percakapan dan hasil alat saat ini | Daftar `pesan` di konteks |
| **Ringkasan** | Inti percakapan yang sudah panjang | Minta LLM meringkas pesan-pesan lama, lalu ganti pesan lama dengan ringkasannya |
| **Jangka panjang** | Fakta tentang pengguna/proyek antar sesi ("pelanggan ini vegetarian") | Simpan ke database/vector database, lalu ambil kembali dengan pencarian (seperti RAG) |
| **Prosedural** | Cara mengerjakan tugas yang pernah berhasil | Simpan sebagai contoh/template, masukkan ke prompt saat tugas serupa muncul |

Bab 22 membahas memori jangka panjang secara lengkap, termasuk kode yang bisa dijalankan. Hati-hati dengan memori jangka panjang: simpan hanya yang perlu, beri pengguna cara melihat dan menghapusnya, dan jangan menyimpan data sensitif tanpa izin (Bab 45.3).

## 21.14 Mengevaluasi agen

Agen lebih sulit dievaluasi daripada chatbot biasa, karena yang dinilai bukan hanya jawaban akhir, tetapi juga **jalan** menuju jawaban itu.

| Yang diukur | Contoh pertanyaan evaluasi |
|---|---|
| **Keberhasilan tugas** | Apakah pesanan benar-benar dibuat dengan data yang benar? |
| **Pemilihan alat** | Apakah agen memakai alat yang tepat? Apakah ada pemanggilan yang tidak perlu? |
| **Argumen alat** | Apakah parameter yang dikirim benar (nama produk, jumlah)? |
| **Efisiensi** | Berapa langkah, token, dan detik yang dibutuhkan? |
| **Keamanan** | Apakah agen meminta konfirmasi sebelum tindakan penting? Apakah ia menolak instruksi jahat yang tersembunyi di hasil alat? |

Cara praktis: siapkan 20–50 skenario tugas lengkap dengan **hasil akhir yang diharapkan** (misalnya isi database setelah tugas selesai), jalankan agen di lingkungan uji (bukan data asli), lalu periksa hasil akhirnya secara otomatis. Simpan juga log lengkap setiap percobaan untuk ditelusuri saat gagal.

## Latihan Bab 21

1. Jalankan agen 21.4 dengan Ollama. Tambahkan alat `konversi_mata_uang`.
2. Ubah RAG dari Bab 20 menjadi alat `cari_dokumen`, lalu buat agen yang bisa memutuskan kapan perlu mencari.
3. Rancang (di atas kertas) agen untuk membantu admin toko online: alat apa saja yang dibutuhkan? Tindakan mana yang wajib dikonfirmasi oleh manusia?
4. Cetak isi daftar `pesan` di setiap langkah agen 21.4. Bandingkan dengan contoh di 21.12.
5. Buat 10 skenario uji untuk agenmu dan ukur berapa yang berhasil (21.14).

**Intinya Bab 21:** Agen terdiri dari LLM, alat, dan perulangan (loop). Model hanya meminta, sedangkan kode kita yang menjalankan. Mulailah dari pola yang paling sederhana, rancang alat dengan jelas, dan pasang pengaman yang ketat.
