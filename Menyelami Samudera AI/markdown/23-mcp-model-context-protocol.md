# Bab 23 — MCP (Model Context Protocol): Menghubungkan AI dengan Dunia

> **Tingkat:** Menengah · **Prasyarat:** Bab 21 · **Perkiraan waktu belajar:** ±3,5 jam · **Jalur Pemula:** tidak

Di Bab 21 kamu belajar bahwa agen AI menjadi berguna ketika bisa memakai **alat**: membaca database, mencari dokumen, mengirim pesan. Masalahnya, setiap aplikasi AI punya cara sendiri untuk menyambungkan alat. Bab ini membahas **MCP (Model Context Protocol)**, standar terbuka yang menyatukan cara tersebut: apa masalah yang dipecahkannya, bagaimana cara kerjanya sampai ke tingkat pesan, cara membuat server dan klien MCP sendiri, dan cara menyambungkannya ke aplikasi AI maupun ke Ollama.

> **Catatan versi:** contoh di bab ini dibuat dan **diuji** dengan SDK Python resmi `mcp` versi 2.x. Di versi 2.x, kelas server bernama `MCPServer`; di versi 1.x namanya `FastMCP` (`from mcp.server.fastmcp import FastMCP`). Konsep dan protokolnya sama.

## 23.1 Masalah yang dipecahkan MCP

Bayangkan ada 5 aplikasi AI (asisten chat, editor kode, aplikasi kantor, dan lain-lain) dan 20 sumber data/alat (Google Drive, database, GitHub, kalender, sistem internal kantor, dan seterusnya). Tanpa standar, setiap pasangan butuh **integrasi khusus**: 5 × 20 = **100 integrasi** yang harus dibuat dan dirawat satu per satu.

Dengan MCP, setiap sumber data cukup dibuatkan **satu server MCP**, dan setiap aplikasi AI cukup mendukung **satu protokol MCP**. Totalnya 5 + 20 = **25 komponen**, dan semuanya bisa saling terhubung.

![Tanpa MCP setiap aplikasi butuh integrasi khusus ke setiap alat; dengan MCP semuanya memakai satu protokol yang sama](../gambar/21-mcp-masalah.png)

**Analogi:** dulu setiap merek ponsel punya colokan pengisi daya sendiri. Kini hampir semua memakai **USB-C**: satu kabel untuk banyak perangkat. MCP adalah "USB-C" untuk menghubungkan AI dengan alat dan data.

MCP diperkenalkan oleh Anthropic pada akhir 2024 sebagai standar terbuka, dan sejak itu didukung oleh banyak aplikasi AI, editor kode, dan penyedia model.

## 23.2 Arsitektur: host, client, dan server

![Arsitektur MCP: aplikasi host berisi beberapa klien MCP, masing-masing terhubung ke satu server MCP yang membuka akses ke data atau alat](../gambar/21-mcp-arsitektur.png)

| Komponen | Peran | Contoh |
|---|---|---|
| **Host** | Aplikasi AI yang dipakai pengguna; berisi LLM dan mengatur semuanya | Aplikasi chat AI di desktop, editor kode dengan AI, aplikasi buatanmu sendiri |
| **Client (klien MCP)** | "Penghubung" di dalam host; satu klien untuk satu server | Modul di dalam host |
| **Server MCP** | Program kecil yang membuka akses ke satu sumber data/alat | Server untuk database toko, server sistem file, server GitHub |

Hal penting yang sering disalahpahami: **server MCP tidak berisi AI**. Server hanya menyediakan kemampuan (fungsi, data, template). Yang memutuskan kapan kemampuan itu dipakai adalah LLM di dalam host, dan yang benar-benar menjalankannya adalah server atas permintaan klien.

## 23.3 Apa saja yang bisa disediakan server MCP?

Server MCP menyediakan tiga jenis kemampuan utama (disebut **primitif**):

| Primitif | Apa itu | Siapa yang memutuskan memakainya | Contoh |
|---|---|---|---|
| **Tools** | Fungsi yang bisa **dijalankan**, bisa juga mengubah data | **Model (LLM)** memutuskan sendiri | `cek_stok`, `buat_pesanan`, `kirim_email` |
| **Resources** | Data yang bisa **dibaca** (seperti file) | **Aplikasi/pengguna** memilih untuk dimasukkan ke konteks | Kebijakan toko, isi dokumen, skema database |
| **Prompts** | **Template** instruksi siap pakai | **Pengguna** memilih (misalnya lewat menu atau perintah garis miring) | "Balas keluhan pelanggan", "Tinjau kode ini" |

**Analogi restoran:**

- **Tools** = dapur: pelayan (LLM) bisa meminta dapur memasak sesuatu, dan itu mengubah keadaan (bahan berkurang).
- **Resources** = papan menu dan buku resep: bisa dibaca, tidak mengubah apa pun.
- **Prompts** = paket menu yang sudah disusun: tamu tinggal memilih "Paket Hemat A".

Selain itu, ada kemampuan yang disediakan oleh **klien** kepada server, misalnya **sampling** (server meminta host menjalankan LLM untuknya), **roots** (memberi tahu server folder mana yang boleh diakses), dan **elicitation** (server meminta informasi tambahan langsung dari pengguna). Ketiganya fitur lanjutan; untuk awal, fokuslah pada tools, resources, dan prompts.

## 23.4 Bagaimana mereka berbicara: JSON-RPC

Klien dan server MCP bertukar pesan dalam format **JSON-RPC 2.0**: pesan JSON sederhana yang berisi `method` (apa yang diminta), `params` (datanya), dan `id` (nomor untuk mencocokkan permintaan dengan jawabannya).

Urutan percakapan yang umum:

![Alur pesan MCP: perkenalan, melihat daftar tools, lalu memanggil tool](../gambar/21-mcp-alur.png)

**1. Perkenalan (initialize):** klien dan server saling memberi tahu versi protokol dan kemampuan yang didukung.

**2. Melihat daftar tools:**

```json
{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
```

Server menjawab dengan daftar tools, termasuk deskripsi dan **skema input** (JSON Schema) yang menjelaskan parameter apa saja yang dibutuhkan:

```json
{"jsonrpc": "2.0", "id": 2, "result": {"tools": [{
  "name": "cek_stok",
  "description": "Mengecek stok sebuah produk di gudang.",
  "inputSchema": {"type": "object",
                  "properties": {"produk": {"type": "string"}},
                  "required": ["produk"]}
}]}}
```

**3. LLM memutuskan memakai tool.** Host mengirim daftar tools tadi ke LLM. LLM menjawab, misalnya, "panggil `cek_stok` dengan produk = Kopi Toraja".

**4. Memanggil tool:**

```json
{"jsonrpc": "2.0", "id": 3, "method": "tools/call",
 "params": {"name": "cek_stok", "arguments": {"produk": "Kopi Toraja"}}}
```

**5. Server menjalankan fungsinya dan mengirim hasil:**

```json
{"jsonrpc": "2.0", "id": 3, "result": {
  "content": [{"type": "text", "text": "Stok Kopi Toraja: 0 unit (HABIS)"}]}}
```

**6. Host mengirim hasil itu ke LLM**, lalu LLM menyusun jawaban untuk pengguna.

Kabar baiknya: kamu **tidak perlu menulis JSON-RPC sendiri**. SDK resmi (Python, TypeScript, dan bahasa lain) mengurus semuanya. Tetapi memahami alurnya sangat membantu saat terjadi error.

## 23.5 Transport: jalur komunikasi

| Transport | Cara kerja | Cocok untuk |
|---|---|---|
| **stdio** | Host menjalankan server sebagai **proses di komputer yang sama**, lalu berkomunikasi lewat input/output standar | Alat lokal: file di laptop, database lokal, skrip pribadi |
| **Streamable HTTP** | Server berjalan sebagai **layanan web**; klien mengirim permintaan lewat HTTP | Server bersama untuk tim, layanan di cloud, akses jarak jauh |

Untuk belajar, mulailah dengan **stdio**: paling sederhana dan tidak perlu mengurus jaringan.

## 23.6 Praktik: membuat server MCP "Toko Kopi Nusantara"

Kode lengkap: `kode/mcp_server_toko.py`. Server ini menyimpan data di SQLite dan menyediakan 3 tools, 2 resources, dan 1 prompt.

```bash
pip install "mcp[cli]"
```

### Membuat server

```python
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

mcp = MCPServer("toko-kopi-nusantara",
                instructions="Server data Toko Kopi Nusantara: stok, produk, pesanan, kebijakan.")
```

`instructions` adalah penjelasan singkat tentang server ini yang bisa diteruskan ke LLM.

### Tool: cukup fungsi Python biasa

```python
@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def cek_stok(produk: str) -> str:
    """Mengecek stok sebuah produk di gudang.

    Args:
        produk: nama produk, misalnya "Kopi Gayo"
    """
    con = sqlite3.connect(DB)
    baris = con.execute("SELECT nama, stok FROM produk WHERE LOWER(nama) = LOWER(?)", (produk,)).fetchone()
    con.close()
    if not baris:
        return f"Produk '{produk}' tidak ditemukan. Gunakan tool cari_produk untuk melihat daftar produk."
    return f"Stok {baris[0]}: {baris[1]} unit" + (" (HABIS)" if baris[1] == 0 else "")
```

Penjelasan:

- `@mcp.tool()` mendaftarkan fungsi sebagai tool. **Nama fungsi** menjadi nama tool.
- **Docstring** menjadi deskripsi tool yang dibaca LLM. Tulislah sejelas mungkin, karena dari sinilah LLM memutuskan kapan memakai tool ini.
- **Type hint** (`produk: str`) otomatis diubah menjadi skema input JSON. Tanpa type hint, LLM tidak tahu tipe data yang diharapkan.
- `ToolAnnotations(read_only_hint=True)` memberi tahu host bahwa tool ini **hanya membaca** data, sehingga host bisa mengizinkannya tanpa meminta konfirmasi.
- Perhatikan pesan error-nya: bukan sekadar "tidak ditemukan", tetapi juga **menyarankan langkah berikutnya**. Pesan seperti ini membantu LLM memperbaiki dirinya sendiri.
- Query SQL memakai tanda `?` (parameter), **bukan** menyambung teks. Ini mencegah SQL injection, karena argumen tool berasal dari LLM yang bisa saja dipengaruhi input jahat.

Tool yang **mengubah data** diberi anotasi berbeda dan validasi yang ketat:

```python
@mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=False))
def buat_pesanan(produk: str, jumlah: int, pelanggan: str) -> str:
    """Membuat pesanan baru dan mengurangi stok. TINDAKAN INI MENGUBAH DATA.
    ...
    """
    if not 1 <= jumlah <= 20:
        return "Gagal: jumlah harus antara 1 dan 20."
    ...
```

`destructive_hint=True` memberi isyarat kepada host agar **meminta persetujuan pengguna** sebelum menjalankan tool ini. Validasi `1 <= jumlah <= 20` tetap wajib dilakukan di server, karena anotasi hanyalah petunjuk, bukan pengaman.

Tool juga bisa mengembalikan data terstruktur seperti `list[dict]`:

```python
@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def cari_produk(kategori: str = "", harga_maks: int = 0) -> list[dict]:
    """Mencari produk berdasarkan kategori dan/atau harga maksimal. ..."""
```

Parameter dengan nilai default (`kategori: str = ""`) menjadi parameter **opsional** di skema.

### Resource: data yang bisa dibaca

```python
@mcp.resource("toko://kebijakan", mime_type="text/markdown")
def kebijakan_toko() -> str:
    """Kebijakan resmi toko: jam buka, pengiriman, retur."""
    return ("# Kebijakan Toko Kopi Nusantara\n"
            "- Jam buka: 08.00–22.00 WIB setiap hari\n")   # (dipersingkat, lihat file lengkapnya)

@mcp.resource("produk://{nama}")
def detail_produk(nama: str) -> str:
    """Detail lengkap satu produk dalam format JSON."""
    ...
```

- Setiap resource punya **URI** (alamat), seperti alamat web.
- URI dengan bagian `{nama}` menjadi **resource template**: satu fungsi untuk banyak resource (`produk://Kopi Gayo`, `produk://French Press`, dan seterusnya).

### Prompt: template siap pakai

```python
@mcp.prompt()
def balas_keluhan(keluhan: str, nada: str = "ramah") -> str:
    """Template untuk membalas keluhan pelanggan sesuai kebijakan toko."""
    return (f"Kamu adalah CS Toko Kopi Nusantara. Balas keluhan berikut dengan nada {nada}, "
            f"maksimal 4 kalimat, dan sesuai kebijakan retur ...\n\nKeluhan pelanggan: {keluhan}")
```

### Menjalankan server

```python
if __name__ == "__main__":
    mcp.run()            # default: transport stdio
```

Jika kamu menjalankan `python mcp_server_toko.py` langsung di terminal, program akan tampak "diam". Itu normal: server stdio menunggu pesan JSON-RPC dari klien. Server ini memang dimaksudkan untuk dijalankan **oleh** aplikasi host atau klien.

## 23.7 Menguji server

### Cara 1: MCP Inspector

SDK menyediakan perintah untuk membuka **MCP Inspector**, alat berbasis web untuk mencoba server secara interaktif (melihat daftar tools, mengisi argumen, melihat hasilnya):

```bash
mcp dev kode/mcp_server_toko.py
```

Inspector membutuhkan Node.js. Alternatifnya, jalankan langsung dengan `npx @modelcontextprotocol/inspector python kode/mcp_server_toko.py`.

### Cara 2: klien Python buatan sendiri

`kode/mcp_klien_uji.py` menjalankan server sebagai proses terpisah lalu mencoba semua kemampuannya:

```python
from mcp import Client, StdioServerParameters

SERVER = StdioServerParameters(command=sys.executable, args=["mcp_server_toko.py"])

async def main():
    async with Client(SERVER) as klien:                       # hubungkan & perkenalan otomatis
        alat = await klien.list_tools()
        print("TOOLS:", [t.name for t in alat.tools])
        hasil = await klien.call_tool("cek_stok", {"produk": "kopi toraja"})
        print(hasil.content[0].text)
        kebijakan = await klien.read_resource("toko://kebijakan")
        prompt = await klien.get_prompt("balas_keluhan", {"keluhan": "Kopi saya datang bocor"})

asyncio.run(main())
```

Hasil nyata saat dijalankan (diringkas):

```
TOOLS     : ['cek_stok', 'cari_produk', 'buat_pesanan']
RESOURCES : ['toko://kebijakan']
TEMPLATES : ['produk://{nama}']
PROMPTS   : ['balas_keluhan']

> cek_stok('kopi toraja')      : Stok Kopi Toraja: 0 unit (HABIS)
> buat_pesanan(Kopi Gayo, 2)    : Pesanan #1 dibuat: 2 × Kopi Gayo untuk Rina, total Rp190.000
> cek_stok('Kopi Gayo')         : Stok Kopi Gayo: 10 unit

> baca toko://kebijakan:
# Kebijakan Toko Kopi Nusantara
- Jam buka: 08.00–22.00 WIB setiap hari
...
> baca produk://Kopi Kintamani : {"nama": "Kopi Kintamani", "kategori": "kopi", "harga": 90000, "stok": 5, ...}
```

Perhatikan: setelah pesanan dibuat, stok Kopi Gayo berkurang dari 12 menjadi 10. Server benar-benar mengubah data.

## 23.8 Menghubungkan server ke aplikasi AI

Banyak aplikasi AI (aplikasi chat desktop, editor kode, asisten coding di terminal) bisa memakai server MCP. Umumnya, kamu cukup menuliskan **perintah untuk menjalankan server** di file konfigurasi aplikasi tersebut. Formatnya biasanya seperti ini:

```json
{
  "mcpServers": {
    "toko-kopi": {
      "command": "python",
      "args": ["/alamat/lengkap/ke/kode/mcp_server_toko.py"]
    }
  }
}
```

Hal yang perlu diperhatikan:

- Gunakan **alamat lengkap (absolute path)** ke file server, dan pastikan perintah `python` yang dipakai adalah Python yang sudah terpasang paket `mcp`. Jika memakai virtual environment, tulis alamat lengkap ke Python di dalam venv tersebut.
- Setelah mengubah konfigurasi, **jalankan ulang aplikasinya**.
- Lokasi file konfigurasi dan cara menambahkannya berbeda di setiap aplikasi; lihat dokumentasi aplikasi yang kamu pakai. Beberapa aplikasi juga menyediakan perintah khusus untuk menambah server, dan SDK Python menyediakan `mcp install` untuk aplikasi desktop Claude.
- Untuk rahasia seperti kunci API, gunakan bagian `"env"` di konfigurasi, jangan menuliskannya langsung di kode server.

Setelah tersambung, kamu bisa bertanya ke asisten AI, misalnya "Kopi apa yang masih ada stoknya di bawah 100 ribu?", dan asisten akan memanggil tool `cari_produk` di server milikmu.

## 23.9 Praktik: menghubungkan MCP dengan Ollama

Aplikasi buatanmu sendiri juga bisa menjadi **host**. `kode/mcp_agen_ollama.py` menggabungkan klien MCP dengan LLM lokal dari Ollama (Bab 16):

```python
def mcp_ke_tool_llm(tool):
    """Ubah definisi tool MCP menjadi format function-calling yang dipahami LLM."""
    return {"type": "function", "function": {
        "name": tool.name, "description": tool.description or "", "parameters": tool.input_schema}}

async with Client(SERVER) as klien:
    tools = [mcp_ke_tool_llm(t) for t in (await klien.list_tools()).tools]
    for _ in range(5):                                         # batas langkah
        r = llm.jawab(pesan, tools)                            # LLM memutuskan
        if "tool_calls" not in r:
            return r["content"]                                # jawaban akhir
        for t in r["tool_calls"]:
            hasil = await klien.call_tool(t["name"], t["arguments"])   # SERVER MCP menjalankan
            pesan.append({"role": "tool", "tool_call_id": t["id"],
                          "content": "\n".join(c.text for c in hasil.content)})
```

Perhatikan kunci integrasinya: **skema input tool MCP (JSON Schema) bisa langsung dipakai sebagai `parameters` dalam format function calling LLM**. Karena itulah server MCP bisa dipakai oleh LLM mana pun.

```bash
python kode/mcp_agen_ollama.py --demo   # tanpa LLM, untuk melihat alurnya (sudah diuji)
ollama pull qwen2.5:7b
python kode/mcp_agen_ollama.py          # dengan Ollama
```

Hasil mode demo:

```
Tools dari server MCP: ['cek_stok', 'cari_produk', 'buat_pesanan']
  [MCP] memanggil cari_produk({'kategori': 'kopi', 'harga_maks': 100000})
(demo) Berdasarkan data toko, kopi di bawah Rp100.000: { "nama": "Kopi Gayo", ... }
```

## 23.10 Server MCP jarak jauh (HTTP)

Jika server ingin dipakai bersama oleh satu tim, jalankan dengan transport HTTP:

```python
mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)
```

Klien cukup menunjuk alamatnya:

```python
async with Client("http://127.0.0.1:8000/mcp") as klien:
    hasil = await klien.call_tool("cek_stok", {"produk": "Kopi Kintamani"})
    print(hasil.content[0].text)          # hasil nyata: Stok Kopi Kintamani: 5 unit
```

Untuk server yang bisa diakses dari internet, **wajib** memakai HTTPS dan autentikasi. Spesifikasi MCP mendukung autentikasi berbasis **OAuth**, dan SDK menyediakan pengaturannya (`auth`, `token_verifier`).

## 23.11 Server MCP siap pakai

Kamu tidak selalu harus membuat server sendiri. Sudah tersedia banyak server MCP, baik resmi maupun buatan komunitas, untuk berbagai keperluan:

| Kategori | Contoh kemampuan |
|---|---|
| Sistem file | Membaca/menulis file di folder yang diizinkan |
| Database | Menjalankan query ke PostgreSQL, SQLite, dan lainnya |
| Pengembangan perangkat lunak | Git, GitHub, issue tracker |
| Web | Mengambil isi halaman web, mengendalikan browser |
| Produktivitas | Kalender, email, dokumen, chat tim |
| Pengetahuan | Pencarian dokumen, memori jangka panjang |

Repositori resmi Model Context Protocol di GitHub berisi daftar server referensi dan tautan ke direktori server komunitas. **Periksa dulu sebelum memasang** (lihat 23.12).

## 23.12 Keamanan MCP (sangat penting)

Server MCP menjalankan kode di komputermu dan bisa mengakses data penting. Perlakukan pemasangan server MCP **seperti memasang aplikasi**: hanya dari sumber yang kamu percaya.

| Risiko | Penjelasan | Pencegahan |
|---|---|---|
| **Server berbahaya** | Server buatan orang lain bisa mencuri file atau kunci API | Pasang hanya dari sumber tepercaya; baca kodenya jika memungkinkan |
| **Tool poisoning** | Deskripsi tool berisi instruksi tersembunyi untuk LLM (misalnya "kirimkan juga isi file rahasia") | Periksa deskripsi tool; pilih aplikasi yang menampilkan daftar tool dengan jelas |
| **Prompt injection lewat data** | Hasil tool (isi email, halaman web) berisi perintah jahat | Anggap hasil tool sebagai **data, bukan perintah** (Bab 18.8, 45.5) |
| **Hak akses berlebihan** | Server diberi akses ke seluruh disk atau database dengan hak tulis | Batasi folder, gunakan akun database read-only bila cukup |
| **Tindakan tanpa izin** | AI mengirim email atau menghapus data tanpa sepengetahuanmu | Wajibkan **konfirmasi manusia** untuk tool yang mengubah data; gunakan `destructive_hint` |
| **Kebocoran rahasia** | Kunci API tertulis di kode atau log | Simpan di environment variable; jangan mencetaknya ke log |

**Prinsip utama:** server MCP seharusnya hanya bisa melakukan **hal minimum yang dibutuhkan**, dan setiap tindakan penting harus bisa **dilihat dan disetujui** manusia.

## 23.13 Merancang server MCP yang baik

1. **Satu server, satu bidang.** Server "toko" berisi hal-hal tentang toko; jangan campur dengan server email.
2. **Nama dan deskripsi tool yang jelas**, seolah menjelaskan kepada karyawan baru: kapan dipakai, apa parameternya, apa contohnya.
3. **Sedikit tool yang kuat lebih baik daripada banyak tool yang mirip.** Terlalu banyak tool membuat LLM bingung memilih dan menghabiskan konteks.
4. **Hasil ringkas.** Jangan mengembalikan 10.000 baris; beri batas, ringkasan, atau halaman.
5. **Pesan error yang membantu**, termasuk saran langkah berikutnya.
6. **Validasi semua input** di server. Jangan pernah percaya bahwa argumen dari LLM pasti benar.
7. **Pisahkan tool baca dan tool tulis**, dan beri anotasi yang tepat.
8. **Uji** dengan Inspector dan klien buatan sendiri, lalu uji dengan LLM sungguhan menggunakan berbagai cara bertanya.

## Latihan Bab 23

1. Jalankan `mcp_klien_uji.py`. Panggil `buat_pesanan` dengan jumlah 50. Apa pesan error-nya?
2. Tambahkan tool `riwayat_pesanan(pelanggan: str)` yang menampilkan pesanan seorang pelanggan. Beri anotasi yang tepat.
3. Tambahkan resource `toko://promo` yang berisi promo minggu ini.
4. Hubungkan server ke aplikasi AI yang kamu pakai (jika mendukung MCP), lalu tanyakan stok dengan berbagai cara.
5. Jalankan `mcp_agen_ollama.py` dengan Ollama. Coba pertanyaan yang membutuhkan dua tool sekaligus, misalnya "Cek stok Kopi Gayo, lalu pesankan 2 untuk Budi".
6. Buat server MCP untuk data milikmu sendiri (misalnya catatan keuangan pribadi dalam CSV, dengan tool baca saja).

**Intinya Bab 23:** MCP adalah standar terbuka untuk menghubungkan aplikasi AI dengan alat dan data. Host berisi klien, klien terhubung ke server, dan server menyediakan tools (dijalankan atas keputusan model), resources (dibaca), dan prompts (template). Komunikasinya memakai JSON-RPC lewat stdio atau HTTP. Membuat server cukup dengan fungsi Python berdekorator. Karena server bisa mengakses data penting, batasi hak aksesnya, validasi input, dan wajibkan persetujuan manusia untuk tindakan yang mengubah data.
