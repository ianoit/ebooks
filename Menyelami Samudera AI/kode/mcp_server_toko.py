"""
mcp_server_toko.py — Server MCP untuk "Toko Kopi Nusantara" (Bab 23).

Menyediakan tiga jenis kemampuan MCP:
  - TOOLS     : fungsi yang bisa dipanggil AI (cek stok, cari produk, buat pesanan)
  - RESOURCES : data yang bisa dibaca AI (kebijakan toko, detail produk)
  - PROMPTS   : template prompt siap pakai (membalas keluhan pelanggan)

Butuh : pip install "mcp[cli]"   (dibuat & diuji dengan SDK Python mcp versi 2.x)
Jalankan sebagai server stdio (dipanggil oleh aplikasi AI / klien MCP):
        python mcp_server_toko.py
Uji dengan klien contoh:  python mcp_klien_uji.py
"""
import json, sqlite3, os
from datetime import date
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toko_mcp.db")

def siapkan_database():
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS produk (nama TEXT PRIMARY KEY, kategori TEXT, harga INTEGER, stok INTEGER, deskripsi TEXT);
    CREATE TABLE IF NOT EXISTS pesanan (id INTEGER PRIMARY KEY AUTOINCREMENT, produk TEXT, jumlah INTEGER, pelanggan TEXT, tanggal TEXT);
    """)
    if con.execute("SELECT COUNT(*) FROM produk").fetchone()[0] == 0:
        con.executemany("INSERT INTO produk VALUES (?,?,?,?,?)", [
            ("Kopi Gayo", "kopi", 95000, 12, "Arabika Aceh, rasa buah & cokelat"),
            ("Kopi Toraja", "kopi", 105000, 0, "Arabika Sulawesi, earthy & rempah"),
            ("Kopi Kintamani", "kopi", 90000, 5, "Arabika Bali, segar seperti jeruk"),
            ("French Press", "alat", 250000, 3, "Alat seduh 350 ml"),
        ])
    con.commit(); con.close()

siapkan_database()
mcp = MCPServer("toko-kopi-nusantara", instructions="Server data Toko Kopi Nusantara: stok, produk, pesanan, kebijakan.")

# ============================== TOOLS ==============================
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

@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def cari_produk(kategori: str = "", harga_maks: int = 0) -> list[dict]:
    """Mencari produk berdasarkan kategori dan/atau harga maksimal.

    Args:
        kategori: "kopi" atau "alat"; kosongkan untuk semua kategori
        harga_maks: batas harga dalam rupiah; 0 berarti tanpa batas
    """
    sql, arg = "SELECT nama, kategori, harga, stok FROM produk WHERE 1=1", []
    if kategori:
        sql += " AND kategori = ?"; arg.append(kategori.lower())
    if harga_maks > 0:
        sql += " AND harga <= ?"; arg.append(harga_maks)
    con = sqlite3.connect(DB)
    hasil = [dict(zip(["nama", "kategori", "harga", "stok"], b)) for b in con.execute(sql, arg)]
    con.close()
    return hasil

@mcp.tool(annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=False))
def buat_pesanan(produk: str, jumlah: int, pelanggan: str) -> str:
    """Membuat pesanan baru dan mengurangi stok. TINDAKAN INI MENGUBAH DATA.

    Args:
        produk: nama produk persis seperti di katalog
        jumlah: jumlah unit (1-20)
        pelanggan: nama pelanggan
    """
    if not 1 <= jumlah <= 20:
        return "Gagal: jumlah harus antara 1 dan 20."
    con = sqlite3.connect(DB)
    baris = con.execute("SELECT nama, stok, harga FROM produk WHERE LOWER(nama) = LOWER(?)", (produk,)).fetchone()
    if not baris:
        con.close(); return f"Gagal: produk '{produk}' tidak ada."
    if baris[1] < jumlah:
        con.close(); return f"Gagal: stok {baris[0]} hanya {baris[1]} unit."
    con.execute("UPDATE produk SET stok = stok - ? WHERE nama = ?", (jumlah, baris[0]))
    cur = con.execute("INSERT INTO pesanan (produk, jumlah, pelanggan, tanggal) VALUES (?,?,?,?)",
                      (baris[0], jumlah, pelanggan, date.today().isoformat()))
    con.commit(); no = cur.lastrowid; con.close()
    total = f"{jumlah * baris[2]:,}".replace(",", ".")          # format ribuan Indonesia
    return f"Pesanan #{no} dibuat: {jumlah} × {baris[0]} untuk {pelanggan}, total Rp{total}"

# ============================ RESOURCES ============================
@mcp.resource("toko://kebijakan", mime_type="text/markdown")
def kebijakan_toko() -> str:
    """Kebijakan resmi toko: jam buka, pengiriman, retur."""
    return ("# Kebijakan Toko Kopi Nusantara\n"
            "- Jam buka: 08.00–22.00 WIB setiap hari\n"
            "- Pengiriman: seluruh Indonesia, 2–5 hari kerja\n"
            "- Retur: maksimal 7 hari jika barang rusak, wajib video unboxing\n")

@mcp.resource("produk://{nama}")
def detail_produk(nama: str) -> str:
    """Detail lengkap satu produk dalam format JSON."""
    con = sqlite3.connect(DB)
    b = con.execute("SELECT * FROM produk WHERE LOWER(nama) = LOWER(?)", (nama,)).fetchone()
    con.close()
    kolom = ["nama", "kategori", "harga", "stok", "deskripsi"]
    return json.dumps(dict(zip(kolom, b)) if b else {"error": "tidak ditemukan"}, ensure_ascii=False)

# ============================= PROMPTS =============================
@mcp.prompt()
def balas_keluhan(keluhan: str, nada: str = "ramah") -> str:
    """Template untuk membalas keluhan pelanggan sesuai kebijakan toko."""
    return (f"Kamu adalah CS Toko Kopi Nusantara. Balas keluhan berikut dengan nada {nada}, "
            f"maksimal 4 kalimat, dan sesuai kebijakan retur (baca resource toko://kebijakan bila perlu).\n\n"
            f"Keluhan pelanggan: {keluhan}")

if __name__ == "__main__":
    mcp.run()            # default: transport stdio
