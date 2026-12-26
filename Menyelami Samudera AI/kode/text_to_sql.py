"""
text_to_sql.py — Bertanya ke database dengan bahasa sehari-hari (Text-to-SQL) secara AMAN.

Mode:
  python text_to_sql.py --demo   # tanpa LLM: memakai SQL contoh, untuk melihat alurnya
  python text_to_sql.py          # memakai LLM sungguhan (default: Ollama lokal, qwen2.5:7b)
Env opsional: LLM_URL, LLM_MODEL, LLM_KEY
"""
import os, re, sys, sqlite3, random, datetime

DB = "toko.db"

# ---------------- 1. Siapkan database contoh ----------------
def buat_database():
    if os.path.exists(DB):
        return
    random.seed(1)
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE produk (id INTEGER PRIMARY KEY, nama TEXT, kategori TEXT, harga INTEGER);
    CREATE TABLE pelanggan (id INTEGER PRIMARY KEY, nama TEXT, kota TEXT, tgl_daftar DATE);
    CREATE TABLE pesanan (id INTEGER PRIMARY KEY, pelanggan_id INTEGER REFERENCES pelanggan(id),
                          produk_id INTEGER REFERENCES produk(id), jumlah INTEGER, tanggal DATE);
    """)
    produk = [("Kopi Gayo 200g", "kopi", 95000), ("Kopi Toraja 200g", "kopi", 105000),
              ("Kopi Kintamani 200g", "kopi", 90000), ("Teh Melati", "teh", 35000),
              ("French Press", "alat", 250000), ("V60 Dripper", "alat", 180000)]
    con.executemany("INSERT INTO produk (nama, kategori, harga) VALUES (?,?,?)", produk)
    kota = ["Jakarta", "Bandung", "Surabaya", "Medan", "Makassar", "Yogyakarta"]
    nama = ["Rina", "Budi", "Sari", "Andi", "Dewi", "Joko", "Putri", "Agus", "Nina", "Rudi"]
    for i, n in enumerate(nama):
        con.execute("INSERT INTO pelanggan (nama, kota, tgl_daftar) VALUES (?,?,?)",
                    (n, random.choice(kota), f"2026-0{random.randint(1, 6)}-1{random.randint(0, 9)}"))
    awal = datetime.date(2026, 7, 1)
    for _ in range(300):
        tgl = awal + datetime.timedelta(days=random.randint(0, 170))
        con.execute("INSERT INTO pesanan (pelanggan_id, produk_id, jumlah, tanggal) VALUES (?,?,?,?)",
                    (random.randint(1, 10), random.choice([1, 1, 1, 2, 2, 3, 4, 5, 6]), random.randint(1, 4), tgl.isoformat()))
    con.commit(); con.close()

# ---------------- 2. Ambil skema + contoh baris untuk prompt ----------------
def deskripsi_skema(con):
    teks = []
    for (nama, sql) in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'"):
        contoh = con.execute(f"SELECT * FROM {nama} LIMIT 2").fetchall()
        teks.append(f"{sql};\n-- contoh baris: {contoh}")
    return "\n\n".join(teks)

CATATAN_BISNIS = """- Pendapatan = jumlah * harga produk.
- "Bulan lalu" dihitung relatif terhadap tanggal hari ini yang diberikan.
- Tanggal disimpan sebagai teks 'YYYY-MM-DD' (SQLite)."""

# ---------------- 3. Validasi keamanan SQL ----------------
TERLARANG = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|pragma|vacuum)\b", re.I)
def validasi(sql):
    sql = sql.strip().rstrip(";")
    if ";" in sql:
        return None, "Hanya boleh satu perintah SQL."
    if not re.match(r"^\s*(select|with)\b", sql, re.I):
        return None, "Hanya perintah SELECT yang diizinkan."
    if TERLARANG.search(sql):
        return None, "Query mengandung perintah yang tidak diizinkan."
    if not re.search(r"\blimit\b", sql, re.I):
        sql += " LIMIT 100"                         # batasi jumlah baris
    return sql, None

# ---------------- 4. LLM ----------------
DEMO_SQL = """SELECT p.nama, SUM(o.jumlah) AS total_terjual, SUM(o.jumlah * p.harga) AS pendapatan
FROM pesanan o JOIN produk p ON p.id = o.produk_id
WHERE o.tanggal >= '2026-11-01' AND o.tanggal < '2026-12-01'
GROUP BY p.nama ORDER BY total_terjual DESC"""

def llm(pesan):
    if "--demo" in sys.argv:
        if "SQL" in pesan[-1]["content"][:40]:
            return DEMO_SQL
        b = eval(pesan[-1]["content"].split("Hasil: ")[1].split("\n")[0])[0]   # hanya untuk demo
        return (f"(demo) Bulan lalu produk paling laku adalah {b[0]} dengan {b[1]} unit terjual "
                f"dan pendapatan Rp{b[2]:,}".replace(",", ".") + ".")
    from openai import OpenAI
    c = OpenAI(base_url=os.getenv("LLM_URL", "http://localhost:11434/v1"), api_key=os.getenv("LLM_KEY", "ollama"))
    r = c.chat.completions.create(model=os.getenv("LLM_MODEL", "qwen2.5:7b"), messages=pesan, temperature=0)
    return r.choices[0].message.content

def tanya(pertanyaan, hari_ini="2026-12-20", maks_coba=3):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)       # koneksi READ-ONLY
    pesan = [{"role": "user", "content": f"""Tulis SQL (dialek SQLite) untuk menjawab pertanyaan.

<skema>
{deskripsi_skema(con)}
</skema>
<catatan_bisnis>
{CATATAN_BISNIS}
</catatan_bisnis>
Tanggal hari ini: {hari_ini}
Pertanyaan: {pertanyaan}

Balas HANYA dengan SQL, tanpa penjelasan dan tanpa ```."""}]
    for _ in range(maks_coba):
        sql_mentah = re.sub(r"```(sql)?", "", llm(pesan)).strip()
        sql, salah = validasi(sql_mentah)
        if not salah:
            try:
                cur = con.execute(sql)
                kolom = [d[0] for d in cur.description]; baris = cur.fetchall()
                break
            except sqlite3.Error as e:
                salah = f"Error SQLite: {e}"
        pesan += [{"role": "assistant", "content": sql_mentah},
                  {"role": "user", "content": f"Query itu gagal: {salah}. Perbaiki, balas hanya SQL."}]
    else:
        return print("Maaf, gagal membuat query yang valid.")
    print("SQL yang dijalankan:\n" + sql + "\n")
    print(" | ".join(kolom)); [print(" | ".join(map(str, b))) for b in baris[:10]]
    ringkas = llm([{"role": "user", "content": f"Pertanyaan: {pertanyaan}\nKolom: {kolom}\nHasil: {baris[:20]}\n"
                                                 "Jawab pertanyaan dalam 1-2 kalimat Bahasa Indonesia berdasarkan hasil ini saja."}])
    print("\nJawaban:", ringkas)

if __name__ == "__main__":
    buat_database()
    tanya("Produk apa yang paling laku bulan lalu, dan berapa pendapatannya?")
    # Coba juga: "Kota mana yang pelanggannya paling banyak belanja kopi?"
    #            "Berapa rata-rata jumlah barang per pesanan tiap bulan?"
    print("\nUji pengaman:", validasi("DELETE FROM pesanan"), validasi("SELECT 1; DROP TABLE produk"))
