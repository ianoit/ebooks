"""Bab 21 - Agen sederhana dengan function calling.
Butuh: pip install openai, dan Ollama berjalan dengan model yang mendukung tool calling.
Jalankan: python agen_sederhana.py
"""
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
