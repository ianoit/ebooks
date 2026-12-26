"""
mcp_klien_uji.py — Klien MCP sederhana untuk menguji mcp_server_toko.py (Bab 23).
Klien menjalankan server sebagai proses terpisah (transport stdio), lalu:
melihat daftar tools/resources/prompts, memanggil tools, membaca resource, mengambil prompt.

Jalankan:  python mcp_klien_uji.py
"""
import asyncio, os, sys
from mcp import Client, StdioServerParameters

SERVER = StdioServerParameters(
    command=sys.executable,
    args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server_toko.py")],
)

def teks(hasil):
    """Ambil teks dari hasil call_tool / read_resource / get_prompt."""
    isi = getattr(hasil, "content", None) or getattr(hasil, "contents", None) or getattr(hasil, "messages", None)
    keluaran = []
    for item in isi:
        item = getattr(item, "content", item)           # untuk prompt: message.content
        keluaran.append(getattr(item, "text", str(item)))
    return "\n".join(keluaran)

async def main():
    async with Client(SERVER) as klien:
        alat = await klien.list_tools()
        print("TOOLS     :", [t.name for t in alat.tools])
        print("RESOURCES :", [str(r.uri) for r in (await klien.list_resources()).resources])
        print("TEMPLATES :", [t.uri_template for t in (await klien.list_resource_templates()).resource_templates])
        print("PROMPTS   :", [p.name for p in (await klien.list_prompts()).prompts])

        print("\nSkema input tool 'buat_pesanan':", alat.tools[2].input_schema["properties"])

        print("\n> cek_stok('kopi toraja')      :", teks(await klien.call_tool("cek_stok", {"produk": "kopi toraja"})))
        print("> cari_produk(kopi, ≤100rb)    :", teks(await klien.call_tool("cari_produk", {"kategori": "kopi", "harga_maks": 100000})))
        print("> buat_pesanan(Kopi Gayo, 2)    :", teks(await klien.call_tool("buat_pesanan", {"produk": "Kopi Gayo", "jumlah": 2, "pelanggan": "Rina"})))
        print("> cek_stok('Kopi Gayo')         :", teks(await klien.call_tool("cek_stok", {"produk": "Kopi Gayo"})))

        print("\n> baca toko://kebijakan:\n" + teks(await klien.read_resource("toko://kebijakan")))
        print("> baca produk://Kopi Kintamani :", teks(await klien.read_resource("produk://Kopi Kintamani")))
        prompt = await klien.get_prompt("balas_keluhan", {"keluhan": "Kopi saya datang bocor", "nada": "empatik"})
        print("\n> prompt balas_keluhan:\n" + teks(prompt))

asyncio.run(main())
