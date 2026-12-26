"""
mcp_agen_ollama.py — Agen AI yang memakai tools dari server MCP (Bab 23).

Alur: hubungkan ke server MCP → ambil daftar tools → ubah ke format "tools" LLM →
LLM (Ollama, API kompatibel OpenAI) memutuskan memanggil tool → klien MCP menjalankannya → ulangi.

Mode:
  python mcp_agen_ollama.py --demo   # tanpa LLM: "LLM" tiruan memanggil tool, untuk melihat alurnya
  python mcp_agen_ollama.py          # dengan Ollama (model yang mendukung tool calling)
Butuh: pip install "mcp[cli]" openai
"""
import asyncio, json, os, sys
from mcp import Client, StdioServerParameters

SERVER = StdioServerParameters(command=sys.executable,
    args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server_toko.py")])
MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")

def mcp_ke_tool_llm(tool):
    """Ubah definisi tool MCP menjadi format function-calling yang dipahami LLM."""
    return {"type": "function", "function": {
        "name": tool.name, "description": tool.description or "", "parameters": tool.input_schema}}

class LLMTiruan:
    """Meniru LLM untuk mode --demo: langkah 1 minta tool, langkah 2 menjawab."""
    def __init__(self): self.langkah = 0
    def jawab(self, pesan, tools):
        self.langkah += 1
        if self.langkah == 1:
            return {"tool_calls": [{"id": "t1", "name": "cari_produk", "arguments": {"kategori": "kopi", "harga_maks": 100000}}]}
        hasil = pesan[-1]["content"]
        return {"content": f"(demo) Berdasarkan data toko, kopi di bawah Rp100.000: {hasil}"}

class LLMOllama:
    def __init__(self):
        from openai import OpenAI
        self.c = OpenAI(base_url=os.getenv("LLM_URL", "http://localhost:11434/v1"), api_key="ollama")
    def jawab(self, pesan, tools):
        m = self.c.chat.completions.create(model=MODEL, messages=pesan, tools=tools).choices[0].message
        if m.tool_calls:
            return {"tool_calls": [{"id": t.id, "name": t.function.name,
                                    "arguments": json.loads(t.function.arguments or "{}")} for t in m.tool_calls]}
        return {"content": m.content}

async def main(pertanyaan):
    llm = LLMTiruan() if "--demo" in sys.argv else LLMOllama()
    async with Client(SERVER) as klien:
        tools = [mcp_ke_tool_llm(t) for t in (await klien.list_tools()).tools]
        print("Tools dari server MCP:", [t["function"]["name"] for t in tools])
        pesan = [{"role": "system", "content": "Kamu CS Toko Kopi Nusantara. Gunakan tools untuk data yang akurat."},
                 {"role": "user", "content": pertanyaan}]
        for _ in range(5):                                   # batas langkah agar tidak berputar
            r = llm.jawab(pesan, tools)
            if "tool_calls" not in r:
                return r["content"]
            pesan.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": json.dumps(t["arguments"])}}
                for t in r["tool_calls"]]})
            for t in r["tool_calls"]:
                print(f"  [MCP] memanggil {t['name']}({t['arguments']})")
                hasil = await klien.call_tool(t["name"], t["arguments"])
                isi = "\n".join(getattr(c, "text", "") for c in hasil.content)
                pesan.append({"role": "tool", "tool_call_id": t["id"], "content": isi})
        return "Maaf, tidak berhasil menyelesaikan permintaan."

print(asyncio.run(main("Kopi apa saja yang harganya di bawah 100 ribu dan masih ada stoknya?")))
