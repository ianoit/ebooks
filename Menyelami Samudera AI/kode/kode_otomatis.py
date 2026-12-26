"""
kode_otomatis.py — AI menulis kode, menguji, lalu memperbaiki sendiri (loop generate → test → fix).

Mode:
  python kode_otomatis.py --demo     # tanpa LLM: memakai jawaban contoh (versi 1 sengaja salah)
  python kode_otomatis.py            # memakai LLM sungguhan lewat API kompatibel OpenAI
                                     # (default: Ollama lokal, model qwen2.5-coder:7b)
Env opsional: LLM_URL, LLM_MODEL, LLM_KEY
"""
import os, re, sys, subprocess, tempfile, textwrap

TUGAS = """Tulis fungsi Python `format_rupiah(angka: int) -> str` yang mengubah bilangan bulat
menjadi format Rupiah Indonesia. Contoh: 1500000 -> "Rp1.500.000", 0 -> "Rp0",
-25000 -> "-Rp25.000". Hanya tulis fungsinya, tanpa contoh pemakaian."""

TEST = textwrap.dedent("""
    from solusi import format_rupiah
    assert format_rupiah(1500000) == "Rp1.500.000", format_rupiah(1500000)
    assert format_rupiah(0) == "Rp0", format_rupiah(0)
    assert format_rupiah(999) == "Rp999", format_rupiah(999)
    assert format_rupiah(1000) == "Rp1.000", format_rupiah(1000)
    assert format_rupiah(-25000) == "-Rp25.000", format_rupiah(-25000)
    print("SEMUA TEST LULUS")
""")

# --- jawaban contoh untuk mode --demo (meniru LLM: percobaan pertama keliru) ---
DEMO = [
    "```python\ndef format_rupiah(angka: int) -> str:\n    return \"Rp\" + f\"{angka:,}\".replace(\",\", \".\")\n```",
    "```python\ndef format_rupiah(angka: int) -> str:\n    tanda = \"-\" if angka < 0 else \"\"\n"
    "    return tanda + \"Rp\" + f\"{abs(angka):,}\".replace(\",\", \".\")\n```",
]

def minta_llm(pesan, percobaan):
    if "--demo" in sys.argv:
        return DEMO[min(percobaan, len(DEMO) - 1)]
    from openai import OpenAI
    client = OpenAI(base_url=os.getenv("LLM_URL", "http://localhost:11434/v1"), api_key=os.getenv("LLM_KEY", "ollama"))
    resp = client.chat.completions.create(model=os.getenv("LLM_MODEL", "qwen2.5-coder:7b"), messages=pesan, temperature=0.2)
    return resp.choices[0].message.content

def ambil_kode(teks):
    m = re.search(r"```(?:python)?\n(.*?)```", teks, re.S)
    return m.group(1) if m else teks

def jalankan_test(kode):
    """Jalankan test di folder sementara, proses terpisah, dengan batas waktu (sandbox sederhana)."""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "solusi.py"), "w").write(kode)
        open(os.path.join(d, "test_solusi.py"), "w").write(TEST)
        try:
            r = subprocess.run([sys.executable, "-E", "-s", "test_solusi.py"], cwd=d, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False, "Timeout: kode berjalan lebih dari 10 detik (mungkin loop tak berujung)."
        return r.returncode == 0, (r.stdout + r.stderr)[-1500:]

pesan = [
    {"role": "system", "content": "Kamu programmer Python yang teliti. Balas hanya dengan satu blok kode ```python```."},
    {"role": "user", "content": TUGAS},
]
for percobaan in range(4):
    jawaban = minta_llm(pesan, percobaan)
    kode = ambil_kode(jawaban)
    lulus, keluaran = jalankan_test(kode)
    print(f"\n=== Percobaan {percobaan + 1} ===\n{kode.strip()}\n--- hasil test ---\n{keluaran.strip()}")
    if lulus:
        print("\nBerhasil! Kode lulus semua test. (Tetap review sebelum dipakai.)")
        break
    pesan += [{"role": "assistant", "content": jawaban},
              {"role": "user", "content": f"Test gagal dengan pesan berikut. Perbaiki kodenya.\n\n{keluaran}"}]
else:
    print("\nGagal setelah beberapa percobaan — saatnya manusia turun tangan.")
