"""Bab 22 - Chatbot dengan memori jangka panjang (ingat antar percakapan).

Alur setiap pesan:
  1. AMBIL memori yang relevan dari file JSON (pencarian TF-IDF).
  2. SUSUN prompt: instruksi + memori + beberapa pesan terakhir.
  3. JAWAB dengan LLM (Ollama).
  4. EKSTRAK fakta baru yang layak diingat dari pesan pengguna, lalu SIMPAN/PERBARUI.

Mode:
  python memori_chatbot.py --demo     # tanpa LLM: simulasi 2 hari percakapan (ekstraksi pakai aturan sederhana)
  python memori_chatbot.py            # chat sungguhan: butuh `pip install ollama` dan Ollama berjalan
Perintah saat chat: /memori (lihat isi memori), /lupakan <kata>, /keluar
Butuh: scikit-learn.
"""
import json, os, re, sys, uuid
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FILE_MEMORI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memori_pengguna.json")
MODEL = "qwen2.5:7b"
KUNCI_TUNGGAL = {"nama", "kota", "pekerjaan"}        # hanya boleh satu nilai; nilai baru menggantikan yang lama
KUNCI_INTI = KUNCI_TUNGGAL | {"suka", "tidak_suka"}  # "profil" singkat yang selalu dikirim ke LLM

# ------------------------------------------------------------------ penyimpanan
class Memori:
    def __init__(self, path=FILE_MEMORI):
        self.path = path
        self.data = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []

    def simpan_file(self):
        json.dump(self.data, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    def aktif(self):
        return [m for m in self.data if m["aktif"]]

    def tambah(self, kunci, isi, sumber):
        sekarang = datetime.now().isoformat(timespec="seconds")
        if kunci in KUNCI_TUNGGAL:                                   # fakta tunggal: nonaktifkan nilai lama
            for m in self.aktif():
                if m["kunci"] == kunci:
                    if m["isi"].lower() == isi.lower():
                        return "sudah ada"
                    m["aktif"] = False; m["diganti_pada"] = sekarang
                    isi_baru = f"{isi} (sebelumnya: {m['isi']})"
                    self.data.append(dict(id=uuid.uuid4().hex[:8], kunci=kunci, isi=isi_baru,
                                          dibuat=sekarang, sumber=sumber, aktif=True))
                    self.simpan_file(); return "diperbarui"
        else:                                                        # fakta ganda: cegah duplikat
            for m in self.aktif():
                if m["kunci"] == kunci and mirip(m["isi"], isi) > 0.8:
                    return "sudah ada"
        self.data.append(dict(id=uuid.uuid4().hex[:8], kunci=kunci, isi=isi,
                              dibuat=sekarang, sumber=sumber, aktif=True))
        self.simpan_file(); return "disimpan"

    def lupakan(self, kata):
        n = 0
        for m in list(self.data):
            if kata.lower() in m["isi"].lower():
                self.data.remove(m); n += 1                          # benar-benar dihapus, bukan sekadar dinonaktifkan
        self.simpan_file(); return n

    def cari(self, pertanyaan, k=5):
        """Memori inti (profil singkat) selalu ikut; catatan lain dicari yang paling relevan."""
        aktif = self.aktif()
        if not aktif:
            return []
        wajib = [m for m in aktif if m["kunci"] in KUNCI_INTI][-10:]
        lain = [m for m in aktif if m["kunci"] not in KUNCI_INTI]
        if not lain:
            return wajib
        teks = [f"{m['kunci']} {m['isi']}" for m in lain]
        vek = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(teks + [pertanyaan])
        skor = cosine_similarity(vek.transform([pertanyaan]), vek.transform(teks))[0]
        urut = sorted(zip(skor, range(len(lain))), reverse=True)
        return wajib + [lain[i] for s, i in urut[:k] if s > 0.05]

def mirip(a, b):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([a, b])
    return cosine_similarity(v.transform([a]), v.transform([b]))[0, 0]

# ------------------------------------------------------------------ ekstraksi fakta
SENSITIF = re.compile(r"\b(penyakit|sakit|diabetes|depresi|hamil|agama|gaji|utang|hutang|pin|password|nik|rekening)\b", re.I)
ATURAN = [   # (pola, kunci, cara menulis isinya)
    (r"\b(?:nama saya|panggil saya|namaku)\s+([A-Z][a-z]+)", "nama", "{}"),
    (r"\b(?i:saya|aku)\s+(?i:tinggal di|pindah ke)\s+([A-Z][a-z]+)", "kota", "{}"),
    (r"\b(?:saya|aku)\s+(?:kerja|bekerja)\s+(?:sebagai|jadi)\s+([a-z ]+?)(?:[.,!]|$)", "pekerjaan", "{}"),
    (r"\b(?:saya|aku)\s+(?:suka|senang|lebih suka)\s+([a-z ]+?)(?:[.,!]|$)", "suka", "suka {}"),
    (r"\b(?:saya|aku)\s+(?:tidak|nggak|gak|ga)\s+(?:suka|minum|makan)\s+([a-z ]+?)(?:[.,!]|$)", "tidak_suka", "tidak suka/tidak mengonsumsi {}"),
    (r"\bingat(?:lah)? (?:bahwa )?(.+?)(?:[.!]|$)", "catatan", "{}"),
]

def ekstrak_aturan(pesan):
    """Versi demo: aturan sederhana. Versi sungguhan: minta LLM (lihat ekstrak_llm)."""
    if SENSITIF.search(pesan):
        return [], True                                              # jangan simpan apa pun dari pesan sensitif
    fakta = []
    for pola, kunci, fmt in ATURAN:
        for m in re.finditer(pola, pesan, flags=re.I if kunci not in ("nama", "kota") else 0):
            fakta.append((kunci, fmt.format(m.group(1).strip())))
    return fakta, False

SKEMA = {"type": "object", "properties": {"fakta": {"type": "array", "items": {"type": "object", "properties": {
    "kunci": {"type": "string", "enum": ["nama", "kota", "pekerjaan", "suka", "tidak_suka", "catatan"]},
    "isi": {"type": "string"}}, "required": ["kunci", "isi"]}}}, "required": ["fakta"]}

def ekstrak_llm(pesan):
    from ollama import chat
    if SENSITIF.search(pesan):
        return [], True
    prompt = ("Ambil FAKTA TAHAN LAMA tentang pengguna dari pesan berikut yang berguna untuk percakapan di masa depan "
              "(nama, kota, pekerjaan, kesukaan, hal yang tidak disukai, atau hal yang diminta untuk diingat). "
              "JANGAN ambil hal sementara (suasana hati hari ini, pertanyaan sekali saja), dan JANGAN ambil data "
              "sensitif (kesehatan, keuangan, agama, nomor identitas). Jika tidak ada, kembalikan daftar kosong.\n\n"
              f"<pesan>{pesan}</pesan>")
    r = chat(model=MODEL, messages=[{"role": "user", "content": prompt}], format=SKEMA, options={"temperature": 0})
    return [(f["kunci"], f["isi"]) for f in json.loads(r.message.content)["fakta"]], False

# ------------------------------------------------------------------ menyusun prompt & menjawab
def susun_prompt(memori_relevan, riwayat, pesan):
    daftar = "\n".join(f"- [{m['kunci']}] {m['isi']} (dicatat {m['dibuat'][:10]})" for m in memori_relevan) or "- (belum ada)"
    system = ("Kamu asisten Toko Kopi Nusantara yang ramah. Berikut catatan tentang pengguna dari percakapan sebelumnya. "
              "Gunakan hanya jika relevan, jangan menyebutkannya satu per satu tanpa alasan, dan jika catatan "
              "tampak bertentangan dengan pesan terbaru, ikuti pesan terbaru.\n"
              f"<memori_pengguna>\n{daftar}\n</memori_pengguna>")
    return [{"role": "system", "content": system}] + riwayat[-6:] + [{"role": "user", "content": pesan}]

def proses(memori, riwayat, pesan, pakai_llm, tampilkan_prompt=False):
    relevan = memori.cari(pesan)
    pesan_llm = susun_prompt(relevan, riwayat, pesan)
    if tampilkan_prompt:
        print("   ┌─ isi <memori_pengguna> yang dikirim ke LLM:")
        for baris in pesan_llm[0]["content"].split("<memori_pengguna>\n")[1].split("\n</memori")[0].split("\n"):
            print("   │ " + baris)
    if pakai_llm:
        from ollama import chat
        jawaban = chat(model=MODEL, messages=pesan_llm, options={"temperature": 0.3}).message.content
    else:
        jawaban = "(mode demo: di sini LLM menjawab berdasarkan prompt di atas)"
    fakta, sensitif = (ekstrak_llm if pakai_llm else ekstrak_aturan)(pesan)
    for kunci, isi in fakta:
        status = memori.tambah(kunci, isi, sumber=pesan[:60])
        print(f"   [memori] {kunci}: {isi} -> {status}")
    if sensitif:
        print("   [memori] pesan mengandung info sensitif -> tidak ada yang disimpan")
    riwayat += [{"role": "user", "content": pesan}, {"role": "assistant", "content": jawaban}]
    return jawaban

# ------------------------------------------------------------------ demo & chat
def demo():
    if os.path.exists(FILE_MEMORI):
        os.remove(FILE_MEMORI)
    hari = {
        "HARI 1": ["Halo, nama saya Rina. Saya tinggal di Bandung.",
                   "Saya suka kopi yang tidak terlalu asam. Saya tidak minum susu.",
                   "Oh ya, saya bekerja sebagai guru SD.",
                   "Saya lagi sakit flu nih, kopi apa yang enak?"],
        "HARI 2 (program dibuka ulang, riwayat chat kosong)": [
                   "Rekomendasikan kopi untuk saya dong.",
                   "Sekarang saya tinggal di Surabaya, ongkirnya berapa?",
                   "Ingat bahwa saya biasa pesan setiap awal bulan.",
                   "Kapan biasanya saya pesan kopi?"],
    }
    for judul, daftar in hari.items():
        print(f"\n===== {judul} =====")
        memori, riwayat = Memori(), []                               # memori dibaca ulang dari file
        for p in daftar:
            print(f"\nPengguna: {p}")
            proses(memori, riwayat, p, pakai_llm=False, tampilkan_prompt=judul.startswith("HARI 2"))
    print("\n===== Isi file memori_pengguna.json =====")
    for m in Memori().data:
        print(f"  {'AKTIF   ' if m['aktif'] else 'diganti '} [{m['kunci']}] {m['isi']}")
    print("\nPerintah lupakan 'Surabaya':", Memori().lupakan("Surabaya"), "catatan dihapus")

def chat_sungguhan():
    memori, riwayat = Memori(), []
    print("Chat dengan memori. Perintah: /memori, /lupakan <kata>, /keluar")
    while True:
        pesan = input("\nKamu: ").strip()
        if pesan == "/keluar":
            break
        if pesan == "/memori":
            for m in memori.aktif():
                print(f"  [{m['kunci']}] {m['isi']}")
            continue
        if pesan.startswith("/lupakan "):
            print("  dihapus:", memori.lupakan(pesan.split(" ", 1)[1])); continue
        print("AI:", proses(memori, riwayat, pesan, pakai_llm=True))

if __name__ == "__main__":
    demo() if "--demo" in sys.argv else chat_sungguhan()
