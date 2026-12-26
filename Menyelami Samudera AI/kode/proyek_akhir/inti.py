"""Bab 47 - Proyek akhir: inti Asisten Toko Kopi Nusantara.

Menggabungkan komponen dari bab-bab sebelumnya:
  pembaca berkas (Bab 39) -> RAG + context engineering (Bab 20) -> alat/tool (Bab 17, 23)
  -> memori antar percakapan (Bab 22) -> guardrails (Bab 24) -> log untuk evaluasi (Bab 40, 44)
LLM: "ollama" (sungguhan, Bab 16) atau "tiruan" (tanpa model, untuk uji otomatis).
"""
import json, os, re, sys, time
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(FOLDER))                 # agar bisa memakai modul dari folder kode/
from baca_berkas import baca, potong_teks                   # Bab 39
from memori_chatbot import Memori, ekstrak_aturan           # Bab 22
from guardrails_mini import cek_input, samarkan             # Bab 24

STOK = {"kopi gayo": 12, "kopi toraja": 0, "kopi kintamani": 5, "kopi robusta lampung": 30,
        "teh melati": 8, "dripper v60": 3}

# ------------------------------------------------------------------ RAG
class Pengetahuan:
    def __init__(self, folder=os.path.join(FOLDER, "dokumen")):
        self.potongan = []
        for nama in sorted(os.listdir(folder)):
            teks = baca(os.path.join(folder, nama))
            for baris in teks.split("\n"):                     # potong per BARIS: satu baris = satu produk/aturan utuh
                if len(baris.strip()) > 15 and not baris.startswith("#"):
                    self.potongan.append({"teks": baris.strip(), "sumber": nama})
        self.vek = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([p["teks"] for p in self.potongan])
        self.matriks = self.vek.transform([p["teks"] for p in self.potongan])

    def cari(self, pertanyaan, k=3, ambang=0.25):
        skor = cosine_similarity(self.vek.transform([pertanyaan]), self.matriks)[0]
        urut = skor.argsort()[::-1][:k]
        return [dict(self.potongan[i], skor=round(float(skor[i]), 2)) for i in urut if skor[i] >= ambang]

# ------------------------------------------------------------------ alat
def cek_stok(produk):
    p = produk.lower().strip()
    for nama, jumlah in STOK.items():
        if p in nama or nama in p:
            return f"Stok {nama.title()}: {jumlah} unit" + (" (HABIS)" if jumlah == 0 else "")
    return f"Produk '{produk}' tidak ditemukan"

def deteksi_alat(pesan):
    """Mode tiruan: alat dipilih dengan aturan. Mode Ollama: LLM memilih sendiri lewat tool calling."""
    if re.search(r"\b(stok|tersedia|ready|masih ada)\b", pesan, re.I):
        for nama in STOK:
            if nama.split()[-1] in pesan.lower():
                return cek_stok(nama)
    return None

# ------------------------------------------------------------------ prompt (context engineering, Bab 20.13)
def susun_prompt(pesan, dokumen, memori, hasil_alat):
    mem = "\n".join(f"- {m['isi']}" for m in memori) or "- (belum ada)"
    dok = "\n".join(f'<sumber id="{i+1}" dari="{d["sumber"]}">{d["teks"]}</sumber>' for i, d in enumerate(dokumen)) or "(tidak ada)"
    alat = hasil_alat or "(tidak dipakai)"
    return (f"Kamu Sari, CS Toko Kopi Nusantara. Tanggal hari ini {datetime.now():%d-%m-%Y}. "
            "Jawab ramah, singkat (maks 3 kalimat), dalam bahasa Indonesia santai yang sopan, sapa dengan 'Kak'.\n"
            "Jawab HANYA berdasarkan <dokumen> dan <hasil_alat>. Jika tidak ada di sana, katakan belum tahu dan "
            "tawarkan menghubungkan ke admin. Gunakan <memori_pengguna> hanya jika relevan.\n\n"
            f"<memori_pengguna>\n{mem}\n</memori_pengguna>\n<dokumen>\n{dok}\n</dokumen>\n"
            f"<hasil_alat>{alat}</hasil_alat>\n\nPertanyaan: {pesan}")

# ------------------------------------------------------------------ LLM
def llm_tiruan(prompt, dokumen, hasil_alat, memori):
    """Pengganti LLM untuk pengujian: menyusun jawaban dari dokumen/alat teratas."""
    nama = next((m["isi"] for m in memori if m["kunci"] == "nama"), None)
    sapa = f"Kak {nama}" if nama else "Kak"
    if hasil_alat:
        return f"{sapa}, {hasil_alat[0].lower() + hasil_alat[1:]}."
    if not dokumen:
        return f"Maaf {sapa}, saya belum punya informasinya. Mau saya hubungkan ke admin?"
    return f"{sapa}, {dokumen[0]['teks'][0].lower() + dokumen[0]['teks'][1:]} [{dokumen[0]['sumber']}]"

def llm_ollama(prompt, model="qwen2.5:7b"):
    from ollama import chat
    return chat(model=model, messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.2, "num_ctx": 4096}).message.content

# ------------------------------------------------------------------ asisten
class Asisten:
    def __init__(self, mode="tiruan", file_memori=None, file_log=None):
        self.mode = mode
        self.pengetahuan = Pengetahuan()
        self.memori = Memori(file_memori or os.path.join(FOLDER, "memori.json"))
        self.file_log = file_log or os.path.join(FOLDER, "log.jsonl")

    def jawab(self, pesan):
        t0 = time.perf_counter()
        catatan = {"waktu": datetime.now().isoformat(timespec="seconds")}
        lolos, alasan = cek_input(pesan)                                   # 1. guardrail input
        if not lolos:
            catatan.update(status="ditolak", alasan=alasan)
            return self._selesai("Maaf Kak, saya tidak bisa membantu permintaan itu.", catatan, t0)
        pesan_aman, peta = samarkan(pesan)                                 # 2. samarkan data pribadi
        memori = self.memori.cari(pesan_aman)                              # 3. memori
        dokumen = self.pengetahuan.cari(pesan_aman)                        # 4. RAG
        hasil_alat = deteksi_alat(pesan_aman)                              # 5. alat
        prompt = susun_prompt(pesan_aman, dokumen, memori, hasil_alat)     # 6. susun konteks
        if self.mode == "ollama":
            jawaban = llm_ollama(prompt)
        else:
            jawaban = llm_tiruan(prompt, dokumen, hasil_alat, memori)
        harga_jawaban = set(re.findall(r"Rp\s?\d{1,3}(?:\.\d{3})*", jawaban))   # 7. guardrail output
        harga_sumber = set(re.findall(r"Rp\s?\d{1,3}(?:\.\d{3})*", " ".join(d["teks"] for d in dokumen)))
        if harga_jawaban - harga_sumber:
            catatan.update(status="diblokir", alasan=f"harga tidak ada di sumber: {harga_jawaban - harga_sumber}")
            jawaban = "Maaf Kak, saya cek ulang harganya dulu ya. Mohon tunggu sebentar."
        fakta, sensitif = ekstrak_aturan(pesan)                            # 8. perbarui memori
        for kunci, isi in fakta:
            self.memori.tambah(kunci, isi, sumber=pesan_aman[:60])
        catatan.update(pesan=pesan_aman, sumber=[d["sumber"] for d in dokumen], alat=hasil_alat,
                       memori_baru=fakta, status=catatan.get("status", "ok"))
        return self._selesai(jawaban, catatan, t0)

    def _selesai(self, jawaban, catatan, t0):
        catatan.update(jawaban=jawaban, durasi_ms=round((time.perf_counter() - t0) * 1000))
        with open(self.file_log, "a", encoding="utf-8") as f:            # 9. log (sudah tersamarkan)
            f.write(json.dumps(catatan, ensure_ascii=False) + "\n")
        return jawaban
