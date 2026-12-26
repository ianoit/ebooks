"""RAG sederhana: folder dokumen .txt/.md/.pdf -> tanya jawab dengan sumber.

Pasang: pip install chromadb sentence-transformers openai pypdf
LLM   : Ollama lokal (default) atau API kompatibel OpenAI lewat env LLM_URL, LLM_MODEL, LLM_KEY.
Jalankan: python rag_sederhana.py   (taruh dokumen di folder ./dokumen)
"""
import os, glob
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI


def chunk_teks(teks, ukuran=800, overlap=150):
    """Potong teks menjadi bagian-bagian, berusaha memotong di akhir paragraf/kalimat."""
    chunks, mulai = [], 0
    while mulai < len(teks):
        akhir = min(mulai + ukuran, len(teks))
        if akhir < len(teks):
            # cari titik potong yang "rapi" di sekitar akhir
            for pemisah in ["\n\n", "\n", ". "]:
                pos = teks.rfind(pemisah, mulai + ukuran // 2, akhir)
                if pos != -1:
                    akhir = pos + len(pemisah)
                    break
        chunks.append(teks[mulai:akhir].strip())
        if akhir >= len(teks):
            break
        mulai = max(akhir - overlap, mulai + 1)
    return [c for c in chunks if c]

FOLDER_DOKUMEN = "dokumen"
NAMA_EMBED = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_URL = os.getenv("LLM_URL", "http://localhost:11434/v1")    # Ollama default
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
LLM_KEY = os.getenv("LLM_KEY", "ollama")

# ---------- Indexing ----------
def muat_dokumen(folder):
    hasil = []
    for path in glob.glob(os.path.join(folder, "**", "*"), recursive=True):
        if path.endswith((".txt", ".md")):
            hasil.append((path, 1, open(path, encoding="utf-8").read()))
        elif path.endswith(".pdf"):
            from pypdf import PdfReader
            for i, hal in enumerate(PdfReader(path).pages):
                hasil.append((path, i + 1, hal.extract_text() or ""))
    return hasil

def bangun_index():
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=NAMA_EMBED)
    client = chromadb.PersistentClient(path="./db_rag")
    kol = client.get_or_create_collection("dok", embedding_function=ef, metadata={"hnsw:space": "cosine"})
    if kol.count() == 0:
        ids, docs, metas = [], [], []
        for path, hal, teks in muat_dokumen(FOLDER_DOKUMEN):
            for j, c in enumerate(chunk_teks(teks)):
                ids.append(f"{path}-{hal}-{j}")
                docs.append(c)
                metas.append({"file": os.path.basename(path), "halaman": hal})
        for i in range(0, len(docs), 100):                       # tambahkan per 100 agar hemat memori
            kol.add(ids=ids[i:i+100], documents=docs[i:i+100], metadatas=metas[i:i+100])
        print(f"Terindeks {len(docs)} potongan.")
    return kol

# ---------- Query ----------
def tanya(kol, llm, pertanyaan, k=4):
    hasil = kol.query(query_texts=[pertanyaan], n_results=k)
    blok = []
    for i, (doc, meta) in enumerate(zip(hasil["documents"][0], hasil["metadatas"][0]), 1):
        blok.append(f'<sumber id="{i}" file="{meta["file"]}" halaman="{meta["halaman"]}">\n{doc}\n</sumber>')
    prompt = (
        "Jawab pertanyaan HANYA berdasarkan dokumen berikut.\n\n"
        f"<dokumen>\n{chr(10).join(blok)}\n</dokumen>\n\n"
        "Jika jawabannya tidak ada di dokumen, katakan bahwa informasinya tidak ditemukan. "
        "Cantumkan nomor sumber seperti [1]. Jawab dalam Bahasa Indonesia.\n\n"
        f"Pertanyaan: {pertanyaan}"
    )
    resp = llm.chat.completions.create(
        model=LLM_MODEL, temperature=0.1,
        messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content, hasil["metadatas"][0]

if __name__ == "__main__":
    kol = bangun_index()
    llm = OpenAI(base_url=LLM_URL, api_key=LLM_KEY)
    while True:
        q = input("\nTanya (kosongkan untuk keluar): ").strip()
        if not q:
            break
        jawaban, sumber = tanya(kol, llm, q)
        print("\n" + jawaban)
        print("Sumber:", ", ".join(f'{s["file"]} hal.{s["halaman"]}' for s in sumber))
