"""Bab 47 - Tampilan web untuk Asisten Toko Kopi (Gradio).

  pip install gradio ollama scikit-learn
  python app.py              # LLM sungguhan lewat Ollama (jalankan: ollama pull qwen2.5:7b)
  python app.py --tiruan     # tanpa LLM, untuk mencoba alurnya
Buka alamat yang muncul (biasanya http://127.0.0.1:7860) di browser.
"""
import sys
import gradio as gr
from inti import Asisten

asisten = Asisten(mode="tiruan" if "--tiruan" in sys.argv else "ollama")

def balas(pesan, riwayat):
    return asisten.jawab(pesan)

def lihat_memori():
    return "\n".join(f"[{m['kunci']}] {m['isi']}" for m in asisten.memori.aktif()) or "(memori kosong)"

def hapus_memori(kata):
    return f"{asisten.memori.lupakan(kata)} catatan dihapus.\n\n" + lihat_memori()

with gr.Blocks(title="Asisten Toko Kopi Nusantara") as demo:
    gr.Markdown("## ☕ Asisten Toko Kopi Nusantara")
    gr.ChatInterface(balas, examples=["Berapa harga kopi gayo?", "Kopi toraja masih ada stok?",
                                      "Nama saya Rina, saya tidak minum susu.", "Retur maksimal berapa hari?"])
    with gr.Accordion("Memori tentang saya", open=False):
        isi = gr.Textbox(label="Yang diingat asisten", lines=6)
        gr.Button("Tampilkan").click(lihat_memori, outputs=isi)
        kata = gr.Textbox(label="Hapus catatan yang mengandung kata")
        gr.Button("Hapus").click(hapus_memori, inputs=kata, outputs=isi)

if __name__ == "__main__":
    demo.launch()
