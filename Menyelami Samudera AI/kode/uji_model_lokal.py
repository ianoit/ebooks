"""Bab 25 - Membandingkan beberapa model lokal di Ollama: kecepatan DAN kualitas.

Pakai:  python uji_model_lokal.py qwen2.5:3b qwen2.5:7b llama3.2:3b
Butuh:  pip install ollama, aplikasi Ollama berjalan, dan model sudah di-pull.
Ganti daftar SOAL dengan pertanyaan dari pekerjaanmu sendiri (lihat Bab 40).
"""
import sys, time
from ollama import chat

# Setiap soal: pertanyaan + kata kunci yang WAJIB ada di jawaban yang benar
SOAL = [
    ("Berapa hasil 17 × 23? Jawab angkanya saja.", ["391"]),
    ("Apa ibu kota Provinsi Sulawesi Selatan? Jawab satu kata.", ["makassar"]),
    ("Ubah ke format JSON dengan kunci nama dan umur: Budi berusia 30 tahun.", ['"nama"', "30"]),
    ("Klasifikasikan sentimen: 'Pengirimannya lama dan barangnya rusak.' "
     "Jawab POSITIF, NEGATIF, atau NETRAL.", ["negatif"]),
    ("Jika semua kucing adalah hewan dan Tom adalah kucing, apakah Tom hewan? Jawab ya atau tidak.", ["ya"]),
]

def uji(model, konteks=4096):
    benar, token, detik_tulis, detik_baca = 0, 0, 0.0, 0.0
    chat(model=model, messages=[{"role": "user", "content": "halo"}],
         options={"num_predict": 1})                      # pemanasan: memuat model ke memori
    t0 = time.perf_counter()
    for pertanyaan, kunci in SOAL:
        r = chat(model=model, messages=[{"role": "user", "content": pertanyaan}],
                 options={"temperature": 0, "num_ctx": konteks, "num_predict": 200})
        jawaban = r.message.content.lower()
        benar += all(k.lower() in jawaban for k in kunci)
        token += r.eval_count or 0
        detik_tulis += (r.eval_duration or 0) / 1e9          # Ollama melaporkan dalam nanodetik
        detik_baca += (r.prompt_eval_duration or 0) / 1e9
    total = time.perf_counter() - t0
    return benar, token / max(detik_tulis, 1e-9), detik_baca / len(SOAL), total

if __name__ == "__main__":
    daftar = sys.argv[1:] or ["qwen2.5:3b"]
    print(f"{'Model':24s}{'Benar':>8s}{'Menulis':>16s}{'Baca prompt':>14s}{'Total':>9s}")
    for m in daftar:
        b, tps, baca, total = uji(m)
        print(f"{m:24s}{b:>4d}/{len(SOAL):<3d}{tps:10.1f} tok/s{baca:11.2f} s{total:8.1f} s")
