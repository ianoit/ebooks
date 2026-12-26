"""Bab 15 & 25 - Kalkulator kebutuhan memori dan perkiraan kecepatan LLM.

Semua angka adalah PERKIRAAN untuk perencanaan, bukan angka pasti.
Contoh:
  python kalkulator_memori_ai.py                       # tabel ringkas semua model
  python kalkulator_memori_ai.py --memori 8 --bandwidth 60 --konteks 4096
       (cari model terbaik untuk laptop RAM 8 GB tanpa GPU)
Tanpa pustaka tambahan.
"""
import argparse

# Arsitektur beberapa model terbuka populer (dari config.json masing-masing)
#   nama: (parameter dalam miliar, jumlah lapisan, jumlah KV head, dimensi head)
MODEL = {
    "Qwen2.5-0.5B": (0.49, 24, 2, 64),
    "Qwen2.5-1.5B": (1.54, 28, 2, 128),
    "Qwen2.5-3B":   (3.09, 36, 2, 128),
    "Qwen2.5-7B":   (7.62, 28, 4, 128),
    "Llama-3.1-8B": (8.03, 32, 8, 128),
    "Qwen2.5-14B":  (14.7, 48, 8, 128),
}
# Rata-rata bit per bobot untuk format GGUF (kira-kira; ada bagian yang disimpan lebih teliti)
KUANTISASI = {"Q3_K_M": 3.9, "Q4_K_M": 4.85, "Q5_K_M": 5.7, "Q8_0": 8.5, "F16": 16.0}

def gb_bobot(param_miliar, bit):
    return param_miliar * 1e9 * bit / 8 / 1e9

def gb_kv_cache(lapisan, kv_head, dim_head, konteks, byte_per_angka=2):
    per_token = 2 * lapisan * kv_head * dim_head * byte_per_angka     # 2 = Key dan Value
    return per_token * konteks / 1e9

def gb_training(param_miliar, cara):
    """Perkiraan kasar memori training (tanpa aktivasi)."""
    p = param_miliar * 1e9
    if cara == "penuh":   # bobot + gradien + 2 catatan AdamW + salinan FP32 ≈ 16 byte/parameter
        return p * 16 / 1e9
    if cara == "lora":    # bobot BF16 (2 byte) + adapter kecil
        return p * 2 / 1e9 * 1.1
    if cara == "qlora":   # bobot 4-bit (±0,55 byte) + adapter kecil
        return p * 0.55 / 1e9 * 1.15
    raise ValueError(cara)

def token_per_detik(gb_model, bandwidth_gbps, efisiensi=0.6):
    """Setiap token baru harus membaca SEMUA bobot sekali dari memori."""
    return bandwidth_gbps / gb_model * efisiensi

def tabel(konteks):
    print(f"Kebutuhan memori untuk inferensi (konteks {konteks} token, KV cache FP16):\n")
    kepala = f"{'Model':14s}" + "".join(f"{q:>9s}" for q in KUANTISASI) + "   KV cache"
    print(kepala); print("-" * len(kepala))
    for nama, (p, l, kv, d) in MODEL.items():
        kv_gb = gb_kv_cache(l, kv, d, konteks)
        baris = f"{nama:14s}" + "".join(f"{gb_bobot(p, b)+kv_gb+0.5:8.1f}G" for b in KUANTISASI.values())
        print(baris + f"   {kv_gb:6.2f} G")
    print("\n(+0,5 GB untuk keperluan lain program. Sisakan juga memori untuk sistem operasi.)")
    print("\nMemori training (tanpa aktivasi):")
    for nama in ["Qwen2.5-1.5B", "Qwen2.5-7B", "Llama-3.1-8B"]:
        p = MODEL[nama][0]
        print(f"  {nama:14s} penuh {gb_training(p,'penuh'):6.1f} GB | LoRA {gb_training(p,'lora'):5.1f} GB"
              f" | QLoRA {gb_training(p,'qlora'):5.1f} GB")

def rekomendasi(memori_gb, bandwidth, konteks, sisa_os):
    tersedia = memori_gb - sisa_os
    print(f"Memori yang bisa dipakai model: {tersedia:.1f} GB, bandwidth ±{bandwidth} GB/detik, "
          f"konteks {konteks} token\n")
    calon = []
    for nama, (p, l, kv, d) in MODEL.items():
        for q, bit in KUANTISASI.items():
            if bit < 4 and p < 7:      # model kecil + kuantisasi sangat rendah biasanya terlalu rusak
                continue
            total = gb_bobot(p, bit) + gb_kv_cache(l, kv, d, konteks) + 0.5
            if total <= tersedia:
                calon.append((p, bit, nama, q, total, token_per_detik(gb_bobot(p, bit), bandwidth)))
    if not calon:
        print("Tidak ada model dalam daftar yang muat. Kurangi konteks atau pakai model yang lebih kecil.")
        return
    calon.sort(key=lambda c: (c[1] >= 4.8, c[0], c[1]), reverse=True)   # utamakan Q4_K_M ke atas, lalu model terbesar
    print(f"{'Model':14s}{'Kuant.':>8s}{'Memori':>9s}{'Perkiraan kecepatan':>22s}")
    for p, bit, nama, q, total, tps in calon[:6]:
        print(f"{nama:14s}{q:>8s}{total:8.1f}G{tps:14.1f} token/detik")
    print("\nAturan praktis: pilih model TERBESAR yang muat dengan Q4_K_M atau lebih tinggi,")
    print("selama kecepatannya masih nyaman (umumnya di atas ±5-10 token/detik untuk chat).")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--memori", type=float, help="RAM (tanpa GPU) atau VRAM GPU, dalam GB")
    ap.add_argument("--bandwidth", type=float, default=60, help="bandwidth memori GB/detik")
    ap.add_argument("--konteks", type=int, default=4096)
    ap.add_argument("--sisa-os", type=float, default=None,
                    help="memori yang disisakan untuk sistem (bawaan: 3 GB untuk RAM, 0,5 GB untuk VRAM)")
    ap.add_argument("--gpu", action="store_true", help="angka --memori adalah VRAM GPU")
    a = ap.parse_args()
    if a.memori is None:
        tabel(a.konteks)
    else:
        sisa = a.sisa_os if a.sisa_os is not None else (0.5 if a.gpu else 3.0)
        rekomendasi(a.memori, a.bandwidth, a.konteks, sisa)
