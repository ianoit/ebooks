"""Bab 26 - Mengapa bahasa Indonesia sering "lebih mahal" bagi LLM, dan cara mendeteksi bahasa.

Eksperimen 1: melatih tiga tokenizer BPE dengan campuran data berbeda, lalu
              menghitung jumlah token untuk kalimat yang SAMA dalam bahasa Inggris dan Indonesia.
              Teks Inggris diambil dari dokumentasi pustaka standar Python di komputermu,
              teks Indonesia dari paragraf-paragraf buku ini (data/korpus_indonesia.txt).
Eksperimen 2: pendeteksi bahasa sederhana (Indonesia, Inggris, Melayu, Jawa, Sunda)
              dengan n-gram huruf + Naive Bayes.
Butuh: pip install "tokenizers<1" scikit-learn.  Waktu: ±10-60 detik.
"""
import os, sys, importlib, inspect, random, re, warnings
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
warnings.filterwarnings("ignore")
random.seed(0)
FOLDER = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- korpus
def teks_inggris(batas=4_000_000):
    potongan, total = [], 0
    # Hanya modul pustaka standar Python (bukan file di folder ini), dan lewati modul yang punya efek samping
    lewati = {"antigravity", "this", "idlelib", "tkinter", "turtle", "turtledemo", "pydoc_data", "__main__"}
    for nama in sorted(sys.stdlib_module_names):
        if nama.startswith("_") or nama in lewati:
            continue
        try:
            mod = importlib.import_module(nama)
        except Exception:
            continue
        for _, obj in inspect.getmembers(mod):
            doc = inspect.getdoc(obj) if (inspect.isfunction(obj) or inspect.isclass(obj)) else None
            if doc and len(doc) > 200:
                potongan.append(doc); total += len(doc)
        if total > batas:
            break
    return potongan

def teks_indonesia():
    """Teks bahasa Indonesia: kumpulan paragraf dari buku ini, disimpan tetap di data/korpus_indonesia.txt."""
    teks = open(os.path.join(FOLDER, "data", "korpus_indonesia.txt"), encoding="utf-8").read()
    return [p for p in teks.split("\n\n") if len(p) > 80]

ing, ind = teks_inggris(), teks_indonesia()
n_ing, n_ind = sum(map(len, ing)), sum(map(len, ind))
print(f"Korpus: Inggris {n_ing/1e6:.1f} juta karakter, Indonesia {n_ind/1e6:.1f} juta karakter")

def ambil(daftar, n_karakter):
    hasil, total = [], 0
    for p in random.sample(daftar, len(daftar)):
        if total >= n_karakter: break
        hasil.append(p); total += len(p)
    return hasil

def latih_tokenizer(teks, kosakata=8000):
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(teks, trainers.BpeTrainer(vocab_size=kosakata, special_tokens=["[UNK]"],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                      show_progress=False))
    return tok

# Kalimat uji yang SAMA artinya (tidak ada di korpus latih)
UJI = [
    ("The farmers harvested the coffee earlier this year because the rainy season arrived late.",
     "Para petani memanen kopi lebih awal tahun ini karena musim hujan datang terlambat."),
    ("Please send the revised invoice before Friday so that the payment can be processed.",
     "Tolong kirimkan faktur yang sudah diperbaiki sebelum hari Jumat agar pembayarannya bisa diproses."),
    ("Our customers are happy with the new delivery service.",
     "Pelanggan kami senang dengan layanan pengiriman yang baru."),
    ("The students were asked to summarize the article in their own words.",
     "Para siswa diminta meringkas artikel itu dengan kata-kata mereka sendiri."),
]

# Total karakter latih dibuat sama (2 juta) agar adil; yang berbeda hanya CAMPURANNYA
CAMPURAN = {"Didominasi Inggris (98:2)": 0.02, "Seimbang (50:50)": 0.5, "Didominasi Indonesia (10:90)": 0.9}
TOTAL = min(2_000_000, int(n_ind / 0.9) - 1000, n_ing)
print(f"\nEksperimen 1 - jumlah token untuk kalimat yang sama (kosakata 8.000, data latih {TOTAL/1e6:.1f} juta karakter)")
print(f"{'Tokenizer':30s}{'Inggris':>9s}{'Indonesia':>11s}{'Rasio':>8s}")
for nama, porsi_id in CAMPURAN.items():
    tok = latih_tokenizer(ambil(ing, TOTAL * (1 - porsi_id)) + ambil(ind, TOTAL * porsi_id))
    t_en = sum(len(tok.encode(e).ids) for e, _ in UJI)
    t_id = sum(len(tok.encode(i).ids) for _, i in UJI)
    print(f"{nama:30s}{t_en:9d}{t_id:11d}{t_id/t_en:8.2f}x")
    if porsi_id == 0.02:
        contoh = UJI[2][1]
        pecahan = [tok.id_to_token(i).replace("Ġ", "▁") for i in tok.encode(contoh).ids]
        tok_inggris_dominan = pecahan
print("\nContoh pemotongan oleh tokenizer yang didominasi Inggris:")
print(" | ".join(tok_inggris_dominan))

# ---------------------------------------------------------------- deteksi bahasa
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

DATA = {
 "id": ["Saya mau pergi ke pasar sekarang.", "Kamu sudah makan belum?", "Rumah saya dekat dengan sekolah.",
        "Bapak sedang tidur di kamar.", "Besok saya tidak masuk sekolah karena sakit.", "Apa kabar, baik-baik saja?",
        "Airnya masih panas sekali.", "Adik saya suka bermain bola.", "Terima kasih banyak atas bantuannya.",
        "Hujan deras sejak pagi.", "Saya belum tahu caranya.", "Nasi ini enak sekali."],
 "en": ["I want to go to the market now.", "Have you eaten yet?", "My house is near the school.",
        "Father is sleeping in the room.", "Tomorrow I will not go to school because I am sick.", "How are you, all good?",
        "The water is still very hot.", "My little brother likes playing football.", "Thank you very much for your help.",
        "It has been raining heavily since morning.", "I don't know how yet.", "This rice is really delicious."],
 "ms": ["Saya hendak pergi ke kedai sekarang.", "Awak sudah makan belum?", "Rumah saya dekat dengan sekolah.",
        "Ayah sedang tidur di dalam bilik.", "Esok saya tidak ke sekolah kerana sakit.", "Apa khabar, semuanya baik?",
        "Air itu masih panas sangat.", "Adik saya suka bermain bola sepak.", "Terima kasih banyak atas bantuan awak.",
        "Hujan lebat sejak pagi tadi.", "Saya belum faham caranya.", "Nasi ini sedap betul."],
 "jv": ["Aku arep lunga menyang pasar saiki.", "Kowe wis mangan durung?", "Omahku cedhak karo sekolah.",
        "Bapak lagi turu ing kamar.", "Sesuk aku ora mlebu sekolah amarga lara.", "Piye kabare, apik-apik wae?",
        "Wedange isih panas banget.", "Adhiku seneng dolanan bal.", "Matur nuwun sanget kanggo bantuane.",
        "Udane deres wiwit esuk.", "Aku durung ngerti carane.", "Sega iki enak tenan."],
 "su": ["Abdi bade angkat ka pasar ayeuna.", "Anjeun parantos tuang teu acan?", "Bumi abdi caket ka sakola.",
        "Bapa nuju kulem di kamar.", "Enjing abdi teu sakola margi teu damang.", "Kumaha damang, sae?",
        "Caina masih panas pisan.", "Adi abdi resep ulin bal.", "Hatur nuhun pisan kana bantosanana.",
        "Hujan gede ti isuk keneh.", "Abdi teu acan terang carana.", "Sangu ieu raos pisan."],
}
UJI_BAHASA = [
    ("Tolong bawakan buku itu ke kelas.", "id"), ("Please bring that book to the class.", "en"),
    ("Tolong bawakan buku itu ke bilik darjah.", "ms"), ("Tulung gawakna buku kuwi menyang kelas.", "jv"),
    ("Punten candak buku eta ka kelas.", "su"), ("Kami sudah sampai di bandara.", "id"),
    ("Kowe arep tuku apa?", "jv"), ("Abdi nuju diajar basa Inggris.", "su"),
]
X = [k for b in DATA for k in DATA[b]]; y = [b for b in DATA for _ in DATA[b]]
detektor = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4)), MultinomialNB(alpha=0.1))
detektor.fit(X, y)
print("\nEksperimen 2 - deteksi bahasa (id=Indonesia, en=Inggris, ms=Melayu, jv=Jawa, su=Sunda)")
benar = 0
for kalimat, label in UJI_BAHASA:
    p = detektor.predict_proba([kalimat])[0]
    tebak = detektor.classes_[p.argmax()]
    benar += tebak == label
    print(f"  {'✓' if tebak == label else '✗'} {kalimat:45s} -> {tebak} ({p.max():.0%})  [seharusnya {label}]")
print(f"Benar {benar} dari {len(UJI_BAHASA)}")
