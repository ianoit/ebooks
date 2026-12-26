# Bab 34 — AI untuk Suara dan Musik

> **Tingkat:** Menengah · **Prasyarat:** Bab 8 · **Perkiraan waktu belajar:** ±2 jam · **Jalur Pemula:** tidak

AI kini bisa **mendengar** (mengubah suara jadi teks), **berbicara** (teks jadi suara), **meniru suara**, **memisahkan vokal dari musik**, dan **menciptakan lagu**. Bab ini menjelaskan cara kerjanya dan menyediakan kode yang bisa langsung dicoba, termasuk membuat musik dari nol tanpa mengunduh model apa pun.

## 34.1 Suara di mata komputer

Suara adalah **getaran udara**. Mikrofon mengukurnya ribuan kali per detik:

- **Sample rate**: berapa kali suara diukur setiap detik. 16.000 Hz (16 kHz) cukup untuk ucapan; 44.100 Hz untuk musik berkualitas CD.
- Satu detik audio 44,1 kHz terdiri dari 44.100 angka. Lagu 3 menit berisi hampir 8 juta angka!

Ada dua cara utama untuk "melihat" suara:

![Waveform (atas) dan spektrogram (bawah) dari tiga nada C, E, G](../gambar/20-gelombang-spektrogram.png)

- **Waveform (gelombang)**: amplitudo terhadap waktu.
- **Spektrogram**: menunjukkan frekuensi apa saja yang muncul di setiap waktu, seperti "foto" dari suara. Versi yang disesuaikan dengan pendengaran manusia disebut **mel-spectrogram**. Banyak model audio sebenarnya memproses spektrogram ini **seperti memproses gambar**.

## 34.2 Peta tugas AI audio

| Tugas | Masukan → Keluaran | Contoh model/alat terbuka |
|---|---|---|
| **ASR** (speech-to-text) | Suara → teks | Whisper, MMS, model ASR Indonesia di Hugging Face |
| **TTS** (text-to-speech) | Teks → suara | MMS-TTS (punya bahasa Indonesia), Piper, Kokoro, dll. |
| **Voice cloning** | Contoh suara + teks → suara orang itu | Berbagai model TTS zero-shot |
| **Speech-to-speech / terjemahan suara** | Suara → suara bahasa lain | SeamlessM4T |
| **Pemisahan sumber** | Lagu → vokal, drum, bass, lainnya | Demucs |
| **Musik dari teks** | Prompt → lagu/instrumental | MusicGen, Stable Audio Open, model musik komersial |
| **Efek suara** | Prompt → suara (hujan, pintu berderit) | AudioGen, Stable Audio Open |
| **Model suara percakapan** | Bicara langsung dengan AI secara real-time | Fitur voice berbagai asisten AI |

## 34.3 Cara AI membuat musik

Ada tiga pendekatan utama:

**1. Token audio + Transformer (contoh: MusicGen).** Audio dikompres oleh **neural audio codec** (misalnya EnCodec) menjadi **token-token diskret**, seperti kata dalam kalimat. Lalu Transformer yang mirip LLM menebak **token audio berikutnya**. Cara kerjanya persis seperti GPT (Bab 13), hanya saja "kosakatanya" berupa potongan suara.

![Alur MusicGen: teks dipahami, token audio ditebak satu per satu, lalu diubah jadi suara](../gambar/20-musicgen.png)

**2. Difusi laten (contoh: Stable Audio).** Caranya sama seperti pada gambar (Bab 33), tetapi ruang latennya berisi audio atau spektrogram.

**3. Musik simbolik (MIDI/notasi).** Model menghasilkan **not balok** (nada, durasi, instrumen), lalu dimainkan oleh synthesizer. Cara ini lebih ringan dan mudah diedit, tetapi kualitas suaranya bergantung pada instrumen virtual yang dipakai.

## 34.4 Praktik 1: membuat musik dari nol (tanpa unduhan model)

`kode/musik_dari_nol.py` membuat "AI musik" yang paling sederhana dengan pendekatan simbolik:

1. **Data latih:** beberapa melodi pendek ciptaan sendiri, ditulis sebagai token `nada:ketukan`, misalnya `C4:1 D4:1 E4:2`.
2. **Training:** menghitung pola "setelah dua token ini, token apa yang biasanya muncul?" (**rantai Markov orde-2**). Ini adalah versi kecil dari ide "tebak token berikutnya".
3. **Generasi:** token demi token dengan **temperature** (Bab 13).
4. **Sintesis:** setiap nada diubah menjadi gelombang (nada dasar + harmonik + peluruhan, mirip bilah metalofon), ditambah iringan bass, lalu disimpan sebagai WAV.

```python
# Training: hitung pola
pola = defaultdict(Counter)
for lagu in data:
    token = ["<awal>", "<awal>"] + lagu + ["<akhir>"]
    for a, b, c in zip(token, token[1:], token[2:]):
        pola[(a, b)][c] += 1

# Generasi dengan temperature
jumlah = np.array([kandidat[t] for t in token], float)
p = jumlah ** (1 / temperature); p /= p.sum()
c = np.random.choice(token, p=p)

# Sintesis satu nada
def nada_ke_gelombang(f, durasi, keras=0.5):
    t = np.arange(int(SR * durasi)) / SR
    g = np.sin(2*np.pi*f*t) + 0.35*np.sin(2*np.pi*2*f*t) + 0.12*np.sin(2*np.pi*3.01*f*t)
    amplop = np.minimum(1, t / 0.01) * np.exp(-3 * t)     # serangan cepat lalu meluruh
    return keras * g * amplop
```

```bash
python kode/musik_dari_nol.py      # menghasilkan musik_ai.wav dan musik_ai_pianoroll.png
```

![Contoh piano roll melodi yang dihasilkan skrip](../gambar/20-pianoroll.png)

Contoh hasil suaranya ada di `contoh-hasil/musik_ai.wav`.

**Eksperimen:**

- Tambahkan melodi latihmu sendiri (lagu ciptaanmu, atau lagu daerah yang sudah menjadi milik umum/domain publik).
- Ubah temperature (0.5 dan 2.0): pada nilai berapa melodinya menjadi monoton, dan pada nilai berapa menjadi kacau?
- Untuk belajar lebih jauh, latih `mini_gpt.py` (Bab 14) dengan ribuan melodi dalam notasi teks (misalnya format ABC). Prinsipnya sama, tetapi modelnya jauh lebih kuat daripada rantai Markov.

## 34.5 Praktik 2: musik dari teks dengan MusicGen

```python
# pip install transformers scipy torch
from transformers import pipeline
import scipy.io.wavfile, numpy as np

synth = pipeline("text-to-audio", model="facebook/musicgen-small")   # ±300M parameter, bisa di CPU (lambat)
musik = synth(
    "relaxing lo-fi beat with gamelan bells and soft rain, 85 bpm",
    forward_params={"do_sample": True, "max_new_tokens": 512},        # ±10 detik audio
)
scipy.io.wavfile.write("lofi_gamelan.wav", rate=musik["sampling_rate"], data=np.squeeze(musik["audio"]))
```

- `max_new_tokens` mengatur durasi (sekitar 50 token ≈ 1 detik).
- Ada versi `medium` dan `large` yang lebih bagus, tetapi lebih berat, serta versi **melody** yang bisa mengikuti melodi rekamanmu.
- **Perhatikan lisensi:** bobot MusicGen dirilis dengan lisensi non-komersial (CC-BY-NC). Untuk penggunaan komersial, pilih model atau layanan yang lisensinya mengizinkan.

## 34.6 Praktik 3: teks menjadi suara bahasa Indonesia (TTS)

```python
# pip install transformers scipy torch
import torch, scipy.io.wavfile
from transformers import VitsModel, AutoTokenizer

model = VitsModel.from_pretrained("facebook/mms-tts-ind")        # MMS: model TTS untuk bahasa Indonesia
tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-ind")

teks = "Selamat pagi! Hari ini kita akan belajar bagaimana kecerdasan buatan bisa berbicara."
inputs = tokenizer(teks, return_tensors="pt")
with torch.no_grad():
    suara = model(**inputs).waveform
scipy.io.wavfile.write("narasi.wav", rate=model.config.sampling_rate, data=suara.squeeze().numpy())
```

File `narasi.wav` ini bisa langsung dipakai di pipeline video pada bab berikutnya (Bab 35). MMS juga tersedia untuk beberapa bahasa daerah (lihat daftar kode bahasanya di halaman model). Model TTS komersial biasanya terdengar lebih alami dan ekspresif.

## 34.7 Praktik 4: suara menjadi teks (ASR) dengan Whisper

```python
# pip install transformers torch   (dan ffmpeg terpasang di sistem)
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="openai/whisper-small",
               chunk_length_s=30)                          # potong audio panjang per 30 detik
hasil = asr("rekaman_rapat.mp3", return_timestamps=True,
            generate_kwargs={"language": "indonesian", "task": "transcribe"})
print(hasil["text"])
for potongan in hasil["chunks"][:5]:
    print(potongan["timestamp"], potongan["text"])
```

- `task="translate"` → langsung diterjemahkan ke bahasa Inggris.
- Versi lebih besar (`medium`, `large-v3`, `large-v3-turbo`) lebih akurat. Untuk kecepatan di CPU, coba **faster-whisper** atau **whisper.cpp**.
- Gabungkan dengan LLM (Bab 18) untuk membuat **notulen rapat otomatis**: transkrip → ringkasan, keputusan, daftar tugas.

## 34.8 Tambahan: memisahkan vokal dari musik

```bash
pip install demucs
demucs --two-stems=vocals lagu.mp3      # hasil: separated/htdemucs/lagu/vocals.wav & no_vocals.wav
```
Berguna untuk karaoke, remix, atau membersihkan suara narasi dari musik latar.

## 34.9 Etika suara dan musik

- **Kloning suara** seseorang tanpa izin bisa dipakai untuk penipuan (misalnya telepon palsu yang menirukan suara anak untuk meminta transfer uang). Kloning hanya suaramu sendiri, atau suara orang lain dengan **izin tertulis**.
- Waspadai penipuan dengan suara palsu: sepakati "kata sandi keluarga" untuk memastikan keaslian panggilan darurat.
- **Hak cipta musik:** jangan melatih atau meniru lagu berhak cipta untuk dipublikasikan/dijual tanpa lisensi. Cek kebijakan platform (YouTube, Spotify, dll.) tentang musik AI.
- Beri tahu pendengar jika narasi atau suara dihasilkan oleh AI, terutama di konteks berita atau iklan.

## 34.10 Dasar suara digital: sample rate dan mel spectrogram

**Sample rate** adalah berapa kali per detik tinggi gelombang suara dicatat.

- CD/musik: **44.100 Hz** (44.100 angka per detik).
- Model ucapan seperti Whisper: **16.000 Hz** (cukup untuk suara manusia).

**Aturan Nyquist:** sample rate harus minimal **2× frekuensi tertinggi** yang ingin direkam. Dengan 44.100 Hz, suara sampai 22.050 Hz bisa direkam (batas pendengaran manusia sekitar 20.000 Hz). Dengan 16.000 Hz, hanya sampai 8.000 Hz. Ini cukup untuk memahami ucapan, tetapi tidak cukup untuk musik berkualitas tinggi.

**Mengapa model tidak langsung memakai gelombang mentah?** Satu menit audio 16 kHz = 960.000 angka. Terlalu panjang. Maka suara biasanya diubah menjadi **mel spectrogram**:

1. Audio dipotong menjadi jendela pendek (misalnya 25 ms), bergeser setiap 10 ms → **100 kolom per detik**.
2. Di setiap jendela dihitung kekuatan setiap frekuensi (seperti equalizer di pemutar musik).
3. Frekuensi dikelompokkan ke skala **mel** (misalnya 80 kelompok), yang lebih rapat di nada rendah dan lebih renggang di nada tinggi, mirip cara telinga manusia mendengar.

Hasilnya: 30 detik audio menjadi "gambar" berukuran 80 × 3.000. Whisper membaca "gambar" seperti ini dengan encoder Transformer, lalu decoder-nya menulis teks token demi token, sama seperti LLM (Bab 13).

## 34.11 Proyek: notulen rapat otomatis (Whisper + Ollama), semuanya lokal

Gabungkan ASR (34.7) dengan LLM lokal (Bab 16), sehingga rekaman rapat tidak perlu dikirim ke layanan luar:

```python
# pip install faster-whisper ollama   (dan jalankan: ollama pull qwen2.5:7b)
from faster_whisper import WhisperModel
from ollama import chat

# 1. Suara -> teks
asr = WhisperModel("small", device="cpu", compute_type="int8")
segmen, info = asr.transcribe("rapat.mp3", language="id", vad_filter=True)
transkrip = "\n".join(f"[{s.start/60:05.1f} mnt] {s.text.strip()}" for s in segmen)

# 2. Teks -> notulen
prompt = f"""<transkrip>
{transkrip}
</transkrip>
Buat notulen rapat dalam bahasa Indonesia:
1. Ringkasan (maks 5 kalimat)
2. Keputusan
3. Tabel tugas: siapa | apa | tenggat ("belum ditentukan" jika tidak disebut)
Jangan menambahkan informasi yang tidak ada di transkrip."""
hasil = chat(model="qwen2.5:7b", messages=[{"role": "user", "content": prompt}],
             options={"temperature": 0.2, "num_ctx": 16384})
open("notulen.md", "w", encoding="utf-8").write(hasil.message.content)
print(hasil.message.content)
```

Penjelasan:

- `vad_filter=True` melewati bagian sunyi, sehingga lebih cepat dan mengurangi "halusinasi" teks saat hening.
- Penanda waktu `[menit]` membantu kamu mengecek ulang bagian rekaman jika notulennya meragukan.
- `num_ctx` diperbesar karena transkrip rapat 1 jam bisa mencapai 10.000+ token. Untuk rapat yang sangat panjang, ringkas per bagian 10 menit dulu, lalu ringkas gabungannya (*map-reduce*).
- Selalu minta izin peserta sebelum merekam rapat.

## Latihan Bab 34

1. Jalankan `musik_dari_nol.py`, tambahkan dua melodi ciptaanmu, dengarkan hasilnya.
2. Buat narasi 3 kalimat dengan MMS-TTS bahasa Indonesia, lalu transkripsikan kembali dengan Whisper. Apakah teksnya sama seperti semula?
3. Buat musik latar 10 detik dengan MusicGen dan gabungkan dengan narasi memakai ffmpeg (caranya ada di Bab 35.4).
4. Berapa banyak angka dalam audio stereo 3 menit dengan sample rate 44.100 Hz? Berapa kolom mel spectrogram untuk audio 3 menit dengan pergeseran 10 ms?

**Intinya Bab 34:** Audio adalah deretan angka yang sering diproses sebagai spektrogram. Musik AI bekerja dengan tiga cara: token audio + Transformer (seperti LLM), difusi laten (seperti gambar), atau notasi simbolik. ASR, TTS, dan musik dari teks sudah bisa dipakai gratis dengan model terbuka.
