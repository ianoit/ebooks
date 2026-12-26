# Bab 3 — Python dari Nol: Untuk yang Belum Pernah Membuat Program

> **Tingkat:** Pemula · **Prasyarat:** Bab 2 · **Perkiraan waktu belajar:** ±5,5 jam · **Jalur Pemula:** ya

Bab ini untuk kamu yang **belum pernah menulis program sama sekali**. Tidak perlu latar belakang IT atau matematika. Kita mulai dari baris pertama, pelan-pelan, sampai kamu bisa membuat program kasir warung sederhana di akhir bab.

Jika kamu sudah terbiasa memrogram dengan Python, bab ini boleh dilewati. Langsung saja ke Bab 4.

Cara belajar yang paling efektif: **ketik sendiri setiap contoh**, jangan disalin-tempel. Jari yang mengetik membantu otak mengingat. Lalu ubah sedikit-sedikit dan lihat apa yang terjadi. Salah itu biasa dan justru bagian dari belajar.

## 3.1 Apa itu program?

Program adalah **daftar perintah** untuk komputer, mirip resep masakan. Resep berisi langkah berurutan: "panaskan minyak, masukkan bawang, aduk 2 menit". Program juga begitu: komputer menjalankan perintah satu per satu, dari atas ke bawah.

Bedanya, komputer sangat **patuh tetapi tidak bisa menebak maksud**. Jika resep bilang "masukkan garam secukupnya", juru masak paham. Komputer tidak. Perintahnya harus tepat, termasuk huruf besar-kecil, tanda kutip, dan spasi di awal baris.

**Python** adalah bahasa untuk menulis perintah-perintah itu. Python dipilih di dunia AI karena tulisannya paling mirip bahasa manusia.

### Program pertamamu

Buka VS Code atau Google Colab (Bab 2). Di VS Code, buat file baru bernama `halo.py`, ketik baris ini, lalu simpan:

```python
print("Halo, dunia AI!")
```

Jalankan dari terminal (pastikan venv sudah aktif):

```bash
python halo.py
```

Hasilnya:

```
Halo, dunia AI!
```

Selamat, kamu baru saja membuat program pertamamu. `print(...)` artinya "tampilkan ini ke layar". Teks di antara tanda kutip disebut **string** (teks).

Di Google Colab atau Jupyter, kamu tidak perlu membuat file: ketik perintah di sebuah sel, lalu tekan **Shift + Enter**.

### Komentar: catatan untuk manusia

Baris yang diawali tanda `#` disebut **komentar**. Python mengabaikannya; komentar ditulis untuk manusia yang membaca kode.

```python
# Program ini menyapa pengguna
print("Selamat pagi!")   # komentar juga boleh di akhir baris
```

## 3.2 Variabel: kotak untuk menyimpan data

**Variabel** adalah kotak berlabel untuk menyimpan nilai. Tanda `=` artinya "masukkan ke kotak", **bukan** "sama dengan" seperti di matematika.

```python
nama = "Sari"
umur = 21
tinggi = 1.58
sudah_menikah = False

print(nama)
print(umur)
```

```
Sari
21
```

Setiap nilai punya **tipe data**:

| Tipe | Nama di Python | Contoh | Dipakai untuk |
|---|---|---|---|
| Bilangan bulat | `int` | `21`, `-5`, `1000000` | Jumlah barang, umur, nomor |
| Bilangan desimal | `float` | `1.58`, `3.14`, `0.001` | Harga rata-rata, berat, peluang |
| Teks | `str` | `"Sari"`, `'kopi'` | Nama, kalimat, alamat |
| Benar/salah | `bool` | `True`, `False` | Kondisi ya/tidak |

Penting: bilangan desimal di Python memakai **titik**, bukan koma. Tulis `1.58`, bukan `1,58`.

Kamu bisa memeriksa tipe sebuah nilai dengan `type()`:

```python
print(type(umur))
print(type(tinggi))
print(type(nama))
```

```
<class 'int'>
<class 'float'>
<class 'str'>
```

Isi variabel bisa diganti kapan saja:

```python
stok = 10
stok = stok - 3     # ambil isi lama (10), kurangi 3, simpan lagi
print(stok)
```

```
7
```

Aturan nama variabel: boleh huruf, angka, dan garis bawah `_`, tidak boleh diawali angka, dan tidak boleh ada spasi. Pakai nama yang jelas: `harga_total` lebih baik daripada `ht`. Huruf besar dan kecil dibedakan, jadi `Nama` dan `nama` adalah dua variabel yang berbeda.

### Menampilkan teks dan angka bersama: f-string

Cara paling mudah menggabungkan teks dan nilai variabel adalah **f-string**: tulis huruf `f` sebelum tanda kutip, lalu taruh nama variabel di dalam kurung kurawal `{ }`.

```python
nama = "Sari"
umur = 21
print(f"Nama saya {nama}, umur {umur} tahun.")
print(f"Tahun depan umur saya {umur + 1}.")
```

```
Nama saya Sari, umur 21 tahun.
Tahun depan umur saya 22.
```

## 3.3 Berhitung dan mengolah teks

Python bisa dipakai sebagai kalkulator:

| Operasi | Simbol | Contoh | Hasil |
|---|---|---|---|
| Tambah | `+` | `7 + 3` | `10` |
| Kurang | `-` | `7 - 3` | `4` |
| Kali | `*` | `7 * 3` | `21` |
| Bagi | `/` | `7 / 2` | `3.5` |
| Bagi, dibulatkan ke bawah | `//` | `7 // 2` | `3` |
| Sisa bagi | `%` | `7 % 2` | `1` |
| Pangkat | `**` | `2 ** 3` | `8` |

Urutan pengerjaannya sama dengan matematika: pangkat dulu, lalu kali/bagi, lalu tambah/kurang. Gunakan kurung jika ragu.

```python
harga = 15000
jumlah = 3
diskon = 0.1                     # 10%
total = harga * jumlah * (1 - diskon)
print(f"Total bayar: Rp {total:,.0f}")
```

```
Total bayar: Rp 40,500
```

`:,.0f` di dalam f-string artinya "pakai pemisah ribuan, tanpa angka di belakang koma". Python memakai koma sebagai pemisah ribuan (gaya Inggris).

Teks juga punya banyak "kemampuan" (disebut **method**), dipanggil dengan titik:

```python
kalimat = "  Kopi Gayo Enak Sekali  "
print(kalimat.strip())            # buang spasi di awal & akhir
print(kalimat.lower())            # huruf kecil semua
print(kalimat.strip().split())    # pecah jadi kata-kata
print(len("kopi"))                # jumlah huruf
print("kopi" + " susu")           # menyambung teks
```

```
Kopi Gayo Enak Sekali
  kopi gayo enak sekali  
['Kopi', 'Gayo', 'Enak', 'Sekali']
4
kopi susu
```

Mengolah teks seperti ini adalah langkah awal di hampir semua proyek AI bahasa (Bab 12).

**Hati-hati:** `"5" + "3"` hasilnya `"53"` (teks disambung), bukan `8`. Untuk mengubah teks menjadi angka, pakai `int("5")` atau `float("2.5")`. Sebaliknya, `str(8)` mengubah angka menjadi teks.

## 3.4 Mengambil keputusan: `if`, `elif`, `else`

Program sering harus memilih: "jika stok habis, tampilkan peringatan". Untuk itu ada `if`:

```python
stok = 3

if stok == 0:
    print("Stok habis!")
elif stok < 5:
    print("Stok menipis, segera pesan lagi.")
else:
    print("Stok aman.")
```

```
Stok menipis, segera pesan lagi.
```

Perhatikan tiga hal penting:

1. Baris `if`, `elif`, dan `else` **diakhiri titik dua** `:`.
2. Baris di bawahnya **menjorok ke dalam** (indentasi), biasanya 4 spasi. Di Python, indentasi bukan hiasan: indentasi menentukan baris mana yang termasuk ke dalam `if`.
3. Untuk membandingkan, pakai `==` (dua tanda sama dengan). Satu `=` artinya mengisi variabel.

Tanda perbandingan lainnya:

| Simbol | Arti |
|---|---|
| `==` | sama dengan |
| `!=` | tidak sama dengan |
| `<`, `>` | kurang dari, lebih dari |
| `<=`, `>=` | kurang dari atau sama dengan, lebih dari atau sama dengan |

Beberapa syarat bisa digabung dengan `and` (keduanya harus benar), `or` (salah satu cukup), dan `not` (kebalikan):

```python
umur = 20
punya_ktp = True
if umur >= 17 and punya_ktp:
    print("Boleh mendaftar.")
```

```
Boleh mendaftar.
```

## 3.5 List: menyimpan banyak data sekaligus

**List** adalah daftar berisi beberapa nilai, ditulis di dalam kurung siku `[ ]`:

```python
buah = ["apel", "mangga", "jeruk"]
harga = [12000, 15000, 9000]

print(buah[0])        # elemen pertama
print(buah[-1])       # elemen terakhir
print(len(buah))      # banyaknya elemen
```

```
apel
jeruk
3
```

**Penting:** urutan di Python **dimulai dari 0**, bukan 1. Elemen pertama adalah `buah[0]`, kedua `buah[1]`, dan seterusnya. Indeks negatif menghitung dari belakang: `-1` adalah elemen terakhir.

Operasi list yang sering dipakai:

```python
buah.append("pisang")         # tambah di akhir
print(buah)
print(buah[1:3])              # potong: elemen ke-1 sampai sebelum ke-3
print("mangga" in buah)       # apakah ada di list?
print(sum(harga), max(harga), min(harga))
print(sorted(harga))          # urutkan dari kecil ke besar
```

```
['apel', 'mangga', 'jeruk', 'pisang']
['mangga', 'jeruk']
True
36000 15000 9000
[9000, 12000, 15000]
```

Di AI, data hampir selalu berbentuk daftar: daftar kalimat, daftar harga, daftar piksel gambar. Nanti di Bab 4 kamu akan bertemu "list versi super" bernama array NumPy.

## 3.6 Perulangan: menyuruh komputer bekerja berulang kali

Kekuatan terbesar komputer adalah mengulang pekerjaan tanpa bosan. **`for`** menjalankan perintah untuk setiap elemen dalam list:

```python
buah = ["apel", "mangga", "jeruk"]
for b in buah:
    print(f"Saya suka {b}")
```

```
Saya suka apel
Saya suka mangga
Saya suka jeruk
```

Bacanya: "untuk setiap `b` di dalam `buah`, tampilkan kalimat ini". Variabel `b` berisi elemen yang sedang diproses, berganti di setiap putaran.

`range(n)` menghasilkan angka 0 sampai n − 1, berguna untuk mengulang sejumlah kali:

```python
for i in range(3):
    print("Putaran ke-", i)
```

```
Putaran ke- 0
Putaran ke- 1
Putaran ke- 2
```

Contoh nyata: menjumlahkan belanjaan.

```python
belanja = [12000, 15000, 9000, 22000]
total = 0
for harga in belanja:
    total = total + harga
print(f"Total belanja: {total}")
```

```
Total belanja: 58000
```

Polanya, "mulai dari 0 lalu tambahkan sedikit demi sedikit", akan sering kamu lihat. Training model AI pun pada dasarnya adalah perulangan: "untuk setiap kelompok data, hitung kesalahan, lalu perbaiki model sedikit" (Bab 8).

**`while`** mengulang **selama** syaratnya benar:

```python
tabungan = 0
minggu = 0
while tabungan < 100000:
    tabungan = tabungan + 15000
    minggu = minggu + 1
print(f"Butuh {minggu} minggu, tabungan Rp {tabungan}")
```

```
Butuh 7 minggu, tabungan Rp 105000
```

Hati-hati dengan `while`: jika syaratnya tidak pernah menjadi salah, program akan berputar selamanya. Hentikan dengan **Ctrl + C** di terminal, atau tombol stop di Colab.

## 3.7 Dictionary: data berlabel

**Dictionary** menyimpan pasangan **kunci → nilai**, seperti kamus: cari katanya, dapat artinya. Ditulis dengan kurung kurawal `{ }`:

```python
produk = {"nama": "Kopi Gayo", "harga": 45000, "stok": 12}

print(produk["nama"])
produk["stok"] = 10              # ubah nilai
produk["kategori"] = "kopi"      # tambah kunci baru
print(produk)
```

```
Kopi Gayo
{'nama': 'Kopi Gayo', 'harga': 45000, 'stok': 10, 'kategori': 'kopi'}
```

**List berisi dictionary** adalah cara sederhana menyimpan data berbentuk tabel. Setiap dictionary adalah satu baris:

```python
katalog = [
    {"nama": "Kopi Gayo", "harga": 45000},
    {"nama": "Kopi Toraja", "harga": 52000},
    {"nama": "Teh Melati", "harga": 18000},
]
for p in katalog:
    if p["harga"] > 40000:
        print(f"{p['nama']} termasuk produk premium")
```

```
Kopi Gayo termasuk produk premium
Kopi Toraja termasuk produk premium
```

Bentuk seperti ini sangat sering muncul di AI. Pesan percakapan untuk chatbot, misalnya, berbentuk `[{"role": "user", "content": "Halo"}]` (Bab 16).

## 3.8 Fungsi: membungkus langkah agar bisa dipakai ulang

Jika kamu menulis langkah yang sama berkali-kali, bungkus menjadi **fungsi**. Fungsi itu seperti mesin: masukkan bahan (**parameter**), keluar hasil (**return**).

```python
def hitung_total(harga, jumlah, diskon=0):
    """Menghitung total bayar setelah diskon (diskon dalam persen)."""
    total = harga * jumlah
    total = total - total * diskon / 100
    return total

print(hitung_total(15000, 3))
print(hitung_total(15000, 3, diskon=10))
```

```
45000.0
40500.0
```

- `def` artinya "definisikan fungsi baru".
- `diskon=0` adalah **nilai bawaan**: jika tidak diisi, diskonnya 0.
- `return` mengirim hasil keluar dari fungsi. Tanpa `return`, fungsi tidak menghasilkan apa-apa (hasilnya `None`).
- Teks dalam tiga tanda kutip di baris pertama adalah **docstring**, penjelasan singkat tentang fungsi itu.

Fungsi membuat program lebih rapi, mudah diuji, dan mudah dipakai ulang. Hampir semua kode AI di buku ini tersusun dari fungsi-fungsi kecil.

## 3.9 Modul dan pustaka: memakai kode buatan orang lain

Python punya ribuan **pustaka** (*library*): kumpulan kode siap pakai buatan orang lain. Untuk memakainya, tulis `import`:

```python
import math
import random

print(math.sqrt(16))           # akar kuadrat
random.seed(1)                 # agar hasil acaknya sama setiap dijalankan
print(random.randint(1, 6))    # angka acak 1 sampai 6, seperti dadu
```

```
4.0
2
```

`math` dan `random` sudah ada di dalam Python. Pustaka lain, seperti `numpy` atau `torch`, perlu dipasang dulu dengan `pip install` (Bab 2). Beberapa cara menulis `import`:

```python
import numpy as np                 # beri nama pendek: np
from math import sqrt              # ambil satu fungsi saja
print(np.mean([1, 2, 3]), sqrt(9))
```

```
2.0 3.0
```

## 3.10 Membaca dan menulis berkas

Data AI sering tersimpan di berkas. Cara aman membuka berkas adalah dengan `with open(...)`, sehingga berkas otomatis ditutup setelah selesai dipakai:

```python
# Menulis
with open("catatan.txt", "w", encoding="utf-8") as f:
    f.write("Kopi Gayo,45000\n")
    f.write("Teh Melati,18000\n")

# Membaca baris demi baris
with open("catatan.txt", encoding="utf-8") as f:
    for baris in f:
        nama, harga = baris.strip().split(",")
        print(f"{nama} -> {int(harga)}")
```

```
Kopi Gayo -> 45000
Teh Melati -> 18000
```

- `"w"` artinya *write* (menulis, menimpa isi lama). `"a"` untuk menambah di akhir. Tanpa huruf itu, berkas dibuka untuk dibaca.
- `encoding="utf-8"` membuat huruf khusus (é, ñ, aksara non-Latin) terbaca dengan benar, terutama di Windows.
- Untuk berkas tabel (CSV, Excel), nanti kamu akan memakai pandas yang jauh lebih praktis (Bab 4).

## 3.11 Membaca pesan error tanpa panik

Pesan error bukan hukuman, melainkan **petunjuk**. Contoh:

```python
harga = [12000, 15000, 9000]
print(harga[3])
```

```
Traceback (most recent call last):
  File "belanja.py", line 2, in <module>
    print(harga[3])
          ~~~~~^^^
IndexError: list index out of range
```

Cara membacanya: **mulai dari baris paling bawah**.

1. `IndexError: list index out of range` adalah **jenis** dan **penjelasan** kesalahannya: indeks di luar jangkauan.
2. Baris di atasnya menunjukkan **lokasinya**: file `belanja.py`, baris 2.
3. Penyebabnya: list berisi 3 elemen, indeksnya 0, 1, 2. Indeks 3 tidak ada.

Error yang paling sering ditemui pemula:

| Error | Artinya | Penyebab umum |
|---|---|---|
| `SyntaxError` | Penulisan kode salah | Lupa titik dua, kurung, atau tanda kutip tidak berpasangan |
| `IndentationError` | Spasi di awal baris salah | Baris di dalam `if`/`for`/`def` tidak menjorok, atau campur Tab dan spasi |
| `NameError` | Nama tidak dikenal | Salah ketik nama variabel, atau variabel belum dibuat |
| `TypeError` | Tipe data tidak cocok | Menjumlahkan teks dengan angka, misalnya `"5" + 3` |
| `IndexError` | Indeks di luar jangkauan | Mengambil elemen ke-n dari list yang lebih pendek |
| `KeyError` | Kunci tidak ada di dictionary | Salah ketik kunci, misalnya `produk["harag"]` |
| `ZeroDivisionError` | Pembagian dengan nol | Rata-rata dari list kosong |
| `ModuleNotFoundError` | Pustaka belum terpasang | Lupa `pip install`, atau venv belum aktif (Bab 2) |
| `FileNotFoundError` | Berkas tidak ditemukan | Nama berkas salah, atau program dijalankan dari folder lain |

Jika error masih membingungkan, salin **baris terakhir** pesan error ke mesin pencari atau tanyakan ke asisten AI beserta potongan kodenya. Ini cara yang dipakai programmer profesional setiap hari.

Untuk kesalahan yang **sudah diperkirakan**, kamu bisa menangkapnya dengan `try`/`except` agar program tidak berhenti:

```python
teks = "dua puluh"
try:
    angka = int(teks)
except ValueError:
    print(f"'{teks}' bukan angka, coba ketik ulang.")
```

```
'dua puluh' bukan angka, coba ketik ulang.
```

## 3.12 Kelas dan objek, secukupnya

Satu konsep lagi sering muncul di kode AI, terutama PyTorch: **kelas** (*class*). Kelas adalah **cetakan** untuk membuat **objek**. Ibaratnya, kelas adalah cetakan kue, sedangkan objek adalah kue-kue yang dicetak. Setiap kue punya bentuk yang sama, tetapi isinya bisa berbeda.

```python
class Rekening:
    def __init__(self, pemilik, saldo=0):     # dijalankan saat objek dibuat
        self.pemilik = pemilik                 # self = objek itu sendiri
        self.saldo = saldo

    def setor(self, jumlah):                   # method: fungsi milik objek
        self.saldo = self.saldo + jumlah

    def info(self):
        return f"{self.pemilik}: Rp {self.saldo}"

a = Rekening("Ani")
b = Rekening("Budi", 50000)
a.setor(20000)
print(a.info())
print(b.info())
```

```
Ani: Rp 20000
Budi: Rp 50000
```

- `__init__` adalah fungsi khusus yang dijalankan saat objek dibuat; di sinilah data awal objek disimpan.
- `self` artinya "objek ini sendiri". `self.saldo` adalah saldo milik objek itu, sehingga saldo Ani dan Budi terpisah.

Di PyTorch, setiap model AI ditulis sebagai kelas. Kamu akan melihat pola seperti ini di Bab 8:

```python
import torch.nn as nn

class ModelKu(nn.Module):              # mewarisi kemampuan nn.Module
    def __init__(self):
        super().__init__()             # jalankan dulu persiapan milik nn.Module
        self.lapisan = nn.Linear(4, 3)

    def forward(self, x):              # cara model mengolah data
        return self.lapisan(x)
```

Tulisan `ModelKu(nn.Module)` artinya kelas `ModelKu` **mewarisi** semua kemampuan `nn.Module` milik PyTorch, lalu menambahkan bagiannya sendiri. Untuk sekarang, cukup kenali bentuknya. Penjelasan lengkapnya ada di Bab 8.

## 3.13 Mini proyek: kasir warung sederhana

Saatnya menggabungkan semuanya: variabel, list, dictionary, perulangan, `if`, fungsi, dan berkas.

```python
KATALOG = {
    "kopi": 5000,
    "teh": 4000,
    "roti": 7000,
    "pisang goreng": 2000,
}

def hitung_belanja(pesanan):
    """pesanan: list berisi (nama_barang, jumlah). Mengembalikan baris struk dan total."""
    baris_struk = []
    total = 0
    for nama, jumlah in pesanan:
        if nama not in KATALOG:
            baris_struk.append(f"  {nama:<15} tidak tersedia")
            continue                                  # lewati, lanjut ke barang berikutnya
        subtotal = KATALOG[nama] * jumlah
        total = total + subtotal
        baris_struk.append(f"  {nama:<15} {jumlah:>2} x {KATALOG[nama]:>5} = {subtotal:>6}")
    if total >= 20000:                                # diskon 10% untuk belanja besar
        diskon = total // 10
        baris_struk.append(f"  {'diskon 10%':<15} {'':>12}-{diskon:>6}")
        total = total - diskon
    return baris_struk, total

pesanan = [("kopi", 2), ("roti", 1), ("pisang goreng", 5), ("es krim", 1)]
struk, total = hitung_belanja(pesanan)

print("=== WARUNG BU SARI ===")
for b in struk:
    print(b)
print(f"  {'TOTAL':<15} {'':>12} {total:>6}")

with open("struk.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(struk) + f"\nTOTAL {total}\n")
print("Struk disimpan ke struk.txt")
```

```
=== WARUNG BU SARI ===
  kopi             2 x  5000 =  10000
  roti             1 x  7000 =   7000
  pisang goreng    5 x  2000 =  10000
  es krim         tidak tersedia
  diskon 10%                  -  2700
  TOTAL                         24300
Struk disimpan ke struk.txt
```

Hal baru di proyek ini:

- `for nama, jumlah in pesanan:` langsung "membongkar" setiap pasangan `("kopi", 2)` menjadi dua variabel.
- `continue` artinya "lewati sisa perintah di putaran ini, lanjut ke elemen berikutnya".
- Di dalam f-string, `{nama:<15}` artinya "rata kiri, lebar 15 karakter" dan `{subtotal:>6}` artinya "rata kanan, lebar 6". Gunanya agar struk tampil rapi.
- Fungsi bisa mengembalikan dua nilai sekaligus: `return baris_struk, total`.

Coba kembangkan sendiri: tambahkan barang baru ke katalog, ubah aturan diskon, atau minta pengguna mengetik pesanan dengan `input()`.

## 3.14 Tips belajar memrogram

- **Sedikit tetapi setiap hari.** 30 menit setiap hari jauh lebih baik daripada 5 jam sekali seminggu.
- **Jalankan sesering mungkin.** Tulis 2–3 baris, jalankan, lihat hasilnya, baru lanjut. Kesalahan lebih mudah ditemukan jika kodenya baru sedikit.
- **Pakai `print()` untuk mengintip isi variabel.** Ini cara mencari kesalahan (*debugging*) yang paling sederhana dan tetap dipakai programmer berpengalaman.
- **Jangan menghafal.** Programmer profesional pun sering mencari cara menulis sesuatu. Yang penting adalah memahami konsepnya.
- **Asisten AI boleh dipakai**, tetapi minta ia **menjelaskan** kodenya, bukan hanya menuliskannya. Ketik ulang dan pastikan kamu paham setiap baris (Bab 36).

## Latihan Bab 3

1. Buat variabel `nama`, `kota`, dan `tahun_lahir`, lalu tampilkan kalimat "Saya Sari dari Medan, umur 21 tahun." dengan f-string. Umur dihitung dari tahun sekarang dikurangi tahun lahir.
2. Tanpa menjalankan Python, tebak hasil `7 // 2`, `7 % 2`, `2 ** 10`, dan `"7" + "2"`. Lalu periksa dengan Python.
3. Buat program yang memberi nilai huruf dari angka ujian: 85 ke atas "A", 70–84 "B", 55–69 "C", di bawah 55 "D". Uji dengan angka 90, 70, 69, dan 10.
4. Diketahui `nilai = [78, 92, 65, 88, 71]`. Hitung rata-ratanya memakai perulangan `for` (tanpa `sum`), lalu periksa dengan `sum(nilai) / len(nilai)`.
5. Tulis fungsi `celsius_ke_fahrenheit(c)` dengan rumus F = C × 9/5 + 32. Berapa hasilnya untuk 0, 37, dan 100?
6. Buat dictionary berisi stok 3 barang. Tampilkan nama barang yang stoknya kurang dari 5.
7. Jalankan kode berikut, baca pesan errornya, lalu perbaiki: `umur = "20"` lalu `print(umur + 1)`.
8. Kembangkan kasir warung di 3.13: jika total di atas Rp 50.000, diskonnya 15% (bukan 10%).

**Intinya Bab 3:** Program adalah daftar perintah yang dijalankan komputer dari atas ke bawah. Variabel menyimpan data dengan tipe seperti angka, teks, dan benar/salah. List menyimpan banyak data berurutan (mulai dari indeks 0), dictionary menyimpan data berlabel, `if` mengambil keputusan, `for` dan `while` mengulang pekerjaan, fungsi membungkus langkah agar bisa dipakai ulang, dan `import` memakai pustaka buatan orang lain. Indentasi di Python itu penting, dan pesan error dibaca dari baris paling bawah. Dengan bekal ini, kamu siap memakai Python untuk AI di Bab 4.
