# Bab 9 — Computer Vision: Mengajari Komputer Melihat

> **Tingkat:** Menengah · **Prasyarat:** Bab 8 · **Perkiraan waktu belajar:** ±3 jam · **Jalur Pemula:** tidak

**Computer vision** adalah cabang AI yang membuat komputer mampu "melihat": mengenali isi gambar, menemukan letak objek, membaca tulisan, sampai memahami video. Teknologi ini ada di sekitar kita: membuka kunci ponsel dengan wajah, kamera tilang elektronik, mesin pemindai barang di kasir otomatis, sampai mobil yang bisa mengerem sendiri.

Di Bab 8 kamu sudah berkenalan singkat dengan CNN. Bab ini membahasnya jauh lebih dalam: bagaimana konvolusi bekerja angka demi angka, bagaimana melatih model visi sendiri, dan bagaimana tugas-tugas visi yang lebih sulit (deteksi dan segmentasi objek) diselesaikan.

## 9.1 Bagaimana komputer "melihat" gambar

Bagi manusia, foto kucing adalah kucing. Bagi komputer, foto itu hanyalah **tabel angka**.

- Gambar **hitam-putih (grayscale)** berukuran 28×28 piksel = tabel 28 baris × 28 kolom. Setiap sel berisi angka kecerahan, biasanya 0 (hitam) sampai 255 (putih).
- Gambar **berwarna** punya 3 lapisan (disebut **channel**): merah (R), hijau (G), dan biru (B). Foto 224×224 berwarna berarti 224 × 224 × 3 = **150.528 angka**.

Sebelum dimasukkan ke model, angka-angka ini biasanya **dinormalisasi**, misalnya dibagi 255 agar berada di rentang 0–1, atau dikurangi rata-rata lalu dibagi standar deviasi (Bab 5).

**Mengapa ini sulit?** Kucing yang sama bisa terlihat sangat berbeda: difoto dari samping atau depan, di tempat terang atau gelap, sebagian tertutup bantal, besar atau kecil di dalam foto. Angka-angka pikselnya berubah total, padahal isinya tetap kucing. Model visi yang baik harus **kebal** terhadap semua perubahan itu.

## 9.2 Mengapa tidak memakai jaringan biasa (fully connected)?

Kita bisa saja "meratakan" gambar 224×224×3 menjadi 150.528 angka lalu memasukkannya ke jaringan `nn.Linear` biasa (Bab 7). Tetapi ada dua masalah besar:

1. **Terlalu banyak parameter.** Satu lapisan dengan 1.000 neuron saja sudah butuh 150.528 × 1.000 ≈ **150 juta bobot**. Boros memori dan mudah overfitting.
2. **Kehilangan informasi posisi.** Setelah diratakan, model tidak tahu lagi bahwa dua piksel itu bertetangga. Padahal dalam gambar, piksel yang berdekatan sangat erat hubungannya (bersama-sama membentuk garis, sudut, tekstur).

Solusinya adalah **konvolusi**.

## 9.3 Konvolusi: kaca pembesar yang digeser

**Analogi:** bayangkan kamu mencari semua garis tegak di sebuah foto dengan kaca pembesar kecil. Kamu meletakkan kaca pembesar di pojok kiri atas, memeriksa area kecil itu, mencatat "ada garis tegak atau tidak", lalu menggesernya sedikit ke kanan, memeriksa lagi, dan seterusnya sampai seluruh foto diperiksa. Kaca pembesar itu adalah **filter** (disebut juga **kernel**), dan proses menggesernya adalah **konvolusi**.

![Konvolusi: filter 3×3 digeser di atas gambar; di setiap posisi, angka-angka dikalikan lalu dijumlahkan](../gambar/07-konvolusi.png)

### Menghitung konvolusi dengan tangan

Ambil gambar kecil 5×5 berisi sebuah kotak (angka 9 = terang, 0 = gelap):

```
0 0 0 0 0
0 9 9 9 0
0 9 0 9 0
0 9 9 9 0
0 0 0 0 0
```

Dan sebuah filter 3×3 untuk mendeteksi **tepi vertikal** (perubahan dari terang ke gelap secara mendatar):

```
1  0  -1
1  0  -1
1  0  -1
```

**Langkah 1 — posisi kiri atas.** Ambil potongan 3×3 di pojok kiri atas gambar:

```
0 0 0
0 9 9
0 9 0
```

Kalikan setiap angka dengan angka filter di posisi yang sama, lalu jumlahkan:

- Kolom kiri: 0×1 + 0×1 + 0×1 = 0
- Kolom tengah: 0×0 + 9×0 + 9×0 = 0
- Kolom kanan: 0×(−1) + 9×(−1) + 0×(−1) = −9
- **Total = −9**

**Langkah 2 — geser satu kolom ke kanan**, ulangi. Lakukan untuk semua posisi. Hasil lengkapnya (dihitung oleh program `kode/cv_cnn_angka.py`):

```
 -9   0   9
-18   0  18
 -9   0   9
```

Perhatikan polanya: angka besar (positif atau negatif) muncul di kolom kiri dan kanan, yaitu tepat di **tepi kiri dan tepi kanan kotak**. Kolom tengah bernilai 0 karena di sana tidak ada perubahan mendatar. Filter ini benar-benar "mendeteksi tepi vertikal"!

Hasil konvolusi disebut **feature map** (peta fitur): peta yang menunjukkan **di mana** pola yang dicari oleh filter ditemukan.

### Hal terpenting: filternya dipelajari sendiri

Dalam contoh di atas, kita yang merancang filternya. Dalam CNN, **angka-angka filter adalah parameter yang dipelajari lewat training** (gradient descent, Bab 5 & 7). Model sendiri yang menemukan filter apa yang berguna: pendeteksi tepi, sudut, tekstur bulu, bentuk mata, dan seterusnya.

### Istilah-istilah penting dalam konvolusi

| Istilah | Arti | Efek |
|---|---|---|
| **Kernel size** | Ukuran filter, misalnya 3×3 atau 5×5 | Filter besar melihat area lebih luas, tetapi lebih berat |
| **Stride** | Seberapa jauh filter digeser setiap langkah | Stride 2 membuat output setengah ukuran |
| **Padding** | Menambah bingkai angka 0 di sekeliling gambar | Agar ukuran output sama dengan input (`padding=1` untuk filter 3×3) |
| **Channel input/output** | Jumlah lapisan masukan dan jumlah filter | `Conv2d(3, 16, ...)`: 3 channel (RGB) masuk, 16 feature map keluar |

**Rumus ukuran output:**

```
ukuran_output = (ukuran_input + 2 × padding − kernel) / stride + 1
```

Contoh: input 5, kernel 3, padding 0, stride 1 → (5 + 0 − 3)/1 + 1 = **3**. Cocok dengan hasil 3×3 di atas.

**Jumlah parameter** satu lapisan konvolusi: `channel_in × kernel × kernel × channel_out + channel_out` (bias). Untuk `Conv2d(1, 16, 3)`: 1×3×3×16 + 16 = **160 parameter** saja, jauh lebih hemat daripada lapisan linear. Hemat karena **filter yang sama dipakai di seluruh posisi gambar** (*weight sharing*).

## 9.4 Pooling: merangkum dan mengecilkan

**Max pooling 2×2** membagi feature map menjadi kotak-kotak 2×2, lalu hanya mengambil **nilai terbesar** dari tiap kotak.

```
Sebelum (4×4):        Sesudah max pooling 2×2 (2×2):
1  3 | 2  0
5  6 | 1  2            6  2
-----+-----            8  4
7  8 | 3  4
0  2 | 1  0
```

Kotak kiri atas (1, 3, 5, 6) → 6; kanan atas (2, 0, 1, 2) → 2; dan seterusnya.

Manfaat pooling:

- Ukuran mengecil → komputasi lebih ringan.
- Model jadi sedikit **kebal terhadap pergeseran posisi**: kalau objek bergeser satu piksel, nilai maksimumnya sering tetap sama.

## 9.5 Arsitektur CNN: dari garis ke konsep

CNN menumpuk beberapa blok `konvolusi → aktivasi (ReLU) → pooling`. Setiap lapisan "melihat" area yang makin luas dari gambar asli (disebut **receptive field**), sehingga polanya makin kompleks:

| Kedalaman | Pola yang biasanya dipelajari |
|---|---|
| Lapisan awal | Garis, tepi, perubahan warna |
| Lapisan tengah | Sudut, lingkaran, tekstur (bulu, kayu, kain) |
| Lapisan akhir | Bagian objek (mata, roda, daun) |
| Kepala klasifikasi | Konsep utuh ("kucing", "mobil") |

Di ujung, feature map diratakan (*flatten*) atau dirata-rata (*global average pooling*), lalu masuk ke lapisan `Linear` yang mengeluarkan skor untuk tiap kelas.

### Arsitektur terkenal (sejarah singkat)

| Model | Tahun | Kontribusi |
|---|---|---|
| LeNet | 1998 | CNN pertama yang sukses, membaca angka pada cek bank |
| AlexNet | 2012 | Memenangkan ImageNet dengan GPU; awal ledakan deep learning |
| VGG | 2014 | Membuktikan bahwa menumpuk banyak filter 3×3 sangat efektif |
| ResNet | 2015 | **Residual connection** (Bab 7) memungkinkan ratusan lapisan |
| EfficientNet, MobileNet | 2017–2019 | Model ringan untuk ponsel |
| Vision Transformer (ViT) | 2020 | Gambar dipotong menjadi petak-petak dan diproses seperti kata (Bab 12) |
| ConvNeXt, model hibrida | 2022– | CNN modern yang mampu bersaing dengan ViT |

## 9.6 Praktik: melatih CNN pengenal angka tulisan tangan

Kode lengkapnya ada di `kode/cv_cnn_angka.py`. Program ini memakai dataset angka tulisan tangan 8×8 piksel yang sudah tersedia di scikit-learn, jadi **tidak perlu mengunduh apa pun** dan bisa dijalankan di laptop biasa.

### Menyiapkan data

```python
X, y = load_digits(return_X_y=True)                     # 1797 gambar 8x8, nilai 0-16
X = (X / 16.0).astype(np.float32).reshape(-1, 1, 8, 8)  # (N, channel, tinggi, lebar)
```

Penjelasan per baris:

- `load_digits` memberi 1.797 gambar angka 0–9. Setiap gambar sudah "diratakan" menjadi 64 angka bernilai 0–16.
- Kita bagi 16 agar nilainya 0–1 (normalisasi), lalu bentuknya dikembalikan menjadi `(jumlah, 1 channel, 8, 8)`. PyTorch selalu memakai urutan **(N, C, H, W)**: jumlah gambar, channel, tinggi, lebar.

### Model

```python
class CNNAngka(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)   # 16 filter 3x3 -> (16, 8, 8)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)  # 32 filter -> (32, 8, 8)
        self.pool = nn.MaxPool2d(2)                                # 8x8 -> 4x4
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(32 * 4 * 4, 10)                        # 10 kelas: angka 0-9
```

Mari lacak **bentuk tensor** satu gambar saat melewati model. Ini kebiasaan yang sangat berguna untuk menghindari error:

| Tahap | Bentuk | Penjelasan |
|---|---|---|
| Input | (1, 8, 8) | 1 channel, 8×8 piksel |
| `conv1` + ReLU | (16, 8, 8) | 16 filter → 16 feature map; padding=1 menjaga ukuran tetap 8×8 |
| `conv2` + ReLU | (32, 8, 8) | 32 feature map |
| `pool` | (32, 4, 4) | Ukuran dibagi dua |
| `flatten` | (512,) | 32 × 4 × 4 = 512 angka |
| `fc` | (10,) | Skor untuk angka 0–9 |

Total parameternya hanya **9.930**, sangat kecil dibanding model di dunia nyata.

### Augmentasi data

```python
def augmentasi(xb):
    dx, dy = np.random.randint(-1, 2, size=2)
    return torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))
```

Setiap batch digeser acak paling jauh 1 piksel ke kiri/kanan/atas/bawah. Model jadi terbiasa melihat angka di posisi yang sedikit berbeda, sehingga tidak "menghafal" posisi piksel. Di gambar sungguhan, augmentasi yang umum dipakai adalah membalik (flip), memutar, memotong acak (random crop), mengubah kecerahan/warna, dan menambah sedikit blur.

### Hasil

Hasil nyata saat dijalankan (sekitar 45 detik di CPU):

```
Jumlah parameter: 9930
epoch  5 | loss 0.932 | akurasi uji 92.5%
epoch 10 | loss 0.593 | akurasi uji 97.8%
epoch 15 | loss 0.592 | akurasi uji 98.6%
epoch 20 | loss 0.418 | akurasi uji 98.3%
epoch 25 | loss 0.056 | akurasi uji 98.9%
```

Model kecil ini menebak benar **98,9%** gambar yang belum pernah ia lihat. Dari 360 gambar uji, hanya 4 yang salah. Confusion matrix-nya menunjukkan kesalahan apa saja yang terjadi; misalnya satu angka 5 ditebak sebagai 8, dan satu angka 8 ditebak sebagai 1.

![Kiri atas: contoh input. Baris atas: 8 filter yang dipelajari model. Baris bawah: feature map yang dihasilkan tiap filter. Kiri bawah: confusion matrix](../gambar/07-cv-hasil.png)

Perhatikan feature map di baris bawah: setiap filter "menyalakan" bagian yang berbeda dari angka yang sama. Ada yang menyorot garis miring, ada yang menyorot tepi bawah, dan seterusnya. Model menemukan filter-filter ini **sendiri** dari data.

## 9.7 Transfer learning: jalan pintas paling praktis

Untuk tugas nyata (misalnya membedakan 20 jenis penyakit daun padi), kamu jarang melatih CNN dari nol. Cara yang jauh lebih efektif adalah memakai model yang sudah dilatih pada jutaan gambar (misalnya ImageNet), lalu menyesuaikannya.

Dua strategi:

1. **Feature extraction:** bekukan seluruh model, ganti dan latih **hanya kepala klasifikasinya**. Cocok jika datamu sedikit (puluhan sampai ratusan gambar per kelas).
2. **Fine-tuning:** setelah kepala dilatih, "cairkan" beberapa lapisan terakhir dan latih ulang dengan learning rate kecil. Cocok jika datamu lebih banyak.

```python
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

bobot = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=bobot)               # sudah pintar mengenali 1000 jenis objek
for p in model.parameters():
    p.requires_grad = False                          # strategi 1: bekukan semua
model.fc = nn.Linear(model.fc.in_features, 4)        # kepala baru untuk 4 kelas milikmu

# Preprocessing HARUS sama dengan saat model dilatih
tf_latih = transforms.Compose([
    transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
# Struktur folder: data/latih/<nama_kelas>/*.jpg  (satu folder per kelas)
ds = datasets.ImageFolder("data/latih", transform=tf_latih)
loader = DataLoader(ds, batch_size=32, shuffle=True)
optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3)   # hanya kepala yang dilatih
# ... lalu gunakan training loop dari Bab 8
```

**Kesalahan umum:** lupa memakai normalisasi yang sama (`Normalize` dengan rata-rata & standar deviasi ImageNet) saat training maupun saat prediksi. Model akan "melihat" warna yang aneh dan akurasinya turun drastis.

## 9.8 Lebih dari klasifikasi: empat tugas utama computer vision

| Tugas | Pertanyaan yang dijawab | Output | Contoh model |
|---|---|---|---|
| **Klasifikasi** | Gambar ini berisi apa? | Satu label ("kucing") | ResNet, ViT, EfficientNet |
| **Deteksi objek** | Apa saja objeknya dan **di mana**? | Kotak + label + skor keyakinan | YOLO, RT-DETR, Faster R-CNN |
| **Segmentasi semantik** | Setiap piksel termasuk kelas apa? | Peta label per piksel | U-Net, DeepLabV3, SegFormer |
| **Segmentasi instance** | Setiap objek terpisah menempati piksel mana? | Mask terpisah per objek | Mask R-CNN, YOLO-seg, SAM |

Selain itu ada **estimasi pose** (titik-titik sendi tubuh), **OCR** (membaca teks), **pelacakan objek** di video, dan **estimasi kedalaman**.

## 9.9 Deteksi objek secara mendalam

Model deteksi mengeluarkan banyak **kotak pembatas (bounding box)**, masing-masing berisi koordinat `[x1, y1, x2, y2]`, label kelas, dan skor keyakinan.

### IoU: mengukur seberapa tepat sebuah kotak

**IoU (Intersection over Union)** = luas irisan dua kotak ÷ luas gabungan keduanya.

![IoU: luas irisan dibagi luas gabungan. NMS membuang kotak dobel untuk objek yang sama](../gambar/07-iou-nms.png)

Contoh hitungan: kotak A = [10, 10, 60, 60] dan kotak B = [12, 14, 62, 58].

- Irisan: x dari 12 sampai 60 (48), y dari 14 sampai 58 (44) → 48 × 44 = **2.112**
- Luas A = 50 × 50 = 2.500; luas B = 50 × 44 = 2.200
- Gabungan = 2.500 + 2.200 − 2.112 = **2.588**
- IoU = 2.112 ÷ 2.588 = **0,816** (sama dengan hasil program)

IoU 1 berarti kedua kotak persis sama; IoU 0 berarti tidak bersentuhan. Tebakan biasanya dianggap "benar" jika IoU-nya dengan kotak asli ≥ 0,5.

### NMS: membuang kotak dobel

Model sering menebak beberapa kotak yang hampir sama untuk satu objek. **Non-Maximum Suppression (NMS)** merapikannya:

1. Urutkan kotak dari skor tertinggi.
2. Ambil kotak dengan skor tertinggi, simpan.
3. Buang semua kotak lain yang IoU-nya dengan kotak tadi melebihi ambang (misalnya 0,5), karena kemungkinan besar itu objek yang sama.
4. Ulangi untuk kotak yang tersisa.

Dalam contoh program, kotak 0 (skor 0,90) dan kotak 1 (skor 0,75) tumpang tindih (IoU 0,816), sehingga kotak 1 dibuang. Kotak 2 berada di tempat lain, jadi tetap disimpan. Hasil: `[0, 2]`.

### Mengukur model deteksi: mAP

**mAP (mean Average Precision)** adalah metrik standar deteksi. Intinya: untuk setiap kelas, hitung seberapa tinggi precision model di berbagai tingkat recall (Bab 6), lalu rata-ratakan untuk semua kelas. `mAP@0.5` berarti tebakan dianggap benar jika IoU ≥ 0,5; `mAP@0.5:0.95` lebih ketat karena dirata-rata dari ambang 0,5 sampai 0,95.

### Melatih detektor untuk objekmu sendiri (YOLO)

Misalnya kamu ingin mendeteksi helm proyek di foto lokasi konstruksi:

1. **Kumpulkan gambar** (beberapa ratus sudah cukup untuk awal), dengan kondisi yang beragam: siang/malam, jauh/dekat, berbagai sudut.
2. **Beri label** dengan alat seperti Label Studio, CVAT, atau Roboflow. Untuk setiap objek, gambar kotak dan pilih kelasnya.
3. **Ekspor ke format YOLO**: satu file `.txt` per gambar, setiap baris berisi `kelas x_tengah y_tengah lebar tinggi` (dalam rentang 0–1).
4. **Buat file konfigurasi** `data.yaml`:
   ```yaml
   path: dataset_helm
   train: images/train
   val: images/val
   names: {0: helm, 1: tanpa_helm}
   ```
5. **Latih:**
   ```python
   from ultralytics import YOLO
   model = YOLO("yolo11n.pt")                     # mulai dari model pretrained (nama versi bisa berbeda)
   model.train(data="data.yaml", epochs=50, imgsz=640, batch=16)
   hasil = model("foto_proyek.jpg"); hasil[0].save("deteksi.jpg")
   ```
6. **Evaluasi** dengan mAP di data validasi, lalu periksa contoh-contoh yang salah secara manual.

## 9.10 Segmentasi: hingga ke tingkat piksel

Segmentasi menjawab "piksel mana yang merupakan objek?". Arsitektur klasiknya adalah **U-Net**: separuh pertama mengecilkan gambar untuk memahami **apa** isinya (seperti CNN biasa), separuh kedua memperbesar kembali untuk menentukan **di mana** tepatnya, dengan *skip connection* yang membawa detail dari lapisan awal.

Model modern **SAM (Segment Anything)** bisa memotong objek apa pun hanya dengan diberi satu klik atau satu kotak, tanpa dilatih khusus. Sangat berguna untuk menghapus latar belakang, membuat mask untuk inpainting (Bab 33), atau mempercepat pelabelan data.

Kegunaan nyata: memisahkan tumor di citra medis, menghitung luas lahan sawah dari citra satelit, menghapus latar foto produk.

## 9.11 Vision Transformer (ViT) secara singkat

ViT memotong gambar menjadi petak-petak kecil (misalnya 16×16 piksel), mengubah setiap petak menjadi vektor, lalu memprosesnya **persis seperti token kata** di Transformer (Bab 12). Attention membuat setiap petak bisa "melihat" petak lain di seluruh gambar sejak lapisan pertama.

| | CNN | ViT |
|---|---|---|
| Cara melihat | Lokal dulu, lalu meluas | Global sejak awal |
| Butuh data | Lebih sedikit | Lebih banyak (atau pakai versi pretrained) |
| Kekuatan | Efisien, bagus untuk perangkat kecil | Sangat kuat jika data & komputasi besar; mudah digabung dengan teks |

ViT juga menjadi "mata" banyak model multimodal (Bab 38).

## 9.12 Kesalahan umum dalam proyek computer vision

| Kesalahan | Akibat | Solusi |
|---|---|---|
| Foto latih dan foto nyata sangat berbeda (misal: foto studio vs foto ponsel di lapangan) | Akurasi anjlok saat dipakai | Kumpulkan data dari kondisi yang sama dengan pemakaian nyata |
| Foto yang mirip/duplikat ada di data latih dan uji | Akurasi uji terlihat bagus padahal palsu | Pisahkan data berdasarkan sumber/waktu, bukan acak per foto |
| Model belajar "jalan pintas" (misal: semua foto daun sakit diambil di meja putih) | Model mengenali meja, bukan penyakit | Variasikan latar, periksa apa yang dilihat model (Grad-CAM) |
| Lupa normalisasi yang sama saat prediksi | Hasil prediksi kacau | Simpan dan pakai pipeline preprocessing yang sama |
| Resolusi terlalu kecil untuk objek kecil | Objek kecil tidak terdeteksi | Naikkan `imgsz`, atau potong gambar besar menjadi beberapa bagian |

**Grad-CAM** adalah teknik untuk menampilkan peta panas bagian gambar yang paling memengaruhi keputusan model. Sangat berguna untuk memastikan model melihat hal yang benar (Bab 41).

## Latihan Bab 9

1. Hitung dengan tangan hasil konvolusi gambar 5×5 di subbab 9.3 dengan filter tepi **horizontal** `[[1,1,1],[0,0,0],[-1,-1,-1]]`. Cocokkan dengan program.
2. Hitung ukuran output `Conv2d` dengan input 32×32, kernel 5, padding 0, stride 1. Lalu dengan stride 2.
3. Jalankan `cv_cnn_angka.py`. Hapus fungsi augmentasi (pakai `X_latih[idx]` langsung). Apakah akurasinya berubah?
4. Hitung IoU kotak [0, 0, 10, 10] dan [5, 5, 15, 15] dengan tangan.
5. Kumpulkan 50 foto dari 2 kelas (misalnya botol vs gelas), lalu latih model dengan transfer learning (9.7).

**Intinya Bab 9:** Gambar adalah tabel angka. Konvolusi menggeser filter kecil untuk menemukan pola, dan filter itu dipelajari sendiri oleh model. CNN menumpuk konvolusi dan pooling untuk naik dari garis ke konsep. Untuk proyek nyata, gunakan transfer learning. Deteksi objek memakai kotak, IoU, dan NMS; segmentasi bekerja hingga tingkat piksel.
