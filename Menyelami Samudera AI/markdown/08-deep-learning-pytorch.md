# Bab 8 — Deep Learning dengan PyTorch

> **Tingkat:** Menengah · **Prasyarat:** Bab 7 · **Perkiraan waktu belajar:** ±3 jam · **Jalur Pemula:** ya

**PyTorch** adalah pustaka deep learning yang paling populer saat ini, baik untuk riset maupun industri. Hampir semua model di Hugging Face, termasuk LLM terbuka, dibuat dengan PyTorch. Bab ini mengajarkan bagian-bagian PyTorch yang kamu butuhkan untuk bab-bab berikutnya.

## 8.1 Tensor: array yang bisa dipindahkan ke GPU dan bisa menghitung gradien

```python
import torch

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.zeros(2, 3)
c = torch.randn(2, 3)                  # acak normal
d = torch.arange(0, 10)

print(c.shape, c.dtype, c.device)      # torch.Size([2, 3]) torch.float32 cpu

# Operasi mirip NumPy
print(a * 2, a.sum(), a.mean())
x = torch.randn(4, 3); W = torch.randn(3, 5)
print((x @ W).shape)                   # torch.Size([4, 5])

# Konversi dengan NumPy
import numpy as np
t = torch.from_numpy(np.array([1, 2, 3]))
n = t.numpy()

# Ubah bentuk
e = torch.arange(12)
print(e.view(3, 4))            # seperti reshape
print(e.view(3, 4).T.shape)    # transpose → (4, 3)
print(e.unsqueeze(0).shape)    # tambah dimensi → (1, 12)
```

### Memindahkan ke GPU
```python
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
x = torch.randn(1000, 1000).to(device)
print(device)
```

- `cuda` = GPU NVIDIA
- `mps` = GPU Apple Silicon (Mac M1/M2/M3/…)
- Aturan penting: **semua tensor yang dioperasikan bersama harus berada di perangkat (device) yang sama.**

## 8.2 Autograd: backpropagation otomatis

Ingat bagian backward pass yang panjang di Bab 7? PyTorch mengerjakannya secara otomatis.

```python
x = torch.tensor(3.0, requires_grad=True)   # "lacak gradien untuk x"
y = x ** 2 + 2 * x                          # y = x² + 2x
y.backward()                                # hitung dy/dx
print(x.grad)                               # 2x + 2 = 8.0
```

Hanya itu. Bahkan untuk jaringan dengan miliaran parameter, caranya tetap sama: hitung `loss`, panggil `loss.backward()`, dan setiap parameter akan punya `.grad`.


### Apa yang sebenarnya terjadi saat `loss.backward()`?

Setiap kali kamu melakukan operasi pada tensor yang `requires_grad=True`, PyTorch diam-diam mencatat **graf komputasi**: catatan langkah demi langkah tentang bagaimana hasil dihitung dari input.

```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
c = a * b          # c = 6     (dicatat: c berasal dari a × b)
d = c + a          # d = 8     (dicatat: d berasal dari c + a)
d.backward()       # telusuri catatan mundur dengan chain rule
print(a.grad, b.grad)   # tensor(4.) tensor(2.)
```

Mari cek dengan tangan: `d = a×b + a`. Turunan terhadap a = b + 1 = **4**; terhadap b = a = **2**. Cocok!

Hal-hal penting tentang autograd:

- **Gradien menumpuk.** Memanggil `backward()` dua kali tanpa mengosongkan gradien akan menjumlahkan hasilnya. Inilah alasan `optimizer.zero_grad()` wajib ada di setiap langkah.
- **`torch.no_grad()`** mematikan pencatatan. Dipakai saat evaluasi/prediksi agar hemat memori dan lebih cepat.
- **`.detach()`** memutus tensor dari graf; **`.item()`** mengambil angka Python dari tensor berisi satu nilai (dipakai untuk mencetak loss).

### Tipe data (dtype) dan perangkat (device)

| dtype | Kegunaan |
|---|---|
| `torch.float32` | Bawaan untuk bobot dan input |
| `torch.float16` / `torch.bfloat16` | Hemat memori & lebih cepat di GPU (mixed precision, Bab 27.6) |
| `torch.long` (int64) | **Label kelas** untuk `CrossEntropyLoss`, dan ID token |
| `torch.bool` | Mask (misalnya causal mask) |

Dua error yang paling sering ditemui pemula:

- `expected scalar type Long but found Float` → label harus bertipe `torch.long`.
- `Expected all tensors to be on the same device` → model di GPU tetapi data masih di CPU (atau sebaliknya). Pindahkan dengan `.to(device)`.

## 8.3 Membangun model dengan `nn.Module`

```python
import torch.nn as nn

class JaringanSederhana(nn.Module):
    def __init__(self, n_input, n_hidden, n_output):
        super().__init__()
        self.lapisan = nn.Sequential(
            nn.Linear(n_input, n_hidden),   # W1, b1
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_output),  # W2, b2 → mengeluarkan logits
        )

    def forward(self, x):                   # mendefinisikan forward pass
        return self.lapisan(x)

model = JaringanSederhana(4, 32, 3)
print(model)
jumlah_param = sum(p.numel() for p in model.parameters())
print("Jumlah parameter:", jumlah_param)
```

Komponen yang sering dipakai:

| Modul | Fungsi |
|---|---|
| `nn.Linear(in, out)` | Lapisan penuh (perkalian matriks + bias) |
| `nn.Conv2d` | Konvolusi untuk gambar |
| `nn.Embedding(vocab, dim)` | Tabel vektor untuk kata/token |
| `nn.LayerNorm`, `nn.BatchNorm1d` | Normalisasi |
| `nn.Dropout(p)` | Dropout |
| `nn.ReLU`, `nn.GELU`, `nn.SiLU` | Aktivasi |
| `nn.MultiheadAttention` | Attention (Bab 12) |
| `nn.CrossEntropyLoss` | Loss klasifikasi (sudah termasuk softmax!) |
| `nn.MSELoss` | Loss regresi |

## 8.4 Dataset & DataLoader: memasukkan data per batch

```python
from torch.utils.data import Dataset, DataLoader

class DatasetKu(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# loader = DataLoader(DatasetKu(X, y), batch_size=32, shuffle=True)
# for xb, yb in loader: ...
```

`shuffle=True` mengacak urutan setiap epoch agar model tidak menghafal urutan data.

## 8.5 Training loop standar (hafalkan pola ini!)

Ini adalah **pola terpenting** dalam deep learning. Hampir semua kode training, termasuk untuk LLM, merupakan variasi dari pola ini:

```python
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ----- Data -----
X, y = load_iris(return_X_y=True)
X_latih, X_val, y_latih, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_latih)
X_latih, X_val = scaler.transform(X_latih), scaler.transform(X_val)

ds_latih = TensorDataset(torch.tensor(X_latih, dtype=torch.float32), torch.tensor(y_latih))
ds_val   = TensorDataset(torch.tensor(X_val,   dtype=torch.float32), torch.tensor(y_val))
dl_latih = DataLoader(ds_latih, batch_size=16, shuffle=True)
dl_val   = DataLoader(ds_val, batch_size=64)

# ----- Model, loss, optimizer -----
model = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3)).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

# ----- Training loop -----
for epoch in range(30):
    model.train()                          # mode latih (dropout aktif)
    total_loss = 0
    for xb, yb in dl_latih:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)                 # 1. forward
        loss = loss_fn(logits, yb)         # 2. loss
        optimizer.zero_grad()              #    hapus gradien lama (WAJIB!)
        loss.backward()                    # 3. backward
        optimizer.step()                   # 4. update bobot
        total_loss += loss.item()

    # ----- Validasi -----
    model.eval()                           # mode evaluasi (dropout mati)
    benar = 0
    with torch.no_grad():                  # tidak perlu gradien → hemat memori
        for xb, yb in dl_val:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb).argmax(dim=1)
            benar += (pred == yb).sum().item()
    if epoch % 5 == 0 or epoch == 29:
        print(f"epoch {epoch:2d} | loss latih {total_loss/len(dl_latih):.3f} | akurasi val {benar/len(ds_val):.2%}")

# ----- Simpan & muat -----
torch.save(model.state_dict(), "model_iris.pt")
# model.load_state_dict(torch.load("model_iris.pt"))
```

**Lima kesalahan yang paling sering dilakukan pemula:**

1. Lupa `optimizer.zero_grad()` → gradien menumpuk dari batch sebelumnya.
2. Lupa `model.eval()` saat validasi → dropout masih aktif, hasil tidak konsisten.
3. Lupa `torch.no_grad()` saat evaluasi → boros memori.
4. Tensor di device berbeda (`cpu` vs `cuda`) → error.
5. Menerapkan softmax sebelum `CrossEntropyLoss` → salah, karena `CrossEntropyLoss` sudah melakukannya sendiri. Berikan **logits mentah**.

## 8.6 CNN: jaringan untuk gambar

**Convolutional Neural Network (CNN)** memakai **filter** kecil (misalnya 3×3) yang "digeser" di seluruh gambar untuk mendeteksi pola.

**Analogi:** kamu memeriksa foto dengan kaca pembesar kecil, menggesernya sedikit demi sedikit. Di lapisan awal, kaca pembesar mencari garis dan tepi; di lapisan berikutnya, mencari bentuk seperti mata atau roda; di lapisan akhir, mengenali "wajah" atau "mobil".

- **Conv2d**: menerapkan filter.
- **Pooling (MaxPool)**: mengecilkan ukuran gambar dengan mengambil nilai terpenting.
- Di bagian akhir, hasilnya diratakan (flatten) lalu dimasukkan ke lapisan `Linear` untuk klasifikasi.

```python
import torch.nn as nn

class CNNKecil(nn.Module):
    def __init__(self, n_kelas=10):
        super().__init__()
        self.fitur = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28→14
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14→7
        )
        self.klasifikasi = nn.Sequential(nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, n_kelas))

    def forward(self, x):
        return self.klasifikasi(self.fitur(x))

# Melatih di dataset angka tulisan tangan MNIST:
# from torchvision import datasets, transforms
# ds = datasets.MNIST("data", train=True, download=True, transform=transforms.ToTensor())
# Lalu gunakan training loop dari 6.5. Akurasi ~99% bisa dicapai dalam beberapa epoch.
```

Saat ini, untuk gambar juga sering dipakai **Vision Transformer (ViT)** — Transformer yang memotong gambar menjadi petak-petak kecil dan memperlakukannya seperti "kata".

## 8.7 RNN & LSTM: jaringan untuk urutan (sejarah singkat)

Sebelum Transformer, teks dan data berurutan diproses dengan **RNN (Recurrent Neural Network)** dan varian **LSTM/GRU**. Model-model ini membaca satu kata per langkah sambil membawa "ingatan" dari kata-kata sebelumnya.

Kelemahannya:

- **Lambat**: harus diproses berurutan, tidak bisa paralel.
- **Mudah lupa**: sulit mengingat informasi dari bagian teks yang sudah jauh di belakang.

Transformer (Bab 12) memecahkan kedua masalah ini dan menggantikan RNN di hampir semua tugas bahasa.

## 8.8 Transfer learning: jangan mulai dari nol

Melatih model besar dari nol membutuhkan data dan komputasi yang sangat besar. Solusinya: **pakai model yang sudah dilatih (pretrained)**, lalu sesuaikan dengan tugasmu.

**Analogi:** daripada mengajari bayi membaca dari nol, kamu merekrut lulusan SMA yang sudah bisa membaca, lalu cukup mengajarinya istilah-istilah khusus di kantormu.

```python
import torchvision.models as models
model = models.resnet18(weights="IMAGENET1K_V1")   # sudah pintar mengenali 1000 jenis objek
for p in model.parameters():
    p.requires_grad = False                         # "bekukan" pengetahuan lama
model.fc = nn.Linear(model.fc.in_features, 2)        # ganti kepala → 2 kelas (misal: kucing vs anjing)
# Latih hanya model.fc. Hanya butuh ratusan gambar, bukan jutaan.
```

Prinsip ini adalah dasar dari **fine-tuning LLM** di Bab 28.

## 8.9 Tips praktis PyTorch

- Mulailah dari model kecil dan data sedikit, lalu pastikan loss bisa turun (bahkan sampai overfit pada 1 batch). Setelah itu baru perbesar.
- Cetak `.shape` di setiap tahap `forward` saat debugging.
- Gunakan `torch.manual_seed(...)` agar hasil bisa diulang.
- Untuk GPU: **mixed precision** (`torch.autocast`) mempercepat training dan menghemat memori.
- Pantau training dengan **TensorBoard** atau **Weights & Biases (wandb)**.


## 8.10 Memakai model terlatih untuk prediksi

Setelah training, model dipakai untuk menebak data baru. Langkah-langkahnya:

```python
model = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3))   # arsitektur HARUS sama
model.load_state_dict(torch.load("model_iris.pt", map_location="cpu"))
model.eval()                                       # matikan dropout dll.

bunga_baru = [[5.9, 3.0, 5.1, 1.8]]                # data mentah
x = torch.tensor(scaler.transform(bunga_baru), dtype=torch.float32)   # preprocessing SAMA seperti saat training
with torch.no_grad():
    probabilitas = torch.softmax(model(x), dim=1)
print(probabilitas)                                # misalnya tensor([[0.01, 0.12, 0.87]])
print("Tebakan kelas:", probabilitas.argmax(dim=1).item())
```

Perhatikan tiga hal:

1. `state_dict` hanya menyimpan **angka-angka bobot**, bukan arsitekturnya. Kamu harus membuat ulang model dengan struktur yang sama sebelum memuat bobot.
2. Data baru harus melewati **preprocessing yang sama** (di sini `scaler` dari training). Simpan scaler bersama model (misalnya dengan `joblib`).
3. Softmax diterapkan **hanya saat ingin melihat probabilitas**, bukan sebelum `CrossEntropyLoss` saat training.

## 8.11 Membaca pesan error PyTorch

| Pesan error (dipotong) | Arti | Solusi |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied (32x784 and 512x10)` | Ukuran input lapisan `Linear` tidak cocok | Ubah `in_features` lapisan menjadi 784, atau periksa `flatten` |
| `CUDA out of memory` | Memori GPU habis | Kecilkan batch size, pakai mixed precision, gradient accumulation (Bab 27.6) |
| `element 0 of tensors does not require grad` | Loss tidak terhubung ke parameter | Jangan memakai `.detach()`/`.item()`/`no_grad` saat menghitung loss latihan |
| `Target 5 is out of bounds` | Label lebih besar dari jumlah kelas | Pastikan output model = jumlah kelas, dan label dimulai dari 0 |
| `Trying to backward through the graph a second time` | `backward()` dipanggil dua kali pada graf yang sama | Hitung ulang loss di setiap langkah |
| Loss menjadi `nan` | Angka meledak | Turunkan learning rate, tambahkan gradient clipping, periksa data (ada `nan`?) |

## Latihan Bab 8

1. Jalankan training loop 8.5. Coba hapus baris `optimizer.zero_grad()`. Apa yang terjadi pada loss?
2. Latih `CNNKecil` di MNIST memakai pola training loop 8.5. Targetkan akurasi validasi > 98%.
3. Hitung manual jumlah parameter `nn.Linear(4, 32)`. (Petunjuk: bobot + bias.) Cocokkan dengan PyTorch.
4. Ubah contoh autograd di 8.2 menjadi `d = a * b * a`. Hitung gradiennya dengan tangan, lalu cek dengan PyTorch.
5. Simpan model Iris, tutup Python, lalu muat kembali dan prediksi 3 bunga baru (8.10).

**Intinya Bab 8:** Kuasai empat hal: tensor, autograd, `nn.Module`, dan training loop (forward → loss → zero_grad → backward → step). Pola ini berlaku untuk semua model, dari klasifikasi bunga sampai LLM.
