"""
cv_cnn_angka.py — Computer Vision praktis (Bab 9) tanpa unduhan apa pun.

1. Konvolusi dihitung manual (agar paham cara kerjanya).
2. CNN dilatih mengenali angka tulisan tangan 8x8 piksel (dataset bawaan scikit-learn).
3. Augmentasi data, evaluasi (akurasi + confusion matrix), dan visualisasi feature map.
4. Fungsi IoU & Non-Maximum Suppression untuk deteksi objek.

Jalankan:  python cv_cnn_angka.py      (±30 detik di CPU)
Hasil   :  cv_hasil.png
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

torch.manual_seed(0); np.random.seed(0)

# ===================== 1. KONVOLUSI MANUAL =====================
gambar = np.array([[0, 0, 0, 0, 0],
                   [0, 9, 9, 9, 0],
                   [0, 9, 0, 9, 0],
                   [0, 9, 9, 9, 0],
                   [0, 0, 0, 0, 0]], dtype=float)
filter_tepi_vertikal = np.array([[1, 0, -1],
                                 [1, 0, -1],
                                 [1, 0, -1]], dtype=float)

def konvolusi(img, k):
    h, w = img.shape; kh, kw = k.shape
    hasil = np.zeros((h - kh + 1, w - kw + 1))
    for i in range(hasil.shape[0]):
        for j in range(hasil.shape[1]):
            potongan = img[i:i + kh, j:j + kw]          # jendela 3x3
            hasil[i, j] = (potongan * k).sum()            # kalikan lalu jumlahkan
    return hasil

print("Hasil konvolusi manual (deteksi tepi vertikal):")
print(konvolusi(gambar, filter_tepi_vertikal))

# ===================== 2. DATA =====================
X, y = load_digits(return_X_y=True)                     # 1797 gambar 8x8, nilai 0-16
X = (X / 16.0).astype(np.float32).reshape(-1, 1, 8, 8)  # (N, channel, tinggi, lebar)
X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
X_latih, X_uji = torch.tensor(X_latih), torch.tensor(X_uji)
y_latih, y_uji = torch.tensor(y_latih), torch.tensor(y_uji)

def augmentasi(xb):
    """Geser gambar acak maksimal 1 piksel: model jadi tahan terhadap posisi yang sedikit berbeda."""
    dx, dy = np.random.randint(-1, 2, size=2)
    return torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))

# ===================== 3. MODEL CNN =====================
class CNNAngka(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)   # 16 filter 3x3 -> (16, 8, 8)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)  # 32 filter -> (32, 8, 8)
        self.pool = nn.MaxPool2d(2)                                # 8x8 -> 4x4
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(32 * 4 * 4, 10)                        # 10 kelas: angka 0-9
    def forward(self, x, kembalikan_fitur=False):
        f1 = F.relu(self.conv1(x))
        f2 = self.pool(F.relu(self.conv2(f1)))
        out = self.fc(self.drop(f2.flatten(1)))
        return (out, f1) if kembalikan_fitur else out

model = CNNAngka()
print("Jumlah parameter:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

for epoch in range(25):
    model.train()
    urutan = torch.randperm(len(X_latih))
    for i in range(0, len(urutan), 64):
        idx = urutan[i:i + 64]
        loss = F.cross_entropy(model(augmentasi(X_latih[idx])), y_latih[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 5 == 4:
        model.eval()
        with torch.no_grad():
            akurasi = (model(X_uji).argmax(1) == y_uji).float().mean().item()
        print(f"epoch {epoch+1:2d} | loss {loss.item():.3f} | akurasi uji {akurasi:.1%}")

model.eval()
with torch.no_grad():
    pred = model(X_uji).argmax(1)
cm = confusion_matrix(y_uji, pred)
print("Confusion matrix (baris = asli, kolom = tebakan):\n", cm)

# ===================== 4. IoU & NMS (deteksi objek) =====================
def iou(a, b):
    """a, b = [x1, y1, x2, y2]. Luas irisan dibagi luas gabungan."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    irisan = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    luas = lambda k: (k[2] - k[0]) * (k[3] - k[1])
    return irisan / (luas(a) + luas(b) - irisan)

def nms(kotak, skor, ambang=0.5):
    """Simpan kotak dengan skor tertinggi, buang kotak lain yang tumpang tindih > ambang."""
    urut = list(np.argsort(skor)[::-1]); simpan = []
    while urut:
        terbaik = urut.pop(0); simpan.append(terbaik)
        urut = [i for i in urut if iou(kotak[terbaik], kotak[i]) < ambang]
    return simpan

kotak = [[10, 10, 60, 60], [12, 14, 62, 58], [100, 100, 150, 140]]
skor = [0.90, 0.75, 0.80]
print("IoU kotak 0 & 1:", round(iou(kotak[0], kotak[1]), 3))
print("Kotak yang dipertahankan NMS:", [int(i) for i in nms(kotak, skor)])

# ===================== 5. VISUALISASI =====================
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    contoh = X_uji[3:4]
    with torch.no_grad():
        _, fitur = model(contoh, kembalikan_fitur=True)
    fig, axs = plt.subplots(2, 9, figsize=(13, 3.4))
    axs[0, 0].imshow(contoh[0, 0], cmap="gray_r"); axs[0, 0].set_title(f"input: {y_uji[3].item()}", fontsize=9)
    for k in range(8):
        axs[0, k + 1].imshow(model.conv1.weight[k, 0].detach(), cmap="coolwarm"); axs[0, k + 1].set_title(f"filter {k+1}", fontsize=9)
        axs[1, k + 1].imshow(fitur[0, k], cmap="viridis"); axs[1, k + 1].set_title(f"feature map {k+1}", fontsize=9)
    axs[1, 0].imshow(cm, cmap="Blues"); axs[1, 0].set_title("confusion", fontsize=9)
    for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig("cv_hasil.png", dpi=150)
    print("Gambar disimpan: cv_hasil.png")
except ImportError:
    pass
