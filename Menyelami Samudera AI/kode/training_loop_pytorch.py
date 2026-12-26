"""Bab 8 - Training loop standar PyTorch (dataset Iris).
Jalankan: python training_loop_pytorch.py
"""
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
