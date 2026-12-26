"""Bab 6 - Proyek ML klasik lengkap: prediksi kanker payudara.
Jalankan: python proyek_kanker_sklearn.py
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Data
data = load_breast_cancer()
X, y = data.data, data.target
print("Jumlah data:", X.shape, "| Fitur:", data.feature_names[:3], "...")

# 2. Bagi data (stratify = jaga proporsi kelas tetap sama)
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Bandingkan beberapa model
# Pipeline: standarisasi + model jadi satu, sehingga aman dari data leakage
kandidat = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
for nama, model in kandidat.items():
    model.fit(X_latih, y_latih)
    print(f"{nama:20s} akurasi uji: {model.score(X_uji, y_uji):.3f}")

# 4. Laporan detail untuk model terbaik
terbaik = kandidat["Logistic Regression"]
pred = terbaik.predict(X_uji)
print(confusion_matrix(y_uji, pred))
print(classification_report(y_uji, pred, target_names=data.target_names))

# 5. Simpan model untuk dipakai nanti
import joblib
joblib.dump(terbaik, "model_kanker.joblib")
# model_dimuat = joblib.load("model_kanker.joblib")
