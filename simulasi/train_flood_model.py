import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/processed/dki_rainfall_features.csv")

# Urutkan berdasarkan waktu agar split benar-benar kronologis (tidak bocor antar jam)
if "time" in df.columns:
  df["time"] = pd.to_datetime(df["time"], errors="coerce")
  df = df.sort_values("time").reset_index(drop=True)

# Bersihkan nilai kosong pada fitur hujan
for col in ["precipitation", "rain", "rain_sum_3h", "rain_sum_6h", "rain_sum_24h"]:
  df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

# Label risiko awal (0 = Aman, 1 = Waspada, 2 = Tinggi/Banjir)
conditions = [
    (df["rain_sum_24h"] >= 100)
    | (df["rain_sum_3h"] >= 50)
    | (df["precipitation"] >= 20),
    (df["rain_sum_24h"] >= 50)
    | (df["rain_sum_3h"] >= 20)
    | (df["precipitation"] >= 5),
]
df["risk_level"] = np.select(conditions, [2, 1], default=0)

features = [
    "precipitation",
    "rain",
    "rain_sum_3h",
    "rain_sum_6h",
    "rain_sum_24h",
    "centroid_lat",
    "centroid_lng",
]
X = df[features]
y = df["risk_level"]

# Split waktu: 80% periode awal untuk train, 20% periode akhir untuk test
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
print("Rentang waktu train:", df["time"].iloc[0], "s.d.", df["time"].iloc[split_idx - 1])
print("Rentang waktu test :", df["time"].iloc[split_idx], "s.d.", df["time"].iloc[-1])
print("Distribusi label di dataset:\n", y.value_counts().sort_index())
print("\nEvaluasi Model (Time-based Split):\n", classification_report(y_test, preds, zero_division=0))

model_path = "models/flood_model.joblib"
joblib.dump({"model": model, "features": features}, model_path)
print("Model berhasil diperbarui di:", model_path)