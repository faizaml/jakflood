import json
import os
import joblib
import numpy as np
import pandas as pd
import requests

os.makedirs("data/processed", exist_ok=True)

# 1. Muat data master kelurahan & model terlatih
df_kel = pd.read_csv("data/processed/master_kelurahan_dki.csv")
bundle = joblib.load("models/flood_model.joblib")
model = bundle["model"]
features = bundle["features"]

# 2. Bangun ulang titik grid perwakilan DKI (~0.05 derajat)
grid = (
    df_kel[["centroid_lat", "centroid_lng"]]
    .dropna()
    .assign(
        lat_g=lambda d: (d["centroid_lat"] / 0.05).round() * 0.05,
        lon_g=lambda d: (d["centroid_lng"] / 0.05).round() * 0.05,
    )
    .groupby(["lat_g", "lon_g"], as_index=False)
    .agg(lat=("centroid_lat", "mean"), lon=("centroid_lng", "mean"))
)

url = "https://api.open-meteo.com/v1/forecast"
latest_grid_rows = []

for _, row in grid.iterrows():
  params = {
      "latitude": round(row["lat"], 4),
      "longitude": round(row["lon"], 4),
      "hourly": "precipitation,rain",
      "timezone": "Asia/Jakarta",
      "past_days": 1,
      "forecast_days": 1,
  }
  r = requests.get(url, params=params, timeout=20)
  r.raise_for_status()
  hourly = r.json().get("hourly", {})

  df_h = pd.DataFrame({
      "time": pd.to_datetime(hourly.get("time", [])),
      "precipitation": pd.to_numeric(hourly.get("precipitation", []), errors="coerce"),
      "rain": pd.to_numeric(hourly.get("rain", []), errors="coerce"),
  }).fillna(0.0)

  for win in [3, 6, 24]:
    df_h[f"rain_sum_{win}h"] = df_h["precipitation"].rolling(win, min_periods=1).sum()

  # Ambil baris jam terdekat dengan waktu sekarang (atau baris terakhir tersedia)
  now_jakarta = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None)
  past_or_now = df_h[df_h["time"] <= now_jakarta]
  snap = past_or_now.iloc[-1] if not past_or_now.empty else df_h.iloc[-1]

  latest_grid_rows.append({
      "grid_lat": row["lat_g"],
      "grid_lon": row["lon_g"],
      "forecast_time": str(snap["time"]),
      "precipitation": float(snap["precipitation"]),
      "rain": float(snap["rain"]),
      "rain_sum_3h": float(snap["rain_sum_3h"]),
      "rain_sum_6h": float(snap["rain_sum_6h"]),
      "rain_sum_24h": float(snap["rain_sum_24h"]),
  })

df_grid_now = pd.DataFrame(latest_grid_rows)

# 3. Petakan ke 267 kelurahan
kel_lat = df_kel["centroid_lat"].to_numpy()[:, None]
kel_lon = df_kel["centroid_lng"].to_numpy()[:, None]
g_lat = df_grid_now["grid_lat"].to_numpy()[None, :]
g_lon = df_grid_now["grid_lon"].to_numpy()[None, :]

nearest_idx = np.argmin((kel_lat - g_lat) ** 2 + (kel_lon - g_lon) ** 2, axis=1)

df_pred = df_kel.copy()
matched = df_grid_now.iloc[nearest_idx].reset_index(drop=True)
for col in [
    "forecast_time",
    "precipitation",
    "rain",
    "rain_sum_3h",
    "rain_sum_6h",
    "rain_sum_24h",
]:
  df_pred[col] = matched[col]

# 4. Prediksi level risiko & probabilitas
probs = model.predict_proba(df_pred[features])
preds = model.predict(df_pred[features])

label_map = {0: "Aman", 1: "Waspada", 2: "Tinggi"}
df_pred["risk_level"] = preds
df_pred["risk_label"] = df_pred["risk_level"].map(label_map)
df_pred["risk_score"] = np.round(1.0 - probs[:, 0], 4) if probs.shape[1] > 1 else 0.0

csv_out = "data/processed/realtime_flood_prediction.csv"
json_out = "data/processed/realtime_flood_prediction.json"
df_pred.to_csv(csv_out, index=False)

records = df_pred[
    [
        "code",
        "name",
        "centroid_lat",
        "centroid_lng",
        "forecast_time",
        "precipitation",
        "rain_sum_3h",
        "rain_sum_6h",
        "rain_sum_24h",
        "risk_level",
        "risk_label",
        "risk_score",
    ]
].to_dict(orient="records")

with open(json_out, "w", encoding="utf-8") as f:
  json.dump(records, f, ensure_ascii=False, indent=2)

print("Prediksi real-time tersimpan di:", csv_out, "dan", json_out)
print(df_pred["risk_label"].value_counts())
print(
    df_pred.sort_values("risk_score", ascending=False)[
        ["code", "name", "precipitation", "rain_sum_24h", "risk_label", "risk_score"]
    ].head(5)
)