from datetime import datetime, timedelta
import os
import pandas as pd
import requests

os.makedirs("data/raw", exist_ok=True)
df_kel = pd.read_csv("data/processed/master_kelurahan_dki.csv")

# Grid kasar (~0.05 derajat) agar cepat dan ringan untuk tahap awal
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
print(f"Jumlah titik grid perwakilan DKI: {len(grid)}")

end_dt = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d")
start_dt = "2025-12-01"

url = "https://archive-api.open-meteo.com/v1/archive"
records = []

for _, row in grid.iterrows():
  params = {
      "latitude": round(row["lat"], 4),
      "longitude": round(row["lon"], 4),
      "start_date": start_dt,
      "end_date": end_dt,
      "hourly": "precipitation,rain",
      "timezone": "Asia/Jakarta",
  }
  r = requests.get(url, params=params, timeout=30)
  r.raise_for_status()
  hourly = r.json().get("hourly", {})
  df_h = pd.DataFrame({
      "time": hourly.get("time", []),
      "precipitation": hourly.get("precipitation", []),
      "rain": hourly.get("rain", []),
      "grid_lat": row["lat_g"],
      "grid_lon": row["lon_g"],
  })
  records.append(df_h)

df_rain = pd.concat(records, ignore_index=True)
out_path = "data/raw/rainfall_dki_hourly.csv"
df_rain.to_csv(out_path, index=False)

print(f"Rentang data: {start_dt} s.d. {end_dt}")
print("Tersimpan:", out_path, "| Total baris:", len(df_rain))
print(df_rain.sort_values("precipitation", ascending=False).head(5))