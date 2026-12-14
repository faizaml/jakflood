import os
import numpy as np
import pandas as pd

os.makedirs("data/processed", exist_ok=True)

df_kel = pd.read_csv("data/processed/master_kelurahan_dki.csv")
df_rain = pd.read_csv("data/raw/rainfall_dki_hourly.csv")

# 1. Rapikan waktu & hitung akumulasi hujan per titik grid
df_rain["time"] = pd.to_datetime(df_rain["time"])
df_rain = df_rain.sort_values(["grid_lat", "grid_lon", "time"]).reset_index(drop=True)

for win in [3, 6, 24]:
  col_name = f"rain_sum_{win}h"
  df_rain[col_name] = (
      df_rain.groupby(["grid_lat", "grid_lon"])["precipitation"]
      .transform(lambda s: s.rolling(win, min_periods=1).sum())
  )

# 2. Petakan tiap kelurahan ke titik grid terdekat
grid_pts = df_rain[["grid_lat", "grid_lon"]].drop_duplicates().reset_index(drop=True)

kel_lat = df_kel["centroid_lat"].to_numpy()[:, None]
kel_lon = df_kel["centroid_lng"].to_numpy()[:, None]
g_lat = grid_pts["grid_lat"].to_numpy()[None, :]
g_lon = grid_pts["grid_lon"].to_numpy()[None, :]

# Perkiraan jarak derajat sederhana (cukup akurat untuk skala DKI Jakarta)
dist_sq = (kel_lat - g_lat) ** 2 + (kel_lon - g_lon) ** 2
nearest_idx = np.argmin(dist_sq, axis=1)

df_kel_map = df_kel.copy()
df_kel_map["grid_lat"] = grid_pts.loc[nearest_idx, "grid_lat"].to_numpy()
df_kel_map["grid_lon"] = grid_pts.loc[nearest_idx, "grid_lon"].to_numpy()

# 3. Gabungkan data hujan grid ke masing-masing kelurahan
df_merged = df_kel_map.merge(df_rain, on=["grid_lat", "grid_lon"], how="inner")

out_path = "data/processed/dki_rainfall_features.csv"
df_merged.to_csv(out_path, index=False)

print("Tersimpan:", out_path)
print("Total baris:", len(df_merged), "| Jumlah kelurahan unik:", df_merged["code"].nunique())
print(
    df_merged.sort_values("rain_sum_24h", ascending=False)[
        ["time", "name", "precipitation", "rain_sum_3h", "rain_sum_6h", "rain_sum_24h"]
    ].head(5)
)