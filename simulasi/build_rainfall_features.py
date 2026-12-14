from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MASTER_KEL_PATH = BASE_DIR / "data" / "processed" / "master_kelurahan_dki.csv"
RAINFALL_RAW_PATH = BASE_DIR / "data" / "raw" / "rainfall_dki_hourly.csv"
OUT_FEATURES_PATH = BASE_DIR / "data" / "processed" / "dki_rainfall_features.csv"

REQUIRED_STATIC_COLS = [
    "code",
    "name",
    "level",
    "centroid_lat",
    "centroid_lng",
    "lat",
    "lon",
    "elevation_m",
    "area_km2",
    "perimeter_km",
    "region_code",
    "is_island",
]


def build_features() -> pd.DataFrame:
    if not MASTER_KEL_PATH.exists():
        raise FileNotFoundError(
            f"Master kelurahan tidak ditemukan: {MASTER_KEL_PATH}. "
            "Jalankan simulasi/enrich_kelurahan_features.py terlebih dahulu."
        )
    if not RAINFALL_RAW_PATH.exists():
        raise FileNotFoundError(f"Data hujan historis tidak ditemukan: {RAINFALL_RAW_PATH}")

    df_kel = pd.read_csv(MASTER_KEL_PATH)
    missing_cols = [c for c in REQUIRED_STATIC_COLS if c not in df_kel.columns]
    if missing_cols:
        raise ValueError(
            f"Kolom fitur wilayah/elevasi belum lengkap di {MASTER_KEL_PATH}: {missing_cols}. "
            "Jalankan python3 simulasi/enrich_kelurahan_features.py terlebih dahulu."
        )

    if df_kel[REQUIRED_STATIC_COLS].isna().any().any():
        bad = df_kel[REQUIRED_STATIC_COLS].isna().sum()
        raise ValueError(f"Terdapat nilai kosong pada master_kelurahan_dki.csv:\n{bad[bad > 0]}")

    df_rain = pd.read_csv(RAINFALL_RAW_PATH)

    # 1. Rapikan waktu & hitung akumulasi hujan per titik grid
    df_rain["time"] = pd.to_datetime(df_rain["time"])
    df_rain = df_rain.sort_values(["grid_lat", "grid_lon", "time"]).reset_index(drop=True)

    for col in ["precipitation", "rain"]:
        df_rain[col] = pd.to_numeric(df_rain[col], errors="coerce").fillna(0.0)

    for win in [3, 6, 24]:
        col_name = f"rain_sum_{win}h"
        df_rain[col_name] = (
            df_rain.groupby(["grid_lat", "grid_lon"])["precipitation"]
            .transform(lambda s: s.rolling(win, min_periods=1).sum())
        )

    # 2. Petakan tiap kelurahan ke titik grid terdekat
    grid_pts = df_rain[["grid_lat", "grid_lon"]].drop_duplicates().reset_index(drop=True)

    kel_lat = df_kel["centroid_lat"].to_numpy(dtype=float)[:, None]
    kel_lon = df_kel["centroid_lng"].to_numpy(dtype=float)[:, None]
    g_lat = grid_pts["grid_lat"].to_numpy(dtype=float)[None, :]
    g_lon = grid_pts["grid_lon"].to_numpy(dtype=float)[None, :]

    # Perkiraan jarak derajat sederhana (cukup akurat untuk skala DKI Jakarta)
    dist_sq = (kel_lat - g_lat) ** 2 + (kel_lon - g_lon) ** 2
    nearest_idx = np.argmin(dist_sq, axis=1)

    df_kel_map = df_kel[REQUIRED_STATIC_COLS].copy()
    df_kel_map["grid_lat"] = grid_pts.loc[nearest_idx, "grid_lat"].to_numpy()
    df_kel_map["grid_lon"] = grid_pts.loc[nearest_idx, "grid_lon"].to_numpy()

    # 3. Gabungkan data hujan grid dan fitur statis nyata per kelurahan
    df_merged = df_kel_map.merge(df_rain, on=["grid_lat", "grid_lon"], how="inner")

    OUT_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_merged.to_csv(OUT_FEATURES_PATH, index=False)
    return df_merged


def main() -> None:
    df_merged = build_features()
    print("Tersimpan:", OUT_FEATURES_PATH)
    print(
        "Total baris:",
        len(df_merged),
        "| Jumlah kelurahan unik:",
        df_merged["code"].nunique(),
    )
    print("Kolom output:", df_merged.columns.tolist())
    print(
        df_merged.sort_values("rain_sum_24h", ascending=False)[
            [
                "time",
                "name",
                "region_code",
                "elevation_m",
                "area_km2",
                "precipitation",
                "rain_sum_3h",
                "rain_sum_6h",
                "rain_sum_24h",
            ]
        ].head(5)
    )


if __name__ == "__main__":
    main()
