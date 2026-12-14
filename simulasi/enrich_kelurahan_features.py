from pathlib import Path
import time
import geopandas as gpd
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
GEOJSON_PATH = BASE_DIR / "data" / "raw" / "jakarta_kelurahan.geojson"
OUT_CSV_PATH = BASE_DIR / "data" / "processed" / "master_kelurahan_dki.csv"

ELEVATION_API_URL = "https://api.open-meteo.com/v1/elevation"
BATCH_SIZE = 90

REQUIRED_OUTPUT_COLS = [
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


def _parse_region_code(code: str) -> int:
    parts = str(code).strip().split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Format kode wilayah tidak valid: {code!r}")
    return int(f"{parts[0]}{parts[1]}")


def _fetch_elevations_batch(lats: list[float], lngs: list[float]) -> list[float]:
    params = {
        "latitude": ",".join(f"{lat:.6f}" for lat in lats),
        "longitude": ",".join(f"{lng:.6f}" for lng in lngs),
    }

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(ELEVATION_API_URL, params=params, timeout=20)
            resp.raise_for_status()
            payload = resp.json()
            elevations = payload.get("elevation")
            if not isinstance(elevations, list) or len(elevations) != len(lats):
                raise ValueError(
                    f"Respons Open-Meteo Elevation tidak sesuai: {len(elevations) if isinstance(elevations, list) else type(elevations)}"
                )
            return [round(float(val), 2) for val in elevations]
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Gagal mengambil elevasi dari Open-Meteo: {last_err}") from last_err


def enrich_kelurahan_master() -> pd.DataFrame:
    if not GEOJSON_PATH.exists():
        raise FileNotFoundError(f"GeoJSON tidak ditemukan: {GEOJSON_PATH}")

    gdf = gpd.read_file(GEOJSON_PATH)
    if gdf.empty:
        raise ValueError("GeoJSON kosong, tidak ada poligon kelurahan.")

    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    # Proyeksi metrik khusus Jakarta (UTM Zone 48S) untuk menghitung luas & keliling nyata
    gdf_utm = gdf.to_crs(epsg=32748)
    centroids_wgs84 = gdf_utm.geometry.centroid.to_crs(epsg=4326)

    if "centroid_lat" in gdf.columns:
        centroid_lat = pd.to_numeric(gdf["centroid_lat"], errors="coerce")
        centroid_lat = centroid_lat.fillna(centroids_wgs84.y)
    else:
        centroid_lat = centroids_wgs84.y

    if "centroid_lng" in gdf.columns:
        centroid_lng = pd.to_numeric(gdf["centroid_lng"], errors="coerce")
        centroid_lng = centroid_lng.fillna(centroids_wgs84.x)
    else:
        centroid_lng = centroids_wgs84.x

    codes = gdf["code"].astype(str).str.strip()
    names = gdf["name"].astype(str).str.strip()
    levels = (
        gdf["level"].astype(str).str.strip()
        if "level" in gdf.columns
        else pd.Series(["village"] * len(gdf))
    )

    area_km2 = np.round(gdf_utm.geometry.area.to_numpy(dtype=float) / 1_000_000.0, 4)
    perimeter_km = np.round(gdf_utm.geometry.length.to_numpy(dtype=float) / 1_000.0, 4)
    region_codes = [_parse_region_code(c) for c in codes]
    is_island = [1 if c.startswith("31.01") else 0 for c in codes]

    lats_list = centroid_lat.astype(float).tolist()
    lngs_list = centroid_lng.astype(float).tolist()

    elevations: list[float] = []
    for start in range(0, len(lats_list), BATCH_SIZE):
        end = start + BATCH_SIZE
        batch_elev = _fetch_elevations_batch(lats_list[start:end], lngs_list[start:end])
        elevations.extend(batch_elev)
        if end < len(lats_list):
            time.sleep(0.2)

    df_out = pd.DataFrame(
        {
            "code": codes,
            "name": names,
            "level": levels,
            "centroid_lat": centroid_lat.astype(float),
            "centroid_lng": centroid_lng.astype(float),
            "lat": centroid_lat.astype(float),
            "lon": centroid_lng.astype(float),
            "elevation_m": pd.Series(elevations, dtype=float),
            "area_km2": area_km2,
            "perimeter_km": perimeter_km,
            "region_code": pd.Series(region_codes, dtype=int),
            "is_island": pd.Series(is_island, dtype=int),
        }
    )

    # Validasi ketat: pastikan tidak ada nilai kosong, duplikat kode, atau angka invalid
    df_out = df_out[REQUIRED_OUTPUT_COLS]
    null_counts = df_out.isna().sum()
    if (null_counts > 0).any():
        raise ValueError(f"Terdapat nilai kosong pada kolom:\n{null_counts[null_counts > 0]}")

    if df_out["code"].duplicated().any():
        dups = df_out[df_out["code"].duplicated()]["code"].tolist()
        raise ValueError(f"Terdapat kode kelurahan duplikat: {dups[:5]}")

    if (df_out["area_km2"] <= 0).any() or (df_out["perimeter_km"] <= 0).any():
        raise ValueError("Nilai area_km2 dan perimeter_km harus > 0.")

    if not np.isfinite(df_out["elevation_m"]).all():
        raise ValueError("Terdapat nilai non-finite pada elevation_m.")

    OUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_CSV_PATH, index=False)
    return df_out


def main() -> None:
    df_out = enrich_kelurahan_master()
    print(f"Tersimpan: {OUT_CSV_PATH}")
    print(f"Jumlah kelurahan: {len(df_out)} | Kolom: {df_out.columns.tolist()}")
    print(
        "Ringkasan elevasi (m):",
        f"min={df_out['elevation_m'].min():.2f},",
        f"median={df_out['elevation_m'].median():.2f},",
        f"max={df_out['elevation_m'].max():.2f}",
    )
    print(
        "Ringkasan luas (km2):",
        f"min={df_out['area_km2'].min():.4f},",
        f"median={df_out['area_km2'].median():.4f},",
        f"max={df_out['area_km2'].max():.4f}",
    )
    print("Distribusi region_code:\n", df_out["region_code"].value_counts().sort_index())
    print("\n5 kelurahan elevasi terendah:")
    print(
        df_out.sort_values(["elevation_m", "area_km2"]).head(5)[
            ["code", "name", "region_code", "elevation_m", "area_km2", "is_island"]
        ]
    )
    print("\n5 kelurahan elevasi tertinggi:")
    print(
        df_out.sort_values("elevation_m", ascending=False).head(5)[
            ["code", "name", "region_code", "elevation_m", "area_km2", "is_island"]
        ]
    )


if __name__ == "__main__":
    main()
