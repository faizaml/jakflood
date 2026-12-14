"""Training model prediksi risiko banjir DKI Jakarta.

Skrip ini mendukung dua mode pelabelan target (y) tanpa bobot buatan:
1. Mode Empiris (Satu Data Jakarta / BPBD):
   Jika file data kejadian banjir historis ditaruh di `data/raw/` (atau diberikan via
   argumen `--flood-history`), label `risk_level` diambil dari rekaman kejadian banjir
   aktual per kelurahan dan tanggal kejadian. Dengan label historis nyata, fitur
   `elevation_m`, `area_km2`, `perimeter_km`, `region_code`, dan `is_island` akan
   memberikan sinyal spasial/topografi asli ke RandomForestClassifier.

2. Mode Baseline Hujan (Default sementara jika belum ada CSV Satu Data/BPBD):
   Menggunakan ambang curah hujan murni (`precipitation`, `rain_sum_3h`, `rain_sum_24h`).
   Pada mode ini tidak ada bobot elevasi karangan yang ditambahkan ke label.
"""

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURES_CSV_PATH = BASE_DIR / "data" / "processed" / "dki_rainfall_features.csv"
MODEL_OUT_PATH = BASE_DIR / "models" / "flood_model.joblib"

# Kandidat lokasi file historis banjir Satu Data Jakarta / BPBD di data/raw/
HISTORICAL_FLOOD_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "bpbd_flood_history.csv",
    BASE_DIR / "data" / "raw" / "jakarta_flood_history.csv",
    BASE_DIR / "data" / "raw" / "satu_data_banjir_dki.csv",
]

RAINFALL_FEATURES = [
    "precipitation",
    "rain",
    "rain_sum_3h",
    "rain_sum_6h",
    "rain_sum_24h",
]

SPATIAL_REGION_FEATURES = [
    "centroid_lat",
    "centroid_lng",
    "elevation_m",
    "area_km2",
    "perimeter_km",
    "region_code",
    "is_island",
]


def _resolve_historical_flood_path(cli_path: str | None) -> Path | None:
    if cli_path:
        path = Path(cli_path)
        if not path.is_absolute():
            path = BASE_DIR / path
        if not path.exists():
            raise FileNotFoundError(f"File histori banjir tidak ditemukan: {path}")
        return path

    for candidate in HISTORICAL_FLOOD_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _attach_historical_flood_labels(df: pd.DataFrame, history_path: Path) -> pd.Series:
    """Gabungkan label kejadian banjir aktual dari CSV Satu Data Jakarta / BPBD.

    Format kolom yang didukung pada CSV historis (fleksibel):
    - Kunci wilayah : `code` (kode Kemendagri, mis. 31.73.07.1005) atau `name` / `kelurahan`
    - Kunci waktu   : `date` atau `tanggal` atau `time` (akan dinormalisasi ke tanggal YYYY-MM-DD)
    - Label target  :
        * `risk_level` (0=Aman, 1=Waspada, 2=Tinggi), ATAU
        * `water_depth_cm` / `ketinggian_cm` (0 cm -> 0, 1..30 cm -> 1, >30 cm -> 2), ATAU
        * `flooded` / `kejadian_banjir` (0 -> 0, 1 -> 2)
    """
    df_hist = pd.read_csv(history_path)
    hist_cols = {c.lower().strip(): c for c in df_hist.columns}

    date_col = next((hist_cols[k] for k in ("date", "tanggal", "time", "waktu") if k in hist_cols), None)
    if not date_col:
        raise ValueError(
            f"CSV histori {history_path} wajib memiliki kolom tanggal (`date`/`tanggal`/`time`)."
        )

    df_work = df.copy()
    df_work["_date_key"] = pd.to_datetime(df_work["time"], errors="coerce").dt.strftime("%Y-%m-%d")
    df_hist["_date_key"] = pd.to_datetime(df_hist[date_col], errors="coerce").dt.strftime("%Y-%m-%d")

    if "risk_level" in hist_cols:
        raw_lbl = pd.to_numeric(df_hist[hist_cols["risk_level"]], errors="coerce").fillna(0).astype(int)
        df_hist["_hist_label"] = np.clip(raw_lbl, 0, 2)
    elif any(k in hist_cols for k in ("water_depth_cm", "ketinggian_cm", "tinggi_genangan_cm")):
        depth_col = next(
            hist_cols[k] for k in ("water_depth_cm", "ketinggian_cm", "tinggi_genangan_cm") if k in hist_cols
        )
        depth = pd.to_numeric(df_hist[depth_col], errors="coerce").fillna(0.0)
        df_hist["_hist_label"] = np.select([depth > 30.0, depth > 0.0], [2, 1], default=0)
    elif any(k in hist_cols for k in ("flooded", "kejadian_banjir", "is_flood")):
        flag_col = next(hist_cols[k] for k in ("flooded", "kejadian_banjir", "is_flood") if k in hist_cols)
        flag = pd.to_numeric(df_hist[flag_col], errors="coerce").fillna(0).astype(int)
        df_hist["_hist_label"] = np.where(flag > 0, 2, 0)
    else:
        raise ValueError(
            f"CSV histori {history_path} wajib memiliki salah satu kolom label: "
            "`risk_level`, `water_depth_cm`/`ketinggian_cm`, atau `flooded`/`kejadian_banjir`."
        )

    if "code" in hist_cols:
        df_hist["_code_key"] = df_hist[hist_cols["code"]].astype(str).str.strip()
        grouped = df_hist.groupby(["_code_key", "_date_key"], as_index=False)["_hist_label"].max()
        merged = df_work.merge(
            grouped,
            left_on=[df_work["code"].astype(str).str.strip(), "_date_key"],
            right_on=["_code_key", "_date_key"],
            how="left",
        )
    elif any(k in hist_cols for k in ("name", "kelurahan", "nama_kelurahan")):
        name_col = next(hist_cols[k] for k in ("name", "kelurahan", "nama_kelurahan") if k in hist_cols)
        df_work["_name_key"] = df_work["name"].astype(str).str.strip().str.lower()
        df_hist["_name_key"] = df_hist[name_col].astype(str).str.strip().str.lower()
        grouped = df_hist.groupby(["_name_key", "_date_key"], as_index=False)["_hist_label"].max()
        merged = df_work.merge(grouped, on=["_name_key", "_date_key"], how="left")
    else:
        raise ValueError(
            f"CSV histori {history_path} wajib memiliki kolom wilayah (`code` atau `name`/`kelurahan`)."
        )

    return merged["_hist_label"].fillna(0).astype(int)


def _compute_rainfall_baseline_labels(df: pd.DataFrame) -> pd.Series:
    """Label baseline murni dari ambang batas curah hujan (tanpa bobot wilayah/elevasi buatan)."""
    conditions = [
        (df["rain_sum_24h"] >= 100)
        | (df["rain_sum_3h"] >= 50)
        | (df["precipitation"] >= 20),
        (df["rain_sum_24h"] >= 50)
        | (df["rain_sum_3h"] >= 20)
        | (df["precipitation"] >= 5),
    ]
    return pd.Series(np.select(conditions, [2, 1], default=0), index=df.index, dtype=int)


def train_model(flood_history_path: str | None = None, n_jobs: int = 1) -> None:
    if not FEATURES_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset fitur tidak ditemukan: {FEATURES_CSV_PATH}. "
            "Jalankan simulasi/build_rainfall_features.py terlebih dahulu."
        )

    df = pd.read_csv(FEATURES_CSV_PATH)

    # Urutkan berdasarkan waktu agar split benar-benar kronologis (tidak bocor antar jam)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.sort_values("time").reset_index(drop=True)

    # Bersihkan nilai kosong pada fitur hujan
    for col in RAINFALL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Gunakan fitur wilayah + elevasi nyata jika sudah tersedia di dki_rainfall_features.csv
    available_spatial = [col for col in SPATIAL_REGION_FEATURES if col in df.columns]
    for col in available_spatial:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(
                f"Terdapat nilai kosong pada fitur spasial/elevasi {col!r}. "
                "Pastikan simulasi/enrich_kelurahan_features.py dan simulasi/build_rainfall_features.py sudah dijalankan."
            )

    features = RAINFALL_FEATURES + available_spatial

    history_file = _resolve_historical_flood_path(flood_history_path)
    if history_file is not None:
        print(f"Menggunakan label kejadian banjir empiris dari: {history_file}")
        df["risk_level"] = _attach_historical_flood_labels(df, history_file)
    else:
        print(
            "Catatan: belum ada file histori banjir Satu Data Jakarta/BPBD di data/raw/. "
            "Menggunakan pelabelan baseline curah hujan murni (tanpa bobot elevasi fiktif)."
        )
        df["risk_level"] = _compute_rainfall_baseline_labels(df)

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
        n_jobs=n_jobs,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Fitur model:", features)
    print("Rentang waktu train:", df["time"].iloc[0], "s.d.", df["time"].iloc[split_idx - 1])
    print("Rentang waktu test :", df["time"].iloc[split_idx], "s.d.", df["time"].iloc[-1])
    print("Distribusi label di dataset:\n", y.value_counts().sort_index())
    print("\nEvaluasi Model (Time-based Split):\n", classification_report(y_test, preds, zero_division=0))

    importances = dict(zip(features, [round(float(val), 4) for val in model.feature_importances_]))
    print("Feature importances:", importances)

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features}, MODEL_OUT_PATH)
    print("Model berhasil diperbarui di:", MODEL_OUT_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model prediksi risiko banjir jakflood")
    parser.add_argument(
        "--flood-history",
        type=str,
        default=None,
        help="Path opsional CSV kejadian banjir historis Satu Data Jakarta / BPBD",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Jumlah worker RandomForest (default 1 agar aman untuk Vercel serverless)",
    )
    args = parser.parse_args()
    train_model(flood_history_path=args.flood_history, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
