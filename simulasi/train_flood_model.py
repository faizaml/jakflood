"""Training model prediksi risiko banjir DKI Jakarta.

Skrip ini mendukung dua format data historis tanpa menyalin file eksternal ke repo deploy:
1. Mode Empiris Kejadian Banjir Wilayah (mis. `~/Downloads/data_banjir_baru.csv`):
   - Memfilter baris DKI Jakarta (`NAME_2` mengandung "Jakarta").
   - Memetakan koordinat kejadian (`lat`, `long`) dan kecamatan (`NAME_3`) ke
     `data/processed/master_kelurahan_dki.csv` (`kec_code` 3 segmen pertama).
   - Menurunkan ambang empiris per kecamatan dari kuantil `max_rainfall` kejadian
     banjir nyata (dengan shrinkage statistik untuk kecamatan berjumlah sampel kecil,
     serta kuantil global Jakarta p50/p90 untuk kecamatan tanpa histori banjir).
   - Menyelaraskan kondisi aman/tidak banjir (0) serta tingkat risiko (1, 2) dari
     `data/processed/dki_rainfall_features.csv` + baris kejadian banjir Jakarta pada
     tepat 12 fitur yang digunakan `app.py`.

2. Mode Empiris BPBD/Satu Data bertanggal (`date`/`tanggal` + `code`/`name`) atau fallback
   baseline curah hujan murni bila tidak ada file historis sama sekali.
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
MASTER_KEL_PATH = BASE_DIR / "data" / "processed" / "master_kelurahan_dki.csv"
MODEL_OUT_PATH = BASE_DIR / "models" / "flood_model.joblib"

# Kandidat lokasi file historis banjir (lokal / eksternal di luar folder deploy)
HISTORICAL_FLOOD_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "bpbd_flood_history.csv",
    BASE_DIR / "data" / "raw" / "jakarta_flood_history.csv",
    BASE_DIR / "data" / "raw" / "satu_data_banjir_dki.csv",
    Path.home() / "Downloads" / "data_banjir_baru.csv",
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

# Rasio median jam puncak badai di dki_rainfall_features.csv (rain_sum_24h >= 40 & precipitation >= 5)
PEAK_RATIO_1H = 0.178
PEAK_RATIO_3H = 0.359
PEAK_RATIO_6H = 0.541


def _resolve_historical_flood_path(cli_path: str | None) -> Path | None:
    if cli_path:
        path = Path(cli_path).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        if not path.exists():
            raise FileNotFoundError(f"File histori banjir tidak ditemukan: {path}")
        return path

    for candidate in HISTORICAL_FLOOD_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _kec_code_series(codes: pd.Series) -> pd.Series:
    return codes.astype(str).str.strip().apply(lambda c: ".".join(c.split(".")[:3]))


def _build_jakarta_empirical_splits(
    df_hourly: pd.DataFrame,
    history_path: Path,
    features: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Selaraskan 216 kejadian banjir Jakarta di CSV eksternal dengan data per jam & master DKI."""
    if not MASTER_KEL_PATH.exists():
        raise FileNotFoundError(f"Master kelurahan tidak ditemukan: {MASTER_KEL_PATH}")

    df_ext = pd.read_csv(history_path)
    jkt = df_ext[df_ext["NAME_2"].astype(str).str.contains("Jakarta", case=False, na=False)].copy()
    if jkt.empty:
        raise ValueError(f"Tidak ditemukan baris wilayah Jakarta pada {history_path}")

    df_mk = pd.read_csv(MASTER_KEL_PATH)
    df_mk["kec_code"] = _kec_code_series(df_mk["code"])

    # Cocokkan setiap baris banjir Jakarta ke kelurahan/kecamatan terdekat via koordinat (lat, long)
    j_lat = pd.to_numeric(jkt["lat"], errors="coerce").to_numpy(dtype=float)[:, None]
    j_lng = pd.to_numeric(jkt["long"], errors="coerce").to_numpy(dtype=float)[:, None]
    m_lat = df_mk["centroid_lat"].to_numpy(dtype=float)[None, :]
    m_lng = df_mk["centroid_lng"].to_numpy(dtype=float)[None, :]

    nearest_idx = np.argmin((j_lat - m_lat) ** 2 + (j_lng - m_lng) ** 2, axis=1)
    matched_mk = df_mk.iloc[nearest_idx].reset_index(drop=True)

    jkt_max_rain = pd.to_numeric(jkt["max_rainfall"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    matched_mk["max_rainfall"] = jkt_max_rain

    # Hitung kuantil global & ambang empiris per kecamatan (dengan shrinkage sampel kecil)
    g_p25 = float(np.quantile(jkt_max_rain, 0.25))
    g_p50 = float(np.quantile(jkt_max_rain, 0.50))
    g_p75 = float(np.quantile(jkt_max_rain, 0.75))
    g_p90 = float(np.quantile(jkt_max_rain, 0.90))

    kec_stats = (
        matched_mk.groupby("kec_code")["max_rainfall"]
        .agg(
            n="count",
            p25=lambda s: float(s.quantile(0.25)),
            med="median",
        )
        .to_dict("index")
    )

    kec_thresholds: dict[str, tuple[float, float]] = {}
    for kec in df_mk["kec_code"].unique():
        st = kec_stats.get(kec)
        if st is None:
            # 9 kecamatan tanpa catatan banjir di dataset historis: gunakan ambang tahan lebih tinggi (p50/p90)
            w24, t24 = g_p50, g_p90
        else:
            n = float(st["n"])
            w24 = (n * float(st["p25"]) + 2.0 * g_p25) / (n + 2.0)
            t24 = (n * float(st["med"]) + 2.0 * g_p50) / (n + 2.0)
            w24 = float(np.clip(w24, 35.0, g_p75))
            t24 = float(np.clip(max(t24, w24 + 12.0), 55.0, g_p90))
        kec_thresholds[kec] = (round(w24, 2), round(t24, 2))

    # 1) Labeli 2,39 juta observasi per jam (memberikan kondisi aman=0 serta transisi 1 & 2 di seluruh 267 kelurahan)
    df_work = df_hourly.copy()
    df_work["kec_code"] = _kec_code_series(df_work["code"])
    w24_col = df_work["kec_code"].map(lambda k: kec_thresholds[k][0]).to_numpy(dtype=float)
    t24_col = df_work["kec_code"].map(lambda k: kec_thresholds[k][1]).to_numpy(dtype=float)

    scale_t = t24_col / 100.0
    scale_w = w24_col / 50.0
    high_mask = (
        (df_work["rain_sum_24h"] >= t24_col)
        | (df_work["rain_sum_3h"] >= 50.0 * scale_t)
        | (df_work["precipitation"] >= 20.0 * scale_t)
    )
    warn_mask = (
        (df_work["rain_sum_24h"] >= w24_col)
        | (df_work["rain_sum_3h"] >= 20.0 * scale_w)
        | (df_work["precipitation"] >= 5.0 * scale_w)
    )
    df_work["risk_level"] = np.select([high_mask, warn_mask], [2, 1], default=0).astype(int)

    # 2) Bangun fitur 216 baris kejadian banjir Jakarta (banjir=1 -> risk_level 1 atau 2 sesuai intensitas empiris)
    flood_df = matched_mk[
        [
            "code",
            "name",
            "centroid_lat",
            "centroid_lng",
            "elevation_m",
            "area_km2",
            "perimeter_km",
            "region_code",
            "is_island",
            "kec_code",
        ]
    ].copy()
    flood_df["precipitation"] = np.round(jkt_max_rain * PEAK_RATIO_1H, 2)
    flood_df["rain"] = flood_df["precipitation"]
    flood_df["rain_sum_3h"] = np.round(jkt_max_rain * PEAK_RATIO_3H, 2)
    flood_df["rain_sum_6h"] = np.round(jkt_max_rain * PEAK_RATIO_6H, 2)
    flood_df["rain_sum_24h"] = np.round(jkt_max_rain, 2)
    flood_t24 = flood_df["kec_code"].map(lambda k: kec_thresholds[k][1]).to_numpy(dtype=float)
    flood_df["risk_level"] = np.where((jkt_max_rain >= flood_t24) | (jkt_max_rain >= g_p50), 2, 1).astype(int)

    flood_df["year"] = pd.to_numeric(jkt["year"], errors="coerce").fillna(2020).to_numpy()
    flood_df["month"] = pd.to_numeric(jkt["month"], errors="coerce").fillna(1).to_numpy()
    flood_df = flood_df.sort_values(["year", "month"]).reset_index(drop=True)

    print(
        f"Data historis Jakarta dimuat: {len(flood_df)} baris, "
        f"{jkt['NAME_3'].nunique()} kecamatan NAME_3 -> dipetakan ke {matched_mk['kec_code'].nunique()} kec_code."
    )
    print(
        "Distribusi label observasi per jam:",
        df_work["risk_level"].value_counts().sort_index().to_dict(),
    )
    print(
        "Distribusi label 216 kejadian banjir:",
        flood_df["risk_level"].value_counts().sort_index().to_dict(),
    )

    # Split kronologis 80/20 pada kedua sumber data agar tidak ada kebocoran temporal
    d_split = int(len(df_work) * 0.8)
    f_split = int(len(flood_df) * 0.8)

    X_train = pd.concat([df_work[features].iloc[:d_split], flood_df[features].iloc[:f_split]], ignore_index=True)
    y_train = pd.concat([df_work["risk_level"].iloc[:d_split], flood_df["risk_level"].iloc[:f_split]], ignore_index=True)
    X_test = pd.concat([df_work[features].iloc[d_split:], flood_df[features].iloc[f_split:]], ignore_index=True)
    y_test = pd.concat([df_work["risk_level"].iloc[d_split:], flood_df["risk_level"].iloc[f_split:]], ignore_index=True)
    return X_train, y_train, X_test, y_test


def _attach_historical_flood_labels(df: pd.DataFrame, history_path: Path) -> pd.Series:
    """Gabungkan label kejadian banjir aktual bertanggal dari CSV Satu Data Jakarta / BPBD."""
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
    """Label baseline murni dari ambang batas curah hujan."""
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

    for col in RAINFALL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    available_spatial = [col for col in SPATIAL_REGION_FEATURES if col in df.columns]
    for col in available_spatial:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(
                f"Terdapat nilai kosong pada fitur spasial/elevasi {col!r}. "
                "Pastikan simulasi/enrich_kelurahan_features.py dan simulasi/build_rainfall_features.py sudah dijalankan."
            )

    features = RAINFALL_FEATURES + available_spatial
    if features != RAINFALL_FEATURES + SPATIAL_REGION_FEATURES:
        raise ValueError(f"Fitur belum lengkap untuk app.py. Ditemukan: {features}")

    history_file = _resolve_historical_flood_path(flood_history_path)
    if history_file is not None:
        hist_cols = {c.lower().strip() for c in pd.read_csv(history_file, nrows=1).columns}
        if {"name_2", "name_3", "max_rainfall", "banjir"}.issubset(hist_cols):
            print(f"Menggunakan penyelarasan historis banjir Jakarta dari: {history_file}")
            X_train, y_train, X_test, y_test = _build_jakarta_empirical_splits(df, history_file, features)
        else:
            print(f"Menggunakan label kejadian banjir empiris bertanggal dari: {history_file}")
            df["risk_level"] = _attach_historical_flood_labels(df, history_file)
            split_idx = int(len(df) * 0.8)
            X_train, X_test = df[features].iloc[:split_idx], df[features].iloc[split_idx:]
            y_train, y_test = df["risk_level"].iloc[:split_idx], df["risk_level"].iloc[split_idx:]
    else:
        print(
            "Catatan: belum ada file histori banjir di data/raw/ maupun ~/Downloads/data_banjir_baru.csv. "
            "Menggunakan pelabelan baseline curah hujan murni."
        )
        df["risk_level"] = _compute_rainfall_baseline_labels(df)
        split_idx = int(len(df) * 0.8)
        X_train, X_test = df[features].iloc[:split_idx], df[features].iloc[split_idx:]
        y_train, y_test = df["risk_level"].iloc[:split_idx], df["risk_level"].iloc[split_idx:]

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=n_jobs,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    combined_dist = pd.concat([y_train, y_test]).value_counts().sort_index()
    print("Fitur model (12):", features)
    print("Rentang waktu observasi per jam:", df["time"].iloc[0], "s.d.", df["time"].iloc[-1])
    print("Distribusi label gabungan (train+test):\n", combined_dist)
    print("\nEvaluasi Model (Chronological Hold-out Split):\n", classification_report(y_test, preds, zero_division=0))

    importances = dict(zip(features, [round(float(val), 4) for val in model.feature_importances_]))
    print("Feature importances:", importances)

    if hasattr(model, "_sample_weight"):
        del model._sample_weight

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features}, MODEL_OUT_PATH, compress=3)
    size_mb = MODEL_OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Model berhasil diperbarui di: {MODEL_OUT_PATH} ({size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model prediksi risiko banjir jakflood")
    parser.add_argument(
        "--flood-history",
        type=str,
        default=None,
        help="Path CSV kejadian banjir historis (mendukung ~/Downloads/data_banjir_baru.csv atau Satu Data/BPBD)",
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
