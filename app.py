from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

os.environ.setdefault("JOBLIB_TEMP_FOLDER", "/tmp")

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import sklearn


def _candidate_roots() -> list[Path]:
    raw_candidates = [
        Path(__file__).resolve().parent,
        Path.cwd().resolve(),
        Path(__file__).resolve().parent.parent,
    ]
    roots: list[Path] = []
    for root in raw_candidates:
        if root not in roots:
            roots.append(root)
    return roots


def _resolve_base_dir() -> Path:
    candidates = _candidate_roots()
    for root in candidates:
        if (root / "models" / "flood_model.joblib").exists() and (root / "static" / "index.html").exists():
            return root
    for root in candidates:
        if (root / "static" / "index.html").exists() or (root / "models" / "flood_model.joblib").exists():
            return root
    return candidates[0]


def _resolve_asset_path(rel_path: str) -> Path:
    for root in _candidate_roots():
        candidate = root / rel_path
        if candidate.exists():
            return candidate
    return BASE_DIR / rel_path


BASE_DIR = _resolve_base_dir()
GEOJSON_PATH = _resolve_asset_path("data/raw/jakarta_kelurahan.geojson")
MASTER_KEL_PATH = _resolve_asset_path("data/processed/master_kelurahan_dki.csv")
REALTIME_JSON_PATH = _resolve_asset_path("data/processed/realtime_flood_prediction.json")
MODEL_PATH = _resolve_asset_path("models/flood_model.joblib")
STATIC_DIR = _resolve_asset_path("static")

RISK_LABEL_MAP = {0: "Aman", 1: "Waspada", 2: "Tinggi"}
REGION_PREFIX_MAP = {
    "31.01": "Kepulauan Seribu",
    "31.71": "Jakarta Pusat",
    "31.72": "Jakarta Utara",
    "31.73": "Jakarta Barat",
    "31.74": "Jakarta Selatan",
    "31.75": "Jakarta Timur",
}

WIB_TZ = timezone(timedelta(hours=7))
CACHE_TTL_SECONDS = 600  # 10 menit
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

BMKG_WEATHER_URL = "https://www.bmkg.go.id/publik/cuaca/{code}"
BMKG_CACHE_TTL_SECONDS = 2700  # 45 menit (BMKG diperbarui 2x sehari)
BMKG_MIN_COOLDOWN_SECONDS = 65  # Jaga aman di bawah limit 60 req/menit per IP
BMKG_REQUEST_TIMEOUT_SECONDS = 4.5
BMKG_MAX_WORKERS = 8

_ASSET_LOCK = threading.Lock()
_GEOJSON_CACHE: dict[str, Any] | None = None
_MODEL_BUNDLE: dict[str, Any] | None = None
_LAST_MODEL_ERROR: str | None = None
_BASE_ROWS_CACHE: list[dict[str, Any]] | None = None
_KECAMATAN_CACHE: list[dict[str, Any]] | None = None

_RAINFALL_CACHE_LOCK = threading.Lock()
_RAINFALL_MAP_CACHE: dict[str, dict[str, float]] | None = None
_RAINFALL_CACHE_TS: float = 0.0

_BMKG_CACHE_LOCK = threading.Lock()
_BMKG_MAP_CACHE: dict[str, dict[str, Any]] | None = None
_BMKG_CACHE_TS: float = 0.0
_BMKG_LAST_ATTEMPT_TS: float = 0.0
_BMKG_STATIONS_COUNT: int = 0

_CACHE_LOCK = threading.Lock()
_REALTIME_RECORDS_CACHE: list[dict[str, Any]] | None = None
_LAST_UPDATED_TS: float = 0.0
_LAST_UPDATED_LABEL: str = ""


def _now_wib_str() -> str:
    return datetime.now(WIB_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _resolve_region(code: str) -> str:
    prefix = ".".join(str(code).split(".")[:2])
    return REGION_PREFIX_MAP.get(prefix, "DKI Jakarta")


def _parse_region_code(code: str) -> int:
    parts = str(code).strip().split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(f"{parts[0]}{parts[1]}")
    return 3171


def _safe_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
        return parsed if np.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _load_master_kelurahan_map() -> dict[str, dict[str, Any]]:
    if not MASTER_KEL_PATH.exists():
        return {}
    mapping: dict[str, dict[str, Any]] = {}
    try:
        with MASTER_KEL_PATH.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                code = str(row.get("code") or "").strip()
                if not code:
                    continue
                mapping[code] = {
                    "centroid_lat": _safe_float(row.get("centroid_lat"), -6.2),
                    "centroid_lng": _safe_float(row.get("centroid_lng"), 106.85),
                    "elevation_m": _safe_float(row.get("elevation_m"), 0.0),
                    "area_km2": _safe_float(row.get("area_km2"), 1.0),
                    "perimeter_km": _safe_float(row.get("perimeter_km"), 4.0),
                    "region_code": _safe_int(row.get("region_code"), _parse_region_code(code)),
                    "is_island": _safe_int(row.get("is_island"), 1 if code.startswith("31.01") else 0),
                }
    except Exception as exc:
        print("[jakflood] Gagal memuat master_kelurahan_dki.csv:", repr(exc))
    return mapping


def _load_geojson() -> dict[str, Any]:
    if not GEOJSON_PATH.exists():
        raise FileNotFoundError(f"GeoJSON tidak ditemukan: {GEOJSON_PATH}")
    with GEOJSON_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_realtime_records_from_disk() -> list[dict[str, Any]]:
    if not REALTIME_JSON_PATH.exists():
        return []
    with REALTIME_JSON_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def _save_realtime_records_to_disk(records: list[dict[str, Any]]) -> None:
    try:
        REALTIME_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        with REALTIME_JSON_PATH.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


def _load_model_bundle() -> dict[str, Any]:
    global MODEL_PATH
    model_path = MODEL_PATH if MODEL_PATH.exists() else _resolve_asset_path("models/flood_model.joblib")
    if not model_path.exists():
        searched = ", ".join(str(r / "models" / "flood_model.joblib") for r in _candidate_roots())
        raise FileNotFoundError(f"Model tidak ditemukan (dicari di: {searched})")
    MODEL_PATH = model_path
    bundle = joblib.load(model_path, mmap_mode=None)
    model = bundle.get("model")
    if model is not None:
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
        if hasattr(model, "verbose"):
            model.verbose = 0
        if hasattr(model, "_sample_weight"):
            del model._sample_weight
    return bundle


def _get_geojson() -> dict[str, Any]:
    global _GEOJSON_CACHE
    with _ASSET_LOCK:
        if _GEOJSON_CACHE is None:
            _GEOJSON_CACHE = _load_geojson()
        return _GEOJSON_CACHE


def _get_model_bundle() -> dict[str, Any]:
    global _MODEL_BUNDLE
    with _ASSET_LOCK:
        if _MODEL_BUNDLE is None:
            _MODEL_BUNDLE = _load_model_bundle()
        return _MODEL_BUNDLE


def _get_base_kelurahan_rows() -> list[dict[str, Any]]:
    global _BASE_ROWS_CACHE
    with _ASSET_LOCK:
        if _BASE_ROWS_CACHE is not None:
            return _BASE_ROWS_CACHE

    master_map = _load_master_kelurahan_map()
    rows: list[dict[str, Any]] = []
    try:
        features = _get_geojson().get("features", [])
        for feat in features:
            props = feat.get("properties") or {}
            code = str(props.get("code") or "").strip()
            if not code:
                continue
            lat, lng = _extract_lat_lng(props, feat.get("geometry"))
            static_info = master_map.get(code, {})
            rows.append(
                {
                    "code": code,
                    "name": str(props.get("name") or "Tidak diketahui"),
                    "region": _resolve_region(code),
                    "centroid_lat": static_info.get("centroid_lat", lat),
                    "centroid_lng": static_info.get("centroid_lng", lng),
                    "elevation_m": static_info.get("elevation_m", 0.0),
                    "area_km2": static_info.get("area_km2", 1.0),
                    "perimeter_km": static_info.get("perimeter_km", 4.0),
                    "region_code": static_info.get("region_code", _parse_region_code(code)),
                    "is_island": static_info.get("is_island", 1 if code.startswith("31.01") else 0),
                }
            )
    except Exception as exc:
        print("[jakflood] Gagal memuat GeoJSON untuk base kelurahan:", repr(exc))

    if not rows:
        for item in _load_realtime_records_from_disk():
            code = str(item.get("code") or "").strip()
            if not code:
                continue
            static_info = master_map.get(code, {})
            rows.append(
                {
                    "code": code,
                    "name": str(item.get("name") or "Tidak diketahui"),
                    "region": _resolve_region(code),
                    "centroid_lat": static_info.get("centroid_lat", _safe_float(item.get("centroid_lat"), -6.2)),
                    "centroid_lng": static_info.get("centroid_lng", _safe_float(item.get("centroid_lng"), 106.85)),
                    "elevation_m": static_info.get("elevation_m", _safe_float(item.get("elevation_m"), 0.0)),
                    "area_km2": static_info.get("area_km2", 1.0),
                    "perimeter_km": static_info.get("perimeter_km", 4.0),
                    "region_code": static_info.get("region_code", _parse_region_code(code)),
                    "is_island": static_info.get("is_island", 1 if code.startswith("31.01") else 0),
                }
            )

    with _ASSET_LOCK:
        if _BASE_ROWS_CACHE is None and rows:
            _BASE_ROWS_CACHE = rows
        return _BASE_ROWS_CACHE or rows


def _fallback_predict_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fallback deterministik berbasis aturan curah hujan bila model joblib gagal dijalankan."""
    p1 = pd.to_numeric(df["precipitation"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    r3 = pd.to_numeric(df["rain_sum_3h"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    r24 = pd.to_numeric(df["rain_sum_24h"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    lats = pd.to_numeric(df["centroid_lat"], errors="coerce").fillna(-6.2).to_numpy(dtype=float)

    high_mask = (r24 >= 100.0) | (r3 >= 50.0) | (p1 >= 20.0)
    warn_mask = (r24 >= 50.0) | (r3 >= 20.0) | (p1 >= 5.0)
    preds = np.select([high_mask, warn_mask], [2, 1], default=0).astype(int)

    intensity = np.maximum.reduce([p1 / 25.0, r3 / 60.0, r24 / 120.0])
    spatial_offset = np.clip((-lats - 6.15) * 0.08, -0.03, 0.04)
    scores = np.where(
        preds == 2,
        np.clip(0.72 + 0.25 * np.clip((intensity - 0.8), 0.0, 1.0) + spatial_offset, 0.68, 0.99),
        np.where(
            preds == 1,
            np.clip(0.45 + 0.22 * np.clip(intensity, 0.0, 1.0) + spatial_offset, 0.35, 0.67),
            np.clip(0.32 * np.clip(intensity, 0.0, 1.0) + np.maximum(0.0, spatial_offset * 0.5), 0.0, 0.34),
        ),
    )
    return preds, np.round(scores, 4)


def _predict_model_probs(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Jalankan predict_proba single-thread, dengan fallback loop tree langsung jika joblib/MP bermasalah."""
    try:
        return np.asarray(model.predict_proba(X), dtype=np.float64)
    except Exception as exc:
        if hasattr(model, "estimators_") and hasattr(model, "_validate_X_predict"):
            print("[jakflood] Direct tree fallback karena predict_proba gagal:", repr(exc))
            X_val = model._validate_X_predict(X)
            n_classes = int(getattr(model, "n_classes_", len(model.classes_)))
            probs = np.zeros((X_val.shape[0], n_classes), dtype=np.float64)
            for estimator in model.estimators_:
                probs += estimator.predict_proba(X_val, check_input=False)
            probs /= len(model.estimators_)
            return probs
        raise


def _predict_arrays_with_fallback(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, bool]:
    """Jalankan inferensi RandomForest hemat memori (n_jobs=1), dengan fallback aman jika gagal."""
    global _LAST_MODEL_ERROR
    try:
        model_bundle = _get_model_bundle()
        model = model_bundle["model"]
        features = model_bundle["features"]

        for col in features:
            if col not in df.columns:
                df[col] = 0.0
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        X = df[features]
        probs = _predict_model_probs(model, X)

        classes = np.asarray(model.classes_)
        preds = classes[np.argmax(probs, axis=1)].astype(int)
        class_list = classes.tolist()
        idx_1 = class_list.index(1) if 1 in class_list else None
        idx_2 = class_list.index(2) if 2 in class_list else None

        p1 = probs[:, idx_1] if idx_1 is not None else np.zeros(len(df))
        p2 = probs[:, idx_2] if idx_2 is not None else np.zeros(len(df))
        scores = np.round(np.clip(0.5 * p1 + 1.0 * p2, 0.0, 1.0), 4)
        _LAST_MODEL_ERROR = None
        return preds, scores, False
    except Exception as exc:
        _LAST_MODEL_ERROR = f"{type(exc).__name__}: {exc}"
        print("[jakflood] Fallback prediksi digunakan:", repr(exc))
        traceback.print_exc()
        preds, scores = _fallback_predict_arrays(df)
        return preds, scores, True


def _extract_lat_lng(props: dict[str, Any], geometry: dict[str, Any] | None) -> tuple[float, float]:
    raw_lat = props.get("centroid_lat")
    raw_lng = props.get("centroid_lng")

    try:
        if raw_lat is not None and raw_lng is not None:
            return float(raw_lat), float(raw_lng)
    except (TypeError, ValueError):
        pass

    coords: list[tuple[float, float]] = []
    geom = geometry or {}
    gtype = geom.get("type")
    gcoords = geom.get("coordinates")

    def _collect(node: Any) -> None:
        if isinstance(node, (list, tuple)) and len(node) >= 2:
            if isinstance(node[0], (int, float)) and isinstance(node[1], (int, float)):
                coords.append((float(node[1]), float(node[0])))
                return
            for item in node:
                _collect(item)

    if gtype in ("Polygon", "MultiPolygon") and gcoords:
        _collect(gcoords)

    if coords:
        avg_lat = sum(c[0] for c in coords) / len(coords)
        avg_lng = sum(c[1] for c in coords) / len(coords)
        return avg_lat, avg_lng

    return -6.2, 106.85


def _get_kecamatan_points() -> list[dict[str, Any]]:
    """Kelompokkan 267 kelurahan menjadi ~44 titik kecamatan berdasarkan 3 segmen pertama kode."""
    global _KECAMATAN_CACHE
    with _ASSET_LOCK:
        if _KECAMATAN_CACHE is not None:
            return _KECAMATAN_CACHE

    base_rows = _get_base_kelurahan_rows()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in base_rows:
        code = str(row["code"]).strip()
        parts = code.split(".")
        kec_code = ".".join(parts[:3]) if len(parts) >= 3 else code
        grouped.setdefault(kec_code, []).append(
            {
                "code": code,
                "lat": float(row["centroid_lat"]),
                "lng": float(row["centroid_lng"]),
            }
        )

    points = []
    for kec_code, items in sorted(grouped.items()):
        sorted_items = sorted(items, key=lambda item: item["code"])
        points.append(
            {
                "kec_code": kec_code,
                "rep_code": sorted_items[0]["code"],
                "lat": sum(item["lat"] for item in sorted_items) / len(sorted_items),
                "lng": sum(item["lng"] for item in sorted_items) / len(sorted_items),
            }
        )

    with _ASSET_LOCK:
        if _KECAMATAN_CACHE is None and points:
            _KECAMATAN_CACHE = points
        return _KECAMATAN_CACHE or points


def _extract_rainfall_metrics(point_payload: dict[str, Any]) -> dict[str, float]:
    current = point_payload.get("current") or {}
    precip_now = float(current.get("precipitation") or 0.0)
    rain_now = float(current.get("rain") or precip_now)

    hourly = point_payload.get("hourly") or {}
    hourly_precip_raw = hourly.get("precipitation") or []
    vals = [float(v) for v in hourly_precip_raw if v is not None]

    if vals:
        rain_3h = sum(vals[-3:])
        rain_6h = sum(vals[-6:])
        rain_24h = sum(vals[-24:])
    else:
        rain_3h = precip_now * 3.0
        rain_6h = precip_now * 6.0
        rain_24h = precip_now * 24.0

    return {
        "precipitation": round(max(0.0, precip_now), 2),
        "rain": round(max(0.0, rain_now), 2),
        "rain_sum_3h": round(max(0.0, rain_3h), 2),
        "rain_sum_6h": round(max(0.0, rain_6h), 2),
        "rain_sum_24h": round(max(0.0, rain_24h), 2),
    }


def _fetch_batch_rainfall(batch_points: list[dict[str, Any]]) -> list[tuple[float, float, dict[str, float]]]:
    """Ambil data hujan Open-Meteo untuk satu batch koordinat kecamatan dalam 1 request."""
    params = urlencode(
        {
            "latitude": ",".join(f"{pt['lat']:.4f}" for pt in batch_points),
            "longitude": ",".join(f"{pt['lng']:.4f}" for pt in batch_points),
            "current": "precipitation,rain",
            "hourly": "precipitation,rain",
            "past_hours": 24,
            "forecast_hours": 1,
            "timezone": "Asia/Jakarta",
        }
    )
    url = f"{OPEN_METEO_URL}?{params}"
    req = Request(url, headers={"User-Agent": "jakflood-app/1.3"})

    with urlopen(req, timeout=6) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    items = payload if isinstance(payload, list) else [payload]
    results: list[tuple[float, float, dict[str, float]]] = []
    for idx, pt in enumerate(batch_points):
        if idx >= len(items) or not isinstance(items[idx], dict):
            continue
        results.append((float(pt["lat"]), float(pt["lng"]), _extract_rainfall_metrics(items[idx])))
    return results


def fetch_latest_rainfall_dki(force_refresh: bool = False) -> dict[str, dict[str, float]]:
    """Ambil data hujan real-time per kecamatan (~44 titik) secara batch dengan cache & fallback."""
    global _RAINFALL_MAP_CACHE, _RAINFALL_CACHE_TS

    now_ts = time.time()
    with _RAINFALL_CACHE_LOCK:
        if (
            not force_refresh
            and _RAINFALL_MAP_CACHE is not None
            and (now_ts - _RAINFALL_CACHE_TS) < CACHE_TTL_SECONDS
        ):
            return {k: dict(v) for k, v in _RAINFALL_MAP_CACHE.items()}

    kec_points = _get_kecamatan_points()
    base_rows = _get_base_kelurahan_rows()
    if not kec_points or not base_rows:
        raise RuntimeError("Data kecamatan/kelurahan tidak tersedia")

    succeeded_points: list[tuple[float, float, dict[str, float]]] = []
    batch_size = 22
    for start in range(0, len(kec_points), batch_size):
        batch = kec_points[start : start + batch_size]
        try:
            succeeded_points.extend(_fetch_batch_rainfall(batch))
        except Exception as exc:
            print(f"[jakflood] Batch Open-Meteo {start}..{start + len(batch)} gagal:", repr(exc))

    if not succeeded_points:
        with _RAINFALL_CACHE_LOCK:
            if _RAINFALL_MAP_CACHE is not None:
                print("[jakflood] Semua batch gagal, menggunakan cache hujan terakhir.")
                return {k: dict(v) for k, v in _RAINFALL_MAP_CACHE.items()}
        raise RuntimeError("Seluruh batch curah hujan Open-Meteo gagal diambil")

    # Petakan setiap kelurahan ke titik kecamatan terdekat yang berhasil diambil
    kel_lats = np.array([float(r["centroid_lat"]) for r in base_rows], dtype=float)[:, None]
    kel_lngs = np.array([float(r["centroid_lng"]) for r in base_rows], dtype=float)[:, None]
    kec_lats = np.array([pt[0] for pt in succeeded_points], dtype=float)[None, :]
    kec_lngs = np.array([pt[1] for pt in succeeded_points], dtype=float)[None, :]

    nearest_idx = np.argmin((kel_lats - kec_lats) ** 2 + (kel_lngs - kec_lngs) ** 2, axis=1)

    rainfall_by_code: dict[str, dict[str, float]] = {}
    for i, row in enumerate(base_rows):
        matched_metrics = succeeded_points[int(nearest_idx[i])][2]
        rainfall_by_code[row["code"]] = dict(matched_metrics)

    with _RAINFALL_CACHE_LOCK:
        _RAINFALL_MAP_CACHE = {k: dict(v) for k, v in rainfall_by_code.items()}
        _RAINFALL_CACHE_TS = time.time()

    return rainfall_by_code


def _safe_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
        return round(parsed, 2) if np.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _safe_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _parse_bmkg_slot_utc(slot: dict[str, Any]) -> datetime | None:
    raw_iso = str(slot.get("datetime") or "").strip()
    if raw_iso:
        try:
            dt = datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    raw_utc = str(slot.get("utc_datetime") or "").strip()
    if raw_utc:
        try:
            return datetime.strptime(raw_utc, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    raw_local = str(slot.get("local_datetime") or "").strip()
    if raw_local:
        try:
            return (
                datetime.strptime(raw_local, "%Y-%m-%d %H:%M:%S")
                .replace(tzinfo=WIB_TZ)
                .astimezone(timezone.utc)
            )
        except ValueError:
            pass

    return None


def _pick_bmkg_slot(cuaca_days: Any, now_utc: datetime) -> dict[str, Any] | None:
    if not isinstance(cuaca_days, list):
        return None

    candidates: list[tuple[float, dict[str, Any]]] = []
    fallback_slot: dict[str, Any] | None = None

    for day_slots in cuaca_days:
        if not isinstance(day_slots, list):
            continue
        for slot in day_slots:
            if not isinstance(slot, dict):
                continue
            if fallback_slot is None:
                fallback_slot = slot
            slot_dt = _parse_bmkg_slot_utc(slot)
            if slot_dt is None:
                continue
            diff_sec = abs((slot_dt - now_utc).total_seconds())
            candidates.append((diff_sec, slot))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]
    return fallback_slot


def _extract_bmkg_metrics(payload: dict[str, Any], rep_code: str, now_utc: datetime) -> dict[str, Any] | None:
    data_list = payload.get("data")
    if not isinstance(data_list, list) or not data_list:
        return None

    first_entry = data_list[0] if isinstance(data_list[0], dict) else {}
    slot = _pick_bmkg_slot(first_entry.get("cuaca"), now_utc)
    if not slot:
        return None

    desc = str(slot.get("weather_desc") or "").strip() or None
    weather_code = _safe_optional_int(slot.get("weather"))
    temp_c = _safe_optional_float(slot.get("t"))
    humidity = _safe_optional_float(slot.get("hu"))
    precip = _safe_optional_float(slot.get("tp"))
    local_dt = str(slot.get("local_datetime") or "").strip() or None
    analysis_date = str(slot.get("analysis_date") or "").strip() or None

    if desc is None and temp_c is None and humidity is None and precip is None:
        return None

    return {
        "bmkg_weather_desc": desc,
        "bmkg_weather_code": weather_code,
        "bmkg_temp_c": temp_c,
        "bmkg_humidity": humidity,
        "bmkg_precip": precip,
        "bmkg_forecast_time": local_dt,
        "bmkg_analysis_date": analysis_date,
        "bmkg_source_code": rep_code,
    }


def _fetch_single_bmkg(pt: dict[str, Any], now_utc: datetime) -> tuple[float, float, dict[str, Any]]:
    rep_code = str(pt["rep_code"])
    url = BMKG_WEATHER_URL.format(code=rep_code)
    req = Request(
        url,
        headers={
            "User-Agent": "jakflood-app/1.3",
            "Accept": "application/json",
        },
    )
    with urlopen(req, timeout=BMKG_REQUEST_TIMEOUT_SECONDS) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    metrics = _extract_bmkg_metrics(payload, rep_code=rep_code, now_utc=now_utc)
    if not metrics:
        raise ValueError(f"Payload BMKG kosong/tidak valid untuk {rep_code}")
    return float(pt["lat"]), float(pt["lng"]), metrics


def fetch_latest_bmkg_dki(force_refresh: bool = False) -> tuple[dict[str, dict[str, Any]], int]:
    """Ambil pembanding cuaca resmi BMKG per kecamatan (~44 titik) dengan cache 45 menit & fallback aman."""
    global _BMKG_MAP_CACHE, _BMKG_CACHE_TS, _BMKG_LAST_ATTEMPT_TS, _BMKG_STATIONS_COUNT

    now_ts = time.time()
    with _BMKG_CACHE_LOCK:
        if _BMKG_MAP_CACHE is not None:
            cache_fresh = (now_ts - _BMKG_CACHE_TS) < BMKG_CACHE_TTL_SECONDS
            cooldown_active = (now_ts - _BMKG_LAST_ATTEMPT_TS) < BMKG_MIN_COOLDOWN_SECONDS
            if (not force_refresh and cache_fresh) or cooldown_active:
                return {k: dict(v) for k, v in _BMKG_MAP_CACHE.items()}, _BMKG_STATIONS_COUNT
        elif (now_ts - _BMKG_LAST_ATTEMPT_TS) < BMKG_MIN_COOLDOWN_SECONDS:
            return {}, 0

        # Catat waktu percobaan sebelum fetch agar request beruntun tetap di bawah limit 60 req/menit
        _BMKG_LAST_ATTEMPT_TS = now_ts

    kec_points = _get_kecamatan_points()
    base_rows = _get_base_kelurahan_rows()
    if not kec_points or not base_rows:
        return {}, 0

    now_utc = datetime.now(timezone.utc)
    succeeded_points: list[tuple[float, float, dict[str, Any]]] = []
    failed_count = 0
    first_error: str | None = None

    with ThreadPoolExecutor(max_workers=BMKG_MAX_WORKERS) as executor:
        futures = [executor.submit(_fetch_single_bmkg, pt, now_utc) for pt in kec_points]
        for fut in as_completed(futures):
            try:
                succeeded_points.append(fut.result())
            except Exception as exc:
                failed_count += 1
                if first_error is None:
                    first_error = repr(exc)

    if failed_count > 0:
        print(
            f"[jakflood] Fetch BMKG Open Data: {len(succeeded_points)}/{len(kec_points)} kecamatan berhasil, "
            f"{failed_count} gagal ({first_error})."
        )

    if not succeeded_points:
        with _BMKG_CACHE_LOCK:
            if _BMKG_MAP_CACHE is not None:
                return {k: dict(v) for k, v in _BMKG_MAP_CACHE.items()}, _BMKG_STATIONS_COUNT
        return {}, 0

    kel_lats = np.array([float(r["centroid_lat"]) for r in base_rows], dtype=float)[:, None]
    kel_lngs = np.array([float(r["centroid_lng"]) for r in base_rows], dtype=float)[:, None]
    kec_lats = np.array([pt[0] for pt in succeeded_points], dtype=float)[None, :]
    kec_lngs = np.array([pt[1] for pt in succeeded_points], dtype=float)[None, :]

    nearest_idx = np.argmin((kel_lats - kec_lats) ** 2 + (kel_lngs - kec_lngs) ** 2, axis=1)

    bmkg_by_code: dict[str, dict[str, Any]] = {}
    for i, row in enumerate(base_rows):
        bmkg_by_code[row["code"]] = dict(succeeded_points[int(nearest_idx[i])][2])

    stations_count = len(succeeded_points)
    with _BMKG_CACHE_LOCK:
        _BMKG_MAP_CACHE = {k: dict(v) for k, v in bmkg_by_code.items()}
        _BMKG_CACHE_TS = time.time()
        _BMKG_STATIONS_COUNT = stations_count

    return bmkg_by_code, stations_count


def _bmkg_conservative_floor(bmkg_info: dict[str, Any] | None) -> float | None:
    """Hitung batas bawah curah hujan konservatif (mm/jam) dari laporan resmi BMKG."""
    if not bmkg_info:
        return None

    floors: list[float] = []
    bmkg_precip = _safe_optional_float(bmkg_info.get("bmkg_precip"))
    if bmkg_precip is not None and bmkg_precip > 0.0:
        floors.append(bmkg_precip)

    desc = str(bmkg_info.get("bmkg_weather_desc") or "").strip().lower()
    wcode = _safe_optional_int(bmkg_info.get("bmkg_weather_code"))

    if "sangat lebat" in desc or "ekstrem" in desc:
        floors.append(18.0)
    elif "hujan lebat" in desc or "hujan petir" in desc:
        floors.append(12.0)
    elif "petir" in desc or wcode in (95, 97):
        floors.append(10.0)
    elif "hujan sedang" in desc or wcode == 63:
        floors.append(6.0)

    return max(floors) if floors else None


def _blend_open_meteo_with_bmkg(
    rain_info: dict[str, float],
    bmkg_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """Gabungkan curah hujan Open-Meteo dengan sinyal hujan/petir BMKG secara konservatif."""
    om_precip = round(max(0.0, float(rain_info.get("precipitation", 0.0))), 2)
    om_rain = round(max(0.0, float(rain_info.get("rain", om_precip))), 2)
    om_3h = round(max(0.0, float(rain_info.get("rain_sum_3h", om_precip))), 2)
    om_6h = round(max(0.0, float(rain_info.get("rain_sum_6h", om_3h))), 2)
    om_24h = round(max(0.0, float(rain_info.get("rain_sum_24h", om_6h))), 2)

    bmkg_floor = _bmkg_conservative_floor(bmkg_info)
    if bmkg_floor is not None and bmkg_floor > om_precip:
        blended_precip = round(max(om_precip, bmkg_floor), 2)
        blended_rain = round(max(om_rain, blended_precip), 2)
        delta_1h = max(0.0, blended_precip - om_precip)

        if blended_precip >= 18.0:
            mult_3h, mult_6h, mult_24h = 1.8, 2.3, 3.2
        else:
            mult_3h, mult_6h, mult_24h = 1.5, 1.8, 2.2

        blended_3h = round(max(blended_precip, om_3h + delta_1h * mult_3h), 2)
        blended_6h = round(max(blended_3h, om_6h + delta_1h * mult_6h), 2)
        blended_24h = round(max(blended_6h, om_24h + delta_1h * mult_24h), 2)
        return {
            "precipitation": blended_precip,
            "rain": blended_rain,
            "rain_sum_3h": blended_3h,
            "rain_sum_6h": blended_6h,
            "rain_sum_24h": blended_24h,
            "open_meteo_precip": om_precip,
            "rain_source": "open-meteo+bmkg",
        }

    return {
        "precipitation": om_precip,
        "rain": om_rain,
        "rain_sum_3h": om_3h,
        "rain_sum_6h": om_6h,
        "rain_sum_24h": om_24h,
        "open_meteo_precip": om_precip,
        "rain_source": "open-meteo",
    }


def _predict_records_from_rainfall(
    rainfall_by_code: dict[str, dict[str, float]],
    forecast_time_str: str,
    bmkg_by_code: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    base_rows = _get_base_kelurahan_rows()
    if not base_rows:
        return []

    bmkg_lookup = bmkg_by_code or {}
    rows: list[dict[str, Any]] = []
    for base in base_rows:
        code = base["code"]
        rain_info = rainfall_by_code.get(code, {})
        blended = _blend_open_meteo_with_bmkg(rain_info, bmkg_lookup.get(code))

        rows.append(
            {
                **base,
                "forecast_time": forecast_time_str,
                **blended,
            }
        )

    df = pd.DataFrame(rows)
    preds, risk_scores, _ = _predict_arrays_with_fallback(df)

    records: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        risk_level = int(preds[i])
        records.append(
            {
                **row,
                "risk_level": risk_level,
                "risk_label": RISK_LABEL_MAP.get(risk_level, "Aman"),
                "risk_score": float(risk_scores[i]),
            }
        )
    return records


def _get_or_refresh_realtime_records(force_refresh: bool = False) -> tuple[list[dict[str, Any]], bool]:
    """Mengembalikan (records, refreshed_from_live_source)."""
    global _REALTIME_RECORDS_CACHE, _LAST_UPDATED_TS, _LAST_UPDATED_LABEL

    with _CACHE_LOCK:
        now_ts = time.time()
        cache_valid = (
            not force_refresh
            and _REALTIME_RECORDS_CACHE is not None
            and (now_ts - _LAST_UPDATED_TS) < CACHE_TTL_SECONDS
        )
        if cache_valid:
            return _REALTIME_RECORDS_CACHE, False

        refreshed_live = False
        records: list[dict[str, Any]] = []

        try:
            rainfall_map = fetch_latest_rainfall_dki(force_refresh=force_refresh)
            bmkg_map: dict[str, dict[str, Any]] = {}
            try:
                bmkg_map, _ = fetch_latest_bmkg_dki(force_refresh=force_refresh)
            except Exception as bmkg_exc:
                print("[jakflood] BMKG saat blending gagal, lanjut murni Open-Meteo:", repr(bmkg_exc))
                bmkg_map = {}

            now_str = _now_wib_str()
            records = _predict_records_from_rainfall(
                rainfall_map,
                now_str,
                bmkg_by_code=bmkg_map,
            )
            if records:
                refreshed_live = True
                _save_realtime_records_to_disk(records)
        except Exception as exc:
            print("[jakflood] Gagal live fetch Open-Meteo / prediksi:", repr(exc))
            records = []

        if not records:
            if _REALTIME_RECORDS_CACHE is not None:
                return _REALTIME_RECORDS_CACHE, False
            records = _load_realtime_records_from_disk()
            if records:
                fallback_time = _now_wib_str()
                records = [{**r, "forecast_time": fallback_time} for r in records]

        if _REALTIME_RECORDS_CACHE is None and not records:
            raise FileNotFoundError(
                f"Prediksi real-time tidak ditemukan: {REALTIME_JSON_PATH}"
            )

        if records:
            _REALTIME_RECORDS_CACHE = records
            _LAST_UPDATED_TS = now_ts
            first_ft = str(records[0].get("forecast_time") or "")
            _LAST_UPDATED_LABEL = first_ft or _now_wib_str()

        return _REALTIME_RECORDS_CACHE or [], refreshed_live


app = FastAPI(
    title="jakflood API",
    description="API Prediksi Risiko Banjir Tingkat Kelurahan DKI Jakarta",
    version="1.2.0",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SimulationRequest(BaseModel):
    precipitation: float = Field(..., ge=0.0, le=200.0, description="Curah hujan 1 jam (mm)")
    rain_sum_3h: float = Field(..., ge=0.0, le=500.0, description="Akumulasi hujan 3 jam (mm)")
    rain_sum_24h: float = Field(..., ge=0.0, le=1000.0, description="Akumulasi hujan 24 jam (mm)")


def _compute_summary(records: list[dict[str, Any]]) -> dict[str, int]:
    aman = sum(1 for r in records if int(r.get("risk_level", 0)) == 0)
    waspada = sum(1 for r in records if int(r.get("risk_level", 0)) == 1)
    tinggi = sum(1 for r in records if int(r.get("risk_level", 0)) == 2)
    return {
        "total": len(records),
        "aman": aman,
        "waspada": waspada,
        "tinggi": tinggi,
    }


def _build_map_payload(
    realtime_records: list[dict[str, Any]],
    live_refreshed: bool,
    force_bmkg_refresh: bool = False,
) -> dict[str, Any]:
    pred_by_code = {str(item["code"]): item for item in realtime_records}
    base_by_code = {str(row["code"]): row for row in _get_base_kelurahan_rows()}
    try:
        bmkg_by_code, bmkg_stations_count = fetch_latest_bmkg_dki(force_refresh=force_bmkg_refresh)
    except Exception as exc:
        print("[jakflood] Pembanding BMKG gagal, lanjut dengan Open-Meteo:", repr(exc))
        bmkg_by_code, bmkg_stations_count = {}, 0

    merged_features: list[dict[str, Any]] = []
    forecast_time = ""

    for feat in _get_geojson().get("features", []):
        props = dict(feat.get("properties", {}))
        code = str(props.get("code", ""))
        pred = pred_by_code.get(code, {})
        base = base_by_code.get(code, {})
        bmkg = bmkg_by_code.get(code, {})

        if not forecast_time and pred.get("forecast_time"):
            forecast_time = str(pred["forecast_time"])

        risk_level = int(pred.get("risk_level", 0))
        merged_props = {
            "code": code,
            "name": props.get("name") or pred.get("name", "Tidak diketahui"),
            "region": _resolve_region(code),
            "centroid_lat": float(
                pred.get("centroid_lat", base.get("centroid_lat", props.get("centroid_lat", -6.2)))
            ),
            "centroid_lng": float(
                pred.get("centroid_lng", base.get("centroid_lng", props.get("centroid_lng", 106.85)))
            ),
            "elevation_m": round(_safe_float(pred.get("elevation_m", base.get("elevation_m")), 0.0), 2),
            "area_km2": round(_safe_float(pred.get("area_km2", base.get("area_km2")), 1.0), 4),
            "perimeter_km": round(_safe_float(pred.get("perimeter_km", base.get("perimeter_km")), 4.0), 4),
            "region_code": _safe_int(pred.get("region_code", base.get("region_code")), _parse_region_code(code)),
            "is_island": _safe_int(pred.get("is_island", base.get("is_island")), 1 if code.startswith("31.01") else 0),
            "forecast_time": str(pred.get("forecast_time", "")),
            "precipitation": round(float(pred.get("precipitation", 0.0)), 2),
            "open_meteo_precip": round(
                float(pred.get("open_meteo_precip", pred.get("precipitation", 0.0))),
                2,
            ),
            "rain_source": str(pred.get("rain_source") or "open-meteo"),
            "rain_sum_3h": round(float(pred.get("rain_sum_3h", 0.0)), 2),
            "rain_sum_6h": round(float(pred.get("rain_sum_6h", 0.0)), 2),
            "rain_sum_24h": round(float(pred.get("rain_sum_24h", 0.0)), 2),
            "risk_level": risk_level,
            "risk_label": str(pred.get("risk_label", RISK_LABEL_MAP.get(risk_level, "Aman"))),
            "risk_score": round(float(pred.get("risk_score", 0.0)), 4),
            "bmkg_weather_desc": bmkg.get("bmkg_weather_desc"),
            "bmkg_weather_code": bmkg.get("bmkg_weather_code"),
            "bmkg_temp_c": bmkg.get("bmkg_temp_c"),
            "bmkg_humidity": bmkg.get("bmkg_humidity"),
            "bmkg_precip": bmkg.get("bmkg_precip"),
            "bmkg_forecast_time": bmkg.get("bmkg_forecast_time"),
            "bmkg_analysis_date": bmkg.get("bmkg_analysis_date"),
            "bmkg_source_code": bmkg.get("bmkg_source_code"),
        }

        merged_features.append(
            {
                "type": "Feature",
                "properties": merged_props,
                "geometry": feat.get("geometry"),
            }
        )

    summary = _compute_summary([f["properties"] for f in merged_features])
    blended_count = sum(
        1 for f in merged_features if f["properties"].get("rain_source") == "open-meteo+bmkg"
    )

    return {
        "type": "FeatureCollection",
        "metadata": {
            "mode": "realtime",
            "forecast_time": forecast_time or _LAST_UPDATED_LABEL,
            "live_refreshed": live_refreshed,
            "cache_ttl_seconds": CACHE_TTL_SECONDS,
            "bmkg_available": bool(bmkg_by_code),
            "bmkg_cache_ttl_seconds": BMKG_CACHE_TTL_SECONDS,
            "bmkg_stations_count": bmkg_stations_count,
            "blended_kelurahan_count": blended_count,
            "summary": summary,
            "model_version": "RandomForest Baseline v1.1",
            "used_fallback": bool(_LAST_MODEL_ERROR),
            "fallback_reason": _LAST_MODEL_ERROR,
        },
        "features": merged_features,
    }


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html tidak ditemukan")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "python_version": sys.version.split()[0],
        "versions": {
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "pandas": pd.__version__,
        },
        "base_dir": str(BASE_DIR),
        "model_path": str(MODEL_PATH),
        "model_exists": MODEL_PATH.exists(),
        "model_loaded": _MODEL_BUNDLE is not None,
        "bmkg_cached": _BMKG_MAP_CACHE is not None,
        "bmkg_stations_count": _BMKG_STATIONS_COUNT,
        "fallback_reason": _LAST_MODEL_ERROR,
    }


@app.get("/api/map-data")
def get_map_data() -> dict[str, Any]:
    records, live_refreshed = _get_or_refresh_realtime_records(force_refresh=False)
    return _build_map_payload(records, live_refreshed=live_refreshed, force_bmkg_refresh=False)


@app.post("/api/refresh-realtime")
def refresh_realtime_data() -> dict[str, Any]:
    records, live_refreshed = _get_or_refresh_realtime_records(force_refresh=True)
    return _build_map_payload(records, live_refreshed=live_refreshed, force_bmkg_refresh=False)


@app.post("/api/simulate")
def simulate_flood_risk(payload: SimulationRequest) -> dict[str, Any]:
    base_rows = _get_base_kelurahan_rows()
    if not base_rows:
        raise HTTPException(status_code=500, detail="Data kelurahan kosong")

    precip = round(float(payload.precipitation), 2)
    rain_3h = round(float(payload.rain_sum_3h), 2)
    rain_24h = round(float(payload.rain_sum_24h), 2)
    rain_6h = round(rain_3h + 0.22 * max(0.0, rain_24h - rain_3h), 2)

    df = pd.DataFrame(
        {
            "centroid_lat": [row["centroid_lat"] for row in base_rows],
            "centroid_lng": [row["centroid_lng"] for row in base_rows],
            "elevation_m": [row["elevation_m"] for row in base_rows],
            "area_km2": [row["area_km2"] for row in base_rows],
            "perimeter_km": [row["perimeter_km"] for row in base_rows],
            "region_code": [row["region_code"] for row in base_rows],
            "is_island": [row["is_island"] for row in base_rows],
            "precipitation": precip,
            "rain": precip,
            "rain_sum_3h": rain_3h,
            "rain_sum_6h": rain_6h,
            "rain_sum_24h": rain_24h,
        }
    )

    preds, risk_scores, used_fallback = _predict_arrays_with_fallback(df)

    now_wib = _now_wib_str()
    predictions: list[dict[str, Any]] = []

    for i, row in enumerate(base_rows):
        risk_level = int(preds[i])
        predictions.append(
            {
                "code": row["code"],
                "name": row["name"],
                "region": row["region"],
                "centroid_lat": row["centroid_lat"],
                "centroid_lng": row["centroid_lng"],
                "elevation_m": round(float(row["elevation_m"]), 2),
                "area_km2": round(float(row["area_km2"]), 4),
                "perimeter_km": round(float(row["perimeter_km"]), 4),
                "region_code": int(row["region_code"]),
                "is_island": int(row["is_island"]),
                "forecast_time": now_wib,
                "precipitation": precip,
                "rain_sum_3h": rain_3h,
                "rain_sum_6h": rain_6h,
                "rain_sum_24h": rain_24h,
                "risk_level": risk_level,
                "risk_label": RISK_LABEL_MAP.get(risk_level, "Aman"),
                "risk_score": float(risk_scores[i]),
            }
        )

    summary = _compute_summary(predictions)

    return {
        "mode": "simulation",
        "forecast_time": now_wib,
        "used_fallback": used_fallback,
        "fallback_reason": _LAST_MODEL_ERROR if used_fallback else None,
        "inputs": {
            "precipitation": precip,
            "rain_sum_3h": rain_3h,
            "rain_sum_6h": rain_6h,
            "rain_sum_24h": rain_24h,
        },
        "summary": summary,
        "predictions": predictions,
    }