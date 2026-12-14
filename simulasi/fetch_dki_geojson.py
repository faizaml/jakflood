import json
import os
import time
import geopandas as gpd
import requests

API_KEY = "aip_live_ro4ivABs6MbZGPpqgwhKOsk0TnSZarRK"
BASE_URL = "https://use.apiindonesia.id/api/v1/wilayah-boundary"
headers = {"x-api-key": API_KEY}

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

checkpoint_path = "data/raw/dki_villages_checkpoint.json"
dki_villages = []
seen_codes = set()
found_dki = False

page = 1
per_page = 100
max_pages = 1000

while page <= max_pages:
  data = None
  for attempt in range(3):
    try:
      res = requests.get(
          BASE_URL,
          headers=headers,
          params={"level": "village", "page": page, "per_page": per_page},
          timeout=20,
      )
      if res.status_code >= 500:
        time.sleep(1.5 * (attempt + 1))
        continue
      res.raise_for_status()
      data = res.json().get("data", [])
      break
    except requests.RequestException as e:
      if attempt == 2:
        print(f"Lewati page={page} setelah 3x gagal: {e}")
      time.sleep(1.5)

  if not data:
    # Jika halaman kosong, bisa jadi akhir data atau halaman bermasalah; coba cek halaman berikutnya sekali
    if found_dki and page > 280:
      break
    page += 1
    continue

  page_codes = [str(item.get("code", "")) for item in data]
  dki_in_page = [item for item in data if str(item.get("code", "")).startswith("31.")]

  if dki_in_page:
    found_dki = True
    for item in dki_in_page:
      c = str(item.get("code", ""))
      if c not in seen_codes:
        seen_codes.add(c)
        dki_villages.append(item)

  # Jika sudah pernah ketemu DKI ("31.") dan di halaman ini semua kode sudah > "31." (misal "32."), stop!
  if found_dki and not dki_in_page and all(c > "31.99.99.9999" for c in page_codes if c):
    print(f"Sudah melewati wilayah 31. di page={page}. Stop paginasi.")
    break

  if page % 25 == 0 or dki_in_page:
    print(
        f"Page {page} | Ditemukan di page ini: {len(dki_in_page)} | Total DKI terkumpul: {len(dki_villages)}"
    )

  if len(data) < per_page:
    break
  page += 1

with open(checkpoint_path, "w", encoding="utf-8") as f:
  json.dump(dki_villages, f, ensure_ascii=False, indent=2)

print(f"Selesai tahap 1. Total kelurahan DKI: {len(dki_villages)}")

# Tahap 2: Ambil GeoJSON poligon tiap kelurahan lewat /wilayah-boundary/:code
all_features = []
for idx, v in enumerate(dki_villages, 1):
  code = v["code"]
  try:
    r = requests.get(f"{BASE_URL}/{code}", headers=headers, timeout=20)
    if r.status_code == 200:
      geo = r.json()
      for feat in geo.get("features", []):
        feat.setdefault("properties", {})
        feat["properties"]["code"] = code
        feat["properties"]["name"] = v.get("name")
        feat["properties"]["centroid_lat"] = v.get("centroid_lat")
        feat["properties"]["centroid_lng"] = v.get("centroid_lng")
        all_features.append(feat)
    else:
      print(f"Gagal ambil geometry {code}: status {r.status_code}")
  except requests.RequestException as e:
    print(f"Error saat ambil geometry {code}: {e}")

  if idx % 50 == 0 or idx == len(dki_villages):
    print(f"Progress GeoJSON: {idx}/{len(dki_villages)}")
  time.sleep(0.05)

raw_geojson_path = "data/raw/jakarta_kelurahan.geojson"
with open(raw_geojson_path, "w", encoding="utf-8") as f:
  json.dump({"type": "FeatureCollection", "features": all_features}, f, ensure_ascii=False)

gdf = gpd.read_file(raw_geojson_path)
print("Jumlah poligon GeoJSON:", len(gdf))
print("Kolom:", gdf.columns.tolist())

# Simpan master CSV (pakai centroid bawaan jika ada, fallback ke centroid geometri)
if "centroid_lat" in gdf.columns and "centroid_lng" in gdf.columns:
  gdf["lat"] = gdf["centroid_lat"]
  gdf["lon"] = gdf["centroid_lng"]
else:
  gdf_proj = gdf.to_crs(epsg=3857)
  centroids = gdf_proj.geometry.centroid.to_crs(epsg=4326)
  gdf["lon"] = centroids.x
  gdf["lat"] = centroids.y

gdf.drop(columns="geometry").to_csv("data/processed/master_kelurahan_dki.csv", index=False)
print("File tersimpan di data/raw/jakarta_kelurahan.geojson dan data/processed/master_kelurahan_dki.csv")