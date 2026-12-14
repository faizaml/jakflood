# DESIGN.md — jakflood

## 1. Brand & Identity
- **Nama Web:** `jakflood` (selalu ditulis huruf kecil semua).
- **Logo:** Monogram huruf **`J`** berwarna putih bersih, diletakkan di kiri atas *header* di samping teks `jakflood`.
- **Karakter Desain:** Clean, modern, dan tidak terasa *AI slop*. Menggunakan gaya *glassmorphism* (*frosted glass*) dengan gradasi biru tua/navy yang halus, *border* semi-transparan tipis, serta tipografi tegas dengan `font-variant-numeric: tabular-nums` pada semua angka metrik dan curah hujan agar angka tidak bergeser saat data berubah.

## 2. Dynamic Theme & Background Rules
- **Mode Hujan / Risiko Aktif (Default Visual di Referensi):**
  - Latar belakang *raindrop blur* bernuansa biru gelap / navy (`#081421` → `#0F2942`).
  - Kartu *frosted glass*: `background: rgba(15, 35, 56, 0.58)` dengan `backdrop-filter: blur(18px)`, `border: 1px solid rgba(255, 255, 255, 0.12)`.
  - Teks utama putih bersih (`#F8FAFC`), teks sekunder abu-abu kebiruan (`#94A3B8`).
- **Mode Cerah / Aman (Saat Kondisi Kering):**
  - Transisi halus ke latar biru langit cerah/terang dengan kartu kaca terang semi-transparan (`rgba(255, 255, 255, 0.72)`) dan teks gelap (`#0F172A`).
- **Aturan Perubahan Background:**
  - Mengikuti data **kelurahan yang sedang dipilih/diklik** user.
  - Jika belum memilih kelurahan spesifik, mengikuti status **simulasi aktif** atau **risiko tertinggi/dominan** di DKI Jakarta.

## 3. Color Palette & Map Semantics
- **UI Accent Colors:**
  - Primary Navy / Slate: `#0F2942`, `#1E4E79`
  - Active / Rainfall Blue: `#38BDF8` / `#0284C7` (untuk slider, tombol simulasi, dan indikator aktif)
- **Map Risk Status Colors (Semantic — Wajib Konsisten):**
  - **Aman (`risk_level = 0`):** `#16A34A` / `#22C55E` (Risiko Rendah)
  - **Waspada (`risk_level = 1`):** `#D97706` / `#F59E0B` (Siaga Sedang)
  - **Tinggi (`risk_level = 2`):** `#DC2626` / `#EF4444` (Siaga Banjir / Genangan)
- Warna dasar peta dijaga tetap netral gelap/terang agar poligon status 267 kelurahan langsung terbaca jelas.

## 4. Layout & Navigation (3 Tabs)
### Top Navigation Bar
- Kiri: Logo `J` putih + `jakflood` + badge mode (`real-time` hijau atau `simulasi` biru/kuning) + timestamp data (`forecast_time`).
- Tengah-Kanan: Tab navigasi **`Peta Risiko`**, **`Simulasi Cuaca`**, **`Tentang`**.
- Kanan: Tombol **`Atur Ulang ke Real-Time`** dan label profil user.

### Page 1 & 2: `Peta Risiko` & `Simulasi Cuaca`
- **Baris Atas (4 KPI Summary Cards):** `Total Kelurahan (267)`, `Aman`, `Waspada`, `Tinggi`.
- **Grid Utama 3 Kolom:**
  1. **Panel Kiri (`Kelurahan Terpilih`):** Nama kelurahan, kode wilayah, badge status (`Aman`/`Waspada`/`Tinggi`), bar **Skor Risiko (`0.00` – `1.00`)**, 4 kotak metrik (`Curah Hujan 1 Jam`, `Akumulasi 3 Jam`, `Akumulasi 6 Jam`, `Akumulasi 24 Jam`), dan ringkasan status singkat di bawahnya.
  2. **Panel Tengah (Peta Interaktif Leaflet):** Kolom pencarian kelurahan di atas peta, poligon 267 kelurahan interaktif (*hover/click* memunculkan tooltip/popup detail dan memperbarui Panel Kiri), legenda warna di kiri bawah, serta tombol zoom (`+`/`-`).
  3. **Panel Kanan (`Simulasi Curah Hujan`):** 3 slider (`Curah Hujan 1 Jam` 0–50 mm, `Akumulasi 3 Jam` 0–100 mm, `Akumulasi 24 Jam` 0–250 mm), 4 tombol preset cepat (`Cerah`, `Hujan Ringan`, `Hujan Lebat`, `Ekstrem / Banjir`), tombol **`Simulasikan Risiko`**, tombol **`Reset ke Kondisi Saat Ini`**, dan mini grafik **`Tren Curah Hujan (24 Jam Terakhir)`**.

### Page 3: `Tentang`
- Header kartu kaca: Judul `Tentang jakflood` & deskripsi singkat platform.
- 3 kolom kartu kaca:
  1. **Metodologi & Pemodelan AI:** `RandomForestClassifier`, *time-based split* (80/20), `class_weight="balanced"`, dan daftar 7 fitur input.
  2. **Klasifikasi Tingkat Risiko:** Penjelasan ambang batas `Aman`, `Waspada`, `Tinggi` + contoh visual bar **Skor Risiko**.
  3. **Sumber Data & Integrasi + Disclaimer Demo:** Open-Meteo API, GeoJSON batas 267 kelurahan DKI Jakarta, dan catatan batasan MVP.

## 5. Data & Architecture Mapping (Untuk Antigravity)
- **Backend:** `app.py` (FastAPI)
  - `GET /` → menyajikan `static/index.html`
  - `GET /api/map-data` → menggabungkan `data/raw/jakarta_kelurahan.geojson` dengan `data/processed/realtime_flood_prediction.json`
  - `POST /api/simulate` → menerima input slider hujan (`precipitation`, `rain_sum_3h`, `rain_sum_24h`), menjalankan `models/flood_model.joblib`, dan mengembalikan hasil prediksi baru untuk 267 kelurahan
- **Frontend:** `static/index.html`, `static/styless.css` (atau `styles.css`), `static/app.js` menggunakan Leaflet.js.