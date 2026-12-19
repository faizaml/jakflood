(() => {
  "use strict";

  const RISK_COLORS = {
    0: "#22C55E",
    1: "#F59E0B",
    2: "#EF4444",
  };

  const MONTH_ID = [
    "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
    "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
  ];

  const state = {
    mode: "realtime",
    activeTab: "peta",
    forecastTime: "",
    selectedCode: null,
    hasExplicitSelection: false,
    featuresByCode: new Map(),
    layersByCode: new Map(),
    bmkgByCode: new Map(),
    allKelurahan: [],
    map: null,
    geoJsonLayer: null,
    tileLayer: null,
    fullBounds: null,
    currentTheme: "rain",
    isSimulating: false,
    isRefreshingRealtime: false,
    pollTimerId: null,
    pollIntervalMs: 600000,
    lastRealtimeFetchAt: 0,
  };

  const el = {
    html: document.documentElement,
    modeBadge: document.getElementById("modeBadge"),
    modeBadgeText: document.getElementById("modeBadgeText"),
    forecastTimeText: document.getElementById("forecastTimeText"),
    navIndicator: document.getElementById("navIndicator"),
    tabButtons: document.querySelectorAll(".nav-tab"),
    viewDashboard: document.getElementById("view-dashboard"),
    viewTentang: document.getElementById("view-tentang"),
    panelMap: document.getElementById("panelMap"),
    panelSim: document.getElementById("panelSim"),
    kpiTotal: document.getElementById("kpiTotal"),
    kpiAman: document.getElementById("kpiAman"),
    kpiWaspada: document.getElementById("kpiWaspada"),
    kpiTinggi: document.getElementById("kpiTinggi"),
    detailName: document.getElementById("detailName"),
    detailMeta: document.getElementById("detailMeta"),
    detailBadge: document.getElementById("detailBadge"),
    detailScoreText: document.getElementById("detailScoreText"),
    detailScoreBar: document.getElementById("detailScoreBar"),
    detailScoreThumb: document.getElementById("detailScoreThumb"),
    metric1h: document.getElementById("metric1h"),
    metric3h: document.getElementById("metric3h"),
    metric6h: document.getElementById("metric6h"),
    metric24h: document.getElementById("metric24h"),
    detailElevation: document.getElementById("detailElevation"),
    detailArea: document.getElementById("detailArea"),
    detailCode: document.getElementById("detailCode"),
    detailBmkgCard: document.getElementById("detailBmkgCard"),
    detailRainSource: document.getElementById("detailRainSource"),
    detailBmkgDesc: document.getElementById("detailBmkgDesc"),
    detailBmkgTime: document.getElementById("detailBmkgTime"),
    detailBmkgMeta: document.getElementById("detailBmkgMeta"),
    detailSummary: document.getElementById("detailSummary"),
    searchInput: document.getElementById("kelurahanSearch"),
    searchResults: document.getElementById("searchResults"),
    btnZoomIn: document.getElementById("btnZoomIn"),
    btnZoomOut: document.getElementById("btnZoomOut"),
    btnZoomReset: document.getElementById("btnZoomReset"),
    simForm: document.getElementById("simForm"),
    slider1h: document.getElementById("slider1h"),
    slider3h: document.getElementById("slider3h"),
    slider24h: document.getElementById("slider24h"),
    val1h: document.getElementById("val1h"),
    val3h: document.getElementById("val3h"),
    val24h: document.getElementById("val24h"),
    presetButtons: document.querySelectorAll(".preset-btn"),
    btnSimulate: document.getElementById("btnSimulate"),
    btnResetTop: document.getElementById("btnResetTop"),
    btnResetTopText: document.getElementById("btnResetTopText"),
    btnResetPanel: document.getElementById("btnResetPanel"),
    trendAreaPath: document.getElementById("trendAreaPath"),
    trendLinePath: document.getElementById("trendLinePath"),
    trendPeakText: document.getElementById("trendPeakText"),
    weatherIcon: document.getElementById("weatherIcon"),
    weatherStatusText: document.getElementById("weatherStatusText"),
    footerMetaText: document.getElementById("footerMetaText"),
    rainCanvas: document.getElementById("rainCanvas"),
  };

  const rainEngine = (() => {
    let ctx = null;
    let width = 0;
    let height = 0;
    let dpr = 1;
    let streaks = [];
    let droplets = [];
    let rafId = null;
    let stopTimer = null;
    let lastTs = 0;
    const motionQuery = window.matchMedia
      ? window.matchMedia("(prefers-reduced-motion: reduce)")
      : null;

    const WIND_SLOPE = -0.23;

    function createStreak(layer, randomY = false) {
      const configs = [
        { lenMin: 16, lenMax: 30, wMin: 0.7, wMax: 1.05, aMin: 0.14, aMax: 0.25, vMin: 520, vMax: 720 },
        { lenMin: 30, lenMax: 54, wMin: 1.1, wMax: 1.65, aMin: 0.25, aMax: 0.42, vMin: 860, vMax: 1140 },
        { lenMin: 54, lenMax: 88, wMin: 1.7, wMax: 2.35, aMin: 0.36, aMax: 0.6, vMin: 1280, vMax: 1660 },
      ];
      const cfg = configs[layer];
      const len = cfg.lenMin + Math.random() * (cfg.lenMax - cfg.lenMin);
      const speed = cfg.vMin + Math.random() * (cfg.vMax - cfg.vMin);
      const spanX = width + height * Math.abs(WIND_SLOPE) + 120;
      return {
        layer,
        x: Math.random() * spanX - 40,
        y: randomY ? Math.random() * (height + 120) - 60 : -len - Math.random() * 140,
        len,
        width: cfg.wMin + Math.random() * (cfg.wMax - cfg.wMin),
        alpha: cfg.aMin + Math.random() * (cfg.aMax - cfg.aMin),
        speed,
      };
    }

    function createDroplet(randomY = false) {
      const r = 7 + Math.random() * 13;
      return {
        x: Math.random() * width,
        y: randomY ? Math.random() * height : -r * 2 - Math.random() * 120,
        r,
        speed: 32 + Math.random() * 54,
        alpha: 0.14 + Math.random() * 0.16,
        phase: Math.random() * Math.PI * 2,
      };
    }

    function populate() {
      const scale = Math.min(1.15, Math.max(0.55, width / 1280));
      const farCount = Math.round(96 * scale);
      const midCount = Math.round(74 * scale);
      const nearCount = Math.round(42 * scale);
      const dropCount = Math.round(14 * scale);

      streaks = [];
      for (let i = 0; i < farCount; i += 1) streaks.push(createStreak(0, true));
      for (let i = 0; i < midCount; i += 1) streaks.push(createStreak(1, true));
      for (let i = 0; i < nearCount; i += 1) streaks.push(createStreak(2, true));

      droplets = [];
      for (let i = 0; i < dropCount; i += 1) droplets.push(createDroplet(true));
    }

    function resize() {
      if (!el.rainCanvas) return;
      dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      width = window.innerWidth || 1280;
      height = window.innerHeight || 720;
      el.rainCanvas.width = Math.round(width * dpr);
      el.rainCanvas.height = Math.round(height * dpr);
      if (ctx) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      populate();
      if (motionQuery && motionQuery.matches && state.currentTheme === "rain") {
        drawFrame(0);
      }
    }

    function drawFrame(dt) {
      if (!ctx) return;
      ctx.clearRect(0, 0, width, height);
      ctx.lineCap = "round";

      for (let i = 0; i < streaks.length; i += 1) {
        const s = streaks[i];
        if (dt > 0) {
          const dy = s.speed * dt;
          s.y += dy;
          s.x += dy * WIND_SLOPE;
          if (s.y - s.len > height + 20 || s.x < -120) {
            const reset = createStreak(s.layer, false);
            streaks[i] = reset;
            continue;
          }
        }

        const dx = s.len * WIND_SLOPE;
        ctx.strokeStyle =
          s.layer === 2
            ? `rgba(220, 244, 255, ${s.alpha})`
            : s.layer === 1
              ? `rgba(176, 224, 246, ${s.alpha})`
              : `rgba(135, 198, 228, ${s.alpha})`;
        ctx.lineWidth = s.width;
        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(s.x + dx, s.y + s.len);
        ctx.stroke();
      }

      for (let i = 0; i < droplets.length; i += 1) {
        const d = droplets[i];
        if (dt > 0) {
          d.y += d.speed * dt;
          d.phase += dt * 1.4;
          d.x += Math.sin(d.phase) * 0.18;
          if (d.y - d.r * 2 > height + 30) {
            droplets[i] = createDroplet(false);
            continue;
          }
        }

        const grad = ctx.createRadialGradient(
          d.x - d.r * 0.28,
          d.y - d.r * 0.28,
          d.r * 0.1,
          d.x,
          d.y,
          d.r
        );
        grad.addColorStop(0, `rgba(224, 245, 255, ${d.alpha * 1.3})`);
        grad.addColorStop(0.5, `rgba(99, 184, 213, ${d.alpha * 0.55})`);
        grad.addColorStop(1, "rgba(99, 184, 213, 0)");

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    function tick(ts) {
      if (!lastTs) lastTs = ts;
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;
      drawFrame(dt);
      rafId = requestAnimationFrame(tick);
    }

    function start() {
      if (!ctx || document.hidden) return;
      if (stopTimer) {
        clearTimeout(stopTimer);
        stopTimer = null;
      }
      if (motionQuery && motionQuery.matches) {
        drawFrame(0);
        return;
      }
      if (!rafId) {
        lastTs = 0;
        rafId = requestAnimationFrame(tick);
      }
    }

    function stop(immediate = false) {
      if (stopTimer) {
        clearTimeout(stopTimer);
        stopTimer = null;
      }
      const halt = () => {
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        lastTs = 0;
      };
      if (immediate) {
        halt();
      } else {
        stopTimer = setTimeout(() => {
          if (state.currentTheme !== "rain") halt();
        }, 850);
      }
    }

    function init() {
      if (!el.rainCanvas) return;
      ctx = el.rainCanvas.getContext("2d");
      if (!ctx) return;
      resize();
      window.addEventListener("resize", resize);
      document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
          stop(true);
        } else if (state.currentTheme === "rain") {
          start();
        }
      });
      if (motionQuery && motionQuery.addEventListener) {
        motionQuery.addEventListener("change", () => {
          if (motionQuery.matches) {
            stop(true);
            if (state.currentTheme === "rain") drawFrame(0);
          } else if (state.currentTheme === "rain") {
            start();
          }
        });
      }
      if (state.currentTheme === "rain") start();
    }

    return { init, start, stop };
  })();

  function formatTimestampWIB(rawTime) {
    if (!rawTime) return "Waktu tidak tersedia";
    const rawStr = String(rawTime).trim();
    const match = rawStr.match(/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})/);
    if (match) {
      const year = Number(match[1]);
      const monthIdx = Number(match[2]) - 1;
      const day = Number(match[3]);
      const hh = match[4];
      const mm = match[5];
      if (monthIdx >= 0 && monthIdx < 12) {
        return `${day} ${MONTH_ID[monthIdx]} ${year}, ${hh}:${mm} WIB`;
      }
    }
    const normalized = rawStr.replace(" ", "T");
    const parsed = new Date(normalized);
    if (Number.isNaN(parsed.getTime())) return rawStr;
    const day = parsed.getDate();
    const month = MONTH_ID[parsed.getMonth()];
    const year = parsed.getFullYear();
    const hh = String(parsed.getHours()).padStart(2, "0");
    const mm = String(parsed.getMinutes()).padStart(2, "0");
    return `${day} ${month} ${year}, ${hh}:${mm} WIB`;
  }

  function getRiskClass(level) {
    if (level === 2) return "is-high";
    if (level === 1) return "is-warn";
    return "is-safe";
  }

  function getPolygonStyle(props, isSelected) {
    const level = Number(props.risk_level || 0);
    const fillColor = RISK_COLORS[level] || RISK_COLORS[0];
    const fillOpacity = level === 2 ? 0.78 : level === 1 ? 0.72 : 0.62;

    if (isSelected) {
      return {
        color: "#FFFFFF",
        weight: 2.8,
        opacity: 1,
        fillColor,
        fillOpacity: Math.min(0.9, fillOpacity + 0.14),
      };
    }

    return {
      color: state.currentTheme === "sunny" ? "rgba(15, 23, 42, 0.42)" : "rgba(15, 23, 42, 0.68)",
      weight: 1,
      opacity: 0.9,
      fillColor,
      fillOpacity,
    };
  }

  function applyTheme(theme) {
    if (state.currentTheme === theme && el.html.getAttribute("data-theme") === theme) {
      return;
    }
    state.currentTheme = theme;
    el.html.setAttribute("data-theme", theme);
    if (theme === "rain") {
      rainEngine.start();
    } else {
      rainEngine.stop(false);
    }
    refreshAllPolygonStyles();
  }

  function evaluateDynamicTheme() {
    if (state.hasExplicitSelection && state.selectedCode) {
      const selected = state.featuresByCode.get(state.selectedCode);
      if (selected) {
        const isRainOrRisk =
          Number(selected.risk_level) >= 1 ||
          Number(selected.precipitation) >= 0.5;
        applyTheme(isRainOrRisk ? "rain" : "sunny");
        return;
      }
    }

    if (state.mode === "simulation") {
      const p1 = Number(el.slider1h.value);
      const p3 = Number(el.slider3h.value);
      const p24 = Number(el.slider24h.value);
      const hasAnyRisk = Array.from(state.featuresByCode.values()).some(
        (item) => Number(item.risk_level) >= 1
      );
      const isRainActive = hasAnyRisk || p1 >= 0.5 || p3 >= 2 || p24 >= 10;
      applyTheme(isRainActive ? "rain" : "sunny");
      return;
    }

    let maxRisk = 0;
    let maxPrecip = 0;
    for (const item of state.featuresByCode.values()) {
      maxRisk = Math.max(maxRisk, Number(item.risk_level || 0));
      maxPrecip = Math.max(maxPrecip, Number(item.precipitation || 0));
    }
    applyTheme(maxRisk >= 1 || maxPrecip >= 0.5 ? "rain" : "sunny");
  }

  function fitAllDKI(animate = true) {
    if (!state.map || !state.fullBounds) return;
    state.map.invalidateSize();
    state.map.fitBounds(state.fullBounds, {
      padding: [24, 24],
      animate,
    });
  }

  function initMap() {
    state.map = L.map("map", {
      center: [-5.88, 106.72],
      zoom: 9.5,
      minZoom: 8,
      maxZoom: 17,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      zoomControl: false,
      attributionControl: true,
    });

    state.tileLayer = L.tileLayer(
      "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      {
        subdomains: "abc",
        maxZoom: 19,
        zIndex: 1,
        attribution:
          '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      }
    ).addTo(state.map);

    el.btnZoomIn.addEventListener("click", () => state.map.zoomIn());
    el.btnZoomOut.addEventListener("click", () => state.map.zoomOut());
    if (el.btnZoomReset) {
      el.btnZoomReset.addEventListener("click", () => fitAllDKI(true));
    }

    if (typeof ResizeObserver !== "undefined" && el.panelMap) {
      const resizeObserver = new ResizeObserver(() => {
        if (state.map) state.map.invalidateSize();
      });
      resizeObserver.observe(el.panelMap);
    }

    window.addEventListener("resize", () => {
      if (state.map) state.map.invalidateSize();
    });
  }

  function createPopupNode(props) {
    const wrap = document.createElement("div");

    const title = document.createElement("div");
    title.className = "popup-title";
    title.textContent = props.name;

    const statusLine = document.createElement("div");
    const statusSpan = document.createElement("span");
    statusSpan.className = `popup-status ${getRiskClass(Number(props.risk_level))}`;
    statusSpan.textContent = props.risk_label;
    statusLine.appendChild(statusSpan);
    statusLine.appendChild(
      document.createTextNode(` | Skor: ${Number(props.risk_score).toFixed(2)}`)
    );

    const rainLine = document.createElement("div");
    rainLine.textContent = `Hujan 24j: ${Number(props.rain_sum_24h).toFixed(1)} mm`;

    wrap.appendChild(title);
    wrap.appendChild(statusLine);
    wrap.appendChild(rainLine);
    return wrap;
  }

  function refreshAllPolygonStyles() {
    for (const [code, layer] of state.layersByCode.entries()) {
      const props = state.featuresByCode.get(code);
      if (props) {
        layer.setStyle(getPolygonStyle(props, code === state.selectedCode));
        if (layer.isPopupOpen()) {
          layer.setPopupContent(createPopupNode(props));
        }
      }
    }
  }

  function buildStatusSummary(props) {
    const level = Number(props.risk_level);
    const region = props.region || "DKI Jakarta";
    const rain24 = Number(props.rain_sum_24h || 0);
    const rain1 = Number(props.precipitation || 0);
    const blendedSuffix =
      state.mode === "realtime" && props.rain_source === "open-meteo+bmkg" && props.bmkg_weather_desc
        ? ` Estimasi hujan turut diperkuat oleh laporan BMKG (${props.bmkg_weather_desc}).`
        : "";

    if (level === 2) {
      return `Intensitas hujan di ${region} tergolong sangat tinggi (${rain1.toFixed(1)} mm/jam, ${rain24.toFixed(1)} mm/24 jam). Model memprediksi potensi genangan parah dan risiko banjir.${blendedSuffix}`;
    }
    if (level === 1) {
      return `Akumulasi hujan di ${region} meningkat (${rain24.toFixed(1)} mm dalam 24 jam). Waspadai potensi genangan lokal pada titik drainase rawan.${blendedSuffix}`;
    }
    if (rain1 >= 0.5) {
      return `Hujan ringan terpantau di ${props.name} (${rain1.toFixed(1)} mm/jam). Tingkat kerawanan masih berada pada kategori aman.${blendedSuffix}`;
    }
    return `Kondisi curah hujan di ${props.name} (${region}) terpantau kondusif dan aman tanpa indikasi genangan berarti.`;
  }

  function formatBmkgShortTime(localDatetime) {
    if (!localDatetime || typeof localDatetime !== "string") return "";
    const parts = localDatetime.trim().split(" ");
    if (parts.length >= 2 && parts[1].length >= 5) {
      return `${parts[1].slice(0, 5)} WIB`;
    }
    return localDatetime;
  }

  function cacheBmkgFromProps(props) {
    if (!props || !props.code) return;
    if (
      props.bmkg_weather_desc !== undefined ||
      props.bmkg_temp_c !== undefined ||
      props.bmkg_precip !== undefined
    ) {
      if (
        props.bmkg_weather_desc !== null ||
        props.bmkg_temp_c !== null ||
        props.bmkg_precip !== null
      ) {
        state.bmkgByCode.set(props.code, {
          bmkg_weather_desc: props.bmkg_weather_desc ?? null,
          bmkg_weather_code: props.bmkg_weather_code ?? null,
          bmkg_temp_c: props.bmkg_temp_c ?? null,
          bmkg_humidity: props.bmkg_humidity ?? null,
          bmkg_precip: props.bmkg_precip ?? null,
          bmkg_forecast_time: props.bmkg_forecast_time ?? null,
          bmkg_analysis_date: props.bmkg_analysis_date ?? null,
          bmkg_source_code: props.bmkg_source_code ?? null,
        });
      }
    }
  }

  function renderBmkgComparison(props) {
    if (!el.detailBmkgDesc || !el.detailBmkgTime || !el.detailBmkgMeta) return;

    const isSim = state.mode === "simulation";
    const isBlended = !isSim && props.rain_source === "open-meteo+bmkg";

    if (el.detailRainSource) {
      el.detailRainSource.textContent = isSim
        ? "Simulasi"
        : isBlended
          ? "Open-Meteo + BMKG"
          : "Open-Meteo";
      el.detailRainSource.classList.toggle("is-blended", isBlended);
    }
    if (el.detailBmkgCard) {
      el.detailBmkgCard.classList.toggle("is-blended", isBlended);
    }

    const hasInlineBmkg =
      props.bmkg_weather_desc !== undefined &&
      (props.bmkg_weather_desc !== null || props.bmkg_temp_c !== null || props.bmkg_precip !== null);
    const bmkg = hasInlineBmkg ? props : state.bmkgByCode.get(props.code) || {};

    const hasData = Boolean(
      bmkg.bmkg_weather_desc ||
        bmkg.bmkg_temp_c !== undefined && bmkg.bmkg_temp_c !== null ||
        bmkg.bmkg_precip !== undefined && bmkg.bmkg_precip !== null
    );

    if (!hasData) {
      el.detailBmkgDesc.textContent = "Belum tersedia (menggunakan Open-Meteo)";
      el.detailBmkgTime.textContent = "Fallback";
      el.detailBmkgMeta.textContent = isSim
        ? "Sumber hujan aktif: Simulasi Skenario • BMKG belum tersedia"
        : "Sumber hujan aktif: Open-Meteo • BMKG belum tersedia";
      return;
    }

    const segments = [];
    if (bmkg.bmkg_weather_desc) segments.push(bmkg.bmkg_weather_desc);
    if (bmkg.bmkg_temp_c !== null && bmkg.bmkg_temp_c !== undefined) {
      segments.push(`${Number(bmkg.bmkg_temp_c).toFixed(0)}°C`);
    }
    if (bmkg.bmkg_humidity !== null && bmkg.bmkg_humidity !== undefined) {
      segments.push(`RH ${Number(bmkg.bmkg_humidity).toFixed(0)}%`);
    }
    if (bmkg.bmkg_precip !== null && bmkg.bmkg_precip !== undefined) {
      segments.push(`${Number(bmkg.bmkg_precip).toFixed(1)} mm`);
    }

    el.detailBmkgDesc.textContent = segments.join(" • ") || "Data tersedia";

    const shortTime = formatBmkgShortTime(bmkg.bmkg_forecast_time);
    if (isSim) {
      el.detailBmkgTime.textContent = shortTime ? `Acuan ${shortTime}` : "Acuan Real-Time";
    } else {
      el.detailBmkgTime.textContent = shortTime || "Real-Time";
    }

    const refLabel = bmkg.bmkg_source_code ? `Titik ${bmkg.bmkg_source_code}` : "DKI Jakarta";
    if (isSim) {
      el.detailBmkgMeta.textContent = `BMKG Open Data (kondisi real-time) • ${refLabel}`;
    } else if (isBlended) {
      const omBase = Number(props.open_meteo_precip ?? 0).toFixed(1);
      el.detailBmkgMeta.textContent = `Open-Meteo asli: ${omBase} mm/j → diperkuat BMKG • ${refLabel}`;
    } else {
      el.detailBmkgMeta.textContent = `Sumber hujan aktif: Open-Meteo • Pembanding ${refLabel}`;
    }
  }

  function renderSelectedDetail(props) {
    if (!props) return;
    const level = Number(props.risk_level || 0);
    const score = Math.max(0, Math.min(1, Number(props.risk_score || 0)));

    el.detailName.textContent = props.name;
    el.detailMeta.textContent = `${props.region || "DKI Jakarta"} • ${props.code}`;

    el.detailBadge.className = `risk-pill ${getRiskClass(level)}`;
    el.detailBadge.textContent = props.risk_label;

    el.detailScoreText.textContent = score.toFixed(2);
    el.detailScoreBar.setAttribute("aria-valuenow", String(Math.round(score * 100)));
    el.detailScoreThumb.style.left = `${(score * 100).toFixed(1)}%`;
    el.detailScoreThumb.style.borderColor = RISK_COLORS[level] || RISK_COLORS[0];

    el.metric1h.textContent = `${Number(props.precipitation).toFixed(1)} mm`;
    el.metric3h.textContent = `${Number(props.rain_sum_3h).toFixed(1)} mm`;
    el.metric6h.textContent = `${Number(props.rain_sum_6h).toFixed(1)} mm`;
    el.metric24h.textContent = `${Number(props.rain_sum_24h).toFixed(1)} mm`;

    if (el.detailElevation) {
      el.detailElevation.textContent =
        props.elevation_m !== undefined && props.elevation_m !== null
          ? `${Number(props.elevation_m).toFixed(1)} m`
          : "— m";
    }
    if (el.detailArea) {
      el.detailArea.textContent =
        props.area_km2 !== undefined && props.area_km2 !== null
          ? `${Number(props.area_km2).toFixed(2)} km²`
          : "— km²";
    }
    if (el.detailCode) {
      el.detailCode.textContent = props.code || "—";
    }

    renderBmkgComparison(props);
    el.detailSummary.textContent = buildStatusSummary(props);

    renderTrendChart(props);
    updateWeatherFooter(props);
  }

  function updateWeatherFooter(props) {
    const precip = Number(props?.precipitation ?? 0);
    const level = Number(props?.risk_level ?? 0);
    let temp = 30;
    let cond = "Cerah";
    let icon = "☀";

    if (level === 2 || precip >= 20) {
      temp = 22;
      cond = "Hujan Ekstrem";
      icon = "⛈";
    } else if (level === 1 || precip >= 5) {
      temp = 23;
      cond = "Hujan Lebat";
      icon = "🌧";
    } else if (precip >= 0.5) {
      temp = 25;
      cond = "Hujan Ringan";
      icon = "🌦";
    } else if (precip > 0) {
      temp = 27;
      cond = "Berawan / Gerimis";
      icon = "⛅";
    }

    const modeSuffix = state.mode === "simulation" ? " (Simulasi)" : " (Real-Time)";
    el.weatherIcon.textContent = icon;
    el.weatherStatusText.textContent = `${temp}°C • ${cond}${modeSuffix}`;

    const modeLabel = state.mode === "simulation" ? "Simulasi Skenario" : "Data Real-Time";
    el.footerMetaText.textContent =
      `Versi Model: RandomForest Baseline v1.1  |  Total Wilayah: ${state.allKelurahan.length} Kelurahan  |  ${modeLabel}  |  Sumber: Open-Meteo & BMKG`;
  }

  function renderTrendChart(props) {
    const r1 = Math.max(0, Number(props.precipitation || 0));
    const r3 = Math.max(r1, Number(props.rain_sum_3h || 0));
    const r6 = Math.max(r3, Number(props.rain_sum_6h || 0));
    const r24 = Math.max(r6, Number(props.rain_sum_24h || 0));

    const segEarly = Math.max(0, r24 - r6) / 18;
    const segMid = Math.max(0, r6 - r3) / 3;
    const segNear = Math.max(0, r3 - r1) / 2;

    const series = [];
    for (let i = 0; i < 18; i += 1) {
      const wave = 0.7 + 0.3 * Math.sin((i / 17) * Math.PI);
      series.push(segEarly * wave);
    }
    for (let i = 0; i < 3; i += 1) {
      series.push(segMid * (0.9 + i * 0.05));
    }
    series.push(segNear * 0.95);
    series.push(segNear * 1.05);
    series.push(r1);

    const maxVal = Math.max(1, ...series);
    el.trendPeakText.textContent = `${maxVal.toFixed(1)} mm/j`;

    const width = 280;
    const height = 76;
    const padTop = 8;
    const padBottom = 6;
    const usableH = height - padTop - padBottom;

    const points = series.map((val, idx) => {
      const x = (idx / (series.length - 1)) * width;
      const y = height - padBottom - (val / maxVal) * usableH;
      return [x, y];
    });

    let lineD = `M ${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)}`;
    for (let i = 1; i < points.length; i += 1) {
      const prev = points[i - 1];
      const curr = points[i];
      const cx = ((prev[0] + curr[0]) / 2).toFixed(1);
      lineD += ` C ${cx} ${prev[1].toFixed(1)}, ${cx} ${curr[1].toFixed(1)}, ${curr[0].toFixed(1)} ${curr[1].toFixed(1)}`;
    }

    const areaD = `${lineD} L ${width} ${height} L 0 ${height} Z`;
    el.trendLinePath.setAttribute("d", lineD);
    el.trendAreaPath.setAttribute("d", areaD);
  }

  function updateKPIs(summary) {
    el.kpiTotal.textContent = String(summary.total ?? 267);
    el.kpiAman.textContent = String(summary.aman ?? 0);
    el.kpiWaspada.textContent = String(summary.waspada ?? 0);
    el.kpiTinggi.textContent = String(summary.tinggi ?? 0);
  }

  function updateModeHeader(mode, forecastTime) {
    state.mode = mode;
    if (forecastTime) {
      state.forecastTime = forecastTime;
    } else if (mode === "realtime") {
      state.forecastTime = "";
    }

    if (mode === "simulation") {
      el.modeBadge.classList.remove("is-realtime");
      el.modeBadge.classList.add("is-simulation");
      el.modeBadgeText.textContent = "simulasi";
    } else {
      el.modeBadge.classList.remove("is-simulation");
      el.modeBadge.classList.add("is-realtime");
      el.modeBadgeText.textContent = "real-time";
    }

    el.forecastTimeText.textContent = formatTimestampWIB(state.forecastTime);
  }

  function selectKelurahan(code, options = {}) {
    const { zoom = false, openPopup = false, explicit = true } = options;
    const props = state.featuresByCode.get(code);
    const layer = state.layersByCode.get(code);
    if (!props) return;

    state.selectedCode = code;
    if (explicit) {
      state.hasExplicitSelection = true;
    }

    renderSelectedDetail(props);
    evaluateDynamicTheme();
    refreshAllPolygonStyles();

    if (layer) {
      layer.bringToFront();
      if (zoom && state.map) {
        state.map.fitBounds(layer.getBounds(), {
          maxZoom: 14,
          padding: [42, 42],
        });
      }
      if (openPopup) {
        layer.bindPopup(createPopupNode(props), { closeButton: true }).openPopup();
      }
    }
  }

  function syncSlidersFromProps(props) {
    if (!props) return;
    const v1 = Math.min(50, Math.round(Number(props.precipitation || 0)));
    const v3 = Math.min(100, Math.round(Number(props.rain_sum_3h || 0)));
    const v24 = Math.min(250, Math.round(Number(props.rain_sum_24h || 0)));

    el.slider1h.value = String(v1);
    el.slider3h.value = String(v3);
    el.slider24h.value = String(v24);
    updateSliderUI();
  }

  function updateSliderUI() {
    const pairs = [
      [el.slider1h, el.val1h, 50],
      [el.slider3h, el.val3h, 100],
      [el.slider24h, el.val24h, 250],
    ];
    for (const [slider, readout, max] of pairs) {
      const val = Number(slider.value);
      readout.textContent = `${val} mm`;
      const pct = Math.min(100, Math.max(0, (val / max) * 100));
      slider.style.background = `linear-gradient(90deg, #63B8D5 0%, #63B8D5 ${pct}%, rgba(148, 163, 184, 0.28) ${pct}%)`;
    }
  }

  function renderGeoJsonFeatures(geojsonData) {
    state.featuresByCode.clear();
    state.layersByCode.clear();
    state.allKelurahan = [];

    if (state.geoJsonLayer) {
      state.map.removeLayer(state.geoJsonLayer);
    }

    state.geoJsonLayer = L.geoJSON(geojsonData, {
      style: (feature) =>
        getPolygonStyle(
          feature.properties,
          feature.properties.code === state.selectedCode
        ),
      onEachFeature: (feature, layer) => {
        const props = feature.properties;
        state.featuresByCode.set(props.code, props);
        state.layersByCode.set(props.code, layer);
        cacheBmkgFromProps(props);
        state.allKelurahan.push(props);

        layer.bindTooltip(
          `${props.name} (${props.risk_label})`,
          { sticky: true, direction: "top" }
        );

        layer.on("mouseover", () => {
          if (props.code !== state.selectedCode) {
            layer.setStyle({ weight: 2.2, color: "#FFFFFF" });
          }
        });

        layer.on("mouseout", () => {
          const latestProps = state.featuresByCode.get(props.code) || props;
          layer.setStyle(
            getPolygonStyle(latestProps, props.code === state.selectedCode)
          );
        });

        layer.on("click", () => {
          selectKelurahan(props.code, {
            zoom: false,
            openPopup: true,
            explicit: true,
          });
        });
      },
    }).addTo(state.map);

    state.fullBounds = state.geoJsonLayer.getBounds();

    if (!state.hasExplicitSelection) {
      fitAllDKI(false);
    }
  }

  function pickDefaultCode() {
    if (state.selectedCode && state.featuresByCode.has(state.selectedCode)) {
      return state.selectedCode;
    }
    const kemanggisan = state.allKelurahan.find(
      (k) => k.name.toLowerCase() === "kemanggisan"
    );
    if (kemanggisan) return kemanggisan.code;

    const sorted = [...state.allKelurahan].sort(
      (a, b) => Number(b.risk_score) - Number(a.risk_score)
    );
    return sorted[0]?.code || null;
  }

  function updateGeoJsonFeaturesInPlace(geojsonData) {
    const features = geojsonData.features || [];
    for (const feat of features) {
      const props = feat.properties;
      if (!props || !props.code) continue;
      state.featuresByCode.set(props.code, props);
      cacheBmkgFromProps(props);
      const layer = state.layersByCode.get(props.code);
      if (layer) {
        if (layer.feature) {
          layer.feature.properties = props;
        }
        layer.setTooltipContent(`${props.name} (${props.risk_label})`);
      }
    }
    state.allKelurahan = Array.from(state.featuresByCode.values());
    refreshAllPolygonStyles();
  }

  function applyRealtimePayload(data, options = {}) {
    const { isBackground = false, isManualReset = false } = options;
    if (isBackground && (state.mode !== "realtime" || state.isRefreshingRealtime)) {
      return;
    }

    const meta = data.metadata || {};
    if (Number.isFinite(Number(meta.cache_ttl_seconds)) && Number(meta.cache_ttl_seconds) > 0) {
      const nextMs = Math.max(60000, Number(meta.cache_ttl_seconds) * 1000);
      if (nextMs !== state.pollIntervalMs) {
        state.pollIntervalMs = nextMs;
        if (state.pollTimerId) {
          startRealtimePolling();
        }
      }
    }
    state.lastRealtimeFetchAt = Date.now();

    updateModeHeader("realtime", meta.forecast_time || "");
    updateKPIs(
      meta.summary || {
        total: data.features?.length || 267,
        aman: 0,
        waspada: 0,
        tinggi: 0,
      }
    );

    if (state.layersByCode.size === 0) {
      renderGeoJsonFeatures(data);
    } else {
      updateGeoJsonFeaturesInPlace(data);
    }

    const defaultCode = pickDefaultCode();
    if (defaultCode) {
      const selectedProps = state.featuresByCode.get(defaultCode);
      if (isBackground || isManualReset) {
        renderSelectedDetail(selectedProps);
        syncSlidersFromProps(selectedProps);
      } else {
        selectKelurahan(defaultCode, {
          zoom: false,
          openPopup: false,
          explicit: false,
        });
        syncSlidersFromProps(selectedProps);
      }
    }

    evaluateDynamicTheme();
  }

  function stopRealtimePolling() {
    if (state.pollTimerId) {
      clearInterval(state.pollTimerId);
      state.pollTimerId = null;
    }
  }

  function startRealtimePolling() {
    stopRealtimePolling();
    state.pollTimerId = setInterval(() => {
      if (
        state.mode === "realtime" &&
        !document.hidden &&
        !state.isSimulating &&
        !state.isRefreshingRealtime
      ) {
        loadRealtimeData({ isBackground: true }).catch((err) => {
          console.error("Polling real-time gagal:", err);
        });
      }
    }, state.pollIntervalMs);
  }

  async function loadRealtimeData(options = {}) {
    const { isBackground = false } = options;
    const res = await fetch("/api/map-data", { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`Gagal memuat data peta: ${res.status}`);
    }
    const data = await res.json();
    applyRealtimePayload(data, { isBackground, isManualReset: false });
  }

  async function runSimulation() {
    if (state.isSimulating) return;
    state.isSimulating = true;
    el.btnSimulate.disabled = true;
    stopRealtimePolling();

    const payload = {
      precipitation: Number(el.slider1h.value),
      rain_sum_3h: Number(el.slider3h.value),
      rain_sum_24h: Number(el.slider24h.value),
    };

    try {
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        throw new Error(`Simulasi gagal: ${res.status}`);
      }

      const data = await res.json();
      updateModeHeader("simulation", data.forecast_time || "");
      updateKPIs(data.summary || {});

      for (const item of data.predictions || []) {
        state.featuresByCode.set(item.code, item);
        const layer = state.layersByCode.get(item.code);
        if (layer && layer.feature) {
          layer.feature.properties = item;
          layer.setTooltipContent(`${item.name} (${item.risk_label})`);
        }
      }

      state.allKelurahan = Array.from(state.featuresByCode.values());
      const activeCode = pickDefaultCode();
      if (activeCode) {
        renderSelectedDetail(state.featuresByCode.get(activeCode));
      }

      evaluateDynamicTheme();
      refreshAllPolygonStyles();
    } catch (err) {
      console.error(err);
      el.detailSummary.textContent = "Terjadi kesalahan saat menjalankan simulasi model.";
    } finally {
      state.isSimulating = false;
      el.btnSimulate.disabled = false;
    }
  }

  function clearActivePreset() {
    el.presetButtons.forEach((btn) => btn.classList.remove("is-active"));
  }

  function setRefreshLoading(loading) {
    state.isRefreshingRealtime = loading;
    if (el.btnResetTop) {
      el.btnResetTop.disabled = loading;
      el.btnResetTop.classList.toggle("is-loading", loading);
    }
    if (el.btnResetTopText) {
      el.btnResetTopText.textContent = loading
        ? "Memperbarui..."
        : "Atur Ulang ke Real-Time";
    }
    if (el.btnResetPanel) {
      el.btnResetPanel.disabled = loading;
      el.btnResetPanel.textContent = loading
        ? "Memperbarui Data Real-Time..."
        : "Reset ke Kondisi Saat Ini";
    }
  }

  async function resetToRealtime() {
    if (state.isRefreshingRealtime) return;
    clearActivePreset();
    state.hasExplicitSelection = false;
    setRefreshLoading(true);

    try {
      let data = null;
      try {
        const res = await fetch("/api/refresh-realtime", {
          method: "POST",
          cache: "no-store",
        });
        if (!res.ok) {
          throw new Error(`Refresh real-time HTTP ${res.status}`);
        }
        data = await res.json();
      } catch (refreshErr) {
        console.warn("POST /api/refresh-realtime gagal, mencoba fallback GET /api/map-data:", refreshErr);
        const fallbackRes = await fetch("/api/map-data", { cache: "no-store" });
        if (!fallbackRes.ok) {
          throw new Error(`Fallback map-data HTTP ${fallbackRes.status}`);
        }
        data = await fallbackRes.json();
      }

      applyRealtimePayload(data, { isBackground: false, isManualReset: true });
      startRealtimePolling();

      if (state.map) {
        state.map.closePopup();
        fitAllDKI(true);
      }
    } catch (err) {
      console.error(err);
      el.detailSummary.textContent =
        "Gagal memperbarui data real-time dari server. Periksa koneksi lalu coba lagi.";
    } finally {
      setRefreshLoading(false);
    }
  }

  function setupSearch() {
    const renderMatches = (query) => {
      const q = query.trim().toLowerCase();
      el.searchResults.replaceChildren();

      if (!q) {
        el.searchResults.hidden = true;
        return;
      }

      const matches = state.allKelurahan
        .filter(
          (item) =>
            item.name.toLowerCase().includes(q) ||
            (item.region && item.region.toLowerCase().includes(q)) ||
            item.code.toLowerCase().includes(q)
        )
        .slice(0, 8);

      if (matches.length === 0) {
        const li = document.createElement("li");
        const empty = document.createElement("div");
        empty.className = "search-result-item";
        empty.textContent = "Kelurahan tidak ditemukan";
        li.appendChild(empty);
        el.searchResults.appendChild(li);
        el.searchResults.hidden = false;
        return;
      }

      for (const item of matches) {
        const li = document.createElement("li");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "search-result-item";

        const left = document.createElement("span");
        left.textContent = item.name;

        const right = document.createElement("span");
        right.className = "search-result-sub";
        right.textContent = `${item.region} • ${item.risk_label}`;

        btn.appendChild(left);
        btn.appendChild(right);
        btn.addEventListener("click", () => {
          el.searchInput.value = item.name;
          el.searchResults.hidden = true;
          selectKelurahan(item.code, {
            zoom: true,
            openPopup: true,
            explicit: true,
          });
        });

        li.appendChild(btn);
        el.searchResults.appendChild(li);
      }

      el.searchResults.hidden = false;
    };

    el.searchInput.addEventListener("input", (e) => {
      renderMatches(e.target.value);
    });

    el.searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        const firstBtn = el.searchResults.querySelector("button.search-result-item");
        if (firstBtn) firstBtn.click();
      } else if (e.key === "Escape") {
        el.searchResults.hidden = true;
      }
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".map-search-wrap")) {
        el.searchResults.hidden = true;
      }
    });
  }

  function updateNavIndicator() {
    if (!el.navIndicator) return;
    const activeBtn = Array.from(el.tabButtons).find((btn) =>
      btn.classList.contains("is-active")
    );
    if (!activeBtn) {
      el.navIndicator.style.opacity = "0";
      return;
    }
    el.navIndicator.style.opacity = "1";
    el.navIndicator.style.width = `${activeBtn.offsetWidth}px`;
    el.navIndicator.style.transform = `translate3d(${activeBtn.offsetLeft}px, 0, 0)`;
  }

  function switchTab(tabName) {
    state.activeTab = tabName;

    el.tabButtons.forEach((btn) => {
      const isMatch = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", isMatch);
      btn.setAttribute("aria-selected", String(isMatch));
    });

    updateNavIndicator();

    if (tabName === "tentang") {
      el.viewDashboard.hidden = true;
      el.viewTentang.hidden = false;
    } else {
      el.viewTentang.hidden = true;
      el.viewDashboard.hidden = false;

      el.panelMap.classList.toggle("panel-focus-ring", tabName === "peta");
      el.panelSim.classList.toggle("panel-focus-ring", tabName === "simulasi");

      setTimeout(() => {
        if (state.map) state.map.invalidateSize();
      }, 60);
    }
  }

  function setupEvents() {
    el.tabButtons.forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.getElementById("brandHome").addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("peta");
    });

    [el.slider1h, el.slider3h, el.slider24h].forEach((slider) => {
      slider.addEventListener("input", () => {
        clearActivePreset();
        updateSliderUI();
      });
    });

    el.presetButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        clearActivePreset();
        btn.classList.add("is-active");
        el.slider1h.value = btn.dataset.p1;
        el.slider3h.value = btn.dataset.p3;
        el.slider24h.value = btn.dataset.p24;
        updateSliderUI();
        runSimulation();
      });
    });

    el.simForm.addEventListener("submit", (e) => {
      e.preventDefault();
      runSimulation();
    });

    el.btnResetTop.addEventListener("click", resetToRealtime);
    el.btnResetPanel.addEventListener("click", resetToRealtime);
    window.addEventListener("resize", updateNavIndicator);
    document.addEventListener("visibilitychange", () => {
      if (
        !document.hidden &&
        state.mode === "realtime" &&
        !state.isSimulating &&
        !state.isRefreshingRealtime &&
        Date.now() - state.lastRealtimeFetchAt >= state.pollIntervalMs
      ) {
        loadRealtimeData({ isBackground: true }).catch((err) => {
          console.error("Pembaruan real-time saat tab aktif gagal:", err);
        });
      }
    });
  }

  async function init() {
    rainEngine.init();
    initMap();
    setupSearch();
    setupEvents();
    updateSliderUI();
    switchTab("peta");
    requestAnimationFrame(updateNavIndicator);

    try {
      await loadRealtimeData();
      startRealtimePolling();
    } catch (err) {
      console.error(err);
      el.detailName.textContent = "Gagal Memuat Data";
      el.detailSummary.textContent =
        "Pastikan server FastAPI berjalan dan file GeoJSON serta JSON prediksi tersedia.";
    }
  }

  init();
})();
