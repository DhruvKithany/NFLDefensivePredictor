/* PRE-SNAP // Film Room — Static Engine Visualizer */
const COVERAGE_OPTIONS = ["Cover-0", "Cover-1", "Cover-2", "Cover-3", "Cover-6", "Quarters"];
const PLAY_OPTIONS = ["Deep Pass", "Play Action Pass", "Short Pass", "Inside Run", "Outside Run"];
const VALID_VIEWS = ["frame", "diagram", "split"];

const DEFAULT_BASE_RATES = {
  shell: { rate: 0.539, n: 1534, label: "Single-High" },
  manZone: { rate: 0.6975, n: 1534, label: "Zone" },
  coverage: { rate: 0.3292, n: 1534, label: "Cover-3" },
  blitz: { rate: 0.727, n: 1534, label: "NoBlitz" },
  runPass: { rate: 0.6058, n: 15959, label: "Pass" },
  runBox: { rate: 0.586, n: 998, label: "Standard(7)" },
  runFront: { rate: 0.569, n: 998, label: "4-Down" },
};

/* Fallback metadata for the 3 FOX TEN @ LV frames if data.json is mid-export */
const BROADCAST_FALLBACK = {
  "ten_lv_3rd_and_6.jpg": {
    matchup: "TEN @ LV",
    gameDate: "DEC 27, 2026",
    yardlineDisplay: "LV 46",
    clockDisplay: "Q2 8:58",
    formationTag: "SHOTGUN 2×2",
    coverageGroundTruth: "Not charted in public PBP",
  },
  "ten_lv_3rd_and_1.jpg": {
    matchup: "TEN @ LV",
    gameDate: "DEC 27, 2026",
    yardlineDisplay: "TEN 39",
    clockDisplay: "Q1 12:46",
    formationTag: "SHOTGUN 2×2",
    coverageGroundTruth: "Not charted in public PBP",
  },
  "ten_lv_1st_and_10.jpg": {
    matchup: "TEN @ LV",
    gameDate: "DEC 27, 2026",
    yardlineDisplay: "TEN 27",
    clockDisplay: "Q1 12:09",
    formationTag: "SHOTGUN 2×2",
    coverageGroundTruth: "Not charted in public PBP",
  },
};

const state = {
  plays: [],
  visionSummary: {},
  baseRates: DEFAULT_BASE_RATES,
  currentIndex: 0,
  selectedPlay: "Deep Pass",
  selectedCov: "Cover-3",
  predictedCov: "Cover-3",
  viewMode: "diagram",
  layers: {
    zones: true,
    routes: true,
    labels: true,
  },
  currentData: null,
};

const el = {
  playRailList: document.getElementById("playRailList"),
  prevBtn: document.getElementById("prevBtn"),
  nextBtn: document.getElementById("nextBtn"),
  errorState: document.getElementById("errorState"),
  scorebugContent: document.getElementById("scorebugContent"),
  scorebugMeta: document.getElementById("scorebugMeta"),
  stageCanvasWrap: document.getElementById("stageCanvasWrap"),
  overlayImg: document.getElementById("overlayImg"),
  visionCaption: document.getElementById("visionCaption"),
  diagramLabel: document.getElementById("diagramLabel"),
  playDiagramSvg: document.getElementById("playDiagramSvg"),
  countWarning: document.getElementById("countWarning"),
  toggleZones: document.getElementById("toggleZones"),
  toggleRoutes: document.getElementById("toggleRoutes"),
  toggleLabels: document.getElementById("toggleLabels"),
  callCardSource: document.getElementById("callCardSource"),
  callHero: document.getElementById("callHero"),
  callMiniGrid: document.getElementById("callMiniGrid"),
  actualOutcomeCard: document.getElementById("actualOutcomeCard"),
  actualOutcomeBody: document.getElementById("actualOutcomeBody"),
  rpBaseTag: document.getElementById("rpBaseTag"),
  passPct: document.getElementById("passPct"),
  runPct: document.getElementById("runPct"),
  rpSplitPass: document.getElementById("rpSplitPass"),
  rpSplitRun: document.getElementById("rpSplitRun"),
  rpBaseTick: document.getElementById("rpBaseTick"),
  rationaleList: document.getElementById("rationaleList"),
  probBarsWrap: document.getElementById("probBarsWrap"),
  rankedPlaysList: document.getElementById("rankedPlaysList"),
  covChips: document.getElementById("covChips"),
  evidenceDrawer: document.getElementById("evidenceDrawer"),
  evidenceList: document.getElementById("evidenceList"),
  visionGapList: document.getElementById("visionGapList"),
  drawerSummaryMeta: document.getElementById("drawerSummaryMeta"),
  copyDockerBtn: document.getElementById("copyDockerBtn"),
  dockerCmd: document.getElementById("dockerCmd"),
  copyStatus: document.getElementById("copyStatus"),
  runLocallyLink: document.getElementById("runLocallyLink"),
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtPct(v) {
  return `${(Number(v || 0) * 100).toFixed(1)}%`;
}

function fmtOrdinal(n) {
  const x = Number(n);
  if (x === 1) return "1ST";
  if (x === 2) return "2ND";
  if (x === 3) return "3RD";
  if (x === 4) return "4TH";
  return `${x}TH`;
}

function fmtClockFromSeconds(sec) {
  const s = Number(sec);
  if (!Number.isFinite(s) || s < 0) return "—";
  const quarter = Math.min(4, Math.max(1, 4 - Math.floor(Math.max(0, s - 1) / 900)));
  const qSec = s === 3600 ? 900 : s % 900;
  const mm = Math.floor(qSec / 60);
  const ss = String(Math.floor(qSec % 60)).padStart(2, "0");
  return `Q${quarter} ${mm}:${ss}`;
}

function getPlaySlug(data) {
  if (!data) return "";
  return String(data.name || "").replace(/\.(jpg|jpeg|png)$/i, "");
}

function getBaseRate(data, key) {
  const dataRates = data && data.baseRates ? data.baseRates : {};
  const globalRates = state.baseRates || {};
  const entry = dataRates[key] ?? globalRates[key] ?? DEFAULT_BASE_RATES[key];
  if (typeof entry === "number") {
    return { rate: entry, n: DEFAULT_BASE_RATES[key].n, label: DEFAULT_BASE_RATES[key].label };
  }
  return entry || DEFAULT_BASE_RATES[key];
}

function getTopEntry(probs) {
  const entries = Object.entries(probs || {}).sort((a, b) => b[1] - a[1]);
  return entries[0] || ["—", 0];
}

function readHashState() {
  const raw = window.location.hash.replace(/^#/, "");
  if (!raw || raw === "top" || raw === "run-locally") return {};
  const params = new URLSearchParams(raw);
  return {
    play: params.get("play") || "",
    call: params.get("call") || "",
    cov: params.get("cov") || "",
    view: params.get("view") || "",
  };
}

function writeHashState() {
  if (!state.currentData) return;
  const params = new URLSearchParams();
  params.set("play", getPlaySlug(state.currentData));
  if (state.selectedPlay) params.set("call", state.selectedPlay);
  if (state.selectedCov) params.set("cov", state.selectedCov);
  if (state.viewMode !== "diagram") params.set("view", state.viewMode);
  const nextHash = `#${params.toString()}`;
  if (window.location.hash !== nextHash) {
    history.replaceState(null, "", nextHash);
  }
}

/* Stage view switching */
function setViewMode(mode, syncHash = true) {
  const next = VALID_VIEWS.includes(mode) ? mode : "diagram";
  state.viewMode = next;
  el.stageCanvasWrap.classList.remove("view-frame", "view-diagram", "view-split");
  el.stageCanvasWrap.classList.add(`view-${next}`);
  document.querySelectorAll(".tabBtn").forEach((btn) => {
    const active = btn.dataset.view === next;
    btn.setAttribute("aria-selected", active ? "true" : "false");
    btn.tabIndex = active ? 0 : -1;
  });
  if (syncHash) writeHashState();
}

/* SVG Telestrator Diagram */
function createSvgEl(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  return node;
}

function appendArrowPath(parent, x1, y1, x2, y2, color, width, markerId) {
  parent.appendChild(createSvgEl("line", {
    x1: x1.toFixed(1),
    y1: y1.toFixed(1),
    x2: x2.toFixed(1),
    y2: y2.toFixed(1),
    stroke: color,
    "stroke-width": width,
    "stroke-linecap": "round",
    "marker-end": `url(#${markerId})`,
  }));
}

function renderSvgDiagram() {
  const data = state.currentData;
  const svg = el.playDiagramSvg;
  svg.innerHTML = "";
  if (!data || !data.offCoords || !data.defCoords) return;

  const W = 800;
  const H = 440;
  const padX = 44;
  const padY = 30;

  const offRaw = data.offCoords || [];
  const defRaw = data.defCoords || [];
  const allX = [...offRaw.map((p) => p[0]), ...defRaw.map((p) => p[0])];
  const allY = [...offRaw.map((p) => p[1]), ...defRaw.map((p) => p[1])];

  const minX = Math.min(-7.0, ...(allX.length ? allX : [-7])) - 2.0;
  const maxX = Math.max(15.0, ...(allX.length ? allX : [14])) + 3.5;
  const maxAbsY = Math.max(10.0, ...(allY.length ? allY.map((v) => Math.abs(v)) : [10])) + 3.2;
  const minY = -maxAbsY;
  const maxY = maxAbsY;

  const toX = (rx) => ((rx - minX) / Math.max(1, maxX - minX)) * (W - padX * 2) + padX;
  const toY = (ry) => ((ry - minY) / Math.max(1, maxY - minY)) * (H - padY * 2) + padY;
  const pxPerX = (W - padX * 2) / Math.max(1, maxX - minX);
  const pxPerY = (H - padY * 2) / Math.max(1, maxY - minY);

  const cov = state.selectedCov;
  const play = state.selectedPlay;
  el.diagramLabel.textContent = `${play} vs ${cov}`;
  svg.setAttribute(
    "aria-label",
    `Pre-snap telestrator diagram for ${data.label || data.name}: ${offRaw.length} offensive O markers and ${defRaw.length} defensive X markers showing ${play} versus ${cov}.`
  );

  // Defs: turf mowing stripe gradient, hatch pattern, arrowheads
  const defs = createSvgEl("defs");

  const hatchBlue = createSvgEl("pattern", {
    id: "zoneHatchDeep",
    width: 8,
    height: 8,
    patternUnits: "userSpaceOnUse",
    patternTransform: "rotate(45)",
  });
  hatchBlue.appendChild(createSvgEl("rect", { width: 8, height: 8, fill: "rgba(110, 193, 255, 0.12)" }));
  hatchBlue.appendChild(createSvgEl("line", { x1: 0, y1: 0, x2: 0, y2: 8, stroke: "rgba(110, 193, 255, 0.34)", "stroke-width": 1.6 }));
  defs.appendChild(hatchBlue);

  const hatchChalk = createSvgEl("pattern", {
    id: "zoneHatchUnder",
    width: 8,
    height: 8,
    patternUnits: "userSpaceOnUse",
    patternTransform: "rotate(-45)",
  });
  hatchChalk.appendChild(createSvgEl("rect", { width: 8, height: 8, fill: "rgba(244, 241, 230, 0.08)" }));
  hatchChalk.appendChild(createSvgEl("line", { x1: 0, y1: 0, x2: 0, y2: 8, stroke: "rgba(244, 241, 230, 0.25)", "stroke-width": 1.4 }));
  defs.appendChild(hatchChalk);

  const mkArrow = (id, color) => {
    const m = createSvgEl("marker", {
      id,
      viewBox: "0 0 10 10",
      refX: 8,
      refY: 5,
      markerWidth: 6,
      markerHeight: 6,
      orient: "auto-start-reverse",
    });
    m.appendChild(createSvgEl("path", { d: "M 0 1.2 L 9.2 5 L 0 8.8 z", fill: color }));
    return m;
  };
  defs.appendChild(mkArrow("arrowMarker", "#FFD400"));
  defs.appendChild(mkArrow("arrowAlert", "#FF6B4A"));
  defs.appendChild(mkArrow("arrowDim", "#B9C2B4"));
  svg.appendChild(defs);

  // Turf background with subtle mowing bands
  svg.appendChild(createSvgEl("rect", { x: 0, y: 0, width: W, height: H, fill: "#0E3D24" }));
  const stripeStart = Math.floor(minX / 5) * 5;
  for (let yx = stripeStart; yx <= maxX + 5; yx += 5) {
    const sx1 = Math.max(0, toX(yx));
    const sx2 = Math.min(W, toX(yx + 5));
    if (Math.abs(Math.round(yx / 5)) % 2 === 0 && sx2 > sx1) {
      svg.appendChild(createSvgEl("rect", {
        x: sx1.toFixed(1),
        y: 0,
        width: (sx2 - sx1).toFixed(1),
        height: H,
        fill: "#17603A",
        opacity: "0.7",
      }));
    }
  }

  // Sidelines
  svg.appendChild(createSvgEl("line", { x1: 0, y1: 18, x2: W, y2: 18, stroke: "rgba(244,241,230,0.45)", "stroke-width": 2 }));
  svg.appendChild(createSvgEl("line", { x1: 0, y1: H - 18, x2: W, y2: H - 18, stroke: "rgba(244,241,230,0.45)", "stroke-width": 2 }));

  // Yard lines every 5 + hash marks
  const hashY1 = H * 0.36;
  const hashY2 = H * 0.64;
  for (let yx = stripeStart - 5; yx <= maxX + 5; yx += 5) {
    const px = toX(yx);
    if (px < 12 || px > W - 12) continue;
    const isLOS = yx === 0;
    svg.appendChild(createSvgEl("line", {
      x1: px.toFixed(1),
      y1: 18,
      x2: px.toFixed(1),
      y2: H - 18,
      stroke: isLOS ? "#6EC1FF" : "rgba(244,241,230,0.28)",
      "stroke-width": isLOS ? 2.5 : 1,
      "stroke-dasharray": isLOS ? "8 4" : "none",
    }));
    if (state.layers.labels && !isLOS) {
      const lbl = createSvgEl("text", {
        x: px.toFixed(1),
        y: H - 5,
        fill: "rgba(244,241,230,0.58)",
        "font-family": "IBM Plex Mono, monospace",
        "font-size": 10,
        "text-anchor": "middle",
      });
      lbl.textContent = yx > 0 ? `+${yx}` : `${yx}`;
      svg.appendChild(lbl);
    }
  }

  // Individual 1-yard hash ticks
  for (let yx = Math.ceil(minX); yx <= Math.floor(maxX); yx += 1) {
    const px = toX(yx);
    if (px < 16 || px > W - 16) continue;
    [hashY1, hashY2, 22, H - 22].forEach((hy) => {
      svg.appendChild(createSvgEl("line", {
        x1: px.toFixed(1),
        y1: (hy - 3).toFixed(1),
        x2: px.toFixed(1),
        y2: (hy + 3).toFixed(1),
        stroke: "rgba(244,241,230,0.34)",
        "stroke-width": 1,
      }));
    });
  }

  // LOS Label & Offense Direction Arrow
  const losX = toX(0);
  if (state.layers.labels) {
    const losTag = createSvgEl("text", {
      x: losX.toFixed(1),
      y: 12,
      fill: "#6EC1FF",
      "font-family": "IBM Plex Mono, monospace",
      "font-size": 10,
      "font-weight": "500",
      "text-anchor": "middle",
    });
    losTag.textContent = "LOS";
    svg.appendChild(losTag);

    const dirG = createSvgEl("g", { opacity: "0.78" });
    const dx1 = Math.max(20, losX - 58);
    const dx2 = Math.min(W - 20, losX - 16);
    if (dx2 - dx1 > 20) {
      appendArrowPath(dirG, dx1, 36, dx2, 36, "#F4F1E6", 1.5, "arrowDim");
      const dt = createSvgEl("text", {
        x: ((dx1 + dx2) / 2).toFixed(1),
        y: 30,
        fill: "#F4F1E6",
        "font-family": "IBM Plex Mono, monospace",
        "font-size": 9,
        "text-anchor": "middle",
      });
      dt.textContent = "OFFENSE →";
      dirG.appendChild(dt);
      svg.appendChild(dirG);
    }
  }

  // Classify offense coords roughly for routes
  const offPts = offRaw.map(([rx, ry]) => [rx, ry, toX(rx), toY(ry)]);
  const defPts = defRaw.map(([rx, ry]) => [rx, ry, toX(rx), toY(ry)]);
  const sortedOff = [...offPts].sort((a, b) => a[1] - b[1]);
  const olOff = sortedOff.filter(([rx, ry]) => rx >= -2.2 && Math.abs(ry) <= 4.0);
  const olSet = new Set(olOff);
  const backOff = sortedOff.filter((p) => !olSet.has(p) && p[0] < -2.2 && Math.abs(p[1]) <= 4.5);
  const backSet = new Set(backOff);
  const skillOff = sortedOff.filter((p) => !olSet.has(p) && !backSet.has(p));

  const maxDefX = defRaw.length ? Math.max(...defRaw.map((p) => p[0])) : 10;
  const deepX = Math.max(8.5, Math.min(maxX - 3.0, maxDefX + 1.2));
  const underX = Math.max(3.5, Math.min(5.8, deepX * 0.45));
  const zSpan = Math.max(6.2, maxAbsY * 0.7);
  const dRx = Math.min(56, Math.max(26, 2.5 * pxPerX));
  const dRy = Math.min(56, Math.max(22, zSpan * 0.30 * pxPerY));
  const uRx = Math.min(36, Math.max(18, 1.7 * pxPerX));
  const uRy = Math.min(34, Math.max(16, zSpan * 0.22 * pxPerY));

  // Layer 1: Coverage Zones
  if (state.layers.zones) {
    const zGroup = createSvgEl("g", { class: "layer-zones" });
    const addZone = (cx, cy, rx, ry, isDeep, lbl) => {
      zGroup.appendChild(createSvgEl("ellipse", {
        cx: cx.toFixed(1),
        cy: cy.toFixed(1),
        rx: rx.toFixed(1),
        ry: ry.toFixed(1),
        fill: isDeep ? "url(#zoneHatchDeep)" : "url(#zoneHatchUnder)",
        stroke: isDeep ? "rgba(110, 193, 255, 0.75)" : "rgba(244, 241, 230, 0.42)",
        "stroke-width": 1.3,
        "stroke-dasharray": isDeep ? "none" : "4 3",
      }));
      if (state.layers.labels && lbl) {
        const t = createSvgEl("text", {
          x: cx.toFixed(1),
          y: (cy + 3).toFixed(1),
          fill: isDeep ? "rgba(110, 193, 255, 0.9)" : "rgba(244, 241, 230, 0.65)",
          "font-family": "IBM Plex Mono, monospace",
          "font-size": 9,
          "text-anchor": "middle",
        });
        t.textContent = lbl;
        zGroup.appendChild(t);
      }
    };

    const addManLinks = (defsList) => {
      defsList.forEach(([, , dx, dy], idx) => {
        const tgt = skillOff[idx];
        if (!tgt) return;
        zGroup.appendChild(createSvgEl("line", {
          x1: dx.toFixed(1),
          y1: dy.toFixed(1),
          x2: tgt[2].toFixed(1),
          y2: tgt[3].toFixed(1),
          stroke: "rgba(255, 107, 74, 0.78)",
          "stroke-width": 1.5,
          "stroke-dasharray": "4 4",
        }));
      });
    };

    if (cov === "Cover-3") {
      [-zSpan * 0.72, 0, zSpan * 0.72].forEach((y, i) => addZone(toX(deepX), toY(y), dRx, dRy, true, ["1/3", "1/3", "1/3"][i]));
      [-zSpan * 0.7, -zSpan * 0.24, zSpan * 0.24, zSpan * 0.7].forEach((y) => addZone(toX(underX), toY(y), uRx, uRy, false, "FLAT/HK"));
    } else if (cov === "Cover-2") {
      [-zSpan * 0.5, zSpan * 0.5].forEach((y) => addZone(toX(deepX), toY(y), dRx, dRy * 1.25, true, "1/2"));
      [-zSpan * 0.75, -zSpan * 0.37, 0, zSpan * 0.37, zSpan * 0.75].forEach((y) => addZone(toX(underX), toY(y), uRx * 0.9, uRy * 0.9, false, "UNDER"));
    } else if (cov === "Quarters") {
      [-zSpan * 0.78, -zSpan * 0.26, zSpan * 0.26, zSpan * 0.78].forEach((y) => addZone(toX(deepX), toY(y), dRx * 0.9, dRy * 0.85, true, "1/4"));
      [-zSpan * 0.5, 0, zSpan * 0.5].forEach((y) => addZone(toX(underX), toY(y), uRx, uRy, false, "HOOK"));
    } else if (cov === "Cover-6") {
      addZone(toX(deepX), toY(-zSpan * 0.55), dRx, dRy * 1.15, true, "1/2");
      [zSpan * 0.25, zSpan * 0.75].forEach((y) => addZone(toX(deepX), toY(y), dRx * 0.9, dRy * 0.85, true, "1/4"));
      [-zSpan * 0.55, 0, zSpan * 0.55].forEach((y) => addZone(toX(underX), toY(y), uRx, uRy, false, "UNDER"));
    } else if (cov === "Cover-1") {
      addZone(toX(deepX), toY(0), dRx, dRy * 1.15, true, "FS");
      addZone(toX(underX), toY(0), uRx, uRy, false, "HOLE");
      const manDefs = defPts.filter(([rx]) => rx < deepX - 1).slice(0, skillOff.length);
      addManLinks(manDefs);
    } else if (cov === "Cover-0") {
      const blitzers = [...defPts].sort((a, b) => a[0] - b[0]).slice(0, 5);
      blitzers.forEach(([, , dx, dy]) => {
        appendArrowPath(zGroup, dx, dy, toX(-1.5), dy, "#FF6B4A", 2.0, "arrowAlert");
      });
      const covDefs = [...defPts].sort((a, b) => b[0] - a[0]).slice(0, skillOff.length);
      addManLinks(covDefs);
    }
    svg.appendChild(zGroup);
  }

  // Layer 2: Offensive Routes
  if (state.layers.routes) {
    const rGroup = createSvgEl("g", { class: "layer-routes" });
    const clampY = (y) => Math.max(minY + 1.5, Math.min(maxY - 1.5, y));
    const routeCol = "#FFD400";

    if (play === "Deep Pass") {
      skillOff.forEach(([rx, ry, sx, sy], idx) => {
        if (idx === 0 || idx === skillOff.length - 1) {
          appendArrowPath(rGroup, sx, sy, toX(Math.min(maxX - 1.2, 14)), sy, routeCol, 2.3, "arrowMarker");
        } else {
          const postY = clampY(ry < 0 ? ry + 3.5 : ry - 3.5);
          const stemX = toX(Math.min(maxX - 5, 7.5));
          rGroup.appendChild(createSvgEl("line", {
            x1: sx.toFixed(1),
            y1: sy.toFixed(1),
            x2: stemX.toFixed(1),
            y2: sy.toFixed(1),
            stroke: routeCol,
            "stroke-width": 2.2,
          }));
          appendArrowPath(rGroup, stemX, sy, toX(Math.min(maxX - 1.2, 13.5)), toY(postY), routeCol, 2.2, "arrowMarker");
        }
      });
    } else if (play === "Short Pass") {
      skillOff.forEach(([rx, ry, sx, sy], idx) => {
        if (idx % 2 === 0) {
          const slantY = clampY(ry < 0 ? ry + 3.5 : ry - 3.5);
          appendArrowPath(rGroup, sx, sy, toX(6.0), toY(slantY), routeCol, 2.2, "arrowMarker");
        } else {
          const outY = clampY(ry < 0 ? ry - 2.6 : ry + 2.6);
          const brkX = toX(4.5);
          rGroup.appendChild(createSvgEl("line", {
            x1: sx.toFixed(1),
            y1: sy.toFixed(1),
            x2: brkX.toFixed(1),
            y2: sy.toFixed(1),
            stroke: routeCol,
            "stroke-width": 2.2,
          }));
          appendArrowPath(rGroup, brkX, sy, brkX, toY(outY), routeCol, 2.2, "arrowMarker");
        }
      });
    } else if (play === "Play Action Pass") {
      backOff.forEach(([rx, ry, sx, sy]) => {
        appendArrowPath(rGroup, sx, sy, toX(0.5), toY(clampY(ry + 1.2)), "#B9C2B4", 2.0, "arrowDim");
      });
      skillOff.forEach(([rx, ry, sx, sy]) => {
        const crossY = clampY(ry < 0 ? ry + 5.0 : ry - 5.0);
        appendArrowPath(rGroup, sx, sy, toX(Math.min(maxX - 1.4, 11.5)), toY(crossY), routeCol, 2.3, "arrowMarker");
      });
    } else if (play === "Inside Run") {
      const runner = backOff[backOff.length - 1] || sortedOff[Math.floor(sortedOff.length / 2)];
      if (runner) {
        appendArrowPath(rGroup, runner[2], runner[3], toX(6.0), toY(0.4), routeCol, 3.2, "arrowMarker");
      }
    } else if (play === "Outside Run") {
      const runner = backOff[backOff.length - 1] || sortedOff[Math.floor(sortedOff.length / 2)];
      if (runner) {
        const edgeY = clampY(zSpan * 0.65);
        rGroup.appendChild(createSvgEl("line", {
          x1: runner[2].toFixed(1),
          y1: runner[3].toFixed(1),
          x2: toX(-1.5).toFixed(1),
          y2: toY(edgeY * 0.75).toFixed(1),
          stroke: routeCol,
          "stroke-width": 3.0,
        }));
        appendArrowPath(rGroup, toX(-1.5), toY(edgeY * 0.75), toX(6.5), toY(edgeY), routeCol, 3.2, "arrowMarker");
      }
    }
    svg.appendChild(rGroup);
  }

  // Layer 3: Players — O for offense (--marker), X for defense (--chalk)
  const pGroup = createSvgEl("g", { class: "layer-players" });
  offPts.forEach(([, , px, py]) => {
    pGroup.appendChild(createSvgEl("circle", {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: 8.5,
      fill: "#0B0F0C",
      stroke: "#FFD400",
      "stroke-width": 2.4,
    }));
    const t = createSvgEl("text", {
      x: px.toFixed(1),
      y: (py + 3.5).toFixed(1),
      fill: "#FFD400",
      "font-family": "IBM Plex Mono, monospace",
      "font-size": 10,
      "font-weight": "700",
      "text-anchor": "middle",
    });
    t.textContent = "O";
    pGroup.appendChild(t);
  });

  defPts.forEach(([, , px, py]) => {
    const r = 6.2;
    pGroup.appendChild(createSvgEl("circle", {
      cx: px.toFixed(1),
      cy: py.toFixed(1),
      r: 9,
      fill: "rgba(11, 15, 12, 0.75)",
      stroke: "rgba(244, 241, 230, 0.25)",
      "stroke-width": 1,
    }));
    pGroup.appendChild(createSvgEl("line", {
      x1: (px - r).toFixed(1),
      y1: (py - r).toFixed(1),
      x2: (px + r).toFixed(1),
      y2: (py + r).toFixed(1),
      stroke: "#F4F1E6",
      "stroke-width": 2.5,
      "stroke-linecap": "round",
    }));
    pGroup.appendChild(createSvgEl("line", {
      x1: (px + r).toFixed(1),
      y1: (py - r).toFixed(1),
      x2: (px - r).toFixed(1),
      y2: (py + r).toFixed(1),
      stroke: "#F4F1E6",
      "stroke-width": 2.5,
      "stroke-linecap": "round",
    }));
  });
  svg.appendChild(pGroup);
}

/* Scorebug */
function renderScorebug(data) {
  const s = data.situation || {};
  const fb = BROADCAST_FALLBACK[data.name] || {};
  const isReal = data.source === "broadcast";

  const matchup = data.matchup || fb.matchup || (isReal ? "FOX BROADCAST" : "SYNTHETIC BDB");
  const gameDate = data.gameDate || fb.gameDate || (isReal ? "DEC 27, 2026" : "HELD-OUT");
  const downDist = `${fmtOrdinal(s.down || 1)} & ${s.yardsToGo ?? 10}`;
  const clock = fb.clockDisplay || fmtClockFromSeconds(s.gameSecondsRemaining);
  const yardlineText = data.yardlineLabel || fb.yardlineDisplay || (s.yardline100 != null ? `${s.yardline100} TO EZ` : "45 TO EZ");
  const yardlineIsDefault = !s.yardlineExtracted;
  const formText = data.formationTag || fb.formationTag || `${s.offenseFormation || "SHOTGUN"} ${s.receiverAlignment || "2×2"}`.trim();
  const formIsDefault = !isReal && !data.formationTag;

  const yardSpan = yardlineIsDefault
    ? `<span class="sbDefault" title="Default placeholder yardline (not extracted from frame)">${escapeHtml(yardlineText)}</span>`
    : `<span>${escapeHtml(yardlineText)}</span>`;

  const formSpan = formIsDefault
    ? `<span class="sbDefault" title="Inferred default formation metadata">${escapeHtml(formText)}</span>`
    : `<span>${escapeHtml(formText)}</span>`;

  const badge = isReal
    ? `<span class="sbBadge sbBadgeReal">REAL · FOX</span>`
    : `<span class="sbBadge">SYNTHETIC</span>`;

  el.scorebugContent.innerHTML = [
    badge,
    `<span>${escapeHtml(matchup)}</span>`,
    `<span class="sbSep">·</span>`,
    `<span>${escapeHtml(gameDate)}</span>`,
    `<span class="sbSep">·</span>`,
    `<span>${escapeHtml(downDist)}</span>`,
    `<span class="sbSep">·</span>`,
    `<span>${escapeHtml(clock)}</span>`,
    `<span class="sbSep">·</span>`,
    yardSpan,
    `<span class="sbSep">·</span>`,
    formSpan,
  ].join(" ");

  const countStatus = `${data.nOffense}v${data.nDefense}`;
  const extraParts = [countStatus];
  if (data.broadcast) extraParts.push(data.broadcast);
  if (data.venue) extraParts.push(data.venue);
  if (data.finalScore) extraParts.push(`Final ${data.finalScore}`);
  if (s.posWinProb != null) extraParts.push(`WP ${Math.round(s.posWinProb * 100)}%`);
  el.scorebugMeta.textContent = extraParts.join(" · ");
}

/* Play Rail Filmstrip */
function renderPlayRail() {
  const realPlays = state.plays.map((p, idx) => ({ p, idx })).filter(({ p }) => p.source === "broadcast");
  const synthPlays = state.plays.map((p, idx) => ({ p, idx })).filter(({ p }) => p.source !== "broadcast");

  const buildGroup = (title, items) => {
    if (!items.length) return "";
    const cards = items.map(({ p, idx }) => {
      const thumb = p.thumbPath || p.framePath || p.overlayPath || "";
      const isCur = idx === state.currentIndex;
      const isExact = p.nOffense === 11 && p.nDefense === 11;
      const countCls = isExact ? "railCountOk" : "railCountWarn";
      const s = p.situation || {};
      const dd = `${s.down || "?"}&${s.yardsToGo ?? "?"}`;
      const shortTitle = (p.label || p.name || "").replace("TEN @ LV · ", "");
      return `
        <button type="button" class="railItem" data-idx="${idx}" aria-current="${isCur ? "true" : "false"}">
          <img class="railThumb" src="${escapeHtml(thumb)}" alt="" loading="lazy" />
          <span class="railInfo">
            <span class="railTitle">${escapeHtml(shortTitle)}</span>
            <span class="railMeta">
              <span>${escapeHtml(dd)}</span>
              <span class="${countCls}">${p.nOffense}v${p.nDefense}</span>
            </span>
          </span>
        </button>
      `;
    }).join("");
    return `
      <div class="railGroup">
        <div class="railGroupTitle"><span>${title}</span><span>${items.length}</span></div>
        <div class="railList">${cards}</div>
      </div>
    `;
  };

  el.playRailList.innerHTML =
    buildGroup("REAL", realPlays) +
    buildGroup("SYNTHETIC", synthPlays);

  el.playRailList.querySelectorAll(".railItem").forEach((btn) => {
    btn.addEventListener("click", () => {
      renderPlay(Number(btn.dataset.idx));
    });
  });
}

/* Call Card (Answer First) */
function renderCallCard(data) {
  const look = data.defensiveLook || {};
  const [covName, covProb] = getTopEntry(look.coverage);
  const [shellName, shellProb] = getTopEntry(look.shell);
  const [mzName, mzProb] = getTopEntry(look.manZone);
  const [blitzName, blitzProb] = getTopEntry(look.blitz);
  const passProb = Number(data.runPass?.Pass || 0);
  const runProb = Math.max(0, 1 - passProb);
  const rpCall = passProb >= runProb ? "Pass" : "Run";
  const rpProb = Math.max(passProb, runProb);

  const covBase = getBaseRate(data, "coverage");
  const covDelta = (covProb - covBase.rate) * 100;
  const covDeltaStr = `${covDelta >= 0 ? "+" : ""}${covDelta.toFixed(1)} pp vs base`;

  el.callCardSource.textContent = data.source === "broadcast" ? "REAL FRAME" : "SYNTHETIC";

  el.callHero.innerHTML = `
    <div>
      <div class="callHeroLabel">Predicted Coverage</div>
      <div class="callHeroValue">${escapeHtml(covName)}</div>
      <div class="callMiniSub">base ${(covBase.rate * 100).toFixed(1)}% · n=${covBase.n.toLocaleString()}</div>
    </div>
    <div>
      <div class="callHeroProb">${fmtPct(covProb)}</div>
      <div class="callHeroDelta ${covDelta < 0 ? "neg" : ""}">${covDeltaStr}</div>
    </div>
  `;

  const miniRows = [
    ["Shell", shellName, shellProb, getBaseRate(data, "shell")],
    ["Man / Zone", mzName, mzProb, getBaseRate(data, "manZone")],
    ["Blitz", blitzName, blitzProb, getBaseRate(data, "blitz")],
    ["Run / Pass", rpCall, rpProb, getBaseRate(data, "runPass")],
  ];

  el.callMiniGrid.innerHTML = miniRows.map(([lbl, name, prob, base]) => {
    const delta = (prob - base.rate) * 100;
    const dCls = delta >= 0 ? "deltaPos" : "deltaNeg";
    const dTxt = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pp`;
    return `
      <div class="callMiniCell">
        <span class="callMiniKey">${lbl}</span>
        <span class="callMiniVal">${escapeHtml(name)}</span>
        <span class="callMiniSub">${fmtPct(prob)} · <span class="${dCls}">${dTxt}</span> (base ${(base.rate * 100).toFixed(1)}%, n=${base.n.toLocaleString()})</span>
      </div>
    `;
  }).join("");
}

/* Actual Outcome Card (Real broadcast frames only) */
function renderActualOutcomeCard(data) {
  if (data.source !== "broadcast") {
    el.actualOutcomeCard.hidden = true;
    return;
  }
  el.actualOutcomeCard.hidden = false;
  const s = data.situation || {};
  const fb = BROADCAST_FALLBACK[data.name] || {};
  const actualPlay = data.actualPlay || s.actualPlay || "";
  const actualResult = data.actualResult || s.actualResult || "";
  const nextPlay = data.nextPlay || s.nextPlay || "";
  const covGT = data.coverageGroundTruth || s.coverageGroundTruth || fb.coverageGroundTruth || "Not charted in public PBP";

  el.actualOutcomeBody.innerHTML = `
    <div class="outcomeRow">
      <span class="outcomeKey">Play called</span>
      <span class="outcomeVal ${actualPlay ? "" : "outcomeMuted"}">${escapeHtml(actualPlay || "Pending PBP export")}</span>
    </div>
    <div class="outcomeRow">
      <span class="outcomeKey">Result</span>
      <span class="outcomeVal ${actualResult ? "" : "outcomeMuted"}">${escapeHtml(actualResult || "Pending PBP export")}</span>
    </div>
    <div class="outcomeRow">
      <span class="outcomeKey">Next play</span>
      <span class="outcomeVal ${nextPlay ? "" : "outcomeMuted"}">${escapeHtml(nextPlay || "Pending PBP export")}</span>
    </div>
    <div class="outcomeRow">
      <span class="outcomeKey">Coverage</span>
      <span class="outcomeVal outcomeMuted">${escapeHtml(covGT)}</span>
    </div>
  `;
}

/* ProbBars with base-rate vertical tick; Coverage = Top 5 + explicit Other summing to 100.0% */
function renderProbBars(data) {
  const look = data.defensiveLook || {};
  const specs = [
    { key: "coverage", title: "Coverage", probs: look.coverage, topN: 5, includeOther: true },
    { key: "shell", title: "Shell", probs: look.shell, topN: 3, includeOther: false },
    { key: "manZone", title: "Man / Zone", probs: look.manZone, topN: 3, includeOther: false },
    { key: "blitz", title: "Blitz", probs: look.blitz, topN: 2, includeOther: false },
    { key: "runBox", title: "Run Box", probs: look.runBox, topN: 3, includeOther: false },
    { key: "runFront", title: "Run Front", probs: look.runFront, topN: 3, includeOther: false },
  ];

  el.probBarsWrap.innerHTML = specs.map((spec) => {
    const entries = Object.entries(spec.probs || {}).sort((a, b) => b[1] - a[1]);
    if (!entries.length) return "";
    const base = getBaseRate(data, spec.key);
    const basePct = Math.max(0, Math.min(100, base.rate * 100));

    let rows = [];
    if (spec.includeOther) {
      const nonOther = entries.filter(([k]) => k !== "Other");
      const top5 = nonOther.slice(0, spec.topN);
      const topSumRaw = top5.reduce((acc, [, v]) => acc + Number(v || 0), 0);
      const otherRaw = Math.max(0, entries.reduce((acc, [, v]) => acc + Number(v || 0), 0) - topSumRaw);
      rows = top5.map(([k, v], i) => ({ name: k, val: v, isTop: i === 0, isOther: false }));
      rows.push({ name: "Other", val: otherRaw, isTop: false, isOther: true });

      // Ensure displayed percentages sum cleanly to 100.0%
      const rounded = rows.map((r) => Number((r.val * 100).toFixed(1)));
      const diff = Number((100 - rounded.reduce((a, b) => a + b, 0)).toFixed(1));
      rounded[rounded.length - 1] = Math.max(0, Number((rounded[rounded.length - 1] + diff).toFixed(1)));
      rows.forEach((r, i) => { r.pctDisplay = rounded[i]; });
    } else {
      rows = entries.slice(0, spec.topN).map(([k, v], i) => ({
        name: k,
        val: v,
        isTop: i === 0,
        isOther: k === "Other",
        pctDisplay: Number((v * 100).toFixed(1)),
      }));
    }

    const totalShown = spec.includeOther
      ? rows.reduce((a, r) => a + r.pctDisplay, 0).toFixed(1)
      : null;

    const barsHtml = rows.map((r) => {
      const width = Math.max(0, Math.min(100, r.pctDisplay));
      const rowCls = `probBarRow${r.isTop ? " isTop" : ""}${r.isOther ? " isOther" : ""}`;
      return `
        <div class="${rowCls}">
          <div class="probBarHead">
            <span>${escapeHtml(r.name)}</span>
            <span>${r.pctDisplay.toFixed(1)}%</span>
          </div>
          <div class="probBarTrack">
            <div class="probBarFill" style="width:${width.toFixed(1)}%"></div>
            <span class="baseTick" style="left:${basePct.toFixed(1)}%" title="Majority base rate: ${basePct.toFixed(1)}% (n=${base.n.toLocaleString()})"></span>
          </div>
        </div>
      `;
    }).join("");

    return `
      <div class="probGroup">
        <div class="probGroupHead">
          <span class="probGroupTitle">${spec.title}</span>
          <span class="probGroupMeta">base ${basePct.toFixed(1)}% · n=${base.n.toLocaleString()}</span>
        </div>
        ${barsHtml}
        ${totalShown ? `<div class="probSumNote">Top 5 + Other = ${totalShown}%</div>` : ""}
      </div>
    `;
  }).join("");
}

/* Ranked Plays — Diverging EPA around labeled zero, real <button> rows */
function renderRankedPlays(data) {
  const plays = data.rankedPlays || [];
  if (!plays.length) {
    el.rankedPlaysList.innerHTML = `<div class="monoTag">No ranked play data.</div>`;
    return;
  }
  const minVal = -0.35;
  const maxVal = 0.65;
  const span = maxVal - minVal;
  const toPct = (v) => Math.max(0, Math.min(100, ((v - minVal) / span) * 100));
  const zeroPct = toPct(0);

  const axisHead = `<div class="epaAxisLegend"><span>${minVal.toFixed(2)}</span><span>0.00 EPA</span><span>+${maxVal.toFixed(2)}</span></div>`;

  const rowsHtml = plays.map((p, i) => {
    const epa = Number(p.expectedEpa || 0);
    const std = Number(p.uncertaintyStd || 0);
    const isPos = epa >= 0;
    const barLeft = isPos ? zeroPct : toPct(epa);
    const barRight = isPos ? toPct(epa) : zeroPct;
    const barWidth = Math.max(0.8, barRight - barLeft);

    const wLeft = toPct(epa - std);
    const wRight = toPct(epa + std);
    const wWidth = Math.max(1, wRight - wLeft);
    const isSel = p.playType === state.selectedPlay;
    const sign = epa >= 0 ? "+" : "";

    return `
      <button type="button" class="rankedBtn" data-play="${escapeHtml(p.playType)}" aria-pressed="${isSel ? "true" : "false"}">
        <div class="rankedRowTop">
          <span class="rankedName"><span class="rankedRank">${i + 1}.</span>${escapeHtml(p.playType)}</span>
          <span class="rankedEpa ${isPos ? "pos" : "neg"}">${sign}${epa.toFixed(3)} EPA</span>
        </div>
        <div class="epaTrack" aria-hidden="true">
          <span class="epaZeroLine" style="left:${zeroPct.toFixed(1)}%"></span>
          <span class="epaBar ${isPos ? "pos" : "neg"}" style="left:${barLeft.toFixed(1)}%;width:${barWidth.toFixed(1)}%"></span>
          <span class="epaWhisker" style="left:${wLeft.toFixed(1)}%;width:${wWidth.toFixed(1)}%"></span>
          <span class="epaWhiskerCap" style="left:${wLeft.toFixed(1)}%"></span>
          <span class="epaWhiskerCap" style="left:${wRight.toFixed(1)}%"></span>
        </div>
        <div class="epaStdText">± ${std.toFixed(3)} EPA uncertainty · key ${i + 1}</div>
      </button>
    `;
  }).join("");

  el.rankedPlaysList.innerHTML = axisHead + rowsHtml;

  el.rankedPlaysList.querySelectorAll(".rankedBtn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedPlay = btn.dataset.play;
      updateRankedSelection();
      renderSvgDiagram();
      writeHashState();
    });
  });
}

function updateRankedSelection() {
  el.rankedPlaysList.querySelectorAll(".rankedBtn").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.play === state.selectedPlay ? "true" : "false");
  });
}

/* Coverage Radio Chips */
function renderCoverageChips() {
  el.covChips.innerHTML = COVERAGE_OPTIONS.map((cov) => {
    const isSel = cov === state.selectedCov;
    const isPred = cov === state.predictedCov;
    const dot = isPred ? `<span class="covChipDot" title="Model top predicted coverage"></span>` : "";
    return `
      <label class="covChip ${isSel ? "isSelected" : ""}">
        <input type="radio" name="coverageOverlay" value="${escapeHtml(cov)}" ${isSel ? "checked" : ""} />
        ${dot}<span>${escapeHtml(cov)}</span>
      </label>
    `;
  }).join("");

  el.covChips.querySelectorAll('input[type="radio"]').forEach((input) => {
    input.addEventListener("change", () => {
      state.selectedCov = input.value;
      updateCoverageChipClasses();
      renderSvgDiagram();
      writeHashState();
    });
  });
}

function updateCoverageChipClasses() {
  el.covChips.querySelectorAll(".covChip").forEach((lbl) => {
    const input = lbl.querySelector("input");
    const active = input && input.value === state.selectedCov;
    if (input) input.checked = active;
    lbl.classList.toggle("isSelected", Boolean(active));
  });
}

/* Evidence Drawer */
function renderEvidence(data) {
  const ev = data.evidence || {};
  const sc = ev.stageConfidences || {};
  const dc = ev.defenseConfidences || {};
  const errLabel = ev.mappingErrLabel || "2.877 yd mean / 6.312 yd p90";

  const rows = [
    ["Detected counts", ev.countsText || `${data.nOffense} offense, ${data.nDefense} defense`],
    ["Mapping method", ev.mappingMethod ? `${ev.mappingMethod} (${errLabel})` : errLabel],
    ["Detect / Field / Form", `${fmtPct(sc.detect)} / ${fmtPct(sc.fieldMap)} / ${fmtPct(sc.formation)}`],
    ["Shell / Man-Zone", `${fmtPct(dc.shell)} / ${fmtPct(dc.manZone)}`],
    ["Coverage / Blitz", `${fmtPct(dc.coverage)} / ${fmtPct(dc.blitz)}`],
    ["Play value conf", fmtPct(sc.recommend)],
  ];
  el.evidenceList.innerHTML = rows.map(([k, v]) => `
    <div class="evItem"><span class="evKey">${escapeHtml(k)}</span><span class="evVal">${escapeHtml(v)}</span></div>
  `).join("");

  const vs = state.visionSummary || {};
  const gapRows = [
    ["Set A exact 11v11", `${((vs.setA_exact11v11Share ?? 0.3243) * 100).toFixed(2)}% (12/${vs.setA_evaluatedPlays || 37})`],
    ["Set A homography err", `${vs.setA_mappingErrorMeanYards ?? 2.877} yd mean / ${vs.setA_mappingErrorP90Yards ?? 6.312} yd p90`],
    ["Vision gap (22 DB)", "59.09% (13/22 · Wilson CI 39–77%)"],
    ["Shell (true → vision)", `${fmtPct(vs.downstream_shellAcc_truePos ?? 0.6818)} → ${fmtPct(vs.downstream_shellAcc_visionPos ?? 0.5909)}`],
    ["Man/Zone (true → vision)", `${fmtPct(vs.downstream_manZoneAcc_truePos ?? 0.6364)} → ${fmtPct(vs.downstream_manZoneAcc_visionPos ?? 0.5909)}`],
    ["Blitz (true → vision)", `${fmtPct(vs.downstream_blitzAcc_truePos ?? 0.6364)} → ${fmtPct(vs.downstream_blitzAcc_visionPos ?? 0.5)}`],
  ];
  el.visionGapList.innerHTML = gapRows.map(([k, v]) => `
    <div class="evItem"><span class="evKey">${escapeHtml(k)}</span><span class="evVal">${escapeHtml(v)}</span></div>
  `).join("");

  el.drawerSummaryMeta.textContent = `${ev.mappingMethod || "hough-lines"} · ${errLabel}`;
}

/* Main Play Renderer */
function renderPlay(idx, opts = {}) {
  const data = state.plays[idx];
  if (!data) return;
  state.currentIndex = idx;
  state.currentData = data;

  const [topCovName] = getTopEntry(data.defensiveLook?.coverage);
  state.predictedCov = COVERAGE_OPTIONS.includes(topCovName) ? topCovName : "Cover-3";

  if (opts.cov && COVERAGE_OPTIONS.includes(opts.cov)) {
    state.selectedCov = opts.cov;
  } else {
    state.selectedCov = state.predictedCov;
  }

  if (opts.call && PLAY_OPTIONS.includes(opts.call)) {
    state.selectedPlay = opts.call;
  } else if (data.rankedPlays && data.rankedPlays.length > 0) {
    state.selectedPlay = data.rankedPlays[0].playType;
  }

  renderScorebug(data);
  renderPlayRail();

  // Keep active rail item scrolled into view smoothly (respecting reduced motion in CSS)
  const activeRail = el.playRailList.querySelector('[aria-current="true"]');
  if (activeRail && typeof activeRail.scrollIntoView === "function" && !opts.skipScroll) {
    activeRail.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  if (data.countWarning) {
    el.countWarning.hidden = false;
    el.countWarning.textContent = data.countWarning;
  } else {
    el.countWarning.hidden = true;
    el.countWarning.textContent = "";
  }

  // Frame image
  const imgSrc = data.framePath || data.overlayPath || "";
  el.overlayImg.src = imgSrc;
  el.overlayImg.alt = `Pre-snap broadcast frame for ${data.label || data.name}: ${data.nOffense} offense, ${data.nDefense} defense`;
  el.visionCaption.textContent = `${data.nPlayers} detected (${data.nOffense} offense, ${data.nDefense} defense) · ${data.nLines} yard lines`;

  // Run/Pass split
  const passBase = getBaseRate(data, "runPass");
  const passPctNum = Number(((data.runPass?.Pass || 0) * 100).toFixed(1));
  const runPctNum = Math.max(0, Number((100 - passPctNum).toFixed(1)));
  el.passPct.textContent = `${passPctNum.toFixed(1)}%`;
  el.runPct.textContent = `${runPctNum.toFixed(1)}%`;
  el.rpSplitPass.style.width = `${passPctNum.toFixed(1)}%`;
  el.rpSplitRun.style.width = `${runPctNum.toFixed(1)}%`;
  el.rpBaseTick.style.left = `${(passBase.rate * 100).toFixed(1)}%`;
  el.rpBaseTag.textContent = `base ${(passBase.rate * 100).toFixed(1)}% Pass`;
  el.rationaleList.innerHTML = (data.rationale || []).slice(0, 4).map((note) => `<li>${escapeHtml(note)}</li>`).join("");

  renderCallCard(data);
  renderActualOutcomeCard(data);
  renderProbBars(data);
  renderRankedPlays(data);
  renderCoverageChips();
  renderSvgDiagram();
  renderEvidence(data);

  if (!opts.skipHash) writeHashState();
}

function cycleCoverage() {
  const idx = COVERAGE_OPTIONS.indexOf(state.selectedCov);
  state.selectedCov = COVERAGE_OPTIONS[(idx + 1) % COVERAGE_OPTIONS.length];
  updateCoverageChipClasses();
  renderSvgDiagram();
  writeHashState();
}

function bindEvents() {
  el.prevBtn.addEventListener("click", () => {
    if (!state.plays.length) return;
    renderPlay((state.currentIndex - 1 + state.plays.length) % state.plays.length);
  });
  el.nextBtn.addEventListener("click", () => {
    if (!state.plays.length) return;
    renderPlay((state.currentIndex + 1) % state.plays.length);
  });

  document.querySelectorAll(".tabBtn").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view));
  });

  el.toggleZones.addEventListener("change", () => {
    state.layers.zones = el.toggleZones.checked;
    renderSvgDiagram();
  });
  el.toggleRoutes.addEventListener("change", () => {
    state.layers.routes = el.toggleRoutes.checked;
    renderSvgDiagram();
  });
  el.toggleLabels.addEventListener("change", () => {
    state.layers.labels = el.toggleLabels.checked;
    renderSvgDiagram();
  });

  el.runLocallyLink.addEventListener("click", (e) => {
    e.preventDefault();
    el.evidenceDrawer.open = true;
    const target = document.getElementById("run-locally");
    if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
  });

  el.copyDockerBtn.addEventListener("click", async () => {
    const cmd = el.dockerCmd.textContent.trim();
    try {
      await navigator.clipboard.writeText(cmd);
      el.copyStatus.textContent = "Copied Docker command.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(el.dockerCmd);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      el.copyStatus.textContent = "Selected command — press Ctrl/Cmd+C.";
    }
    setTimeout(() => { el.copyStatus.textContent = ""; }, 2600);
  });

  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select" || e.ctrlKey || e.metaKey || e.altKey) {
      return;
    }
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (state.plays.length) renderPlay((state.currentIndex - 1 + state.plays.length) % state.plays.length);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (state.plays.length) renderPlay((state.currentIndex + 1) % state.plays.length);
    } else if (e.key === "f" || e.key === "F") {
      setViewMode("frame");
    } else if (e.key === "d" || e.key === "D") {
      setViewMode("diagram");
    } else if (e.key === "s" || e.key === "S") {
      setViewMode("split");
    } else if (e.key === "c" || e.key === "C") {
      cycleCoverage();
    } else if (["1", "2", "3", "4", "5"].includes(e.key)) {
      const rankIdx = Number(e.key) - 1;
      const ranked = state.currentData?.rankedPlays || [];
      if (ranked[rankIdx]) {
        state.selectedPlay = ranked[rankIdx].playType;
        updateRankedSelection();
        renderSvgDiagram();
        writeHashState();
      }
    }
  });
}

async function init() {
  bindEvents();
  const initialHash = readHashState();
  setViewMode(VALID_VIEWS.includes(initialHash.view) ? initialHash.view : "diagram", false);

  try {
    const resp = await fetch("visualizer/data.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const payload = await resp.json();
    state.plays = payload.plays || [];
    state.visionSummary = payload.visionSummary || {};
    if (payload.baseRates && typeof payload.baseRates === "object") {
      state.baseRates = { ...DEFAULT_BASE_RATES, ...payload.baseRates };
    }

    if (!state.plays.length) {
      el.errorState.hidden = false;
      el.errorState.textContent = "No recorded plays found in visualizer/data.json.";
      return;
    }

    let startIdx = 0;
    if (initialHash.play) {
      const found = state.plays.findIndex(
        (p) => getPlaySlug(p) === initialHash.play || p.name === initialHash.play
      );
      if (found >= 0) startIdx = found;
    }

    renderPlay(startIdx, {
      call: initialHash.call,
      cov: initialHash.cov,
      skipScroll: true,
      skipHash: !initialHash.play,
    });
  } catch (err) {
    el.errorState.hidden = false;
    el.errorState.textContent = `Failed to load visualizer/data.json (${err.message}).`;
  }
}

init();
