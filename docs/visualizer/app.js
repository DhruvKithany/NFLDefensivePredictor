/* PRE-SNAP // Film Room — Static Engine Visualizer */
const COVERAGE_OPTIONS = ["Cover-0", "Cover-1", "Cover-2", "Cover-3", "Cover-6", "Quarters"];
const PLAY_OPTIONS = ["Deep Pass", "Play Action Pass", "Short Pass", "Inside Run", "Outside Run"];
const VALID_VIEWS = ["frame", "diagram", "split"];
const VALID_FILTERS = ["all", "real", "synthetic", "degraded"];

const PER_CLASS_BASE_RATES = {
  isPass: {
    n: 2532,
    rates: { Pass: 0.6058, Run: 0.3942 },
  },
  manZone: {
    n: 1534,
    rates: { Zone: 0.6975, Man: 0.2568, Other: 0.0456 },
  },
  coverage: {
    n: 1534,
    rates: {
      "Cover-3": 0.3292,
      "Cover-1": 0.2099,
      Quarters: 0.1525,
      "Cover-2": 0.1428,
      "Cover-6": 0.0730,
      Other: 0.0535,
      "Cover-0": 0.0391,
    },
  },
  blitz: {
    n: 1534,
    rates: { NoBlitz: 0.7269, Blitz: 0.2731 },
  },
  shell: {
    n: 1534,
    rates: { "Single-High": 0.5391, "Two-High": 0.3761, Other: 0.0847 },
  },
  runBox: {
    n: 998,
    rates: { "Light(<=6)": 0.5862, "Standard(7)": 0.2675, "Heavy(8+)": 0.1463 },
  },
  runFront: {
    n: 998,
    rates: { "4-Down": 0.5691, "5-Down": 0.2295, "3-Down": 0.2014 },
  },
};

const DEFAULT_BASE_RATES = {
  shell: { rate: 0.5391, n: 1534, label: "Single-High" },
  manZone: { rate: 0.6975, n: 1534, label: "Zone" },
  coverage: { rate: 0.3292, n: 1534, label: "Cover-3" },
  blitz: { rate: 0.7269, n: 1534, label: "NoBlitz" },
  runPass: { rate: 0.6058, n: 2532, label: "Pass" },
  isPass: { rate: 0.6058, n: 2532, label: "Pass" },
  runBox: { rate: 0.5862, n: 998, label: "Light(<=6)" },
  runFront: { rate: 0.5691, n: 998, label: "4-Down" },
};

const OUTCOME_SOURCE_LINKS = {
  espn: "https://www.espn.com/nfl/playbyplay/_/gameId/401873152",
  pfr: "https://www.pro-football-reference.com/boxscores/202612270rai.htm",
};

const RESERVED_HASHES = new Set(["", "top", "main", "main-content", "run-locally", "stagePanel"]);
const VALID_HASH_KEYS = new Set(["play", "call", "cov", "view", "filter"]);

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
  perClassBaseRates: PER_CLASS_BASE_RATES,
  buildSha: "",
  currentIndex: 0,
  selectedPlay: "Deep Pass",
  selectedCov: "Cover-3",
  predictedCov: "Cover-3",
  viewMode: "frame",
  userExplicitView: false,
  railFilter: "all",
  outcomeRevealed: false,
  transientNotice: "",
  transientNoticeTimer: null,
  exportStatusTimer: null,
  layers: {
    zones: true,
    routes: true,
    labels: true,
  },
  currentData: null,
};

const el = {
  playRailList: document.getElementById("playRailList"),
  railFilterCount: document.getElementById("railFilterCount"),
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
  frameNote: document.getElementById("frameNote"),
  callCardSource: document.getElementById("callCardSource"),
  callHero: document.getElementById("callHero"),
  verdictRow: document.getElementById("verdictRow"),
  verdictPill: document.getElementById("verdictPill"),
  verdictNote: document.getElementById("verdictNote"),
  callMiniGrid: document.getElementById("callMiniGrid"),
  actualOutcomeCard: document.getElementById("actualOutcomeCard"),
  actualOutcomeBody: document.getElementById("actualOutcomeBody"),
  revealOutcomeBtn: document.getElementById("revealOutcomeBtn"),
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
  exportPlayBtn: document.getElementById("exportPlayBtn"),
  exportStatus: document.getElementById("exportStatus"),
  viewEvidenceBtn: document.getElementById("viewEvidenceBtn"),
  stageCaption: document.getElementById("stageCaption"),
  evidenceDrawer: document.getElementById("evidenceDrawer"),
  evidenceList: document.getElementById("evidenceList"),
  visionGapList: document.getElementById("visionGapList"),
  drawerSummaryMeta: document.getElementById("drawerSummaryMeta"),
  buildShaLabel: document.getElementById("buildShaLabel"),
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
  return String(data.name || "").replace(/\.(jpg|jpeg|png|webp)$/i, "");
}

function getBaseRate(data, key) {
  const canonicalKey = key === "runPass" ? "isPass" : key;
  const dataRates = data && data.baseRates ? data.baseRates : {};
  const globalRates = state.baseRates || {};
  const fallback = DEFAULT_BASE_RATES[canonicalKey] || DEFAULT_BASE_RATES[key];
  const entry = dataRates[key] ?? dataRates[canonicalKey] ?? globalRates[key] ?? globalRates[canonicalKey] ?? fallback;
  if (typeof entry === "number") {
    return { rate: entry, n: fallback ? fallback.n : 0, label: fallback ? fallback.label : "" };
  }
  return entry || fallback;
}

function normalizeClassRatesEntry(raw, fallback) {
  if (!raw || typeof raw !== "object") return fallback || null;
  if (raw.rates && typeof raw.rates === "object") {
    return {
      n: Number.isFinite(Number(raw.n)) ? Number(raw.n) : (fallback ? fallback.n : 0),
      rates: raw.rates,
    };
  }
  // Support flat maps like { Pass: 0.6058, Run: 0.3942, n?: 2532 }
  const rates = {};
  for (const [k, v] of Object.entries(raw)) {
    if (k === "n" || k === "label") continue;
    const num = Number(v);
    if (Number.isFinite(num)) rates[k] = num;
  }
  if (!Object.keys(rates).length) return fallback || null;
  return {
    n: Number.isFinite(Number(raw.n)) ? Number(raw.n) : (fallback ? fallback.n : 0),
    rates,
  };
}

function getHeadClassRates(data, headKey) {
  const canonicalKey = headKey === "runPass" ? "isPass" : headKey;
  const fallback = PER_CLASS_BASE_RATES[canonicalKey] || null;
  const dataPerClass = data && data.perClassBaseRates ? data.perClassBaseRates : null;
  const globalPerClass = state.perClassBaseRates || null;
  const candidate =
    (dataPerClass && (dataPerClass[canonicalKey] || dataPerClass[headKey])) ||
    (globalPerClass && (globalPerClass[canonicalKey] || globalPerClass[headKey])) ||
    null;
  return normalizeClassRatesEntry(candidate, fallback);
}

function getClassBaseRate(data, headKey, className) {
  const head = getHeadClassRates(data, headKey);
  if (head && head.rates && Object.prototype.hasOwnProperty.call(head.rates, className)) {
    return { rate: Number(head.rates[className]), n: head.n, label: className };
  }
  const fallback = getBaseRate(data, headKey);
  return { rate: Number(fallback?.rate || 0), n: Number(fallback?.n || 0), label: className || fallback?.label || "" };
}

function getTopEntry(probs) {
  const entries = Object.entries(probs || {}).sort((a, b) => b[1] - a[1]);
  return entries[0] || ["—", 0];
}

function isMalformedHash(raw) {
  if (!raw || RESERVED_HASHES.has(raw)) return false;
  if (!raw.includes("=")) return true;
  try {
    const params = new URLSearchParams(raw);
    for (const key of params.keys()) {
      if (VALID_HASH_KEYS.has(key)) return false;
    }
    return true;
  } catch {
    return true;
  }
}

function readHashState() {
  const raw = window.location.hash.replace(/^#/, "");
  if (RESERVED_HASHES.has(raw) || isMalformedHash(raw)) return {};
  try {
    const params = new URLSearchParams(raw);
    return {
      play: params.get("play") || "",
      call: params.get("call") || "",
      cov: params.get("cov") || "",
      view: params.get("view") || "",
      filter: params.get("filter") || "",
    };
  } catch {
    return {};
  }
}

function getDefaultViewForPlay(data) {
  return data && data.source === "broadcast" ? "frame" : "diagram";
}

function writeHashState(mode = "replace") {
  if (!state.currentData) return;
  const params = new URLSearchParams();
  params.set("play", getPlaySlug(state.currentData));
  if (state.selectedPlay) params.set("call", state.selectedPlay);
  if (state.selectedCov) params.set("cov", state.selectedCov);
  if (state.railFilter && state.railFilter !== "all") {
    params.set("filter", state.railFilter);
  }
  const defaultView = getDefaultViewForPlay(state.currentData);
  if (state.userExplicitView && state.viewMode !== defaultView) {
    params.set("view", state.viewMode);
  }
  const nextHash = `#${params.toString()}`;
  if (window.location.hash === nextHash) return;
  if (mode === "push") {
    history.pushState(null, "", nextHash);
  } else {
    history.replaceState(null, "", nextHash);
  }
}

function findPlayIndex(playKey) {
  if (!playKey) return -1;
  return state.plays.findIndex((p) => getPlaySlug(p) === playKey || p.name === playKey);
}

function applyHashState() {
  if (!state.plays.length) return;
  const raw = window.location.hash.replace(/^#/, "");
  if (raw === "") {
    state.userExplicitView = false;
    state.railFilter = "all";
    renderPlay(0, { skipHash: true });
    return;
  }
  if (RESERVED_HASHES.has(raw)) return;
  if (isMalformedHash(raw)) {
    state.userExplicitView = false;
    state.railFilter = "all";
    renderPlay(0, { skipHash: true });
    writeHashState("replace");
    showTransientNotice("Unrecognized link hash — showing default play.");
    return;
  }
  const h = readHashState();
  state.railFilter = VALID_FILTERS.includes(h.filter) ? h.filter : "all";
  const hasExplicitView = VALID_VIEWS.includes(h.view);
  if (hasExplicitView) {
    state.userExplicitView = true;
    setViewMode(h.view, false);
  } else {
    state.userExplicitView = false;
  }

  const nextIdx = h.play ? findPlayIndex(h.play) : state.currentIndex;
  const invalidPlayHash = Boolean(h.play && nextIdx < 0);
  const hasValidPlay = Boolean(h.play && nextIdx >= 0);
  let reconciledFilter = false;
  if (
    hasValidPlay &&
    VALID_FILTERS.includes(h.filter) &&
    h.filter !== "all" &&
    !playMatchesFilter(state.plays[nextIdx], state.railFilter)
  ) {
    state.railFilter = "all";
    reconciledFilter = true;
  }
  const resolvedIdx = invalidPlayHash ? 0 : (nextIdx >= 0 ? nextIdx : state.currentIndex);
  const validCall = h.call && PLAY_OPTIONS.includes(h.call) ? h.call : "";
  const validCov = h.cov && COVERAGE_OPTIONS.includes(h.cov) ? h.cov : "";

  if (resolvedIdx !== state.currentIndex) {
    renderPlay(resolvedIdx, {
      call: validCall,
      cov: validCov,
      skipHash: !invalidPlayHash && !reconciledFilter,
      hashMode: "replace",
    });
  } else {
    if (!hasExplicitView && state.currentData) {
      setViewMode(getDefaultViewForPlay(state.currentData), false);
    }
    if (validCall) {
      state.selectedPlay = validCall;
      updateRankedSelection();
    }
    if (validCov) {
      state.selectedCov = validCov;
      updateCoverageChipClasses();
    }
    renderPlayRail();
    renderSvgDiagram();
    if (invalidPlayHash || reconciledFilter) {
      writeHashState("replace");
    }
  }
  if (invalidPlayHash) {
    showTransientNotice(`Unrecognized play "${h.play}" in link — showing default play.`);
  }
}

function clearTransientNotice() {
  state.transientNotice = "";
  if (state.transientNoticeTimer) {
    clearTimeout(state.transientNoticeTimer);
    state.transientNoticeTimer = null;
  }
  syncLayerControlsForView();
}

function showTransientNotice(message, durationMs = 4500) {
  state.transientNotice = message;
  if (state.transientNoticeTimer) {
    clearTimeout(state.transientNoticeTimer);
    state.transientNoticeTimer = null;
  }
  if (el.frameNote) {
    el.frameNote.textContent = message;
    el.frameNote.hidden = false;
  }
  state.transientNoticeTimer = setTimeout(() => {
    state.transientNotice = "";
    state.transientNoticeTimer = null;
    syncLayerControlsForView();
  }, durationMs);
}

function syncLegendSwatches() {
  const isFrameOnly = state.viewMode === "frame";
  const showZones = !isFrameOnly && state.layers.zones && state.selectedCov !== "Cover-0";
  const showRoutes = !isFrameOnly && state.layers.routes;
  document.querySelectorAll(".swatchZone").forEach((swatch) => {
    const item = swatch.closest(".legendItem") || swatch;
    item.hidden = !showZones;
  });
  document.querySelectorAll(".swatchRoute").forEach((swatch) => {
    const item = swatch.closest(".legendItem") || swatch;
    item.hidden = !showRoutes;
  });
}

function ensureDiagramViewForOverlay() {
  if (state.viewMode !== "frame") return false;
  state.userExplicitView = true;
  setViewMode("diagram", false);
  const stagePanel = document.querySelector(".stagePanel");
  if (stagePanel && typeof stagePanel.getBoundingClientRect === "function") {
    const rect = stagePanel.getBoundingClientRect();
    if (rect.top < 0 || rect.bottom > window.innerHeight) {
      stagePanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }
  return true;
}

function getCoverageOverlayCaption() {
  const cov = state.selectedCov;
  const predCov = state.predictedCov;
  const covProbs = (state.currentData && state.currentData.defensiveLook && state.currentData.defensiveLook.coverage) || {};
  const predProb = covProbs[predCov];
  if (cov && predCov && cov !== predCov) {
    const probText = Number.isFinite(Number(predProb)) ? ` ${fmtPct(predProb)}` : "";
    return `Viewing ${cov} overlay (model predicted: ${predCov}${probText})`;
  }
  return `${state.selectedPlay} vs ${cov}`;
}

function syncLayerControlsForView() {
  const isFrameOnly = state.viewMode === "frame";
  [el.toggleZones, el.toggleRoutes, el.toggleLabels].forEach((input) => {
    if (!input) return;
    input.disabled = isFrameOnly;
    const lbl = input.closest("label");
    if (lbl) lbl.classList.toggle("isDisabled", isFrameOnly);
  });
  syncLegendSwatches();
  if (el.frameNote && !state.transientNotice) {
    if (isFrameOnly) {
      el.frameNote.textContent = "Click a coverage chip or press C to switch to Diagram";
      el.frameNote.hidden = false;
    } else {
      el.frameNote.textContent = "";
      el.frameNote.hidden = true;
    }
  }
}

/* Stage view switching */
function setViewMode(mode, syncHash = true) {
  const next = VALID_VIEWS.includes(mode) ? mode : "diagram";
  state.viewMode = next;
  if (syncHash) clearTransientNotice();
  el.stageCanvasWrap.classList.remove("view-frame", "view-diagram", "view-split");
  el.stageCanvasWrap.classList.add(`view-${next}`);
  document.querySelectorAll(".tabBtn").forEach((btn) => {
    const active = btn.dataset.view === next;
    btn.setAttribute("aria-selected", active ? "true" : "false");
    btn.tabIndex = active ? 0 : -1;
  });
  syncLayerControlsForView();
  if (syncHash) writeHashState("replace");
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
  if (!svg) return;
  if (!data || !data.offCoords || !data.defCoords) {
    svg.innerHTML = "";
    return;
  }

  const cov = state.selectedCov;
  const play = state.selectedPlay;
  const captionText = getCoverageOverlayCaption();
  if (el.diagramLabel) {
    el.diagramLabel.textContent = captionText;
  }
  if (el.stageCaption) {
    el.stageCaption.textContent = captionText;
  }

  if (window.DiagramRenderer && typeof window.DiagramRenderer.render === "function") {
    window.DiagramRenderer.render(svg, data, {
      selectedCov: cov,
      selectedPlay: play,
      layers: state.layers,
    });
    return;
  }

  renderDiagramSvgFallback(svg, data, cov, play);
}

function renderDiagramSvgFallback(svg, data, cov, play) {
  svg.innerHTML = "";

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
  const rawDate = data.gameDate || fb.gameDate || (isReal ? "DEC 27, 2026" : "HELD-OUT");
  const gameDate = String(rawDate).replace(/^Sunday,\s*December\s+27,\s*2026$/i, "DEC 27, 2026");
  const downDist = `${fmtOrdinal(s.down || 1)} & ${s.yardsToGo ?? 10}`;
  const hasClock = Boolean(fb.clockDisplay || (s.yardlineExtracted && s.gameSecondsRemaining != null));
  const clock = hasClock ? (fb.clockDisplay || fmtClockFromSeconds(s.gameSecondsRemaining)) : "";
  const hasYardline = Boolean(data.yardlineLabel || fb.yardlineDisplay || (s.yardlineExtracted && s.yardline100 != null));
  const yardlineText = hasYardline
    ? (data.yardlineLabel || fb.yardlineDisplay || `${s.yardline100} TO EZ`)
    : "";
  let formText = data.formationTag || fb.formationTag || `${s.offenseFormation || "SHOTGUN"} ${s.receiverAlignment || "2×2"}`.trim();
  if (/jeanty/i.test(formText)) {
    formText = "Wildcat / off-ball";
  }
  const formIsDefault = !isReal && !data.formationTag;

  const formSpan = formIsDefault
    ? `<span class="sbDefault" title="Inferred default formation metadata">${escapeHtml(formText)}</span>`
    : `<span>${escapeHtml(formText)}</span>`;

  const badge = isReal
    ? `<span class="sbBadge sbBadgeReal">REAL · FOX</span>`
    : `<span class="sbBadge">SYNTHETIC</span>`;

  const sbItems = [
    badge,
    `<span>${escapeHtml(matchup)}</span>`,
    `<span>${escapeHtml(downDist)}</span>`,
  ];
  if (clock) sbItems.push(`<span>${escapeHtml(clock)}</span>`);
  if (yardlineText) sbItems.push(`<span>${escapeHtml(yardlineText)}</span>`);
  sbItems.push(formSpan);

  el.scorebugContent.innerHTML = sbItems.join(` <span class="sbSep">·</span> `);

  const countStatus = `${data.nOffense}v${data.nDefense}`;
  const extraParts = [countStatus];
  if (gameDate) extraParts.push(gameDate);
  if (data.broadcast) extraParts.push(data.broadcast);
  if (data.venue) extraParts.push(data.venue);
  el.scorebugMeta.textContent = extraParts.join(" · ");
}

/* Play Rail Filmstrip */
function isDegradedPlay(p) {
  if (!p) return false;
  const exactCount = p.nOffense === 11 && p.nDefense === 11;
  const hasExactFlag = typeof p.exact11v11 === "boolean" ? p.exact11v11 : exactCount;
  return !hasExactFlag || !exactCount || p.degraded === true || p.stageUsed === "degraded";
}

function playMatchesFilter(p, filterKey) {
  if (!p) return false;
  if (filterKey === "real") return p.source === "broadcast";
  if (filterKey === "synthetic") return p.source !== "broadcast";
  if (filterKey === "degraded") return isDegradedPlay(p);
  return true;
}

function getFilteredPlayEntries() {
  return state.plays
    .map((p, idx) => ({ p, idx }))
    .filter(({ p }) => playMatchesFilter(p, state.railFilter));
}

function stepFilteredPlay(dir) {
  const filtered = getFilteredPlayEntries();
  if (!filtered.length) return;
  const pos = filtered.findIndex((entry) => entry.idx === state.currentIndex);
  const nextPos = pos === -1
    ? (dir > 0 ? 0 : filtered.length - 1)
    : (pos + dir + filtered.length) % filtered.length;
  selectPlay(filtered[nextPos].idx, { hashMode: "push" });
}

function setRailFilter(filterKey) {
  clearTransientNotice();
  state.railFilter = VALID_FILTERS.includes(filterKey) ? filterKey : "all";
  const filtered = getFilteredPlayEntries();
  const currentInFiltered = filtered.some(({ idx }) => idx === state.currentIndex);
  if (filtered.length && !currentInFiltered) {
    selectPlay(filtered[0].idx, { hashMode: "replace" });
    return;
  }
  renderPlayRail();
  writeHashState("replace");
}

function formatFilmstripTitle(p, synthIndexMap) {
  const s = p.situation || {};
  const fb = BROADCAST_FALLBACK[p.name] || {};
  if (p.source === "broadcast") {
    const down = s.down ? `${fmtOrdinal(s.down).toLowerCase()} & ${s.yardsToGo ?? "?"}` : "";
    const clock = fb.clockDisplay || (s.gameSecondsRemaining != null ? fmtClockFromSeconds(s.gameSecondsRemaining) : "");
    if (down && clock) return `${down} · ${clock}`;
    if (down) return down;
    return String(p.label || p.name || "Broadcast play")
      .replace(/^.*·\s*/, "")
      .replace(/\s*\(([^)]+)\)\s*$/, " · $1");
  }
  const sIdx = synthIndexMap.has(p) ? synthIndexMap.get(p) : 0;
  const letter = String.fromCharCode(65 + (sIdx % 26));
  return `Synthetic ${letter} · ${p.nOffense}v${p.nDefense}`;
}

function renderPlayRail() {
  const filtered = getFilteredPlayEntries();
  const realPlays = filtered.filter(({ p }) => p.source === "broadcast");
  const synthPlays = filtered.filter(({ p }) => p.source !== "broadcast");
  const synthIndexMap = new Map();
  let synthCounter = 0;
  state.plays.forEach((p) => {
    if (p.source !== "broadcast") {
      synthIndexMap.set(p, synthCounter++);
    }
  });

  if (el.railFilterCount) {
    el.railFilterCount.textContent = state.railFilter === "all"
      ? `${state.plays.length}`
      : `${filtered.length}/${state.plays.length}`;
  }

  document.querySelectorAll(".railFilterBtn").forEach((btn) => {
    const active = btn.dataset.filter === state.railFilter;
    btn.setAttribute("aria-selected", active ? "true" : "false");
    btn.tabIndex = active ? 0 : -1;
  });

  const buildGroup = (title, items) => {
    if (!items.length) return "";
    const cards = items.map(({ p, idx }) => {
      const thumb = p.thumbPath || p.framePath || p.overlayPath || "";
      const isCur = idx === state.currentIndex;
      const isExact = p.nOffense === 11 && p.nDefense === 11;
      const countCls = isExact ? "railCountOk" : "railCountWarn";
      const s = p.situation || {};
      const dd = `${s.down || "?"}&${s.yardsToGo ?? "?"}`;
      const shortTitle = formatFilmstripTitle(p, synthIndexMap);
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

  if (!filtered.length) {
    el.playRailList.innerHTML = `<div class="railEmpty monoTag">No plays match the "${escapeHtml(state.railFilter)}" filter.</div>`;
    return;
  }

  el.playRailList.innerHTML =
    buildGroup("REAL", realPlays) +
    buildGroup("SYNTHETIC", synthPlays);

  el.playRailList.querySelectorAll(".railItem").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectPlay(Number(btn.dataset.idx), { hashMode: "push" });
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

  const covBase = getClassBaseRate(data, "coverage", covName);
  const covDelta = (covProb - covBase.rate) * 100;
  const covDeltaStr = `${covDelta >= 0 ? "+" : ""}${covDelta.toFixed(1)} pp vs ${covName} base`;

  el.callCardSource.textContent = data.source === "broadcast" ? "REAL FRAME" : "SYNTHETIC";

  el.callHero.innerHTML = `
    <div>
      <div class="callHeroLabel">Predicted Coverage</div>
      <div class="callHeroValue">${escapeHtml(covName)}</div>
      <div class="callMiniSub">${escapeHtml(covName)} base ${(covBase.rate * 100).toFixed(1)}% · n=${covBase.n.toLocaleString()}</div>
    </div>
    <div>
      <div class="callHeroProb">${fmtPct(covProb)}</div>
      <div class="callHeroDelta ${covDelta < 0 ? "neg" : ""}">${escapeHtml(covDeltaStr)}</div>
    </div>
  `;

  if (el.verdictPill && el.verdictNote) {
    const exact11v11 = data.nOffense === 11 && data.nDefense === 11;
    const isDegraded = data.degraded === true || data.stageUsed === "degraded" || !exact11v11;
    el.verdictPill.className = "verdictPill";
    if (isDegraded) {
      el.verdictPill.classList.add("isAbstain");
      el.verdictPill.textContent = "ABSTAIN";
      el.verdictNote.textContent = !exact11v11
        ? `Incomplete frame (${data.nOffense}v${data.nDefense}) — not 11v11`
        : "Degraded frame — review film directly";
    } else if (Number(covProb) < 0.45) {
      el.verdictPill.classList.add("isAmbiguous");
      el.verdictPill.textContent = "AMBIGUOUS";
      el.verdictNote.textContent = `Exact 11v11 · top coverage < 45% (${fmtPct(covProb)})`;
    } else {
      el.verdictPill.classList.add("isLean");
      el.verdictPill.textContent = "LEAN";
      el.verdictNote.textContent = `Exact 11v11 · top coverage ≥ 45% (${fmtPct(covProb)})`;
    }

    if (
      window.DiagramRenderer &&
      typeof window.DiagramRenderer.checkShellCoherence === "function" &&
      (data.source === "broadcast" || exact11v11)
    ) {
      const coherence = window.DiagramRenderer.checkShellCoherence(look);
      if (coherence && coherence.conflict) {
        const warnText =
          coherence.message ||
          coherence.note ||
          (coherence.shell && coherence.coverage
            ? `Unresolved: ${coherence.shell} vs ${coherence.coverage}`
            : "Unresolved: Single-High vs Cover-2");
        el.verdictNote.textContent = el.verdictNote.textContent
          ? `${el.verdictNote.textContent} · ${warnText}`
          : warnText;
      }
    }
  }

  const miniRows = [
    ["Shell", shellName, shellProb, getClassBaseRate(data, "shell", shellName)],
    ["Man / Zone", mzName, mzProb, getClassBaseRate(data, "manZone", mzName)],
    ["Blitz", blitzName, blitzProb, getClassBaseRate(data, "blitz", blitzName)],
    ["Run / Pass", rpCall, rpProb, getClassBaseRate(data, "isPass", rpCall)],
  ];

  el.callMiniGrid.innerHTML = miniRows.map(([lbl, name, prob, base]) => {
    const delta = (prob - base.rate) * 100;
    const dCls = delta >= 0 ? "deltaPos" : "deltaNeg";
    const dTxt = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pp`;
    return `
      <div class="callMiniCell">
        <span class="callMiniKey">${lbl}</span>
        <span class="callMiniVal">${escapeHtml(name)}</span>
        <span class="callMiniSub">${fmtPct(prob)} · <span class="${dCls}">${dTxt}</span> (${escapeHtml(name)} base ${(base.rate * 100).toFixed(1)}%, n=${base.n.toLocaleString()})</span>
      </div>
    `;
  }).join("");
}

function ensureRevealOutcomeBtn() {
  if (!el.actualOutcomeCard) return null;
  let btn = el.revealOutcomeBtn || document.getElementById("revealOutcomeBtn");
  if (!btn) {
    btn = document.createElement("button");
    btn.type = "button";
    btn.id = "revealOutcomeBtn";
    btn.className = "revealBtn";
    btn.textContent = "Reveal actual play";
    el.actualOutcomeCard.insertBefore(btn, el.actualOutcomeBody || null);
  }
  el.revealOutcomeBtn = btn;
  if (!btn.dataset.bound) {
    btn.dataset.bound = "true";
    btn.addEventListener("click", () => {
      state.outcomeRevealed = !state.outcomeRevealed;
      if (state.currentData) renderActualOutcomeCard(state.currentData);
    });
  }
  return btn;
}

/* Actual Outcome Card (Real broadcast frames only, gated behind reveal) */
function renderActualOutcomeCard(data) {
  if (!el.actualOutcomeCard || !el.actualOutcomeBody) return;
  const s = (data && data.situation) || {};
  const fb = (data && BROADCAST_FALLBACK[data.name]) || {};
  const actualPlay = (data && (data.actualPlay || s.actualPlay)) || "";
  const isRealWithOutcome = Boolean(data && data.source === "broadcast" && actualPlay);

  const revealBtn = ensureRevealOutcomeBtn();

  if (!isRealWithOutcome) {
    el.actualOutcomeCard.hidden = true;
    el.actualOutcomeBody.hidden = true;
    el.actualOutcomeBody.innerHTML = "";
    if (revealBtn) {
      revealBtn.hidden = true;
      revealBtn.textContent = "Reveal actual play";
      revealBtn.setAttribute("aria-expanded", "false");
    }
    return;
  }

  el.actualOutcomeCard.hidden = false;
  const badgeEl = el.actualOutcomeCard.querySelector(".outcomeBadge, .panelMeta, .cardMeta");
  if (badgeEl) {
    badgeEl.textContent = "Actual play · play-by-play checked";
  }

  if (!state.outcomeRevealed) {
    if (revealBtn) {
      revealBtn.hidden = false;
      revealBtn.textContent = "Reveal actual play";
      revealBtn.setAttribute("aria-expanded", "false");
    }
    el.actualOutcomeBody.hidden = true;
    el.actualOutcomeBody.innerHTML = "";
    return;
  }

  if (revealBtn) {
    revealBtn.hidden = false;
    revealBtn.textContent = "Hide";
    revealBtn.setAttribute("aria-expanded", "true");
  }
  el.actualOutcomeBody.hidden = false;

  const actualResult = data.actualResult || s.actualResult || "";
  const nextPlay = data.nextPlay || s.nextPlay || "";
  const covGT = data.coverageGroundTruth || s.coverageGroundTruth || fb.coverageGroundTruth || "Not charted in public play-by-play";
  const espnUrl = data.espnUrl || OUTCOME_SOURCE_LINKS.espn;
  const pfrUrl = data.pfrUrl || OUTCOME_SOURCE_LINKS.pfr;

  el.actualOutcomeBody.innerHTML = `
    <div class="outcomeBadgeInline">Actual play · play-by-play checked</div>
    <div class="outcomeRow">
      <span class="outcomeKey">Play called</span>
      <span class="outcomeVal">${escapeHtml(actualPlay)}</span>
    </div>
    <div class="outcomeRow">
      <span class="outcomeKey">Result</span>
      <span class="outcomeVal ${actualResult ? "" : "outcomeMuted"}">${escapeHtml(actualResult || "Not recorded")}</span>
    </div>
    <div class="outcomeRow">
      <span class="outcomeKey">Next play</span>
      <span class="outcomeVal ${nextPlay ? "" : "outcomeMuted"}">${escapeHtml(nextPlay || "Not recorded")}</span>
    </div>
    <div class="outcomeRow">
      <span class="outcomeKey">Coverage</span>
      <span class="outcomeVal outcomeMuted">${escapeHtml(covGT)}</span>
    </div>
    <div class="outcomeSources">
      <a href="${escapeHtml(espnUrl)}" target="_blank" rel="noopener noreferrer">ESPN PBP</a>
      <span aria-hidden="true">·</span>
      <a href="${escapeHtml(pfrUrl)}" target="_blank" rel="noopener noreferrer">PFR Boxscore</a>
      <span class="outcomeScope">Permission scope: pending owner confirmation (unofficial FOX frame)</span>
    </div>
  `;
}

/* ProbBars with per-class historical base-rate tick; Coverage = Top 5 + explicit Other summing to 100.0% */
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
    const headBase = getHeadClassRates(data, spec.key);
    const groupN = headBase ? headBase.n : getBaseRate(data, spec.key).n;

    let rows = [];
    if (spec.includeOther) {
      const nonOther = entries.filter(([k]) => k !== "Other");
      const top5 = nonOther.slice(0, spec.topN);
      const top5Names = new Set(top5.map(([k]) => k));
      const topSumRaw = top5.reduce((acc, [, v]) => acc + Number(v || 0), 0);
      const otherRaw = Math.max(0, entries.reduce((acc, [, v]) => acc + Number(v || 0), 0) - topSumRaw);

      let otherBaseRate = null;
      if (headBase && headBase.rates) {
        otherBaseRate = Object.entries(headBase.rates)
          .filter(([k]) => !top5Names.has(k))
          .reduce((acc, [, v]) => acc + Number(v || 0), 0);
      }

      rows = top5.map(([k, v], i) => {
        const clsBase = getClassBaseRate(data, spec.key, k);
        return {
          name: k,
          val: v,
          isTop: i === 0,
          isOther: false,
          baseRate: clsBase.rate,
          baseN: clsBase.n,
        };
      });
      rows.push({
        name: "Other",
        val: otherRaw,
        isTop: false,
        isOther: true,
        baseRate: otherBaseRate != null ? otherBaseRate : getClassBaseRate(data, spec.key, "Other").rate,
        baseN: groupN,
      });

      // Ensure displayed percentages sum cleanly to 100.0%
      const rounded = rows.map((r) => Number((r.val * 100).toFixed(1)));
      const diff = Number((100 - rounded.reduce((a, b) => a + b, 0)).toFixed(1));
      rounded[rounded.length - 1] = Math.max(0, Number((rounded[rounded.length - 1] + diff).toFixed(1)));
      rows.forEach((r, i) => { r.pctDisplay = rounded[i]; });
    } else {
      rows = entries.slice(0, spec.topN).map(([k, v], i) => {
        const clsBase = getClassBaseRate(data, spec.key, k);
        return {
          name: k,
          val: v,
          isTop: i === 0,
          isOther: k === "Other",
          pctDisplay: Number((v * 100).toFixed(1)),
          baseRate: clsBase.rate,
          baseN: clsBase.n,
        };
      });
    }

    const totalShown = spec.includeOther
      ? rows.reduce((a, r) => a + r.pctDisplay, 0).toFixed(1)
      : null;

    const barsHtml = rows.map((r) => {
      const width = Math.max(0, Math.min(100, r.pctDisplay));
      const classBasePct = Math.max(0, Math.min(100, Number(r.baseRate || 0) * 100));
      const rowCls = `probBarRow${r.isTop ? " isTop" : ""}${r.isOther ? " isOther" : ""}`;
      return `
        <div class="${rowCls}">
          <div class="probBarHead">
            <span>${escapeHtml(r.name)}</span>
            <span>${r.pctDisplay.toFixed(1)}% <span class="probBarBase">(base ${classBasePct.toFixed(1)}%)</span></span>
          </div>
          <div class="probBarTrack">
            <div class="probBarFill" style="width:${width.toFixed(1)}%"></div>
            <span class="baseTick" style="left:${classBasePct.toFixed(1)}%" title="Historical ${escapeHtml(r.name)} base rate: ${classBasePct.toFixed(1)}% (n=${Number(r.baseN || groupN).toLocaleString()})"></span>
          </div>
        </div>
      `;
    }).join("");

    return `
      <div class="probGroup">
        <div class="probGroupHead">
          <span class="probGroupTitle">${spec.title}</span>
          <span class="probGroupMeta">tick = class base rate · n=${Number(groupN).toLocaleString()}</span>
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
      ensureDiagramViewForOverlay();
      updateRankedSelection();
      renderSvgDiagram();
      writeHashState("replace");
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
  const covProbs = (state.currentData && state.currentData.defensiveLook && state.currentData.defensiveLook.coverage) || {};
  el.covChips.innerHTML = COVERAGE_OPTIONS.map((cov) => {
    const isSel = cov === state.selectedCov;
    const isPred = cov === state.predictedCov;
    const prob = covProbs[cov];
    const probSpan = Number.isFinite(Number(prob))
      ? ` <span class="covChipProb">${fmtPct(prob)}</span>`
      : "";
    const dot = isPred ? `<span class="covChipDot" title="Predicted by model"></span>` : "";
    return `
      <label class="covChip ${isSel ? "isSelected" : ""}">
        <input type="radio" name="coverageOverlay" value="${escapeHtml(cov)}" ${isSel ? "checked" : ""} />
        ${dot}<span>${escapeHtml(cov)}${probSpan}</span>
      </label>
    `;
  }).join("");

  el.covChips.querySelectorAll('input[type="radio"]').forEach((input) => {
    input.addEventListener("change", () => {
      clearTransientNotice();
      state.selectedCov = input.value;
      ensureDiagramViewForOverlay();
      updateCoverageChipClasses();
      renderSvgDiagram();
      writeHashState("replace");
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
  syncLegendSwatches();
}

/* Evidence Drawer */
function renderEvidence(data) {
  const ev = data.evidence || {};
  const sc = ev.stageConfidences || {};
  const dc = ev.defenseConfidences || {};
  const errLabel = ev.mappingErrLabel || "2.877 yd mean / 6.312 yd p90";

  const [blitzTopLabel] = getTopEntry(data.defensiveLook?.blitz);
  const blitzLabel = blitzTopLabel && blitzTopLabel !== "—" ? blitzTopLabel : "Blitz";

  const rows = [
    ["Detected counts", ev.countsText || `${data.nOffense} offense, ${data.nDefense} defense`],
    ["Mapping method", ev.mappingMethod ? `${ev.mappingMethod} (${errLabel})` : errLabel],
    ["Detect / Field / Form", `${fmtPct(sc.detect)} / ${fmtPct(sc.fieldMap)} / ${fmtPct(sc.formation)}`],
    ["Shell / Man-Zone", `${fmtPct(dc.shell)} / ${fmtPct(dc.manZone)}`],
    [`Coverage / ${blitzLabel}`, `${fmtPct(dc.coverage)} / ${fmtPct(dc.blitz)}`],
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

function selectPlay(idx, opts = {}) {
  renderPlay(idx, opts);
}

/* Main Play Renderer */
function renderPlay(idx, opts = {}) {
  const data = state.plays[idx];
  if (!data) return;
  clearTransientNotice();
  if (!opts.preserveOutcome) {
    state.outcomeRevealed = false;
  }
  state.currentIndex = idx;
  state.currentData = data;

  if (!opts.preserveView && !state.userExplicitView) {
    setViewMode(getDefaultViewForPlay(data), false);
  }

  // Clear actual outcome immediately on every play switch to prevent leaked revealed state
  if (el.actualOutcomeBody) el.actualOutcomeBody.innerHTML = "";
  if (el.revealOutcomeBtn && !state.outcomeRevealed) {
    el.revealOutcomeBtn.textContent = "Reveal actual play";
    el.revealOutcomeBtn.setAttribute("aria-expanded", "false");
  }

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
    activeRail.scrollIntoView({ block: "nearest", inline: "center" });
  }

  const isIncompleteSynth = data.source !== "broadcast" && (data.nOffense !== 11 || data.nDefense !== 11);
  if (data.countWarning || isIncompleteSynth) {
    const incompleteNote = "Incomplete count — recorded synthetic stress example";
    const warningText = data.countWarning
      ? (isIncompleteSynth && !String(data.countWarning).includes("Incomplete count")
          ? `${incompleteNote}. ${data.countWarning}`
          : data.countWarning)
      : incompleteNote;
    el.countWarning.hidden = false;
    el.countWarning.textContent = warningText;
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
  const passBase = getClassBaseRate(data, "isPass", "Pass");
  const passPctNum = Number(((data.runPass?.Pass || 0) * 100).toFixed(1));
  const runPctNum = Math.max(0, Number((100 - passPctNum).toFixed(1)));
  el.passPct.textContent = `${passPctNum.toFixed(1)}%`;
  el.runPct.textContent = `${runPctNum.toFixed(1)}%`;
  el.rpSplitPass.style.width = `${passPctNum.toFixed(1)}%`;
  el.rpSplitRun.style.width = `${runPctNum.toFixed(1)}%`;
  el.rpBaseTick.style.left = `${(passBase.rate * 100).toFixed(1)}%`;
  el.rpBaseTag.textContent = `base ${(passBase.rate * 100).toFixed(1)}% Pass (n=${passBase.n.toLocaleString()})`;
  el.rationaleList.innerHTML = (data.rationale || []).slice(0, 4).map((note) => `<li>${escapeHtml(note)}</li>`).join("");

  renderCallCard(data);
  renderActualOutcomeCard(data);
  renderProbBars(data);
  renderRankedPlays(data);
  renderCoverageChips();
  renderSvgDiagram();
  renderEvidence(data);
  syncLayerControlsForView();

  if (!opts.skipHash) writeHashState(opts.hashMode || "replace");
}

function cycleCoverage() {
  const idx = COVERAGE_OPTIONS.indexOf(state.selectedCov);
  state.selectedCov = COVERAGE_OPTIONS[(idx + 1) % COVERAGE_OPTIONS.length];
  clearTransientNotice();
  const switched = ensureDiagramViewForOverlay();
  updateCoverageChipClasses();
  renderSvgDiagram();
  writeHashState("replace");
  if (switched) {
    showTransientNotice(`Switched to Diagram — ${getCoverageOverlayCaption()}`, 3200);
  }
}

function exportCurrentPlaySnapshot() {
  const data = state.currentData;
  if (!data) return;
  const rawName = String(data.name || getPlaySlug(data) || "play").trim();
  const baseName = rawName.replace(/\.(png|jpe?g|webp)$/i, "") || "play";
  const filename = `${baseName}_audit.json`;
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  if (el.exportStatus) {
    if (state.exportStatusTimer) {
      clearTimeout(state.exportStatusTimer);
      state.exportStatusTimer = null;
    }
    el.exportStatus.textContent = `Exported ${filename}`;
    state.exportStatusTimer = setTimeout(() => {
      if (el.exportStatus) el.exportStatus.textContent = "";
      state.exportStatusTimer = null;
    }, 3000);
  }
}

function syncEvidenceDrawerAria() {
  if (!el.evidenceDrawer) return;
  const summary = el.evidenceDrawer.querySelector(".drawerSummary");
  if (summary) {
    summary.setAttribute("aria-expanded", el.evidenceDrawer.open ? "true" : "false");
  }
}

function bindEvents() {
  window.addEventListener("hashchange", applyHashState);

  if (el.evidenceDrawer) {
    syncEvidenceDrawerAria();
    el.evidenceDrawer.addEventListener("toggle", syncEvidenceDrawerAria);
  }

  const railFilterBtns = Array.from(document.querySelectorAll(".railFilterBtn"));
  railFilterBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => setRailFilter(btn.dataset.filter));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        const nextBtn = railFilterBtns[(idx + dir + railFilterBtns.length) % railFilterBtns.length];
        if (nextBtn) {
          setRailFilter(nextBtn.dataset.filter);
          nextBtn.focus();
        }
      } else if (e.key === "Home") {
        e.preventDefault();
        if (railFilterBtns[0]) {
          setRailFilter(railFilterBtns[0].dataset.filter);
          railFilterBtns[0].focus();
        }
      } else if (e.key === "End") {
        e.preventDefault();
        const lastBtn = railFilterBtns[railFilterBtns.length - 1];
        if (lastBtn) {
          setRailFilter(lastBtn.dataset.filter);
          lastBtn.focus();
        }
      }
    });
  });

  if (el.exportPlayBtn) {
    el.exportPlayBtn.addEventListener("click", exportCurrentPlaySnapshot);
  }

  if (el.viewEvidenceBtn) {
    el.viewEvidenceBtn.addEventListener("click", (e) => {
      e.preventDefault();
      if (!el.evidenceDrawer) return;
      el.evidenceDrawer.open = true;
      syncEvidenceDrawerAria();
      el.evidenceDrawer.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  el.prevBtn.addEventListener("click", () => {
    stepFilteredPlay(-1);
  });
  el.nextBtn.addEventListener("click", () => {
    stepFilteredPlay(1);
  });

  const tabBtns = Array.from(document.querySelectorAll(".tabBtn"));
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      state.userExplicitView = true;
      setViewMode(btn.dataset.view);
    });
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        e.stopPropagation();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        const nextBtn = tabBtns[(idx + dir + tabBtns.length) % tabBtns.length];
        if (nextBtn) {
          state.userExplicitView = true;
          setViewMode(nextBtn.dataset.view);
          nextBtn.focus();
        }
      } else if (e.key === "Home") {
        e.preventDefault();
        e.stopPropagation();
        if (tabBtns[0]) {
          state.userExplicitView = true;
          setViewMode(tabBtns[0].dataset.view);
          tabBtns[0].focus();
        }
      } else if (e.key === "End") {
        e.preventDefault();
        e.stopPropagation();
        const lastBtn = tabBtns[tabBtns.length - 1];
        if (lastBtn) {
          state.userExplicitView = true;
          setViewMode(lastBtn.dataset.view);
          lastBtn.focus();
        }
      }
    });
  });

  el.toggleZones.addEventListener("change", () => {
    state.layers.zones = el.toggleZones.checked;
    syncLegendSwatches();
    renderSvgDiagram();
  });
  el.toggleRoutes.addEventListener("change", () => {
    state.layers.routes = el.toggleRoutes.checked;
    syncLegendSwatches();
    renderSvgDiagram();
  });
  el.toggleLabels.addEventListener("change", () => {
    state.layers.labels = el.toggleLabels.checked;
    renderSvgDiagram();
  });

  const skipLink = document.querySelector(".skipLink");
  if (skipLink) {
    skipLink.addEventListener("click", (e) => {
      e.preventDefault();
      const target = document.getElementById("stagePanel");
      if (target) {
        if (!target.hasAttribute("tabindex")) {
          target.setAttribute("tabindex", "-1");
        }
        target.scrollIntoView({ behavior: "smooth", block: "start" });
        target.focus({ preventScroll: true });
      }
    });
  }

  const topLink = document.getElementById("top");
  if (topLink) {
    topLink.addEventListener("click", (e) => {
      e.preventDefault();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }

  el.runLocallyLink.addEventListener("click", (e) => {
    e.preventDefault();
    el.evidenceDrawer.open = true;
    syncEvidenceDrawerAria();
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
    const target = e.target;
    const tag = (target && target.tagName) ? target.tagName.toLowerCase() : "";
    const isCovRadio =
      tag === "input" &&
      target.type === "radio" &&
      typeof target.closest === "function" &&
      Boolean(target.closest("#covChips"));
    const isLayerCheckbox =
      tag === "input" &&
      target.type === "checkbox" &&
      typeof target.closest === "function" &&
      Boolean(target.closest(".layerGroup"));
    const isCycleCovKey = e.key === "c" || e.key === "C";
    if (e.ctrlKey || e.metaKey || e.altKey) {
      return;
    }
    if ((tag === "input" && !((isCovRadio || isLayerCheckbox) && isCycleCovKey)) || tag === "textarea" || tag === "select") {
      return;
    }
    if (target && typeof target.closest === "function" && (target.closest(".railFilters") || target.closest(".tabGroup"))) {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") return;
    }
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepFilteredPlay(-1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      stepFilteredPlay(1);
    } else if (e.key === "f" || e.key === "F") {
      state.userExplicitView = true;
      setViewMode("frame");
    } else if (e.key === "d" || e.key === "D") {
      state.userExplicitView = true;
      setViewMode("diagram");
    } else if (e.key === "s" || e.key === "S") {
      state.userExplicitView = true;
      setViewMode("split");
    } else if (e.key === "c" || e.key === "C") {
      cycleCoverage();
    } else if (["1", "2", "3", "4", "5"].includes(e.key)) {
      const rankIdx = Number(e.key) - 1;
      const ranked = state.currentData?.rankedPlays || [];
      if (ranked[rankIdx]) {
        state.selectedPlay = ranked[rankIdx].playType;
        ensureDiagramViewForOverlay();
        updateRankedSelection();
        renderSvgDiagram();
        writeHashState("replace");
      }
    }
  });
}

async function init() {
  bindEvents();
  const rawInitialHash = window.location.hash.replace(/^#/, "");
  const malformedInitialHash = isMalformedHash(rawInitialHash);
  const initialHash = readHashState();
  state.railFilter = VALID_FILTERS.includes(initialHash.filter) ? initialHash.filter : "all";
  if (VALID_VIEWS.includes(initialHash.view)) {
    state.userExplicitView = true;
    setViewMode(initialHash.view, false);
  } else {
    state.userExplicitView = false;
  }

  try {
    const resp = await fetch("visualizer/data.json?v=16");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const payload = await resp.json();
    state.plays = payload.plays || [];
    state.visionSummary = payload.visionSummary || {};
    state.buildSha = payload.buildSha || "";
    if (payload.baseRates && typeof payload.baseRates === "object") {
      state.baseRates = { ...DEFAULT_BASE_RATES, ...payload.baseRates };
    }
    if (payload.perClassBaseRates && typeof payload.perClassBaseRates === "object") {
      state.perClassBaseRates = { ...PER_CLASS_BASE_RATES, ...payload.perClassBaseRates };
    }
    if (el.buildShaLabel && state.buildSha) {
      el.buildShaLabel.textContent = `data snapshot ${state.buildSha}`;
    }

    if (!state.plays.length) {
      el.errorState.hidden = false;
      el.errorState.textContent = "No recorded plays found in visualizer/data.json.";
      return;
    }

    let startIdx = 0;
    let invalidInitialPlay = false;
    let reconciledInitialFilter = false;
    const filteredInitial = getFilteredPlayEntries();
    if (initialHash.play) {
      const found = findPlayIndex(initialHash.play);
      if (found >= 0) {
        startIdx = found;
        if (
          VALID_FILTERS.includes(initialHash.filter) &&
          initialHash.filter !== "all" &&
          !playMatchesFilter(state.plays[found], state.railFilter)
        ) {
          state.railFilter = "all";
          reconciledInitialFilter = true;
        }
      } else {
        invalidInitialPlay = true;
      }
    } else if (filteredInitial.length) {
      startIdx = filteredInitial[0].idx;
    }

    selectPlay(startIdx, {
      call: initialHash.call,
      cov: initialHash.cov,
      skipScroll: true,
      skipHash: !initialHash.play && !invalidInitialPlay && !malformedInitialHash && !reconciledInitialFilter && state.railFilter === "all",
      hashMode: "replace",
    });

    if (malformedInitialHash) {
      showTransientNotice("Unrecognized link hash — showing default play.");
    } else if (invalidInitialPlay) {
      showTransientNotice(`Unrecognized play "${initialHash.play}" in link — showing default play.`);
    }
  } catch (err) {
    el.errorState.hidden = false;
    el.errorState.textContent = `Failed to load visualizer/data.json (${err.message}).`;
  }
}

init();
