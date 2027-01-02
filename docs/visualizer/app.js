/* PRE-SNAP // Film Room — Static Engine Visualizer (Schema v2) */
(function () {
  "use strict";

  const EXPECTED_RELEASE_ID = "part16-3ee5715576d9";
  const EXPECTED_SCHEMA_VERSION = 2;
  const EXPECTED_ASSET_VERSION = "5e2419545298";
  const EXPECTED_DATA_SHA256 = "d43ff7e8fd68f588c62216fb176b6ad401279b9a550c318220da2439374840ff";

  const VS = window.VisualizerState;
  const COVERAGE_OPTIONS = (VS && VS.COVERAGE_OPTIONS) || [
    "Cover-0", "Cover-1", "Cover-2", "Cover-3", "Cover-6", "Quarters",
  ];
  const PLAY_OPTIONS = (VS && VS.PLAY_OPTIONS) || [
    "Deep Pass", "Play Action Pass", "Short Pass", "Inside Run", "Outside Run",
  ];
  const VALID_VIEWS = (VS && VS.VALID_VIEWS) || ["frame", "diagram", "split"];
  const VALID_FILTERS = (VS && VS.VALID_FILTERS) || ["all", "real", "synthetic", "degraded"];

  const RELEASE_RELOAD_GUARD_KEY = "visualizer_release_reload_guard";
  const FETCH_TIMEOUT_MS = 10000;
  const EXPORT_ANNOUNCE_MS = 8000;
  const NARROW_SPLIT_PX = 1260;

  class VisualizerValidationError extends Error {
    constructor(message, code = "VALIDATION_ERROR") {
      super(message);
      this.name = "VisualizerValidationError";
      this.code = code;
    }
  }

  const state = {
    loaded: false,
    failed: false,
    pendingHash: null,
    releaseId: "",
    dataSha256: "",
    schemaVersion: EXPECTED_SCHEMA_VERSION,
    plays: [],
    visionSummary: {},
    baseRates: {},
    perClassBaseRates: {},
    currentIndex: 0,
    currentData: null,
    selectedPlay: PLAY_OPTIONS[0],
    selectedCov: "Cover-3",
    predictedCov: "Cover-3",
    viewMode: "frame",
    railFilter: "all",
    outcomeRevealed: false,
    hashIssues: [],
    transientNotice: "",
    transientNoticeTimer: null,
    exportStatusTimer: null,
    exportStatusGeneration: 0,
    diagramWidthBucket: "normal",
    diagramRenderedWidth: 760,
    layers: {
      zones: true,
      routes: true,
      labels: true,
    },
    dom: {
      railBuilt: false,
      railButtons: [],
      railGroups: { real: null, synthetic: null },
      covChipsBuilt: false,
      covChipNodes: new Map(),
      rankedBuilt: false,
      rankedNodes: [],
    },
  };

  const el = {
    playRailList: document.getElementById("playRailList"),
    railScrollWrap: document.querySelector(".railScrollWrap"),
    railFilterCount: document.getElementById("railFilterCount"),
    prevBtn: document.getElementById("prevBtn"),
    nextBtn: document.getElementById("nextBtn"),
    errorState: document.getElementById("errorState"),
    scorebugContent: document.getElementById("scorebugContent"),
    scorebugMeta: document.getElementById("scorebugMeta"),
    stagePanel: document.getElementById("stagePanel"),
    stageCanvasWrap: document.getElementById("stageCanvasWrap"),
    stageFrameWrap: document.querySelector(".stageFrameWrap"),
    overlayImg: document.getElementById("overlayImg"),
    visionCaption: document.getElementById("visionCaption"),
    diagramLabel: document.getElementById("diagramLabel"),
    diagramScaleNote: document.getElementById("diagramScaleNote"),
    svgWrap: document.getElementById("svgWrap"),
    playDiagramSvg: document.getElementById("playDiagramSvg"),
    countWarning: document.getElementById("countWarning"),
    toggleZones: document.getElementById("toggleZones"),
    toggleRoutes: document.getElementById("toggleRoutes"),
    toggleLabels: document.getElementById("toggleLabels"),
    frameNote: document.getElementById("frameNote"),
    stateNotice: document.getElementById("stateNotice"),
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
    releaseLabel: document.getElementById("releaseLabel") || document.getElementById("buildShaLabel"),
    copyDockerBtn: document.getElementById("copyDockerBtn"),
    dockerCmd: document.getElementById("dockerCmd"),
    copyStatus: document.getElementById("copyStatus"),
    runLocallyLink: document.getElementById("runLocallyLink"),
  };

  function isTemplatePlaceholder(val) {
    return typeof val === "string" && /^__VISUALIZER_[A-Z0-9_]+__$/.test(val);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtPct(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "0.0%";
    return `${(n * 100).toFixed(1)}%`;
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
    if (!Number.isFinite(s) || s < 0) return "";
    const quarter = Math.min(4, Math.max(1, 4 - Math.floor(Math.max(0, s - 1) / 900)));
    const qSec = s === 3600 ? 900 : s % 900;
    const mm = Math.floor(qSec / 60);
    const ss = String(Math.floor(qSec % 60)).padStart(2, "0");
    return `Q${quarter} ${mm}:${ss}`;
  }

  function formatShortDate(rawDate) {
    if (!rawDate) return "";
    const cleaned = String(rawDate).trim();
    const m = cleaned.match(/(?:^[A-Za-z]+,\s*)?([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})$/);
    if (m) return `${m[1].slice(0, 3).toUpperCase()} ${m[2]}, ${m[3]}`;
    return cleaned;
  }

  function formatVenueShort(venue) {
    if (!venue) return "";
    return String(venue).split(",")[0].trim();
  }

  function withAssetVersion(path) {
    if (!path) return "";
    if (!EXPECTED_ASSET_VERSION || isTemplatePlaceholder(EXPECTED_ASSET_VERSION)) {
      return path;
    }
    const sep = path.includes("?") ? "&" : "?";
    return `${path}${sep}v=${encodeURIComponent(EXPECTED_ASSET_VERSION)}`;
  }

  function getPlaySlug(play) {
    if (VS && typeof VS.getPlaySlug === "function") return VS.getPlaySlug(play);
    if (!play) return "";
    if (typeof play.id === "string" && play.id.trim()) return play.id.trim();
    return String(play.name || "").replace(/\.(jpg|jpeg|png|webp)$/i, "");
  }

  function isDegradedPlay(play) {
    if (VS && typeof VS.isDegradedPlay === "function") return VS.isDegradedPlay(play);
    if (!play || !play.detection) return false;
    return play.detection.nOffense !== 11 || play.detection.nDefense !== 11;
  }

  function playMatchesFilter(play, filterKey) {
    if (VS && typeof VS.playMatchesFilter === "function") return VS.playMatchesFilter(play, filterKey);
    if (!play) return false;
    if (filterKey === "real") return play.source === "broadcast";
    if (filterKey === "synthetic") return play.source !== "broadcast";
    if (filterKey === "degraded") return isDegradedPlay(play);
    return true;
  }

  function getTopEntry(probs) {
    const entries = Object.entries(probs || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
    return entries[0] || ["—", 0];
  }

  function normalizeClassRatesEntry(raw) {
    if (!raw || typeof raw !== "object") return null;
    if (raw.rates && typeof raw.rates === "object") {
      return {
        n: Number.isFinite(Number(raw.n)) ? Number(raw.n) : 0,
        rates: raw.rates,
      };
    }
    const rates = {};
    for (const [k, v] of Object.entries(raw)) {
      if (k === "n" || k === "label") continue;
      const num = Number(v);
      if (Number.isFinite(num)) rates[k] = num;
    }
    if (!Object.keys(rates).length) return null;
    return {
      n: Number.isFinite(Number(raw.n)) ? Number(raw.n) : 0,
      rates,
    };
  }

  function getHeadClassRates(headKey) {
    const canonicalKey = headKey === "runPass" ? "isPass" : headKey;
    const candidate = state.perClassBaseRates[canonicalKey] || state.perClassBaseRates[headKey] || null;
    const normalized = normalizeClassRatesEntry(candidate);
    if (!normalized) return { n: 0, rates: {} };
    if (!normalized.n) {
      if (canonicalKey === "runBox" || canonicalKey === "runFront") {
        normalized.n = Number(state.baseRates.nRuns || 0);
      } else if (canonicalKey === "isPass") {
        normalized.n = Number(state.baseRates.nDropbacks || 0) + Number(state.baseRates.nRuns || 0);
      } else {
        normalized.n = Number(state.baseRates.nDropbacks || 0);
      }
    }
    return normalized;
  }

  function getClassBaseRate(headKey, className) {
    const head = getHeadClassRates(headKey);
    if (head.rates && Object.prototype.hasOwnProperty.call(head.rates, className)) {
      return { rate: Number(head.rates[className]), n: head.n, label: className };
    }
    return { rate: 0, n: head.n, label: className || "" };
  }

  /* Network, Crypto & Schema v2 Validation */
  async function fetchWithTimeout(url, options = {}, timeoutMs = FETCH_TIMEOUT_MS) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      return await fetch(url, { ...options, signal: controller.signal });
    } catch (err) {
      if (err && err.name === "AbortError") {
        throw new Error(`Request timed out after ${timeoutMs}ms: ${url}`);
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  async function sha256Hex(arrayBuffer) {
    if (!globalThis.crypto || !globalThis.crypto.subtle || typeof globalThis.crypto.subtle.digest !== "function") {
      throw new VisualizerValidationError(
        "Web Crypto API (SHA-256) is unavailable in this browser context; cannot verify data integrity.",
        "NO_WEB_CRYPTO",
      );
    }
    const digest = await globalThis.crypto.subtle.digest("SHA-256", arrayBuffer);
    const bytes = new Uint8Array(digest);
    let hex = "";
    for (let i = 0; i < bytes.length; i += 1) {
      hex += bytes[i].toString(16).padStart(2, "0");
    }
    return hex;
  }

  function isPlainObject(v) {
    return Boolean(v && typeof v === "object" && !Array.isArray(v));
  }

  function validatePlayV2(play, idx) {
    if (!isPlainObject(play)) {
      throw new VisualizerValidationError(`Play[${idx}] is not an object.`);
    }
    const requiredSections = ["assets", "situation", "model", "detection", "provenance"];
    for (const key of requiredSections) {
      if (!isPlainObject(play[key])) {
        throw new VisualizerValidationError(`Play[${idx}] missing required Schema v2 section "${key}".`);
      }
    }
    if (typeof play.assets.framePath !== "string" && typeof play.assets.overlayPath !== "string") {
      throw new VisualizerValidationError(`Play[${idx}] missing assets.framePath/overlayPath.`);
    }
    if (!isPlainObject(play.model.defensiveLook)) {
      throw new VisualizerValidationError(`Play[${idx}] missing model.defensiveLook.`);
    }
    if (!Array.isArray(play.model.rankedPlays)) {
      throw new VisualizerValidationError(`Play[${idx}] missing model.rankedPlays array.`);
    }
    if (!Number.isInteger(play.detection.nOffense) || !Number.isInteger(play.detection.nDefense)) {
      throw new VisualizerValidationError(`Play[${idx}] missing integer detection.nOffense/nDefense.`);
    }
  }

  function validatePayload(payload, manifest) {
    if (!isPlainObject(payload)) {
      throw new VisualizerValidationError("Payload must be a JSON object.");
    }
    if (payload.schemaVersion !== EXPECTED_SCHEMA_VERSION) {
      throw new VisualizerValidationError(
        `Unsupported schemaVersion: expected ${EXPECTED_SCHEMA_VERSION}, got ${String(payload.schemaVersion)}.`,
        "SCHEMA_MISMATCH",
      );
    }
    if (!Array.isArray(payload.plays) || payload.plays.length === 0) {
      throw new VisualizerValidationError("Payload contains no plays.", "EMPTY_PLAYS");
    }
    for (let i = 0; i < payload.plays.length; i += 1) {
      validatePlayV2(payload.plays[i], i);
    }
    if (manifest) {
      if (!isPlainObject(manifest)) {
        throw new VisualizerValidationError("Release manifest must be a JSON object.", "BAD_MANIFEST");
      }
      if (manifest.schemaVersion !== EXPECTED_SCHEMA_VERSION) {
        throw new VisualizerValidationError(
          `Manifest schemaVersion mismatch: expected ${EXPECTED_SCHEMA_VERSION}, got ${String(manifest.schemaVersion)}.`,
          "MANIFEST_SCHEMA_MISMATCH",
        );
      }
      if (manifest.releaseId && payload.releaseId && manifest.releaseId !== payload.releaseId) {
        throw new VisualizerValidationError(
          `Release ID mismatch between manifest (${manifest.releaseId}) and data (${payload.releaseId}).`,
          "RELEASE_MISMATCH",
        );
      }
    }
    if (!isTemplatePlaceholder(EXPECTED_RELEASE_ID) && payload.releaseId && payload.releaseId !== EXPECTED_RELEASE_ID) {
      throw new VisualizerValidationError(
        `Release ID mismatch: expected ${EXPECTED_RELEASE_ID}, got ${payload.releaseId}.`,
        "RELEASE_MISMATCH",
      );
    }
  }

  function maybeReloadForNewRelease(targetReleaseId) {
    if (!targetReleaseId || isTemplatePlaceholder(EXPECTED_RELEASE_ID)) return false;
    if (targetReleaseId === EXPECTED_RELEASE_ID) return false;
    try {
      const guarded = window.sessionStorage.getItem(RELEASE_RELOAD_GUARD_KEY);
      if (guarded === targetReleaseId) {
        return false;
      }
      window.sessionStorage.setItem(RELEASE_RELOAD_GUARD_KEY, targetReleaseId);
      const url = new URL(window.location.href);
      url.searchParams.set("release", targetReleaseId);
      window.location.replace(url.toString());
      return true;
    } catch {
      return false;
    }
  }

  function updateReleaseFooter(isError = false) {
    if (!el.releaseLabel) return;
    if (isError) {
      el.releaseLabel.textContent = "release validation failed";
      return;
    }
    const rel = state.releaseId || "unknown";
    const sha12 = state.dataSha256 ? state.dataSha256.slice(0, 12) : "unverified";
    el.releaseLabel.textContent = `release ${rel} · data sha256 ${sha12}`;
  }

  function setControlsDisabled(disabled) {
    const selectors = [
      ".railFilterBtn",
      ".tabBtn",
      "#prevBtn",
      "#nextBtn",
      "#toggleZones",
      "#toggleRoutes",
      "#toggleLabels",
      "#exportPlayBtn",
      "#revealOutcomeBtn",
      ".rankedBtn",
      ".covChip input",
      ".railItem",
    ];
    selectors.forEach((sel) => {
      document.querySelectorAll(sel).forEach((node) => {
        if ("disabled" in node) node.disabled = disabled;
      });
    });
  }

  function showFatalError(message) {
    state.failed = true;
    updateReleaseFooter(true);
    setControlsDisabled(true);
    if (el.scorebugContent) el.scorebugContent.textContent = "Release validation failed";
    if (el.scorebugMeta) el.scorebugMeta.textContent = "";
    if (!el.errorState) return;
    el.errorState.hidden = false;
    el.errorState.innerHTML = "";

    const msgSpan = document.createElement("span");
    msgSpan.textContent = message;
    el.errorState.appendChild(msgSpan);

    const reloadBtn = document.createElement("button");
    reloadBtn.type = "button";
    reloadBtn.id = "reloadReleaseBtn";
    reloadBtn.className = "ctrlBtn";
    reloadBtn.textContent = "Reload release";
    reloadBtn.addEventListener("click", () => {
      try {
        window.sessionStorage.removeItem(RELEASE_RELOAD_GUARD_KEY);
      } catch {
        // ignore storage errors
      }
      const url = new URL(window.location.href);
      url.searchParams.set("release", String(Date.now()));
      window.location.replace(url.toString());
    });
    el.errorState.appendChild(reloadBtn);
  }

  /* Notices */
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

  function renderStateNotice(issues) {
    state.hashIssues = Array.isArray(issues) ? issues : [];
    const visible = state.hashIssues.filter(
      (i) => i && i.code !== "key-case-normalized" && i.code !== "duplicate-key-same-value",
    );
    if (!el.stateNotice) return;
    if (!visible.length) {
      el.stateNotice.textContent = "";
      el.stateNotice.hidden = true;
      return;
    }
    el.stateNotice.textContent = visible.map((i) => i.message || i.code).join(" · ");
    el.stateNotice.hidden = false;
  }

  /* Legend & Layer Controls */
  function syncLegendSwatches() {
    const isFrameOnly = state.viewMode === "frame";
    const isCover0 = state.selectedCov === "Cover-0";
    const showZones = !isFrameOnly && state.layers.zones;
    const showRoutes = !isFrameOnly && state.layers.routes;
    const showBlitz = !isFrameOnly && state.layers.zones && isCover0;

    document.querySelectorAll(".swatchZone").forEach((swatch) => {
      const item = swatch.closest(".legendItem") || swatch;
      item.hidden = !showZones;
    });
    document.querySelectorAll(".swatchRoute").forEach((swatch) => {
      const item = swatch.closest(".legendItem") || swatch;
      item.hidden = !showRoutes;
    });
    document.querySelectorAll(".legendBlitz").forEach((item) => {
      item.hidden = !showBlitz;
    });
  }

  function syncLayerControlsForView() {
    const isFrameOnly = state.viewMode === "frame";
    [el.toggleZones, el.toggleRoutes, el.toggleLabels].forEach((input) => {
      if (!input) return;
      input.disabled = isFrameOnly || state.failed;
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

  function syncSplitLayout() {
    if (!el.stageCanvasWrap) return;
    const stageW = el.stagePanel ? el.stagePanel.getBoundingClientRect().width : window.innerWidth;
    const isNarrow = stageW > 0 && stageW < NARROW_SPLIT_PX;
    el.stageCanvasWrap.classList.toggle("isNarrowSplit", isNarrow);
  }

  function applyViewModeDom(mode) {
    const next = VALID_VIEWS.includes(mode) ? mode : "diagram";
    state.viewMode = next;
    if (el.stageCanvasWrap) {
      el.stageCanvasWrap.classList.remove("view-frame", "view-diagram", "view-split");
      el.stageCanvasWrap.classList.add(`view-${next}`);
    }
    const tabBtns = Array.from(document.querySelectorAll(".tabBtn"));
    const focusWasInTabs = tabBtns.includes(document.activeElement);
    tabBtns.forEach((btn) => {
      const active = btn.dataset.view === next;
      btn.setAttribute("aria-selected", active ? "true" : "false");
      btn.tabIndex = active ? 0 : -1;
    });
    if (focusWasInTabs) {
      const activeBtn = tabBtns.find((b) => b.dataset.view === next);
      if (activeBtn && document.activeElement !== activeBtn) activeBtn.focus({ preventScroll: true });
    }
    syncSplitLayout();
    syncLayerControlsForView();
  }

  /* Central State Transition (single hash writer; renderPlay NEVER writes hash) */
  function getCurrentCanonicalState() {
    const play = state.currentData;
    return {
      play: getPlaySlug(play),
      playIndex: state.currentIndex,
      call: state.selectedPlay,
      cov: state.selectedCov,
      view: state.viewMode,
      filter: state.railFilter,
    };
  }

  function clearExportStatus() {
    state.exportStatusGeneration += 1;
    if (state.exportStatusTimer) {
      clearTimeout(state.exportStatusTimer);
      state.exportStatusTimer = null;
    }
    if (el.exportStatus && el.exportStatus.textContent) {
      el.exportStatus.textContent = "";
    }
  }

  function transitionToState(next, options = {}) {
    if (!state.plays.length) return;
    clearExportStatus();
    const prev = getCurrentCanonicalState();
    const resolvedIdx = Number.isInteger(next.playIndex) && next.playIndex >= 0 && next.playIndex < state.plays.length
      ? next.playIndex
      : Math.max(0, state.plays.findIndex((p) => getPlaySlug(p) === next.play));

    const play = state.plays[resolvedIdx];
    const targetFilter = VALID_FILTERS.includes(next.filter) ? next.filter : prev.filter;
    const targetCall = PLAY_OPTIONS.includes(next.call)
      ? next.call
      : (VS ? VS.getDefaultCallForPlay(play) : (play.model.rankedPlays[0]?.playType || PLAY_OPTIONS[0]));
    const targetCov = COVERAGE_OPTIONS.includes(next.cov)
      ? next.cov
      : (VS ? VS.getDefaultCoverageForPlay(play) : "Cover-3");
    const targetView = VALID_VIEWS.includes(next.view)
      ? next.view
      : (VS ? VS.getDefaultViewForPlay(play) : (play.source === "broadcast" ? "frame" : "diagram"));

    const playChanged = resolvedIdx !== state.currentIndex || !state.currentData;
    const filterChanged = targetFilter !== state.railFilter;
    const viewChanged = targetView !== state.viewMode;
    const callChanged = targetCall !== state.selectedPlay;
    const covChanged = targetCov !== state.selectedCov;

    state.railFilter = targetFilter;
    state.selectedPlay = targetCall;
    state.selectedCov = targetCov;
    state.viewMode = targetView;

    if (options.clearIssues) {
      renderStateNotice([]);
    }

    if (playChanged) {
      renderPlay(resolvedIdx, {
        skipScroll: Boolean(options.skipScroll),
      });
    } else {
      if (viewChanged) applyViewModeDom(targetView);
      if (callChanged) updateRankedSelection();
      if (covChanged) updateCoverageChipClasses();
      if (filterChanged) updateRailFilterState();
      if (callChanged || covChanged || viewChanged) renderSvgDiagram();
      if (filterChanged) updateRailScrollShadows();
    }

    if (!options.skipHash && VS && typeof VS.serializeHashState === "function") {
      const canonicalHash = VS.serializeHashState({
        play: getPlaySlug(play),
        call: state.selectedPlay,
        cov: state.selectedCov,
        view: state.viewMode,
        filter: state.railFilter,
      });
      if (window.location.hash !== canonicalHash) {
        const shouldPush = options.historyMode === "push" || (!options.historyMode && (playChanged || filterChanged));
        if (shouldPush) {
          history.pushState(null, "", canonicalHash);
        } else {
          history.replaceState(null, "", canonicalHash);
        }
      }
    }
  }

  function ensureDiagramViewForOverlay() {
    if (state.viewMode !== "frame") return false;
    state.viewMode = "diagram";
    applyViewModeDom("diagram");
    if (el.stagePanel && typeof el.stagePanel.getBoundingClientRect === "function") {
      const rect = el.stagePanel.getBoundingClientRect();
      if (rect.top < 0 || rect.bottom > window.innerHeight) {
        el.stagePanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
    return true;
  }

  /* Diagram Delegation */
  function getCoverageOverlayCaption() {
    const cov = state.selectedCov;
    const predCov = state.predictedCov;
    const covProbs = (state.currentData && state.currentData.model && state.currentData.model.defensiveLook && state.currentData.model.defensiveLook.coverage) || {};
    const predProb = covProbs[predCov];
    if (cov && predCov && cov !== predCov) {
      const probText = Number.isFinite(Number(predProb)) ? ` ${fmtPct(predProb)}` : "";
      return `Viewing ${cov} overlay (model predicted: ${predCov}${probText})`;
    }
    return `${state.selectedPlay} vs ${cov}`;
  }

  function buildDiagramAdapter(play) {
    const det = play.detection || {};
    const coords = det.coordinates || {};
    const offCoords = Array.isArray(coords.offense) ? coords.offense : [];
    const defCoords = Array.isArray(coords.defense) ? coords.defense : [];
    return {
      ...play,
      offCoords,
      defCoords,
      defensiveLook: play.model.defensiveLook,
      nOffense: det.nOffense,
      nDefense: det.nDefense,
      nPlayers: det.nPlayers,
      exact11v11: det.exact11v11,
      degraded: det.degraded,
      losX: Number.isFinite(Number(coords.losX)) ? Number(coords.losX) : 0,
    };
  }

  function getWidthBucket(width) {
    if (width < 430) return "tiny";
    if (width < 620) return "compact";
    return "normal";
  }

  function renderSvgDiagram() {
    const play = state.currentData;
    const svg = el.playDiagramSvg;
    if (!svg || !play) return;

    const captionText = getCoverageOverlayCaption();
    if (el.diagramLabel) el.diagramLabel.textContent = captionText;
    if (el.stageCaption) el.stageCaption.textContent = captionText;

    if (!window.DiagramRenderer || typeof window.DiagramRenderer.render !== "function") {
      svg.innerHTML = "";
      if (el.diagramLabel) {
        el.diagramLabel.textContent = "Diagram renderer failed to load (DiagramRenderer missing).";
      }
      if (el.diagramScaleNote) {
        el.diagramScaleNote.textContent = "";
        el.diagramScaleNote.hidden = true;
      }
      return;
    }

    const bucket = state.diagramWidthBucket;
    const diagramData = buildDiagramAdapter(play);
    const result = window.DiagramRenderer.render(svg, diagramData, {
      selectedCov: state.selectedCov,
      selectedPlay: state.selectedPlay,
      layers: state.layers,
      compact: bucket === "compact" || bucket === "tiny",
      tiny: bucket === "tiny",
      renderedWidth: state.diagramRenderedWidth,
    });

    if (el.diagramScaleNote) {
      const aniso = result && Number(result.anisotropy);
      if (Number.isFinite(aniso) && aniso > 1.25) {
        el.diagramScaleNote.textContent = `Not to 1:1 scale (X stretched ${aniso.toFixed(2)}× for legibility)`;
        el.diagramScaleNote.hidden = false;
      } else {
        el.diagramScaleNote.textContent = "";
        el.diagramScaleNote.hidden = true;
      }
    }
  }

  /* Scorebug (NO ellipsis, NO Final score pre-reveal) */
  function renderScorebug(play) {
    const s = play.situation || {};
    const det = play.detection || {};
    const isReal = play.source === "broadcast";

    const matchup = s.matchup || play.matchup || (isReal ? "TEN @ LV" : "SYNTHETIC BDB");
    const downDist = `${fmtOrdinal(s.down || 1)} & ${s.yardsToGo ?? 10}`;
    const clock = s.clockDisplay || (s.gameSecondsRemaining != null ? fmtClockFromSeconds(s.gameSecondsRemaining) : "");
    const yardlineText = s.yardlineLabel || s.yardlineDisplay || (s.yardlineExtracted && s.yardline100 != null ? `${s.yardline100} TO EZ` : "");
    const scoreDisplay = s.scoreDisplay && !/final/i.test(String(s.scoreDisplay)) ? String(s.scoreDisplay) : "";
    const formText = s.formationTag || `${s.offenseFormation || "SHOTGUN"} ${s.receiverAlignment || "2×2"}`.trim();
    const formIsDefault = !isReal && !s.formationTag;

    const badge = isReal
      ? `<span class="sbBadge sbBadgeReal">REAL · FOX</span>`
      : `<span class="sbBadge">SYNTHETIC</span>`;

    const parts = [
      badge,
      `<span>${escapeHtml(matchup)}</span>`,
      `<span>${escapeHtml(downDist)}</span>`,
    ];
    if (clock) parts.push(`<span>${escapeHtml(clock)}</span>`);
    if (yardlineText) parts.push(`<span class="sbYardline">${escapeHtml(yardlineText)}</span>`);
    if (scoreDisplay) parts.push(`<span>${escapeHtml(scoreDisplay)}</span>`);
    parts.push(
      formIsDefault
        ? `<span class="sbFormation sbDefault" title="Inferred default formation metadata">${escapeHtml(formText)}</span>`
        : `<span class="sbFormation">${escapeHtml(formText)}</span>`,
    );

    if (el.scorebugContent) {
      el.scorebugContent.innerHTML = parts.join(` <span class="sbSep">·</span> `);
    }

    if (el.scorebugMeta) {
      const countStatus = `${det.nOffense}v${det.nDefense}`;
      const gameDate = formatShortDate(s.gameDate || (isReal ? "" : "HELD-OUT"));
      const venueShort = formatVenueShort(s.venue);
      const baseMeta = [countStatus, gameDate].filter(Boolean).join(" · ");
      el.scorebugMeta.innerHTML = venueShort
        ? `${escapeHtml(baseMeta)}<span class="sbMetaVenue"> · ${escapeHtml(venueShort)}</span>`
        : escapeHtml(baseMeta);
    }
  }

  /* Filmstrip Rail (created once, updated in-place) */
  function formatFilmstripTitle(play, synthIdx) {
    const s = play.situation || {};
    const det = play.detection || {};
    if (play.source === "broadcast") {
      const down = s.down ? `${fmtOrdinal(s.down).toLowerCase()} & ${s.yardsToGo ?? "?"}` : "";
      const clock = s.clockDisplay || (s.gameSecondsRemaining != null ? fmtClockFromSeconds(s.gameSecondsRemaining) : "");
      if (down && clock) return `${down} · ${clock}`;
      if (down) return down;
      return play.label || getPlaySlug(play);
    }
    const letter = String.fromCharCode(65 + (synthIdx % 26));
    return `Synthetic ${letter} · ${det.nOffense}v${det.nDefense}`;
  }

  function buildPlayRailOnce() {
    if (!el.playRailList || state.dom.railBuilt) return;
    el.playRailList.innerHTML = "";
    state.dom.railButtons = [];

    const realGroup = document.createElement("div");
    realGroup.className = "railGroup";
    realGroup.innerHTML = `<div class="railGroupTitle"><span>REAL</span><span class="railGroupCount">0</span></div><div class="railList"></div>`;

    const synthGroup = document.createElement("div");
    synthGroup.className = "railGroup";
    synthGroup.innerHTML = `<div class="railGroupTitle"><span>SYNTHETIC</span><span class="railGroupCount">0</span></div><div class="railList"></div>`;

    const emptyMsg = document.createElement("div");
    emptyMsg.className = "railEmpty monoTag";
    emptyMsg.hidden = true;

    const realList = realGroup.querySelector(".railList");
    const synthList = synthGroup.querySelector(".railList");
    let synthCounter = 0;

    state.plays.forEach((play, idx) => {
      const det = play.detection || {};
      const assets = play.assets || {};
      const s = play.situation || {};
      const isReal = play.source === "broadcast";
      const thumb = withAssetVersion(assets.thumbPath || assets.framePath || assets.overlayPath || "");
      const isExact = det.nOffense === 11 && det.nDefense === 11;
      const dd = `${s.down || "?"}&${s.yardsToGo ?? "?"}`;
      const shortTitle = formatFilmstripTitle(play, isReal ? 0 : synthCounter++);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "railItem";
      btn.dataset.idx = String(idx);
      btn.setAttribute("aria-current", "false");
      btn.innerHTML = `
        <img class="railThumb" src="${escapeHtml(thumb)}" alt="" loading="lazy" />
        <span class="railInfo">
          <span class="railTitle">${escapeHtml(shortTitle)}</span>
          <span class="railMeta">
            <span>${escapeHtml(dd)}</span>
            <span class="${isExact ? "railCountOk" : "railCountWarn"}">${det.nOffense}v${det.nDefense}</span>
          </span>
        </span>
      `;
      btn.addEventListener("click", () => {
        if (state.failed) return;
        transitionToState(
          {
            playIndex: idx,
            play: getPlaySlug(play),
            call: VS ? VS.getDefaultCallForPlay(play) : undefined,
            cov: VS ? VS.getDefaultCoverageForPlay(play) : undefined,
            view: VS ? VS.getDefaultViewForPlay(play) : undefined,
            filter: state.railFilter,
          },
          { historyMode: "push", clearIssues: true },
        );
      });

      if (isReal) realList.appendChild(btn);
      else synthList.appendChild(btn);
      state.dom.railButtons.push({ btn, idx, play, isReal });
    });

    el.playRailList.appendChild(realGroup);
    el.playRailList.appendChild(synthGroup);
    el.playRailList.appendChild(emptyMsg);
    state.dom.railGroups = { real: realGroup, synthetic: synthGroup, empty: emptyMsg };
    state.dom.railBuilt = true;
  }

  function updateRailFilterState() {
    buildPlayRailOnce();
    let realCount = 0;
    let synthCount = 0;
    let totalMatched = 0;

    for (const entry of state.dom.railButtons) {
      const visible = playMatchesFilter(entry.play, state.railFilter);
      entry.btn.hidden = !visible;
      entry.btn.setAttribute("aria-current", entry.idx === state.currentIndex ? "true" : "false");
      if (visible) {
        totalMatched += 1;
        if (entry.isReal) realCount += 1;
        else synthCount += 1;
      }
    }

    if (state.dom.railGroups.real) {
      state.dom.railGroups.real.hidden = realCount === 0;
      const cnt = state.dom.railGroups.real.querySelector(".railGroupCount");
      if (cnt) cnt.textContent = String(realCount);
    }
    if (state.dom.railGroups.synthetic) {
      state.dom.railGroups.synthetic.hidden = synthCount === 0;
      const cnt = state.dom.railGroups.synthetic.querySelector(".railGroupCount");
      if (cnt) cnt.textContent = String(synthCount);
    }
    if (state.dom.railGroups.empty) {
      state.dom.railGroups.empty.hidden = totalMatched > 0;
      state.dom.railGroups.empty.textContent = `No plays match the "${state.railFilter}" filter.`;
    }

    if (el.railFilterCount) {
      el.railFilterCount.textContent = state.railFilter === "all"
        ? `${state.plays.length}`
        : `${totalMatched}/${state.plays.length}`;
    }

    document.querySelectorAll(".railFilterBtn").forEach((btn) => {
      const active = btn.dataset.filter === state.railFilter;
      btn.setAttribute("aria-selected", active ? "true" : "false");
      btn.tabIndex = active ? 0 : -1;
    });

    updateRailScrollShadows();
  }

  function updateRailScrollShadows() {
    const wrap = el.railScrollWrap;
    const scroller = el.playRailList;
    if (!wrap || !scroller) return;
    const maxScroll = scroller.scrollWidth - scroller.clientWidth;
    const canLeft = scroller.scrollLeft > 2;
    const canRight = maxScroll > 2 && scroller.scrollLeft < maxScroll - 2;
    wrap.classList.toggle("canScrollLeft", canLeft);
    wrap.classList.toggle("canScrollRight", canRight);
  }

  function getFilteredPlayEntries() {
    return state.plays
      .map((play, idx) => ({ play, idx }))
      .filter(({ play }) => playMatchesFilter(play, state.railFilter));
  }

  function stepFilteredPlay(dir) {
    const filtered = getFilteredPlayEntries();
    if (!filtered.length) return;
    const pos = filtered.findIndex((entry) => entry.idx === state.currentIndex);
    const nextPos = pos === -1
      ? (dir > 0 ? 0 : filtered.length - 1)
      : (pos + dir + filtered.length) % filtered.length;
    const target = filtered[nextPos];
    transitionToState(
      {
        playIndex: target.idx,
        play: getPlaySlug(target.play),
        call: VS ? VS.getDefaultCallForPlay(target.play) : undefined,
        cov: VS ? VS.getDefaultCoverageForPlay(target.play) : undefined,
        view: VS ? VS.getDefaultViewForPlay(target.play) : undefined,
        filter: state.railFilter,
      },
      { historyMode: "push", clearIssues: true },
    );
  }

  function setRailFilter(filterKey) {
    const nextFilter = VALID_FILTERS.includes(filterKey) ? filterKey : "all";
    const matching = state.plays
      .map((play, idx) => ({ play, idx }))
      .filter(({ play }) => playMatchesFilter(play, nextFilter));
    const currentOk = matching.some((e) => e.idx === state.currentIndex);
    const target = currentOk ? { idx: state.currentIndex, play: state.plays[state.currentIndex] } : matching[0];
    if (!target) {
      state.railFilter = nextFilter;
      updateRailFilterState();
      return;
    }
    transitionToState(
      {
        playIndex: target.idx,
        play: getPlaySlug(target.play),
        call: currentOk ? state.selectedPlay : (VS ? VS.getDefaultCallForPlay(target.play) : undefined),
        cov: currentOk ? state.selectedCov : (VS ? VS.getDefaultCoverageForPlay(target.play) : undefined),
        view: currentOk ? state.viewMode : (VS ? VS.getDefaultViewForPlay(target.play) : undefined),
        filter: nextFilter,
      },
      { historyMode: "push", clearIssues: true },
    );
  }

  /* Call Card */
  function renderCallCard(play) {
    const look = play.model.defensiveLook || {};
    const det = play.detection || {};
    const [covName, covProb] = getTopEntry(look.coverage);
    const [shellName, shellProb] = getTopEntry(look.shell);
    const [mzName, mzProb] = getTopEntry(look.manZone);
    const [blitzName, blitzProb] = getTopEntry(look.blitz);
    const passProb = Number(play.model.runPass?.Pass || 0);
    const runProb = Math.max(0, 1 - passProb);
    const rpCall = passProb >= runProb ? "Pass" : "Run";
    const rpProb = Math.max(passProb, runProb);

    const covBase = getClassBaseRate("coverage", covName);
    const covDelta = (Number(covProb) - covBase.rate) * 100;
    const covDeltaStr = `${covDelta >= 0 ? "+" : ""}${covDelta.toFixed(1)} pp vs ${covName} base`;

    if (el.callCardSource) {
      el.callCardSource.textContent = play.source === "broadcast" ? "REAL FRAME" : "SYNTHETIC";
    }

    if (el.callHero) {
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
    }

    if (el.verdictPill && el.verdictNote) {
      const exact11v11 = det.nOffense === 11 && det.nDefense === 11;
      const isDegraded = det.degraded === true || det.stageUsed === "degraded" || !exact11v11;
      el.verdictPill.className = "verdictPill";
      if (isDegraded) {
        el.verdictPill.classList.add("isAbstain");
        el.verdictPill.textContent = "ABSTAIN";
        el.verdictNote.textContent = !exact11v11
          ? `Incomplete frame (${det.nOffense}v${det.nDefense}) — not 11v11`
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
        (play.source === "broadcast" || exact11v11)
      ) {
        const coherence = window.DiagramRenderer.checkShellCoherence(look);
        if (coherence && coherence.conflict) {
          const warnText = coherence.summary || coherence.message || `Unresolved: ${coherence.shellTop} vs ${coherence.covTop}`;
          el.verdictNote.textContent = el.verdictNote.textContent
            ? `${el.verdictNote.textContent} · ${warnText}`
            : warnText;
        }
      }
    }

    const miniRows = [
      ["Shell", shellName, shellProb, getClassBaseRate("shell", shellName)],
      ["Man / Zone", mzName, mzProb, getClassBaseRate("manZone", mzName)],
      ["Blitz", blitzName, blitzProb, getClassBaseRate("blitz", blitzName)],
      ["Run / Pass", rpCall, rpProb, getClassBaseRate("isPass", rpCall)],
    ];

    if (el.callMiniGrid) {
      el.callMiniGrid.innerHTML = miniRows.map(([lbl, name, prob, base]) => {
        const delta = (Number(prob) - base.rate) * 100;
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
  }

  /* Actual Outcome Card (removed from DOM when hidden; reset on play switch) */
  function ensureRevealOutcomeBtn() {
    if (!el.actualOutcomeCard) return null;
    let btn = el.revealOutcomeBtn || document.getElementById("revealOutcomeBtn");
    if (!btn) {
      btn = document.createElement("button");
      btn.type = "button";
      btn.id = "revealOutcomeBtn";
      btn.className = "ctrlBtn revealBtn";
      el.actualOutcomeCard.insertBefore(btn, el.actualOutcomeBody || null);
    }
    btn.setAttribute("aria-controls", "actualOutcomeBody");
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

  function renderActualOutcomeCard(play) {
    if (!el.actualOutcomeCard || !el.actualOutcomeBody) return;
    const s = play.situation || {};
    const prov = play.provenance || {};
    const urls = prov.sourceUrls || {};
    const actualPlay = s.actualPlay || "";
    const hasOutcome = Boolean(play.source === "broadcast" && actualPlay);
    const btn = ensureRevealOutcomeBtn();

    if (!hasOutcome) {
      el.actualOutcomeCard.hidden = true;
      el.actualOutcomeBody.hidden = true;
      el.actualOutcomeBody.innerHTML = "";
      if (btn) {
        btn.hidden = true;
        btn.textContent = "Reveal actual play";
        btn.setAttribute("aria-expanded", "false");
      }
      return;
    }

    el.actualOutcomeCard.hidden = false;
    if (!state.outcomeRevealed) {
      if (btn) {
        btn.hidden = false;
        btn.textContent = "Reveal actual play";
        btn.setAttribute("aria-expanded", "false");
      }
      el.actualOutcomeBody.hidden = true;
      el.actualOutcomeBody.innerHTML = "";
      return;
    }

    if (btn) {
      btn.hidden = false;
      btn.textContent = "Hide actual play";
      btn.setAttribute("aria-expanded", "true");
    }
    el.actualOutcomeBody.hidden = false;

    const actualResult = s.actualResult || "Not recorded";
    const nextPlay = s.nextPlay || "Not recorded";
    const covGT = s.coverageGroundTruth || "Not charted in public play-by-play";
    const finalScoreRow = s.finalScore
      ? `<div class="outcomeRow"><span class="outcomeKey">Final score</span><span class="outcomeVal outcomeMuted">${escapeHtml(s.finalScore)}</span></div>`
      : "";

    const sourceLinks = [];
    if (urls.espn) sourceLinks.push(`<a href="${escapeHtml(urls.espn)}" target="_blank" rel="noopener noreferrer">ESPN PBP</a>`);
    if (urls.pfr) sourceLinks.push(`<a href="${escapeHtml(urls.pfr)}" target="_blank" rel="noopener noreferrer">PFR Boxscore</a>`);

    el.actualOutcomeBody.innerHTML = `
      <div class="outcomeRow">
        <span class="outcomeKey">Play called</span>
        <span class="outcomeVal">${escapeHtml(actualPlay)}</span>
      </div>
      <div class="outcomeRow">
        <span class="outcomeKey">Result</span>
        <span class="outcomeVal">${escapeHtml(actualResult)}</span>
      </div>
      <div class="outcomeRow">
        <span class="outcomeKey">Next play</span>
        <span class="outcomeVal">${escapeHtml(nextPlay)}</span>
      </div>
      <div class="outcomeRow">
        <span class="outcomeKey">Coverage</span>
        <span class="outcomeVal outcomeMuted">${escapeHtml(covGT)}</span>
      </div>
      ${finalScoreRow}
      ${sourceLinks.length ? `<div class="outcomeSources">${sourceLinks.join(' <span aria-hidden="true">·</span> ')}${prov.sourceAccessedDate ? ` <span class="outcomeScope">Accessed ${escapeHtml(prov.sourceAccessedDate)}</span>` : ""}</div>` : ""}
    `;
  }

  /* Probability Bars */
  function renderProbBars(play) {
    if (!el.probBarsWrap) return;
    const look = play.model.defensiveLook || {};
    const specs = [
      { key: "coverage", title: "Coverage", probs: play.model.coverageTop5PlusOther || look.coverage, includeOther: true },
      { key: "shell", title: "Shell", probs: look.shell, includeOther: false },
      { key: "manZone", title: "Man / Zone", probs: look.manZone, includeOther: false },
      { key: "blitz", title: "Blitz", probs: look.blitz, includeOther: false },
      { key: "runBox", title: "Run Box", probs: look.runBox, includeOther: false },
      { key: "runFront", title: "Run Front", probs: look.runFront, includeOther: false },
    ];

    el.probBarsWrap.innerHTML = specs.map((spec) => {
      const entries = Object.entries(spec.probs || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
      if (!entries.length) return "";
      const headBase = getHeadClassRates(spec.key);
      const groupN = headBase.n;

      let rows = [];
      if (spec.includeOther) {
        const nonOther = entries.filter(([k]) => k !== "Other").slice(0, 5);
        const top5Names = new Set(nonOther.map(([k]) => k));
        const topSumRaw = nonOther.reduce((acc, [, v]) => acc + Number(v || 0), 0);
        const otherRaw = Math.max(0, entries.reduce((acc, [, v]) => acc + Number(v || 0), 0) - topSumRaw);
        const otherBaseRate = Object.entries(headBase.rates || {})
          .filter(([k]) => !top5Names.has(k))
          .reduce((acc, [, v]) => acc + Number(v || 0), 0);

        rows = nonOther.map(([k, v], i) => {
          const base = getClassBaseRate(spec.key, k);
          return { name: k, val: Number(v || 0), isTop: i === 0, isOther: false, baseRate: base.rate, baseN: base.n };
        });
        rows.push({
          name: "Other",
          val: otherRaw,
          isTop: false,
          isOther: true,
          baseRate: otherBaseRate,
          baseN: groupN,
        });
        const rounded = rows.map((r) => Number((r.val * 100).toFixed(1)));
        const diff = Number((100 - rounded.reduce((a, b) => a + b, 0)).toFixed(1));
        rounded[rounded.length - 1] = Math.max(0, Number((rounded[rounded.length - 1] + diff).toFixed(1)));
        rows.forEach((r, i) => { r.pctDisplay = rounded[i]; });
      } else {
        rows = entries.slice(0, 3).map(([k, v], i) => {
          const base = getClassBaseRate(spec.key, k);
          return {
            name: k,
            val: Number(v || 0),
            isTop: i === 0,
            isOther: k === "Other",
            pctDisplay: Number((Number(v || 0) * 100).toFixed(1)),
            baseRate: base.rate,
            baseN: base.n,
          };
        });
      }

      const totalShown = spec.includeOther ? rows.reduce((a, r) => a + r.pctDisplay, 0).toFixed(1) : null;
      const barsHtml = rows.map((r) => {
        const width = Math.max(0, Math.min(100, r.pctDisplay));
        const basePct = Math.max(0, Math.min(100, Number(r.baseRate || 0) * 100));
        const rowCls = `probBarRow${r.isTop ? " isTop" : ""}${r.isOther ? " isOther" : ""}`;
        return `
          <div class="${rowCls}">
            <div class="probBarHead">
              <span>${escapeHtml(r.name)}</span>
              <span>${r.pctDisplay.toFixed(1)}% <span class="probBarBase">(base ${basePct.toFixed(1)}%)</span></span>
            </div>
            <div class="probBarTrack">
              <div class="probBarFill" style="width:${width.toFixed(1)}%"></div>
              <span class="baseTick" style="left:${basePct.toFixed(1)}%" title="Historical ${escapeHtml(r.name)} base rate: ${basePct.toFixed(1)}% (n=${Number(r.baseN || groupN).toLocaleString()})"></span>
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

  /* Ranked Plays (5 buttons created once, updated in-place for focus preservation) */
  const EPA_MIN = -0.35;
  const EPA_MAX = 0.65;
  const EPA_SPAN = EPA_MAX - EPA_MIN;
  const epaToPct = (v) => Math.max(0, Math.min(100, ((v - EPA_MIN) / EPA_SPAN) * 100));

  function ensureRankedButtons() {
    if (!el.rankedPlaysList || state.dom.rankedBuilt) return;
    el.rankedPlaysList.innerHTML = "";
    const axis = document.createElement("div");
    axis.className = "epaAxisLegend";
    axis.innerHTML = `<span>${EPA_MIN.toFixed(2)}</span><span>0.00 EPA</span><span>+${EPA_MAX.toFixed(2)}</span>`;
    el.rankedPlaysList.appendChild(axis);

    const zeroPct = epaToPct(0);
    state.dom.rankedNodes = [];

    for (let i = 0; i < 5; i += 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rankedBtn";
      btn.setAttribute("aria-pressed", "false");
      btn.innerHTML = `
        <div class="rankedRowTop">
          <span class="rankedName"><span class="rankedRank">${i + 1}.</span><span class="rankedPlayText"></span></span>
          <span class="rankedEpa"></span>
        </div>
        <div class="epaTrack" aria-hidden="true">
          <span class="epaZeroLine" style="left:${zeroPct.toFixed(1)}%"></span>
          <span class="epaBar"></span>
          <span class="epaWhisker"></span>
          <span class="epaWhiskerCap epaCapLeft"></span>
          <span class="epaWhiskerCap epaCapRight"></span>
        </div>
        <div class="epaStdText"></div>
      `;
      btn.addEventListener("click", () => {
        if (state.failed) return;
        const playType = btn.dataset.play;
        if (!playType) return;
        const nextView = state.viewMode === "frame" ? "diagram" : state.viewMode;
        transitionToState(
          { ...getCurrentCanonicalState(), call: playType, view: nextView },
          { historyMode: "replace", clearIssues: true },
        );
      });
      el.rankedPlaysList.appendChild(btn);
      state.dom.rankedNodes.push({
        btn,
        name: btn.querySelector(".rankedPlayText"),
        epa: btn.querySelector(".rankedEpa"),
        bar: btn.querySelector(".epaBar"),
        whisker: btn.querySelector(".epaWhisker"),
        capL: btn.querySelector(".epaCapLeft"),
        capR: btn.querySelector(".epaCapRight"),
        stdText: btn.querySelector(".epaStdText"),
      });
    }
    state.dom.rankedBuilt = true;
  }

  function updateRankedPlays(play) {
    ensureRankedButtons();
    const ranked = (play.model && Array.isArray(play.model.rankedPlays)) ? play.model.rankedPlays : [];
    const zeroPct = epaToPct(0);

    for (let i = 0; i < state.dom.rankedNodes.length; i += 1) {
      const node = state.dom.rankedNodes[i];
      const item = ranked[i];
      if (!item) {
        node.btn.hidden = true;
        node.btn.dataset.play = "";
        continue;
      }
      const epa = Number(item.expectedEpa || 0);
      const std = Number(item.uncertaintyStd || 0);
      const isPos = epa >= 0;
      const barLeft = isPos ? zeroPct : epaToPct(epa);
      const barRight = isPos ? epaToPct(epa) : zeroPct;
      const barWidth = Math.max(0.8, barRight - barLeft);
      const wLeft = epaToPct(epa - std);
      const wRight = epaToPct(epa + std);
      const wWidth = Math.max(1, wRight - wLeft);
      const sign = isPos ? "+" : "";

      node.btn.hidden = false;
      node.btn.dataset.play = item.playType;
      node.btn.setAttribute("aria-pressed", item.playType === state.selectedPlay ? "true" : "false");
      node.name.textContent = item.playType;
      node.epa.textContent = `${sign}${epa.toFixed(3)} EPA`;
      node.epa.className = `rankedEpa ${isPos ? "pos" : "neg"}`;
      node.bar.className = `epaBar ${isPos ? "pos" : "neg"}`;
      node.bar.style.left = `${barLeft.toFixed(1)}%`;
      node.bar.style.width = `${barWidth.toFixed(1)}%`;
      node.whisker.style.left = `${wLeft.toFixed(1)}%`;
      node.whisker.style.width = `${wWidth.toFixed(1)}%`;
      node.capL.style.left = `${wLeft.toFixed(1)}%`;
      node.capR.style.left = `${wRight.toFixed(1)}%`;
      node.stdText.textContent = `± ${std.toFixed(3)} EPA uncertainty · key ${i + 1}`;
    }
  }

  function updateRankedSelection() {
    for (const node of state.dom.rankedNodes) {
      node.btn.setAttribute("aria-pressed", node.btn.dataset.play === state.selectedPlay ? "true" : "false");
    }
  }

  /* Coverage Chips (6 nodes created once, updated in-place for focus preservation) */
  function ensureCoverageChips() {
    if (!el.covChips || state.dom.covChipsBuilt) return;
    el.covChips.innerHTML = "";
    state.dom.covChipNodes.clear();

    for (const cov of COVERAGE_OPTIONS) {
      const label = document.createElement("label");
      label.className = "covChip";

      const input = document.createElement("input");
      input.type = "radio";
      input.name = "coverageOverlay";
      input.value = cov;

      const dot = document.createElement("span");
      dot.className = "covChipDot";
      dot.title = "Predicted by model";
      dot.hidden = true;

      const textWrap = document.createElement("span");
      const nameSpan = document.createElement("span");
      nameSpan.textContent = cov;
      const probSpan = document.createElement("span");
      probSpan.className = "covChipProb";
      textWrap.appendChild(nameSpan);
      textWrap.appendChild(document.createTextNode(" "));
      textWrap.appendChild(probSpan);

      label.appendChild(input);
      label.appendChild(dot);
      label.appendChild(textWrap);

      input.addEventListener("change", () => {
        if (state.failed) return;
        clearTransientNotice();
        const nextView = state.viewMode === "frame" ? "diagram" : state.viewMode;
        transitionToState(
          { ...getCurrentCanonicalState(), cov: input.value, view: nextView },
          { historyMode: "replace", clearIssues: true },
        );
      });

      el.covChips.appendChild(label);
      state.dom.covChipNodes.set(cov, { label, input, dot, probSpan });
    }
    state.dom.covChipsBuilt = true;
  }

  function updateCoverageChipClasses() {
    ensureCoverageChips();
    const activeEl = document.activeElement;
    const focusWasInside = Boolean(activeEl && el.covChips && el.covChips.contains(activeEl));
    const covProbs = (state.currentData && state.currentData.model && state.currentData.model.defensiveLook && state.currentData.model.defensiveLook.coverage) || {};
    for (const cov of COVERAGE_OPTIONS) {
      const node = state.dom.covChipNodes.get(cov);
      if (!node) continue;
      const active = cov === state.selectedCov;
      const isPred = cov === state.predictedCov;
      const prob = covProbs[cov];
      node.input.checked = active;
      node.label.classList.toggle("isSelected", active);
      node.dot.hidden = !isPred;
      node.probSpan.textContent = Number.isFinite(Number(prob)) ? fmtPct(prob) : "";
    }
    if (focusWasInside) {
      const nextNode = state.dom.covChipNodes.get(state.selectedCov);
      if (nextNode && nextNode.input && document.activeElement !== nextNode.input) {
        nextNode.input.focus({ preventScroll: true });
      }
    }
    syncLegendSwatches();
  }

  /* Evidence Drawer */
  function renderEvidence(play) {
    const det = play.detection || {};
    const ev = det.evidence || {};
    const sc = ev.stageConfidences || {};
    const dc = ev.defenseConfidences || {};
    const errLabel = ev.mappingErrLabel || "2.877 yd mean / 6.312 yd p90";
    const [blitzTopLabel] = getTopEntry(play.model.defensiveLook?.blitz);
    const blitzLabel = blitzTopLabel && blitzTopLabel !== "—" ? blitzTopLabel : "Blitz";

    if (el.evidenceList) {
      const rows = [
        ["Detected counts", ev.countsText || `${det.nOffense} offense, ${det.nDefense} defense`],
        ["Mapping method", det.mappingMethod ? `${det.mappingMethod} (${errLabel})` : errLabel],
        ["Detect / Field / Form", `${fmtPct(sc.detect)} / ${fmtPct(sc.fieldMap)} / ${fmtPct(sc.formation)}`],
        ["Shell / Man-Zone", `${fmtPct(dc.shell)} / ${fmtPct(dc.manZone)}`],
        [`Coverage / ${blitzLabel}`, `${fmtPct(dc.coverage)} / ${fmtPct(dc.blitz)}`],
      ];
      el.evidenceList.innerHTML = rows.map(([k, v]) => `
        <div class="evItem"><span class="evKey">${escapeHtml(k)}</span><span class="evVal">${escapeHtml(v)}</span></div>
      `).join("");
    }

    if (el.visionGapList) {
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
    }

    if (el.drawerSummaryMeta) {
      el.drawerSummaryMeta.textContent = `${det.mappingMethod || "hough-lines"} · ${errLabel}`;
    }
  }

  /* Main Play Renderer (NEVER writes hash) */
  function renderPlay(idx, opts = {}) {
    const play = state.plays[idx];
    if (!play) return;
    const det = play.detection || {};
    const assets = play.assets || {};

    clearTransientNotice();
    state.outcomeRevealed = false;
    state.currentIndex = idx;
    state.currentData = play;
    state.predictedCov = VS ? VS.getDefaultCoverageForPlay(play) : "Cover-3";

    if (el.actualOutcomeBody) el.actualOutcomeBody.innerHTML = "";
    applyViewModeDom(state.viewMode);
    renderScorebug(play);
    updateRailFilterState();

    const activeRail = el.playRailList && el.playRailList.querySelector('[aria-current="true"]');
    if (activeRail && !opts.skipScroll) {
      scrollRailCardIntoView(activeRail);
    }

    const isIncompleteSynth = play.source !== "broadcast" && (det.nOffense !== 11 || det.nDefense !== 11);
    if (el.countWarning) {
      if (det.countWarning || isIncompleteSynth) {
        const note = "Incomplete count — recorded synthetic stress example";
        el.countWarning.hidden = false;
        el.countWarning.textContent = det.countWarning
          ? (isIncompleteSynth && !String(det.countWarning).includes("Incomplete count")
              ? `${note}. ${det.countWarning}`
              : det.countWarning)
          : note;
      } else {
        el.countWarning.hidden = true;
        el.countWarning.textContent = "";
      }
    }

    // Native frame aspect & versioned asset URL
    const imgW = Number(assets.imageWidth);
    const imgH = Number(assets.imageHeight);
    if (el.stageFrameWrap && imgW > 0 && imgH > 0) {
      el.stageFrameWrap.style.setProperty("--frame-aspect", `${imgW} / ${imgH}`);
    }
    if (el.overlayImg) {
      const imgSrc = withAssetVersion(assets.framePath || assets.overlayPath || "");
      el.overlayImg.src = imgSrc;
      if (imgW > 0 && imgH > 0) {
        el.overlayImg.width = imgW;
        el.overlayImg.height = imgH;
      }
      el.overlayImg.alt = `Pre-snap broadcast frame for ${play.label || getPlaySlug(play)}: ${det.nOffense} offense, ${det.nDefense} defense`;
    }
    if (el.visionCaption) {
      const nLines = Number.isFinite(Number(det.nLines)) ? ` · ${det.nLines} yard lines` : "";
      el.visionCaption.textContent = `${det.nPlayers ?? (det.nOffense + det.nDefense)} detected (${det.nOffense} offense, ${det.nDefense} defense)${nLines}`;
    }

    // Run/Pass Split
    const passBase = getClassBaseRate("isPass", "Pass");
    const passPctNum = Number(((play.model.runPass?.Pass || 0) * 100).toFixed(1));
    const runPctNum = Math.max(0, Number((100 - passPctNum).toFixed(1)));
    if (el.passPct) el.passPct.textContent = `${passPctNum.toFixed(1)}%`;
    if (el.runPct) el.runPct.textContent = `${runPctNum.toFixed(1)}%`;
    if (el.rpSplitPass) el.rpSplitPass.style.width = `${passPctNum.toFixed(1)}%`;
    if (el.rpSplitRun) el.rpSplitRun.style.width = `${runPctNum.toFixed(1)}%`;
    if (el.rpBaseTick) el.rpBaseTick.style.left = `${(passBase.rate * 100).toFixed(1)}%`;
    if (el.rpBaseTag) el.rpBaseTag.textContent = `base ${(passBase.rate * 100).toFixed(1)}% Pass (n=${passBase.n.toLocaleString()})`;
    if (el.rationaleList) {
      el.rationaleList.innerHTML = (play.model.rationale || []).slice(0, 4).map((note) => `<li>${escapeHtml(note)}</li>`).join("");
    }

    renderCallCard(play);
    renderActualOutcomeCard(play);
    renderProbBars(play);
    updateRankedPlays(play);
    updateCoverageChipClasses();
    renderSvgDiagram();
    renderEvidence(play);
    syncLayerControlsForView();
  }

  function scrollRailCardIntoView(card) {
    const scroller = el.playRailList;
    if (!scroller || !card || typeof scroller.scrollTo !== "function") return;
    const pad = 12;
    const sRect = scroller.getBoundingClientRect();
    const cRect = card.getBoundingClientRect();
    if (scroller.scrollWidth > scroller.clientWidth + 1) {
      const targetLeft = scroller.scrollLeft + (cRect.left - sRect.left) - pad;
      const rightDelta = (cRect.right + pad) - sRect.right;
      if (cRect.left < sRect.left + pad) {
        scroller.scrollTo({ left: Math.max(0, targetLeft), behavior: "auto" });
      } else if (rightDelta > 0) {
        scroller.scrollTo({ left: scroller.scrollLeft + rightDelta, behavior: "auto" });
      }
    }
    if (scroller.scrollHeight > scroller.clientHeight + 1) {
      const targetTop = scroller.scrollTop + (cRect.top - sRect.top) - pad;
      const bottomDelta = (cRect.bottom + pad) - sRect.bottom;
      if (cRect.top < sRect.top + pad) {
        scroller.scrollTo({ top: Math.max(0, targetTop), behavior: "auto" });
      } else if (bottomDelta > 0) {
        scroller.scrollTo({ top: scroller.scrollTop + bottomDelta, behavior: "auto" });
      }
    }
  }

  /* Export v1 Wrapper JSON with clear-then-set rAF live announcement */
  function announceExportStatus(message) {
    if (!el.exportStatus) return;
    clearExportStatus();
    const gen = state.exportStatusGeneration;
    requestAnimationFrame(() => {
      if (!el.exportStatus || gen !== state.exportStatusGeneration) return;
      el.exportStatus.textContent = message;
    });
    state.exportStatusTimer = setTimeout(() => {
      if (gen !== state.exportStatusGeneration) return;
      if (el.exportStatus) el.exportStatus.textContent = "";
      state.exportStatusTimer = null;
    }, EXPORT_ANNOUNCE_MS);
  }

  function exportCurrentPlaySnapshot() {
    const play = state.currentData;
    if (!play) return;
    const slug = getPlaySlug(play) || "play";
    const filename = `${slug}_audit.json`;
    const wrapper = {
      exportVersion: 1,
      releaseId: state.releaseId,
      schemaVersion: state.schemaVersion,
      dataSha256: state.dataSha256,
      exportedAt: new Date().toISOString(),
      state: {
        play: slug,
        call: state.selectedPlay,
        cov: state.selectedCov,
        view: state.viewMode,
        filter: state.railFilter,
      },
      play,
    };
    const blob = new Blob([JSON.stringify(wrapper, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    announceExportStatus(`Exported ${filename}`);
  }

  /* Hash Routing */
  function applyHashString(rawHash, opts = {}) {
    if (!VS) return;
    const parsed = VS.parseHash(rawHash);
    const resolved = VS.resolveHashState(parsed, state.plays);
    if (resolved.kind === "reserved") return;

    renderStateNotice(resolved.issues);
    transitionToState(resolved.state, {
      skipHash: resolved.kind === "empty" && resolved.issues.length === 0,
      historyMode: "replace",
      skipScroll: Boolean(opts.skipScroll),
    });
  }

  function handleHashChange() {
    const rawHash = window.location.hash;
    if (!state.loaded) {
      state.pendingHash = rawHash;
      return;
    }
    if (state.failed) return;
    applyHashString(rawHash);
  }

  function cycleCoverage() {
    const idx = COVERAGE_OPTIONS.indexOf(state.selectedCov);
    const nextCov = COVERAGE_OPTIONS[(idx + 1) % COVERAGE_OPTIONS.length];
    clearTransientNotice();
    const switched = ensureDiagramViewForOverlay();
    transitionToState(
      { ...getCurrentCanonicalState(), cov: nextCov, view: state.viewMode },
      { historyMode: "replace", clearIssues: true },
    );
    if (switched) {
      showTransientNotice(`Switched to Diagram — ${getCoverageOverlayCaption()}`, 3200);
    }
  }

  function isTextInputTarget(target) {
    if (!target) return false;
    if (target.isContentEditable) return true;
    const tag = target.tagName ? target.tagName.toLowerCase() : "";
    if (tag === "textarea" || tag === "select") return true;
    if (tag === "input") {
      const type = String(target.type || "text").toLowerCase();
      return ["text", "search", "email", "url", "tel", "password", "number"].includes(type);
    }
    return false;
  }

  function syncEvidenceDrawerAria() {
    if (!el.evidenceDrawer) return;
    const summary = el.evidenceDrawer.querySelector(".drawerSummary");
    if (summary) summary.setAttribute("aria-expanded", el.evidenceDrawer.open ? "true" : "false");
  }

  function setupObservers() {
    if (typeof ResizeObserver !== "function") {
      window.addEventListener("resize", () => {
        syncSplitLayout();
        updateRailScrollShadows();
      });
      return;
    }

    if (el.svgWrap) {
      const svgRo = new ResizeObserver((entries) => {
        const entry = entries[0];
        if (!entry) return;
        const w = entry.contentRect.width;
        if (!w) return;
        const nextBucket = getWidthBucket(w);
        const changedBucket = nextBucket !== state.diagramWidthBucket;
        const changedWidth = Math.abs(w - state.diagramRenderedWidth) >= 20;
        state.diagramRenderedWidth = w;
        state.diagramWidthBucket = nextBucket;
        if (state.loaded && !state.failed && (changedBucket || changedWidth)) {
          renderSvgDiagram();
        }
      });
      svgRo.observe(el.svgWrap);
    }

    if (el.stagePanel) {
      const stageRo = new ResizeObserver(() => {
        syncSplitLayout();
        updateRailScrollShadows();
      });
      stageRo.observe(el.stagePanel);
    }
  }

  function bindEvents() {
    window.addEventListener("hashchange", handleHashChange);

    if (el.playRailList) {
      el.playRailList.addEventListener("scroll", updateRailScrollShadows, { passive: true });
    }

    if (el.evidenceDrawer) {
      syncEvidenceDrawerAria();
      el.evidenceDrawer.addEventListener("toggle", syncEvidenceDrawerAria);
    }

    const railFilterBtns = Array.from(document.querySelectorAll(".railFilterBtn"));
    railFilterBtns.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        if (state.failed) return;
        setRailFilter(btn.dataset.filter);
      });
      btn.addEventListener("keydown", (e) => {
        if (state.failed) return;
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
          e.preventDefault();
          e.stopPropagation();
          const dir = e.key === "ArrowRight" ? 1 : -1;
          const nextBtn = railFilterBtns[(idx + dir + railFilterBtns.length) % railFilterBtns.length];
          if (nextBtn) {
            setRailFilter(nextBtn.dataset.filter);
            nextBtn.focus();
          }
        } else if (e.key === "Home") {
          e.preventDefault();
          e.stopPropagation();
          if (railFilterBtns[0]) {
            setRailFilter(railFilterBtns[0].dataset.filter);
            railFilterBtns[0].focus();
          }
        } else if (e.key === "End") {
          e.preventDefault();
          e.stopPropagation();
          const last = railFilterBtns[railFilterBtns.length - 1];
          if (last) {
            setRailFilter(last.dataset.filter);
            last.focus();
          }
        }
      });
    });

    if (el.prevBtn) el.prevBtn.addEventListener("click", () => { if (!state.failed) stepFilteredPlay(-1); });
    if (el.nextBtn) el.nextBtn.addEventListener("click", () => { if (!state.failed) stepFilteredPlay(1); });

    const tabBtns = Array.from(document.querySelectorAll(".tabBtn"));
    tabBtns.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        if (state.failed) return;
        transitionToState({ ...getCurrentCanonicalState(), view: btn.dataset.view }, { historyMode: "replace" });
      });
      btn.addEventListener("keydown", (e) => {
        if (state.failed) return;
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
          e.preventDefault();
          e.stopPropagation();
          const dir = e.key === "ArrowRight" ? 1 : -1;
          const nextBtn = tabBtns[(idx + dir + tabBtns.length) % tabBtns.length];
          if (nextBtn) {
            transitionToState({ ...getCurrentCanonicalState(), view: nextBtn.dataset.view }, { historyMode: "replace" });
            nextBtn.focus();
          }
        } else if (e.key === "Home") {
          e.preventDefault();
          e.stopPropagation();
          if (tabBtns[0]) {
            transitionToState({ ...getCurrentCanonicalState(), view: tabBtns[0].dataset.view }, { historyMode: "replace" });
            tabBtns[0].focus();
          }
        } else if (e.key === "End") {
          e.preventDefault();
          e.stopPropagation();
          const last = tabBtns[tabBtns.length - 1];
          if (last) {
            transitionToState({ ...getCurrentCanonicalState(), view: last.dataset.view }, { historyMode: "replace" });
            last.focus();
          }
        }
      });
    });

    if (el.toggleZones) {
      el.toggleZones.addEventListener("change", () => {
        state.layers.zones = el.toggleZones.checked;
        syncLegendSwatches();
        renderSvgDiagram();
      });
    }
    if (el.toggleRoutes) {
      el.toggleRoutes.addEventListener("change", () => {
        state.layers.routes = el.toggleRoutes.checked;
        syncLegendSwatches();
        renderSvgDiagram();
      });
    }
    if (el.toggleLabels) {
      el.toggleLabels.addEventListener("change", () => {
        state.layers.labels = el.toggleLabels.checked;
        renderSvgDiagram();
      });
    }

    if (el.exportPlayBtn) el.exportPlayBtn.addEventListener("click", exportCurrentPlaySnapshot);

    if (el.viewEvidenceBtn) {
      el.viewEvidenceBtn.addEventListener("click", (e) => {
        e.preventDefault();
        if (!el.evidenceDrawer) return;
        el.evidenceDrawer.open = true;
        syncEvidenceDrawerAria();
        el.evidenceDrawer.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }

    const skipLink = document.querySelector(".skipLink");
    if (skipLink) {
      skipLink.addEventListener("click", (e) => {
        e.preventDefault();
        const target = document.getElementById("stagePanel");
        if (target) {
          if (!target.hasAttribute("tabindex")) target.setAttribute("tabindex", "-1");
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

    if (el.runLocallyLink && el.evidenceDrawer) {
      el.runLocallyLink.addEventListener("click", (e) => {
        e.preventDefault();
        el.evidenceDrawer.open = true;
        syncEvidenceDrawerAria();
        const target = document.getElementById("run-locally");
        if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    }

    if (el.copyDockerBtn && el.dockerCmd && el.copyStatus) {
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
    }

    document.addEventListener("keydown", (e) => {
      if (state.failed || !state.loaded) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target;
      if (isTextInputTarget(target)) return;

      const inTablistOrRadio = Boolean(
        target &&
        typeof target.closest === "function" &&
        target.closest('[role="tablist"], [role="radiogroup"], .railFilters, .tabGroup, #covChips'),
      );

      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        if (inTablistOrRadio) return;
        e.preventDefault();
        stepFilteredPlay(e.key === "ArrowRight" ? 1 : -1);
      } else if (e.key === "f" || e.key === "F") {
        transitionToState({ ...getCurrentCanonicalState(), view: "frame" }, { historyMode: "replace" });
      } else if (e.key === "d" || e.key === "D") {
        transitionToState({ ...getCurrentCanonicalState(), view: "diagram" }, { historyMode: "replace" });
      } else if (e.key === "s" || e.key === "S") {
        transitionToState({ ...getCurrentCanonicalState(), view: "split" }, { historyMode: "replace" });
      } else if (e.key === "c" || e.key === "C") {
        cycleCoverage();
      } else if (["1", "2", "3", "4", "5"].includes(e.key)) {
        const rankIdx = Number(e.key) - 1;
        const ranked = state.currentData?.model?.rankedPlays || [];
        if (ranked[rankIdx]) {
          const nextView = state.viewMode === "frame" ? "diagram" : state.viewMode;
          transitionToState(
            { ...getCurrentCanonicalState(), call: ranked[rankIdx].playType, view: nextView },
            { historyMode: "replace", clearIssues: true },
          );
        }
      }
    });
  }

  /* Initialization */
  async function init() {
    bindEvents();
    setupObservers();

    if (!VS) {
      showFatalError("Missing VisualizerState module (visualizer/state.js).");
      return;
    }

    try {
      // 1. Fetch release manifest (optional if absent? Fail closed on HTTP error other than missing manifest during dev)
      let manifest = null;
      const manifestResp = await fetchWithTimeout("visualizer/release.json", { cache: "no-store" });
      if (manifestResp.ok) {
        manifest = await manifestResp.json();
        if (manifest && manifest.releaseId && maybeReloadForNewRelease(manifest.releaseId)) {
          return;
        }
      }

      // 2. Fetch data.json raw bytes for SHA-256 verification
      const dataUrl = withAssetVersion("visualizer/data.json");
      const dataResp = await fetchWithTimeout(dataUrl, { cache: "no-store" });
      if (!dataResp.ok) {
        throw new Error(`Failed to fetch visualizer/data.json (HTTP ${dataResp.status}).`);
      }
      const rawBuf = await dataResp.arrayBuffer();
      const computedSha = await sha256Hex(rawBuf);

      if (!isTemplatePlaceholder(EXPECTED_DATA_SHA256) && computedSha !== EXPECTED_DATA_SHA256.toLowerCase()) {
        throw new VisualizerValidationError(
          `data.json SHA-256 mismatch (expected ${EXPECTED_DATA_SHA256.slice(0, 12)}, got ${computedSha.slice(0, 12)}).`,
          "SHA256_MISMATCH",
        );
      }
      if (manifest && manifest.dataSha256 && computedSha !== String(manifest.dataSha256).toLowerCase()) {
        throw new VisualizerValidationError(
          `data.json SHA-256 does not match release.json manifest.`,
          "MANIFEST_SHA256_MISMATCH",
        );
      }

      const text = new TextDecoder("utf-8").decode(rawBuf);
      const payload = JSON.parse(text);
      validatePayload(payload, manifest);

      state.releaseId = (manifest && manifest.releaseId) || payload.releaseId || EXPECTED_RELEASE_ID;
      state.dataSha256 = computedSha;
      state.schemaVersion = payload.schemaVersion;
      state.plays = payload.plays;
      state.visionSummary = payload.visionSummary || {};
      state.baseRates = isPlainObject(payload.baseRates) ? payload.baseRates : {};
      state.perClassBaseRates = isPlainObject(payload.perClassBaseRates) ? payload.perClassBaseRates : {};
      state.loaded = true;

      updateReleaseFooter(false);
      buildPlayRailOnce();
      ensureCoverageChips();
      ensureRankedButtons();

      const initialHash = state.pendingHash !== null ? state.pendingHash : window.location.hash;
      state.pendingHash = null;
      applyHashString(initialHash, { skipScroll: true });

      if (state.pendingHash !== null) {
        const queued = state.pendingHash;
        state.pendingHash = null;
        applyHashString(queued, { skipScroll: true });
      }
    } catch (err) {
      const msg = err && err.message ? err.message : String(err);
      showFatalError(`Failed to load visualizer release: ${msg}`);
    }
  }

  init();
})();
