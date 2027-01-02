/* PRE-SNAP // Film Room — Diagram Geometry & Coherence Engine */
(function (root) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const VIEW_W = 760;
  const VIEW_H = 500;
  const FIELD_PAD_L = 38;
  const FIELD_PAD_R = 30;
  const FIELD_PAD_T = 48;
  const FIELD_PAD_B = 42;
  const PLOT_W = VIEW_W - FIELD_PAD_L - FIELD_PAD_R; // 692
  const PLOT_H = VIEW_H - FIELD_PAD_T - FIELD_PAD_B; // 410

  const FIELD_HALF_W = 26.67; // NFL field width 53.33 yd => ±26.67 yd
  const HASH_OFFSET = 3.08;   // NFL hashes ~6.17 yd apart (±3.08 from center)
  const OUTLIER_DEPTH_YD = 22;
  const ZONE_GAP_YD = 0.35;
  const EDGE_PAD = 18;

  const TWO_HIGH_FAMILY = new Set(["Cover-2", "Quarters", "Cover-6"]);
  const ONE_HIGH_FAMILY = new Set(["Cover-1", "Cover-3", "Cover-0"]);

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function svgEl(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function topEntry(dist) {
    if (!dist || typeof dist !== "object") return { key: null, prob: 0 };
    let bestKey = null;
    let bestVal = -Infinity;
    for (const [k, v] of Object.entries(dist)) {
      const n = Number(v);
      if (Number.isFinite(n) && n > bestVal) {
        bestVal = n;
        bestKey = k;
      }
    }
    return { key: bestKey, prob: Number.isFinite(bestVal) ? bestVal : 0 };
  }

  function normalizeCovKey(raw) {
    const s = String(raw || "").trim().toLowerCase();
    if (s === "cover2" || s === "cover-2" || s === "cover 2" || s === "cov2") return "Cover-2";
    if (s === "cover3" || s === "cover-3" || s === "cover 3" || s === "cov3") return "Cover-3";
    if (s === "cover1" || s === "cover-1" || s === "cover 1" || s === "cov1") return "Cover-1";
    if (s === "cover0" || s === "cover-0" || s === "cover 0" || s === "cov0" || s === "blitz") return "Cover-0";
    if (s === "cover6" || s === "cover-6" || s === "cover 6" || s === "cov6") return "Cover-6";
    if (s === "quarters" || s === "cover4" || s === "cover-4" || s === "cover 4") return "Quarters";
    return "Cover-3";
  }

  function getDefensiveLook(data) {
    if (!data || typeof data !== "object") return null;
    if (data.model && data.model.defensiveLook) return data.model.defensiveLook;
    if (data.defensiveLook) return data.defensiveLook;
    if (data.coverage || data.shell) return data;
    return null;
  }

  /**
   * Checks coherence between top coverage class and top safety shell.
   * Accepts `look = { coverage, shell }`, legacy `play.defensiveLook`, or Schema v2 `play.model.defensiveLook`.
   */
  function checkShellCoherence(look) {
    const src = getDefensiveLook(look);
    if (!src) {
      return { conflict: false, covTop: null, shellTop: null, summary: "" };
    }

    const cov = topEntry(src.coverage);
    const shell = topEntry(src.shell);
    const covTop = cov.key;
    const shellTop = shell.key;

    if (!covTop || !shellTop) {
      return { conflict: false, covTop, shellTop, summary: "" };
    }

    const covFam = TWO_HIGH_FAMILY.has(covTop)
      ? "Two-High"
      : (ONE_HIGH_FAMILY.has(covTop) ? "Single-High" : null);

    const shellLower = shellTop.toLowerCase();
    const shellIsTwo = shellLower.includes("two") || shellLower.includes("2");
    const shellIsOne = shellLower.includes("single") || shellLower.includes("one") || shellLower.includes("1");

    let mismatch = false;
    if (covFam === "Two-High" && shellIsOne) mismatch = true;
    if (covFam === "Single-High" && shellIsTwo) mismatch = true;

    if (mismatch) {
      return {
        conflict: true,
        covTop,
        shellTop,
        summary: `Unresolved: ${shellTop} vs ${covTop} (${covFam})`,
        familyMismatch: true,
      };
    }

    return { conflict: false, covTop, shellTop, summary: "" };
  }

  /**
   * Normalize a player entry from either `[x, y]` tuple or `{ x, y, role, team/side }`.
   */
  function parsePoint(entry, idx, defaultSide) {
    if (Array.isArray(entry) && entry.length >= 2) {
      const x = Number(entry[0]);
      const y = Number(entry[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
      return { x, y, side: defaultSide, role: "", idx };
    }
    if (entry && typeof entry === "object") {
      const x = Number(entry.x);
      const y = Number(entry.y);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
      const rawSide = String(entry.side || entry.team || defaultSide || "").toLowerCase();
      const side = rawSide.startsWith("off") || rawSide === "o"
        ? "off"
        : (rawSide.startsWith("def") || rawSide === "d" ? "def" : defaultSide);
      const rawRole = entry.role || entry.position || entry.pos || "";
      const role = typeof rawRole === "string" && rawRole !== "0" && rawRole.length <= 4
        ? rawRole.trim().toUpperCase()
        : "";
      return { x, y, side, role, idx };
    }
    return null;
  }

  function extractFromContainer(src, offPts, defPts) {
    if (!src || typeof src !== "object") return false;

    if (Array.isArray(src)) {
      src.forEach((p, i) => {
        const pt = parsePoint(p, i, "");
        if (!pt) return;
        if (pt.side === "off") offPts.push(pt);
        else if (pt.side === "def") defPts.push(pt);
      });
      return offPts.length > 0 || defPts.length > 0;
    }

    if (Array.isArray(src.players) && src.players.length > 0) {
      src.players.forEach((p, i) => {
        const pt = parsePoint(p, i, "");
        if (!pt) return;
        if (pt.side === "off") offPts.push(pt);
        else if (pt.side === "def") defPts.push(pt);
      });
      return offPts.length > 0 || defPts.length > 0;
    }

    const rawOff = Array.isArray(src.off)
      ? src.off
      : (Array.isArray(src.offense) ? src.offense : (Array.isArray(src.offCoords) ? src.offCoords : null));
    const rawDef = Array.isArray(src.def)
      ? src.def
      : (Array.isArray(src.defense) ? src.defense : (Array.isArray(src.defCoords) ? src.defCoords : null));

    if (rawOff || rawDef) {
      (rawOff || []).forEach((p, i) => {
        const pt = parsePoint(p, i, "off");
        if (pt) offPts.push(pt);
      });
      (rawDef || []).forEach((p, i) => {
        const pt = parsePoint(p, i, "def");
        if (pt) defPts.push(pt);
      });
      return offPts.length > 0 || defPts.length > 0;
    }
    return false;
  }

  /**
   * Supports Schema v2 (`play.detection.coordinates`) and legacy flat coords.
   */
  function extractPlayers(data) {
    const offPts = [];
    const defPts = [];
    if (!data || typeof data !== "object") return { offPts, defPts };

    if (data.detection && data.detection.coordinates !== undefined) {
      if (extractFromContainer(data.detection.coordinates, offPts, defPts)) {
        return { offPts, defPts };
      }
    }

    extractFromContainer(data, offPts, defPts);
    return { offPts, defPts };
  }

  function resolveLosX(data) {
    if (!data || typeof data !== "object") return 0;
    const candidates = [
      data.losX,
      data.detection && data.detection.losX,
      data.detection && data.detection.coordinates && data.detection.coordinates.losX,
    ];
    for (const c of candidates) {
      const n = Number(c);
      if (Number.isFinite(n)) return n;
    }
    return 0;
  }

  /**
   * Validates player counts and geometric plausibility of mapped coordinates.
   */
  function checkGeometryValidity(data) {
    const { offPts, defPts } = extractPlayers(data);
    const losX = resolveLosX(data);
    const reasons = [];

    const countOk = offPts.length === 11 && defPts.length === 11;
    if (!countOk) {
      reasons.push(`Expected 11v11 players (got ${offPts.length} off / ${defPts.length} def).`);
    }

    let deepestDefYd = null;
    let deepOutlierCount = 0;
    for (const p of defPts) {
      const depth = p.x - losX;
      if (deepestDefYd === null || depth > deepestDefYd) {
        deepestDefYd = depth;
      }
      if (depth > OUTLIER_DEPTH_YD) {
        deepOutlierCount += 1;
      }
    }

    const outlierDepth = deepestDefYd !== null && deepestDefYd > OUTLIER_DEPTH_YD;
    if (outlierDepth) {
      reasons.push(
        `Deepest defender at +${deepestDefYd.toFixed(1)} yd from LOS (>${OUTLIER_DEPTH_YD} yd outlier; possible homography distortion).`
      );
    }

    const valid = countOk && !outlierDepth;
    return {
      valid,
      reasons,
      deepestDefYd: deepestDefYd !== null ? Number(deepestDefYd.toFixed(1)) : null,
      deepOutlierCount,
      countOk,
      outlierDepth,
    };
  }

  /**
   * Computes a tight field window around the snap.
   * Never expands xMin for a single backfield outlier; crops tightly and insets clamped markers.
   */
  function computeFieldWindow(offPts, defPts, losX = 0) {
    const los = Number.isFinite(Number(losX)) ? Number(losX) : 0;
    const allDef = Array.isArray(defPts) ? defPts : [];
    const allOff = Array.isArray(offPts) ? offPts : [];
    const all = [...allOff, ...allDef];

    // Fixed left edge so a single backfield outlier never stretches empty turf
    const xMin = los - 8;

    let maxPlayerDepth = 0;
    const deepCluster = [];
    const nonOutlierDefDepths = [];

    for (const p of all) {
      const px = Array.isArray(p) ? Number(p[0]) : Number(p && p.x);
      if (!Number.isFinite(px)) continue;
      const d = px - los;
      if (d > maxPlayerDepth) maxPlayerDepth = d;
    }

    for (const p of allDef) {
      const px = Array.isArray(p) ? Number(p[0]) : Number(p && p.x);
      if (!Number.isFinite(px)) continue;
      const d = px - los;
      if (d > OUTLIER_DEPTH_YD) {
        deepCluster.push(d);
      } else {
        nonOutlierDefDepths.push(d);
      }
    }

    nonOutlierDefDepths.sort((a, b) => b - a);
    const maxRelevant = Math.min(maxPlayerDepth, OUTLIER_DEPTH_YD);
    const deepOutlierCount = deepCluster.length;

    let xMax = los + 23;
    if (deepCluster.length >= 3) {
      xMax = los + clamp(Math.max(...deepCluster) + 3, 26, 30);
    } else if (nonOutlierDefDepths.length > 0) {
      xMax = los + clamp(Math.max(23, nonOutlierDefDepths[0] + 4), 23, 25);
    }

    let maxAbsY = 0;
    for (const p of all) {
      const py = Array.isArray(p) ? Number(p[1]) : Number(p && p.y);
      if (Number.isFinite(py)) {
        maxAbsY = Math.max(maxAbsY, Math.min(Math.abs(py), FIELD_HALF_W - 1));
      }
    }
    const yHalf = clamp(Math.max(15.5, maxAbsY + 3.2), 15.5, 20);

    const pxPerYdX = PLOT_W / (xMax - xMin);
    const pxPerYdY = PLOT_H / (2 * yHalf);
    const anisotropy = pxPerYdX / pxPerYdY;

    return {
      xMin,
      xMax,
      yMin: -yHalf,
      yMax: yHalf,
      losX: los,
      maxPlayerDepth: Number(maxPlayerDepth.toFixed(1)),
      maxRelevant: Number(maxRelevant.toFixed(1)),
      deepOutlierCount,
      pxPerYdX,
      pxPerYdY,
      anisotropy,
    };
  }

  /**
   * Computes symmetric underneath zone bands with 0.35 yd gaps across y = 0.
   */
  function getUnderBands(win) {
    const yTop = win.yMin + 1.0;
    const yBot = win.yMax - 1.0;
    const ySpan = yBot - yTop;
    const gap = ZONE_GAP_YD;
    const net = ySpan - 4 * gap;
    const flatH = net * 0.21;
    const curlH = net * 0.19;
    const hookH = net * 0.20;

    const flatTop = { y0: yTop, y1: yTop + flatH };
    const curlTop = { y0: flatTop.y1 + gap, y1: flatTop.y1 + gap + curlH };
    const hook = { y0: -hookH / 2, y1: hookH / 2 };
    const curlBottom = { y0: hook.y1 + gap, y1: hook.y1 + gap + curlH };
    const flatBottom = { y0: curlBottom.y1 + gap, y1: yBot };

    return { yTop, yBot, ySpan, gap, flatTop, curlTop, hook, curlBottom, flatBottom };
  }

  /**
   * Pure geometry function returning coverage zone descriptors for any supported coverage shell.
   * Counts: Cover-0 = 0, Cover-1 = 4, Cover-2 = 7, Cover-3 = 8, Quarters = 7, Cover-6 = 8.
   */
  function getCoverageZones(covKey, losX = 0, win) {
    const canon = normalizeCovKey(covKey);
    const los = Number.isFinite(Number(losX)) ? Number(losX) : 0;
    const w = win || computeFieldWindow([], [], los);
    const { yTop, yBot, ySpan, gap, flatTop, curlTop, hook, curlBottom, flatBottom } = getUnderBands(w);

    const z = (id, kind, x0, x1, y0, y1, label, compactLabel) => ({
      id,
      coverage: canon,
      kind,
      x0,
      x1,
      y0,
      y1,
      label,
      compactLabel,
      priority: kind === "deep" ? 1 : 2,
    });

    const fiveUnder = (x0, x1) => [
      z("under-flat-top", "under", x0, x1, flatTop.y0, flatTop.y1, "FLAT", "FLAT"),
      z("under-curl-top", "under", x0, x1, curlTop.y0, curlTop.y1, "CURL", "CURL"),
      z("under-hook", "under", x0, x1, hook.y0, hook.y1, "HOOK", "HOOK"),
      z("under-curl-bottom", "under", x0, x1, curlBottom.y0, curlBottom.y1, "CURL", "CURL"),
      z("under-flat-bottom", "under", x0, x1, flatBottom.y0, flatBottom.y1, "FLAT", "FLAT"),
    ];

    if (canon === "Cover-0") {
      return [];
    }

    if (canon === "Cover-1") {
      return [
        z("deep-middle", "deep", los + 13, los + 22, -ySpan * 0.26, ySpan * 0.26, "DEEP MIDDLE", "MIDDLE"),
        z("under-hole", "under", los + 5, los + 10, -ySpan * 0.16, ySpan * 0.16, "HOLE", "HOLE"),
        z("under-flat-top", "under", los + 5, los + 10, flatTop.y0, flatTop.y1, "FLAT", "FLAT"),
        z("under-flat-bottom", "under", los + 5, los + 10, flatBottom.y0, flatBottom.y1, "FLAT", "FLAT"),
      ];
    }

    if (canon === "Cover-2") {
      return [
        z("deep-half-top", "deep", los + 12, los + 20, yTop, -gap / 2, "DEEP HALF", "1/2"),
        z("deep-half-bottom", "deep", los + 12, los + 20, gap / 2, yBot, "DEEP HALF", "1/2"),
        ...fiveUnder(los + 5, los + 10),
      ];
    }

    if (canon === "Cover-3") {
      const thirdNet = (ySpan - 2 * gap) / 3;
      return [
        z("deep-third-top", "deep", los + 12, los + 22, yTop, yTop + thirdNet, "DEEP THIRD", "1/3"),
        z("deep-third-middle", "deep", los + 12, los + 22, -thirdNet / 2, thirdNet / 2, "DEEP THIRD", "1/3"),
        z("deep-third-bottom", "deep", los + 12, los + 22, yBot - thirdNet, yBot, "DEEP THIRD", "1/3"),
        ...fiveUnder(los + 4.5, los + 9.5),
      ];
    }

    if (canon === "Quarters") {
      const qNet = (ySpan - 3 * gap) / 4;
      const deeps = [];
      for (let i = 0; i < 4; i++) {
        const y0 = yTop + i * (qNet + gap);
        const y1 = y0 + qNet;
        deeps.push(z(`deep-quarter-${i + 1}`, "deep", los + 10.5, los + 20.5, y0, y1, "QUARTER", "1/4"));
      }
      return [
        ...deeps,
        z("under-flat-top", "under", los + 4.5, los + 9.5, flatTop.y0, flatTop.y1, "FLAT", "FLAT"),
        z("under-hook-wide", "under", los + 4.5, los + 9.5, curlTop.y0, curlBottom.y1, "HOOK", "HOOK"),
        z("under-flat-bottom", "under", los + 4.5, los + 9.5, flatBottom.y0, flatBottom.y1, "FLAT", "FLAT"),
      ];
    }

    if (canon === "Cover-6") {
      const botStart = gap / 2;
      const midBot = (botStart + yBot) / 2;
      return [
        z("deep-half-top", "deep", los + 12, los + 20, yTop, -gap / 2, "DEEP HALF", "1/2"),
        z("deep-quarter-bottom-1", "deep", los + 10.5, los + 20.5, botStart, midBot - gap / 2, "QUARTER", "1/4"),
        z("deep-quarter-bottom-2", "deep", los + 10.5, los + 20.5, midBot + gap / 2, yBot, "QUARTER", "1/4"),
        ...fiveUnder(los + 5, los + 10),
      ];
    }

    return [];
  }

  function normPts(pts, defaultSide) {
    if (!Array.isArray(pts)) return [];
    const out = [];
    for (let i = 0; i < pts.length; i++) {
      const pt = parsePoint(pts[i], i, defaultSide);
      if (pt) out.push(pt);
    }
    return out;
  }

  function buildManLinks(offList, defList, limit) {
    if (offList.length === 0 || defList.length === 0) return [];
    const receivers = offList
      .slice()
      .sort((a, b) => Math.abs(b.y) - Math.abs(a.y))
      .slice(0, limit);

    const usedDef = new Set();
    const links = [];
    for (const off of receivers) {
      let bestIdx = -1;
      let bestDist = Infinity;
      for (let i = 0; i < defList.length; i++) {
        if (usedDef.has(i)) continue;
        const d = defList[i];
        const dist = Math.hypot(d.x - off.x, d.y - off.y);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      }
      if (bestIdx !== -1) {
        usedDef.add(bestIdx);
        const def = defList[bestIdx];
        links.push({
          type: "man-link",
          from: { x: def.x, y: def.y },
          to: { x: off.x, y: off.y },
        });
      }
    }
    return links;
  }

  /**
   * Pure annotation descriptors for man/blitz coverages (Cover-0, Cover-1).
   * Blitz arrows originate from actual nearest defenders (no fixed y=-7,-2.5,2.5,7!).
   */
  function getCoverageAnnotations(covKey, losX = 0, win, offPts, defPts) {
    const canon = normalizeCovKey(covKey);
    const los = Number.isFinite(Number(losX)) ? Number(losX) : 0;
    const w = win || computeFieldWindow(offPts, defPts, los);
    const off = normPts(offPts, "off");
    const def = normPts(defPts, "def");
    const annotations = [];

    if (canon === "Cover-0") {
      annotations.push({
        type: "man-label",
        label: "MAN / BLITZ",
        compactLabel: "MAN",
        x: los + 14.5,
        y: 0,
      });

      const nonOutlierDef = def.filter((d) => d.x - los <= OUTLIER_DEPTH_YD);
      const rushPool = (nonOutlierDef.length >= 3 ? nonOutlierDef : def)
        .slice()
        .sort((a, b) => {
          const da = Math.abs(a.x - los);
          const db = Math.abs(b.x - los);
          if (Math.abs(da - db) > 0.05) return da - db;
          return Math.abs(a.y) - Math.abs(b.y);
        });

      const rushers = rushPool.slice(0, Math.min(5, rushPool.length));
      const rusherSet = new Set(rushers.map((r) => r.idx));

      for (const r of rushers) {
        annotations.push({
          type: "blitz",
          from: { x: r.x, y: r.y },
          to: { x: los + 0.8, y: clamp(r.y * 0.65, w.yMin + 2, w.yMax - 2) },
        });
      }

      const covDef = def.filter((d) => !rusherSet.has(d.idx) && d.x - los <= OUTLIER_DEPTH_YD);
      annotations.push(...buildManLinks(off, covDef.length > 0 ? covDef : def, 5));
      return annotations;
    }

    if (canon === "Cover-1") {
      const sortedByDepth = def
        .filter((d) => d.x - los <= OUTLIER_DEPTH_YD)
        .slice()
        .sort((a, b) => (b.x - los) - (a.x - los));
      const deepFreeIdx = sortedByDepth.length > 0 ? sortedByDepth[0].idx : -1;
      const manDef = def.filter((d) => d.idx !== deepFreeIdx && d.x - los <= OUTLIER_DEPTH_YD);
      annotations.push(...buildManLinks(off, manDef.length > 0 ? manDef : def, 5));
      return annotations;
    }

    return annotations;
  }

  let cachedMeasureCanvas = null;

  function estimateTextWidth(text, fontSize, customMeasure) {
    const str = String(text || "");
    if (!str) return 0;
    const fallback = str.length * fontSize * 0.72 + Math.max(0, str.length - 1) * fontSize * 0.06;
    if (typeof customMeasure === "function") {
      const w = Number(customMeasure(str, fontSize));
      return Number.isFinite(w) && w > 0 ? Math.max(w, fallback * 0.85) : fallback;
    }
    if (typeof document !== "undefined" && typeof document.createElement === "function") {
      try {
        if (!cachedMeasureCanvas) {
          cachedMeasureCanvas = document.createElement("canvas");
        }
        const c2d = cachedMeasureCanvas.getContext && cachedMeasureCanvas.getContext("2d");
        if (c2d) {
          c2d.font = `700 ${fontSize}px system-ui, -apple-system, sans-serif`;
          const m = c2d.measureText(str);
          if (m && Number.isFinite(m.width) && m.width > 0) {
            return Math.max(m.width, fallback * 0.85);
          }
        }
      } catch (_err) {
        // Ignore canvas errors in headless/restricted environments
      }
    }
    return fallback;
  }

  function boxesOverlap(a, b, pad = 2) {
    return !(
      a.x1 + pad <= b.x0 ||
      b.x1 + pad <= a.x0 ||
      a.y1 + pad <= b.y0 ||
      b.y1 + pad <= a.y0
    );
  }

  /**
   * Pure zone label layout engine avoiding zone edges, plot edges, 1ST line,
   * player markers, and previously placed labels.
   */
  function layoutZoneLabels(zones, ctx) {
    if (!Array.isArray(zones) || zones.length === 0) return [];
    const c = ctx || {};
    const mapX = c.mapX || ((x) => x);
    const mapY = c.mapY || ((y) => y);
    const plot = c.plotBounds || { x: FIELD_PAD_L, y: FIELD_PAD_T, width: PLOT_W, height: PLOT_H };
    const plotX0 = plot.x;
    const plotX1 = plot.x + plot.width;
    const plotY0 = plot.y;
    const plotY1 = plot.y + plot.height;
    const compact = Boolean(c.compact);
    const fontSize = Number.isFinite(Number(c.fontSize)) ? Number(c.fontSize) : (compact ? 9.5 : 10.5);
    const labelH = fontSize * 1.15;
    const fdPx = Number.isFinite(Number(c.firstDownPx)) ? Number(c.firstDownPx) : null;
    const markers = Array.isArray(c.playerMarkers) ? c.playerMarkers : [];
    const edgePad = 4;

    const ordered = zones.slice().sort((a, b) => (a.priority || 1) - (b.priority || 1));
    const placedBoxes = [];
    const results = [];

    for (const z of ordered) {
      const text = compact && z.compactLabel ? z.compactLabel : z.label;
      if (!text) continue;

      const rx0 = mapX(z.x0);
      const rx1 = mapX(z.x1);
      const ry0 = mapY(z.y0);
      const ry1 = mapY(z.y1);

      const zx0 = Math.max(Math.min(rx0, rx1), plotX0);
      const zx1 = Math.min(Math.max(rx0, rx1), plotX1);
      const zy0 = Math.max(Math.min(ry0, ry1), plotY0);
      const zy1 = Math.min(Math.max(ry0, ry1), plotY1);

      const w = estimateTextWidth(text, fontSize, c.measureText);
      const halfW = w / 2;
      const halfH = labelH / 2;

      const minCx = zx0 + halfW + edgePad;
      const maxCx = zx1 - halfW - edgePad;
      const minCy = zy0 + halfH + edgePad;
      const maxCy = zy1 - halfH - edgePad;

      const baseCx = (zx0 + zx1) / 2;
      const baseCy = (zy0 + zy1) / 2;
      const clampCx = (x) => (minCx <= maxCx ? clamp(x, minCx, maxCx) : baseCx);
      const clampCy = (y) => (minCy <= maxCy ? clamp(y, minCy, maxCy) : baseCy);

      const dyOffsets = [0, -14, 14, -28, 28, -42, 42];
      const dxOffsets = [0];
      if (fdPx !== null && fdPx >= zx0 && fdPx <= zx1) {
        const leftShift = fdPx - halfW - 8 - baseCx;
        const rightShift = fdPx + halfW + 8 - baseCx;
        dxOffsets.push(leftShift, rightShift);
      }

      let best = null;
      let bestPenalty = Infinity;

      for (const dx of dxOffsets) {
        for (const dy of dyOffsets) {
          const cx = clampCx(baseCx + dx);
          const cy = clampCy(baseCy + dy);
          const bbox = {
            x0: cx - halfW,
            y0: cy - halfH,
            x1: cx + halfW,
            y1: cy + halfH,
          };

          let penalty = Math.abs(dy) * 0.05 + Math.abs(dx) * 0.02;

          // First-down line collision
          if (fdPx !== null && fdPx > bbox.x0 - 5 && fdPx < bbox.x1 + 5) {
            penalty += 60;
          }

          // Player marker collisions
          for (const pm of markers) {
            const mr = Number.isFinite(Number(pm.r)) ? Number(pm.r) : 10;
            const mBox = { x0: pm.cx - mr, y0: pm.cy - mr, x1: pm.cx + mr, y1: pm.cy + mr };
            if (boxesOverlap(bbox, mBox, 3)) {
              penalty += 40;
            }
          }

          // Previously placed label collisions
          for (const pb of placedBoxes) {
            if (boxesOverlap(bbox, pb, 2)) {
              penalty += 100;
            }
          }

          if (penalty < bestPenalty) {
            bestPenalty = penalty;
            best = { cx, cy, bbox };
            if (penalty === 0) break;
          }
        }
        if (bestPenalty === 0) break;
      }

      if (best) {
        placedBoxes.push(best.bbox);
        results.push({
          zoneId: z.id,
          text,
          x: best.cx,
          y: best.cy + fontSize * 0.35,
          width: w,
          height: labelH,
          fontSize,
          placed: true,
          bbox: best.bbox,
        });
      }
    }

    return results;
  }

  /**
   * Deterministic tiny jitter for tightly overlapping trench players so markers stay legible.
   * Never alters tooltip coordinates or underlying analytics.
   */
  function applyDisplayJitter(pts) {
    const out = pts.map((p) => ({
      ...p,
      dx: p.x,
      dy: p.y,
    }));

    const MIN_SEP = 1.25; // yards
    for (let i = 0; i < out.length; i++) {
      for (let j = i + 1; j < out.length; j++) {
        const a = out[i];
        const b = out[j];
        const distX = b.dx - a.dx;
        const distY = b.dy - a.dy;
        const dist = Math.hypot(distX, distY);
        if (dist < MIN_SEP) {
          const seed = ((i * 7 + j * 13) % 8) * (Math.PI / 4) + (a.side === "off" ? 0.35 : -0.35);
          const push = (MIN_SEP - dist) * 0.55;
          const ox = Math.cos(seed) * push;
          const oy = Math.sin(seed) * push;
          a.dx -= ox;
          a.dy -= oy;
          b.dx += ox;
          b.dy += oy;
        }
      }
    }
    return out;
  }

  function resolveCovKey(data, opts) {
    if (opts && opts.covKey) return normalizeCovKey(opts.covKey);
    const look = getDefensiveLook(data);
    if (look && look.coverage) {
      const top = topEntry(look.coverage);
      if (top.key) return normalizeCovKey(top.key);
    }
    return "Cover-3";
  }

  function getYardsToGo(data) {
    const raw = data && data.situation && data.situation.yardsToGo !== undefined
      ? data.situation.yardsToGo
      : (data && data.yardsToGo);
    const n = Number(raw);
    return Number.isFinite(n) && n > 0 && n <= 40 ? n : null;
  }

  function renderRoutes(layer, mapX, mapY, offPts, losX) {
    if (!offPts || offPts.length === 0) return;

    const eligible = offPts
      .filter((p) => Math.abs(p.y) >= 4.5)
      .sort((a, b) => Math.abs(b.y) - Math.abs(a.y))
      .slice(0, 3);

    if (eligible.length === 0) return;

    eligible.forEach((wr, i) => {
      const sideSign = wr.y >= 0 ? -1 : 1;
      const sx = mapX(wr.dx);
      const sy = mapY(wr.dy);

      let ctrlX, ctrlY, endX, endY;
      if (i === 0) {
        ctrlX = mapX(Math.min(wr.dx + 6.5, losX + 12));
        ctrlY = mapY(wr.dy);
        endX = mapX(Math.min(wr.dx + 10.5, losX + 13.5));
        endY = mapY(wr.dy + sideSign * 3.8);
      } else if (i === 1) {
        ctrlX = mapX(Math.min(wr.dx + 5.5, losX + 10));
        ctrlY = mapY(wr.dy);
        endX = mapX(Math.min(wr.dx + 9.2, losX + 11.5));
        endY = mapY(wr.dy + sideSign * 4.5);
      } else {
        ctrlX = mapX(Math.min(wr.dx + 6.2, losX + 9.5));
        ctrlY = mapY(wr.dy);
        endX = mapX(Math.min(wr.dx + 5.6, losX + 8.5));
        endY = mapY(wr.dy + sideSign * 2.1);
      }

      const d = `M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${endX.toFixed(1)} ${endY.toFixed(1)}`;
      svgEl("path", {
        d,
        fill: "none",
        stroke: "#FFD400",
        "stroke-width": "1.7",
        "stroke-dasharray": "4,3.5",
        "stroke-opacity": "0.68",
        "marker-end": "url(#diagRouteArrow)",
      }, layer);
    });
  }

  /**
   * Renders the interactive-quality crisp SVG field diagram into `svgElTarget`.
   */
  function renderDiagramSvg(svgElTarget, data, opts) {
    if (!svgElTarget) return null;
    const options = Object.assign(
      { showZones: true, showRoutes: true, showLabels: true, covKey: null, compact: false },
      opts || {}
    );

    const losX = resolveLosX(data);
    const { offPts, defPts } = extractPlayers(data);
    const geom = checkGeometryValidity(data);
    const win = computeFieldWindow(offPts, defPts, losX);
    const covKey = resolveCovKey(data, options);
    const yardsToGo = getYardsToGo(data);

    while (svgElTarget.firstChild) {
      svgElTarget.removeChild(svgElTarget.firstChild);
    }

    svgElTarget.setAttribute("viewBox", `0 0 ${VIEW_W} ${VIEW_H}`);
    svgElTarget.setAttribute("preserveAspectRatio", "xMidYMid meet");
    svgElTarget.setAttribute("role", "img");
    svgElTarget.setAttribute(
      "aria-label",
      `Pre-snap football diagram (${covKey}, ${offPts.length} offense vs ${defPts.length} defense)`
    );

    const desc = svgEl("desc", null, svgElTarget);
    const descParts = [
      `Pre-snap ${covKey} diagram showing ${offPts.length} offensive and ${defPts.length} defensive players.`,
      `Field window: ${win.xMin - losX} to +${(win.xMax - losX).toFixed(1)} yd relative to LOS, ±${win.yMax.toFixed(1)} yd wide.`,
    ];
    if (geom.outlierDepth) {
      descParts.push(`Contains ${geom.deepOutlierCount} deep outlier(s) beyond +${OUTLIER_DEPTH_YD} yd inset at the crop edge.`);
    }
    desc.textContent = descParts.join(" ");

    const mapX = (x) => FIELD_PAD_L + ((x - win.xMin) / (win.xMax - win.xMin)) * PLOT_W;
    const mapY = (y) => FIELD_PAD_T + ((y - win.yMin) / (win.yMax - win.yMin)) * PLOT_H;
    const fdX = yardsToGo !== null ? losX + yardsToGo : null;
    const fdPx = fdX !== null && fdX <= win.xMax ? mapX(fdX) : null;

    // Defs: clipPath + arrowheads
    const defs = svgEl("defs", null, svgElTarget);
    const clip = svgEl("clipPath", { id: "diagFieldClip" }, defs);
    svgEl("rect", {
      x: FIELD_PAD_L,
      y: FIELD_PAD_T,
      width: PLOT_W,
      height: PLOT_H,
    }, clip);

    const routeMarker = svgEl("marker", {
      id: "diagRouteArrow",
      viewBox: "0 0 10 10",
      refX: "7",
      refY: "5",
      markerWidth: "5.5",
      markerHeight: "5.5",
      orient: "auto-start-reverse",
    }, defs);
    svgEl("path", { d: "M 0 1.5 L 8 5 L 0 8.5 z", fill: "#FFD400", opacity: "0.78" }, routeMarker);

    const blitzMarker = svgEl("marker", {
      id: "diagBlitzArrow",
      viewBox: "0 0 10 10",
      refX: "7",
      refY: "5",
      markerWidth: "6",
      markerHeight: "6",
      orient: "auto-start-reverse",
    }, defs);
    svgEl("path", { d: "M 0 1 L 8.5 5 L 0 9 z", fill: "#f87171", opacity: "0.9" }, blitzMarker);

    // Outer frame background
    svgEl("rect", {
      x: 0,
      y: 0,
      width: VIEW_W,
      height: VIEW_H,
      fill: "#0d1b14",
    }, svgElTarget);

    // Base turf rect
    svgEl("rect", {
      x: FIELD_PAD_L,
      y: FIELD_PAD_T,
      width: PLOT_W,
      height: PLOT_H,
      fill: "#173c2a",
    }, svgElTarget);

    const fieldLayer = svgEl("g", { "clip-path": "url(#diagFieldClip)" }, svgElTarget);
    const startYard = Math.floor(win.xMin / 5) * 5;
    const endYard = Math.ceil(win.xMax / 5) * 5;

    for (let yx = startYard; yx < endYard; yx += 5) {
      const idx = Math.round(yx / 5);
      if (Math.abs(idx) % 2 === 1) {
        const sx0 = mapX(yx);
        const sx1 = mapX(yx + 5);
        svgEl("rect", {
          x: sx0.toFixed(1),
          y: FIELD_PAD_T,
          width: (sx1 - sx0).toFixed(1),
          height: PLOT_H,
          fill: "#1c4732",
        }, fieldLayer);
      }
    }

    for (let yx = startYard; yx <= endYard; yx += 5) {
      const px = mapX(yx);
      svgEl("line", {
        x1: px.toFixed(1),
        y1: FIELD_PAD_T,
        x2: px.toFixed(1),
        y2: FIELD_PAD_T + PLOT_H,
        stroke: "rgba(244, 241, 230, 0.24)",
        "stroke-width": yx % 10 === 0 ? "1.3" : "0.9",
      }, fieldLayer);
    }

    const hTopY = mapY(-HASH_OFFSET);
    const hBotY = mapY(HASH_OFFSET);
    for (let yx = Math.ceil(win.xMin); yx <= Math.floor(win.xMax); yx += 1) {
      if (yx % 5 === 0) continue;
      const px = mapX(yx);
      [hTopY, hBotY].forEach((hy) => {
        svgEl("line", {
          x1: px.toFixed(1),
          y1: (hy - 3).toFixed(1),
          x2: px.toFixed(1),
          y2: (hy + 3).toFixed(1),
          stroke: "rgba(244, 241, 230, 0.28)",
          "stroke-width": "1",
        }, fieldLayer);
      });
    }

    svgEl("rect", {
      x: FIELD_PAD_L,
      y: FIELD_PAD_T,
      width: PLOT_W,
      height: PLOT_H,
      fill: "none",
      stroke: "rgba(244, 241, 230, 0.55)",
      "stroke-width": "2",
    }, svgElTarget);

    // Yard line labels (bottom margin)
    if (options.showLabels) {
      for (let yx = startYard; yx <= endYard; yx += 5) {
        const px = mapX(yx);
        if (px < FIELD_PAD_L + 10 || px > VIEW_W - FIELD_PAD_R - 10) continue;
        const rel = yx - losX;
        const lbl = rel === 0 ? "LOS" : (rel > 0 ? `+${rel}` : `${rel}`);
        const tBot = svgEl("text", {
          class: "axisLabel",
          x: px.toFixed(1),
          y: (VIEW_H - 14).toFixed(1),
          "text-anchor": "middle",
          fill: rel === 0 ? "#60a5fa" : "rgba(244, 241, 230, 0.65)",
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
          "font-size": "10.5",
          "font-weight": rel === 0 ? "700" : "500",
        }, svgElTarget);
        tBot.textContent = lbl;
      }
    }

    // Blue dashed Line of Scrimmage (LOS)
    const losPx = mapX(losX);
    svgEl("line", {
      x1: losPx.toFixed(1),
      y1: FIELD_PAD_T,
      x2: losPx.toFixed(1),
      y2: FIELD_PAD_T + PLOT_H,
      stroke: "#3b82f6",
      "stroke-width": "2.2",
      "stroke-dasharray": "7,5",
      "stroke-opacity": "0.9",
    }, fieldLayer);

    // Yellow first-down line
    if (fdPx !== null) {
      svgEl("line", {
        x1: fdPx.toFixed(1),
        y1: FIELD_PAD_T,
        x2: fdPx.toFixed(1),
        y2: FIELD_PAD_T + PLOT_H,
        stroke: "#FFD400",
        "stroke-width": "2.2",
        "stroke-opacity": "0.85",
      }, fieldLayer);
      if (options.showLabels) {
        const fdLbl = svgEl("text", {
          class: "axisLabel",
          x: fdPx.toFixed(1),
          y: (FIELD_PAD_T - 8).toFixed(1),
          "text-anchor": "middle",
          fill: "#FFD400",
          "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
          "font-size": "10",
          "font-weight": "700",
        }, svgElTarget);
        fdLbl.textContent = "1ST";
      }
    }

    // Display-only deterministic jitter for tightly overlapping trench players
    const jittered = applyDisplayJitter([...offPts, ...defPts]);
    const jOff = jittered.filter((p) => p.side === "off");
    const jDef = jittered.filter((p) => p.side === "def");

    const computeMarker = (p) => {
      const rawCx = mapX(p.dx);
      const rawCy = mapY(p.dy);
      const cx = clamp(rawCx, FIELD_PAD_L + EDGE_PAD, FIELD_PAD_L + PLOT_W - EDGE_PAD);
      const cy = clamp(rawCy, FIELD_PAD_T + EDGE_PAD, FIELD_PAD_T + PLOT_H - EDGE_PAD);
      const isClamped = Math.abs(cx - rawCx) > 2 || Math.abs(cy - rawCy) > 2;
      const clampEdge = !isClamped
        ? null
        : rawCx > cx + 2
          ? "right"
          : rawCx < cx - 2
            ? "left"
            : rawCy < cy - 2
              ? "top"
              : "bottom";
      return { p, cx, cy, rawCx, rawCy, isClamped, clampEdge, r: 10 };
    };

    const offMarkers = jOff.map(computeMarker);
    const defMarkers = jDef.map(computeMarker);
    const clampedCount = [...offMarkers, ...defMarkers].filter((m) => m.isClamped).length;

    // Zones & coverage annotations layer
    if (options.showZones) {
      const zoneLayer = svgEl("g", { class: "diag-zones" }, fieldLayer);
      const zones = getCoverageZones(covKey, losX, win);
      const dash = geom.outlierDepth ? "4,3" : "6,4";
      const strokeCol = geom.outlierDepth ? "#f59e0b" : "#93c5fd";
      const strokeOp = geom.outlierDepth ? "0.78" : "0.62";

      for (const z of zones) {
        const g = svgEl("g", {
          class: "diag-zone",
          "data-zone-id": z.id,
          "data-coverage": z.coverage,
          "data-kind": z.kind,
        }, zoneLayer);

        const rx0 = mapX(z.x0);
        const rx1 = mapX(z.x1);
        const ry0 = mapY(z.y0);
        const ry1 = mapY(z.y1);
        const x = Math.min(rx0, rx1);
        const y = Math.min(ry0, ry1);
        const w = Math.max(4, Math.abs(rx1 - rx0));
        const h = Math.max(4, Math.abs(ry1 - ry0));

        svgEl("rect", {
          x: x.toFixed(1),
          y: y.toFixed(1),
          width: w.toFixed(1),
          height: h.toFixed(1),
          rx: 8,
          ry: 8,
          fill: z.kind === "deep" ? "#3b82f6" : "#38bdf8",
          "fill-opacity": "0.18",
          stroke: strokeCol,
          "stroke-opacity": strokeOp,
          "stroke-width": geom.outlierDepth ? "1.4" : "1.2",
          "stroke-dasharray": dash,
        }, g);
      }

      if (options.showLabels && zones.length > 0) {
        const placedLabels = layoutZoneLabels(zones, {
          mapX,
          mapY,
          plotBounds: { x: FIELD_PAD_L, y: FIELD_PAD_T, width: PLOT_W, height: PLOT_H },
          firstDownPx: fdPx,
          playerMarkers: [...offMarkers, ...defMarkers],
          compact: options.compact,
        });

        for (const lbl of placedLabels) {
          const t = svgEl("text", {
            class: "zoneLabel",
            "data-zone-id": lbl.zoneId,
            x: lbl.x.toFixed(1),
            y: lbl.y.toFixed(1),
            "text-anchor": "middle",
            fill: geom.outlierDepth ? "#fde68a" : "#dbeafe",
            "font-family": "system-ui, -apple-system, sans-serif",
            "font-size": String(lbl.fontSize),
            "font-weight": "700",
            "letter-spacing": "0.06em",
            opacity: "0.96",
            stroke: "#0d1b14",
            "stroke-width": "3.2",
            "stroke-linejoin": "round",
            "paint-order": "stroke",
          }, zoneLayer);
          t.textContent = lbl.text;
        }
      }

      // Coverage annotations (Cover-0 blitz arrows / man links / label, Cover-1 man links)
      const annotations = getCoverageAnnotations(covKey, losX, win, jOff, jDef);
      for (const ann of annotations) {
        if (ann.type === "blitz") {
          svgEl("line", {
            class: "diag-blitz-arrow",
            x1: mapX(ann.from.x).toFixed(1),
            y1: mapY(ann.from.y).toFixed(1),
            x2: mapX(ann.to.x).toFixed(1),
            y2: mapY(ann.to.y).toFixed(1),
            stroke: "#f87171",
            "stroke-width": "2.2",
            "stroke-opacity": "0.86",
            "marker-end": "url(#diagBlitzArrow)",
          }, zoneLayer);
        } else if (ann.type === "man-link") {
          svgEl("line", {
            class: "diag-man-link",
            x1: mapX(ann.from.x).toFixed(1),
            y1: mapY(ann.from.y).toFixed(1),
            x2: mapX(ann.to.x).toFixed(1),
            y2: mapY(ann.to.y).toFixed(1),
            stroke: "rgba(248, 113, 113, 0.45)",
            "stroke-width": "1.2",
            "stroke-dasharray": "3,3",
          }, zoneLayer);
        } else if (ann.type === "man-label" && options.showLabels) {
          const ml = svgEl("text", {
            class: "zoneLabel",
            x: mapX(ann.x).toFixed(1),
            y: mapY(ann.y).toFixed(1),
            "text-anchor": "middle",
            fill: "#fca5a5",
            "font-family": "system-ui, -apple-system, sans-serif",
            "font-size": options.compact ? "10" : "11.5",
            "font-weight": "800",
            "letter-spacing": "0.08em",
            stroke: "#0d1b14",
            "stroke-width": "3.2",
            "stroke-linejoin": "round",
            "paint-order": "stroke",
          }, zoneLayer);
          ml.textContent = options.compact ? ann.compactLabel : ann.label;
        }
      }
    }

    // Routes layer
    if (options.showRoutes) {
      const routeLayer = svgEl("g", { class: "diag-routes" }, fieldLayer);
      renderRoutes(routeLayer, mapX, mapY, jOff, losX);
    }

    // Player markers layer
    const markerLayer = svgEl("g", { class: "diag-players", "clip-path": "url(#diagFieldClip)" }, svgElTarget);

    function drawOutwardTick(parent, cx, cy, edge) {
      if (!edge) return;
      let pts = "";
      if (edge === "right") pts = `${cx + 12},${cy - 3.5} ${cx + 16},${cy} ${cx + 12},${cy + 3.5}`;
      else if (edge === "left") pts = `${cx - 12},${cy - 3.5} ${cx - 16},${cy} ${cx - 12},${cy + 3.5}`;
      else if (edge === "top") pts = `${cx - 3.5},${cy - 12} ${cx},${cy - 16} ${cx + 3.5},${cy - 12}`;
      else if (edge === "bottom") pts = `${cx - 3.5},${cy + 12} ${cx},${cy + 16} ${cx + 3.5},${cy + 12}`;
      if (pts) {
        svgEl("polygon", {
          points: pts,
          fill: "#f59e0b",
          opacity: "0.9",
        }, parent);
      }
    }

    // Offense: yellow circle outline
    offMarkers.forEach(({ p, cx, cy, isClamped, clampEdge }) => {
      const g = svgEl("g", {
        class: "diag-player diag-off",
        "data-clamped": isClamped ? "true" : undefined,
      }, markerLayer);
      const title = svgEl("title", null, g);
      title.textContent = `Offense (${p.x.toFixed(1)}, ${p.y.toFixed(1)} yd)${p.role ? " · " + p.role : ""}${isClamped ? ` [inset: mapped x=${p.x.toFixed(1)}]` : ""}`;

      if (isClamped) {
        svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: "11.5",
          fill: "none",
          stroke: "#f59e0b",
          "stroke-width": "1.4",
          "stroke-dasharray": "2,2",
        }, g);
        drawOutwardTick(g, cx, cy, clampEdge);
      }

      svgEl("circle", {
        cx: cx.toFixed(1),
        cy: cy.toFixed(1),
        r: "8.5",
        fill: "#111827",
        "fill-opacity": "0.88",
        stroke: "#FFD400",
        "stroke-width": "2.2",
      }, g);

      if (options.showLabels && p.role) {
        const lbl = svgEl("text", {
          x: cx.toFixed(1),
          y: (cy + 3.2).toFixed(1),
          "text-anchor": "middle",
          fill: "#FFD400",
          "font-family": "system-ui, sans-serif",
          "font-size": "7.5",
          "font-weight": "700",
        }, g);
        lbl.textContent = p.role;
      } else {
        svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: "1.9",
          fill: "#FFD400",
          opacity: "0.7",
        }, g);
      }
    });

    // Defense: chalk crisp X inside subtle dark halo circle
    defMarkers.forEach(({ p, cx, cy, isClamped, clampEdge }) => {
      const g = svgEl("g", {
        class: "diag-player diag-def",
        "data-clamped": isClamped ? "true" : undefined,
      }, markerLayer);
      const title = svgEl("title", null, g);
      title.textContent = `Defense (${p.x.toFixed(1)}, ${p.y.toFixed(1)} yd)${isClamped ? ` [inset: mapped x=${p.x.toFixed(1)}]` : ""}`;

      svgEl("circle", {
        cx: cx.toFixed(1),
        cy: cy.toFixed(1),
        r: "9.5",
        fill: "#0b1220",
        "fill-opacity": "0.72",
        stroke: isClamped ? "#f59e0b" : "rgba(244, 241, 230, 0.25)",
        "stroke-width": isClamped ? "1.6" : "1",
        "stroke-dasharray": isClamped ? "2,2" : null,
      }, g);

      if (isClamped) {
        drawOutwardTick(g, cx, cy, clampEdge);
      }

      const arm = 5.4;
      svgEl("line", {
        x1: (cx - arm).toFixed(1),
        y1: (cy - arm).toFixed(1),
        x2: (cx + arm).toFixed(1),
        y2: (cy + arm).toFixed(1),
        stroke: "#F4F1E6",
        "stroke-width": "2.4",
        "stroke-linecap": "round",
      }, g);
      svgEl("line", {
        x1: (cx + arm).toFixed(1),
        y1: (cy - arm).toFixed(1),
        x2: (cx - arm).toFixed(1),
        y2: (cy + arm).toFixed(1),
        stroke: "#F4F1E6",
        "stroke-width": "2.4",
        "stroke-linecap": "round",
      }, g);
    });

    // Top margin route note (left-aligned)
    if (options.showRoutes && options.showLabels) {
      const note = svgEl("text", {
        class: "noteLabel",
        x: FIELD_PAD_L + 2,
        y: 22,
        fill: "rgba(255, 212, 0, 0.82)",
        "font-family": "system-ui, -apple-system, sans-serif",
        "font-size": "10",
        "font-weight": "600",
      }, svgElTarget);
      note.textContent = "Dashed yellow: possible route families";
    }

    // Top margin outlier chip (right-aligned, NO diagonal leader crossing zones)
    if (geom.outlierDepth || clampedCount > 0) {
      const pillText = geom.deepOutlierCount === 1
        ? "Homography outlier >22 yd · inset X"
        : "Homography outliers inset at crop edge";
      const pillW = estimateTextWidth(pillText, 10, null) + 18;
      const pillH = 20;
      const pillX = VIEW_W - FIELD_PAD_R - pillW;
      const pillY = 10;
      svgEl("rect", {
        x: pillX.toFixed(1),
        y: pillY.toFixed(1),
        width: pillW.toFixed(1),
        height: pillH.toFixed(1),
        rx: 10,
        ry: 10,
        fill: "rgba(120, 53, 15, 0.88)",
        stroke: "#f59e0b",
        "stroke-width": "1",
      }, svgElTarget);
      const pt = svgEl("text", {
        class: "noteLabel",
        x: (pillX + pillW / 2).toFixed(1),
        y: (pillY + 13.5).toFixed(1),
        "text-anchor": "middle",
        fill: "#fef3c7",
        "font-family": "system-ui, -apple-system, sans-serif",
        "font-size": "10",
        "font-weight": "700",
      }, svgElTarget);
      pt.textContent = pillText;
    }

    return {
      geom,
      window: win,
      covKey,
      coherence: checkShellCoherence(data),
    };
  }

  function render(svgElTarget, data, opts) {
    const o = opts || {};
    const layers = o.layers || {};
    return renderDiagramSvg(svgElTarget, data, {
      covKey: o.covKey || o.selectedCov || null,
      showZones: o.showZones !== undefined ? Boolean(o.showZones) : layers.zones !== false,
      showRoutes: o.showRoutes !== undefined ? Boolean(o.showRoutes) : layers.routes !== false,
      showLabels: o.showLabels !== undefined ? Boolean(o.showLabels) : layers.labels !== false,
      compact: Boolean(o.compact),
    });
  }

  root.DiagramRenderer = {
    checkShellCoherence,
    checkGeometryValidity,
    computeFieldWindow,
    getCoverageZones,
    getCoverageAnnotations,
    layoutZoneLabels,
    renderDiagramSvg,
    render,
    constants: {
      VIEW_W,
      VIEW_H,
      FIELD_PAD_L,
      FIELD_PAD_R,
      FIELD_PAD_T,
      FIELD_PAD_B,
      PLOT_W,
      PLOT_H,
      OUTLIER_DEPTH_YD,
    },
  };
})(typeof window !== "undefined" ? window : globalThis);
