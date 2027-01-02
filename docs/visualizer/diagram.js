/* PRE-SNAP // Film Room — Diagram Geometry & Coherence Engine */
(function (root) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const VIEW_W = 760;
  const VIEW_H = 475;
  const FIELD_PAD_L = 32;
  const FIELD_PAD_R = 24;
  const FIELD_PAD_T = 34;
  const FIELD_PAD_B = 34;
  const PLOT_W = VIEW_W - FIELD_PAD_L - FIELD_PAD_R;
  const PLOT_H = VIEW_H - FIELD_PAD_T - FIELD_PAD_B;

  const FIELD_HALF_W = 26.67; // NFL field width 53.33 yd => ±26.67 yd
  const HASH_OFFSET = 3.08;   // NFL hashes ~6.17 yd apart (±3.08 from center)
  const OUTLIER_DEPTH_YD = 22;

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

  function coverageFamily(covLabel) {
    const canon = normalizeCovKey(covLabel);
    if (TWO_HIGH_FAMILY.has(canon)) return "Two-High";
    if (ONE_HIGH_FAMILY.has(canon)) return "Single-High";
    return null;
  }

  /**
   * Checks coherence between top coverage class and top safety shell.
   * Accepts either `look = { coverage, shell }` or a play object with `defensiveLook`.
   */
  function checkShellCoherence(look) {
    const src = (look && (look.coverage || look.shell))
      ? look
      : (look && look.defensiveLook ? look.defensiveLook : null);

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

  function extractPlayers(data) {
    const offPts = [];
    const defPts = [];
    if (!data || typeof data !== "object") return { offPts, defPts };

    if (Array.isArray(data.players) && data.players.length > 0) {
      data.players.forEach((p, i) => {
        const pt = parsePoint(p, i, "");
        if (!pt) return;
        if (pt.side === "off") offPts.push(pt);
        else if (pt.side === "def") defPts.push(pt);
      });
    } else {
      const rawOff = Array.isArray(data.offense)
        ? data.offense
        : (Array.isArray(data.offCoords) ? data.offCoords : []);
      const rawDef = Array.isArray(data.defense)
        ? data.defense
        : (Array.isArray(data.defCoords) ? data.defCoords : []);
      rawOff.forEach((p, i) => {
        const pt = parsePoint(p, i, "off");
        if (pt) offPts.push(pt);
      });
      rawDef.forEach((p, i) => {
        const pt = parsePoint(p, i, "def");
        if (pt) defPts.push(pt);
      });
    }

    return { offPts, defPts };
  }

  /**
   * Validates player counts and geometric plausibility of mapped coordinates.
   */
  function checkGeometryValidity(data) {
    const { offPts, defPts } = extractPlayers(data);
    const losX = Number.isFinite(Number(data && data.losX)) ? Number(data.losX) : 0;
    const reasons = [];

    const countOk = offPts.length === 11 && defPts.length === 11;
    if (!countOk) {
      reasons.push(`Expected 11v11 players (got ${offPts.length} off / ${defPts.length} def).`);
    }

    let deepestDefYd = null;
    for (const p of defPts) {
      const depth = p.x - losX;
      if (deepestDefYd === null || depth > deepestDefYd) {
        deepestDefYd = depth;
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
      countOk,
      outlierDepth,
    };
  }

  /**
   * Computes a dynamic, tight field window around the snap instead of wasting +40 yd of empty turf.
   */
  function computeFieldWindow(offPts, defPts, losX = 0) {
    const los = Number.isFinite(Number(losX)) ? Number(losX) : 0;
    const allDef = Array.isArray(defPts) ? defPts : [];
    const allOff = Array.isArray(offPts) ? offPts : [];
    const all = [...allOff, ...allDef];

    let minOffX = los - 5;
    for (const p of allOff) {
      const px = Array.isArray(p) ? Number(p[0]) : Number(p && p.x);
      if (Number.isFinite(px) && px < minOffX) minOffX = px;
    }
    const xMin = Math.max(los - 10, Math.min(los - 7, minOffX - 1.5));

    let maxPlayerDepth = 0;
    const nonOutlierDepths = [];

    for (const p of all) {
      const px = Array.isArray(p) ? Number(p[0]) : Number(p && p.x);
      if (!Number.isFinite(px)) continue;
      const d = px - los;
      if (d > maxPlayerDepth) maxPlayerDepth = d;
      if (d <= OUTLIER_DEPTH_YD) nonOutlierDepths.push(d);
    }

    // Check if there is a genuine non-outlier cluster beyond +24 yd (rare; kept bounded)
    const maxRelevant = Math.min(maxPlayerDepth, OUTLIER_DEPTH_YD);
    let xMax = clamp(Math.max(los + 18, los + maxRelevant + 6), los + 16, los + 30);

    // If multiple players (3+) legitimately sit deeper than 22 yd, allow gentle expansion up to +32.
    // If only a single outlier defender (>22 yd) exists, crop tightly to the second-deepest defender
    // so there isn't a large empty right-side turf band.
    const deepCluster = allDef.filter((p) => {
      const px = Array.isArray(p) ? Number(p[0]) : Number(p && p.x);
      return Number.isFinite(px) && px - los > OUTLIER_DEPTH_YD;
    });
    if (deepCluster.length >= 3) {
      const clusterMax = Math.min(
        Math.max(...deepCluster.map((p) => (Array.isArray(p) ? p[0] : p.x) - los)),
        28
      );
      xMax = Math.max(xMax, clamp(los + clusterMax + 4, los + 26, los + 32));
    } else if (deepCluster.length === 1) {
      const defDepths = allDef
        .map((p) => (Array.isArray(p) ? Number(p[0]) : Number(p && p.x)) - los)
        .filter(Number.isFinite)
        .sort((a, b) => b - a);
      const secondDeepest = defDepths.length >= 2
        ? defDepths[1]
        : (nonOutlierDepths.length > 0 ? Math.max(...nonOutlierDepths) : 0);
      xMax = Math.min(los + 24, los + Math.max(18, secondDeepest + 6));
    }

    // Compute symmetric lateral window that fits all visible players comfortably
    let maxAbsY = 18;
    for (const p of all) {
      const py = Array.isArray(p) ? Number(p[1]) : Number(p && p.y);
      if (Number.isFinite(py)) {
        maxAbsY = Math.max(maxAbsY, Math.min(Math.abs(py), FIELD_HALF_W - 1));
      }
    }
    const yHalf = clamp(Math.max(22, maxAbsY + 2), 22, FIELD_HALF_W);

    return {
      xMin,
      xMax,
      yMin: -yHalf,
      yMax: yHalf,
      losX: los,
      maxPlayerDepth: Number(maxPlayerDepth.toFixed(1)),
      maxRelevant: Number(maxRelevant.toFixed(1)),
    };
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
          // Deterministic angle derived from indices and side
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
    const look = data && data.defensiveLook ? data.defensiveLook : null;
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

  function renderZones(layer, mapX, mapY, losX, win, covKey, isOutlier, fdX, playerMarkers, showLabels) {
    const yTop = win.yMin + 1.2;
    const yBot = win.yMax - 1.2;
    const ySpan = yBot - yTop;
    const dash = isOutlier ? "4,3" : "6,4";
    const strokeCol = isOutlier ? "#f59e0b" : "#93c5fd";
    const strokeOp = isOutlier ? "0.78" : "0.62";
    const deepFill = "#3b82f6";
    const underFill = "#38bdf8";

    function zoneRect(x0, x1, y0, y1, label, fill, labelOpts) {
      const rx0 = mapX(x0);
      const rx1 = mapX(x1);
      const ry0 = mapY(y0);
      const ry1 = mapY(y1);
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
        fill: fill || deepFill,
        "fill-opacity": "0.18",
        stroke: strokeCol,
        "stroke-opacity": strokeOp,
        "stroke-width": isOutlier ? "1.4" : "1.2",
        "stroke-dasharray": dash,
      }, layer);

      if (label && showLabels !== false) {
        const lo = labelOpts || {};
        const labelHalfW = Math.max(20, label.length * 3.9);
        const visX = Math.max(x, FIELD_PAD_L);
        const visRight = Math.min(x + w, FIELD_PAD_L + PLOT_W);
        const visW = Math.max(0, visRight - visX);
        const minLabelX = visX + labelHalfW + 4;
        const maxLabelX = visRight - labelHalfW - 4;
        const boxCenterX = visX + visW / 2;
        const clampLabelX = (val) => (minLabelX <= maxLabelX ? clamp(val, minLabelX, maxLabelX) : boxCenterX);

        let lx = clampLabelX(x + w / 2);
        let ly = y + h / 2 + 4 + (lo.dy || 0);

        // Keep zone labels clear of the yellow first-down line
        if (fdX !== null && lo.avoidFirstDown !== false) {
          const fdPx = mapX(fdX);
          const minGap = labelHalfW + 8;
          if (Math.abs(lx - fdPx) < minGap) {
            const leftSpace = fdPx - visX;
            const rightSpace = visRight - fdPx;
            if (rightSpace >= leftSpace) {
              lx = Math.max(lx, fdPx + minGap);
            } else {
              lx = Math.min(lx, fdPx - minGap);
            }
            lx = clampLabelX(lx);
          }
        }

        // Keep zone labels clear of nearby player markers (offense & clamped outliers)
        if (Array.isArray(playerMarkers) && playerMarkers.length > 0) {
          const hitTest = (tx, ty) => playerMarkers.some(
            (pm) => Math.abs(pm.cx - tx) < labelHalfW + 10 && Math.abs(pm.cy - ty) < 16
          );
          if (hitTest(lx, ly)) {
            const offsets = [-18, 18, -32, 32, -46, 46];
            for (const dy of offsets) {
              const candY = clamp(ly + dy, y + 13, y + h - 8);
              if (!hitTest(lx, candY)) {
                ly = candY;
                break;
              }
            }
          }
        }

        // Final clamp so label never escapes its box or the visible field border
        lx = clampLabelX(lx);

        const t = svgEl("text", {
          x: lx.toFixed(1),
          y: ly.toFixed(1),
          "text-anchor": "middle",
          fill: isOutlier ? "#fde68a" : "#dbeafe",
          "font-family": "system-ui, -apple-system, sans-serif",
          "font-size": "10.5",
          "font-weight": "700",
          "letter-spacing": "0.06em",
          opacity: "0.96",
          stroke: "#0d1b14",
          "stroke-width": "3.2",
          "stroke-linejoin": "round",
          "paint-order": "stroke",
        }, layer);
        t.textContent = label;
      }
    }

    if (covKey === "Cover-2") {
      // Two deep halves at 12-20 yd + flat/under zones at 5-10 yd
      zoneRect(losX + 12, losX + 20, yTop, 0 - 0.6, "DEEP HALF", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 12, losX + 20, 0 + 0.6, yBot, "DEEP HALF", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 5, losX + 10, yTop, yTop + ySpan * 0.24, "FLAT", underFill, { avoidFirstDown: true });
      zoneRect(losX + 5, losX + 10, yBot - ySpan * 0.24, yBot, "FLAT", underFill, { avoidFirstDown: true });
      zoneRect(losX + 5, losX + 10, -ySpan * 0.16, ySpan * 0.16, "HOOK / CURL", underFill, { dy: 10, avoidFirstDown: true });
    } else if (covKey === "Cover-3") {
      // Three deep thirds at 12-22 yd
      const third = ySpan / 3;
      zoneRect(losX + 12, losX + 22, yTop, yTop + third - 0.5, "DEEP THIRD", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 12, losX + 22, yTop + third + 0.5, yBot - third - 0.5, "DEEP THIRD", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 12, losX + 22, yBot - third + 0.5, yBot, "DEEP THIRD", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 4, losX + 9.5, -ySpan * 0.18, ySpan * 0.18, "HOOK / CURL", underFill, { dy: 10, avoidFirstDown: true });
    } else if (covKey === "Quarters") {
      // Four deep quarters at 10-20 yd
      const q = ySpan / 4;
      for (let i = 0; i < 4; i++) {
        const q0 = yTop + i * q + 0.45;
        const q1 = yTop + (i + 1) * q - 0.45;
        zoneRect(losX + 10, losX + 20, q0, q1, "QUARTER", deepFill, { avoidFirstDown: true });
      }
    } else if (covKey === "Cover-6") {
      // Split-field: top half = Cover-2 half (12-20 yd), bottom half = two Quarters (10-20 yd)
      zoneRect(losX + 12, losX + 20, yTop, -0.6, "DEEP HALF", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 10, losX + 20, 0.6, yBot * 0.5 - 0.4, "QUARTER", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 10, losX + 20, yBot * 0.5 + 0.4, yBot, "QUARTER", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 5, losX + 10, yTop, yTop + ySpan * 0.22, "FLAT", underFill, { avoidFirstDown: true });
    } else if (covKey === "Cover-1") {
      // Single deep middle hole at 13-22 yd
      zoneRect(losX + 13, losX + 22, -ySpan * 0.26, ySpan * 0.26, "DEEP MIDDLE", deepFill, { avoidFirstDown: true });
      zoneRect(losX + 5, losX + 10.5, -ySpan * 0.14, ySpan * 0.14, "HOLE", underFill, { dy: 10, avoidFirstDown: true });
    } else if (covKey === "Cover-0") {
      // No deep zones; short blitz arrows toward LOS
      const blitzOffsets = [-7, -2.5, 2.5, 7];
      blitzOffsets.forEach((by) => {
        const xStart = mapX(losX + 4.8);
        const xEnd = mapX(losX + 0.9);
        const yPx = mapY(by);
        svgEl("line", {
          x1: xStart.toFixed(1),
          y1: yPx.toFixed(1),
          x2: xEnd.toFixed(1),
          y2: yPx.toFixed(1),
          stroke: "#f87171",
          "stroke-width": "2.2",
          "stroke-opacity": "0.85",
          "marker-end": "url(#diagBlitzArrow)",
        }, layer);
      });
    }
  }

  /**
   * Draws curved quadratic Bezier concept stems for at most 3 wide/slot receivers
   * (furthest laterally from center, never offensive linemen).
   */
  function renderRoutes(layer, mapX, mapY, offPts, losX) {
    if (!offPts || offPts.length === 0) return;

    // Exclude players clustered inside the tackle box (|y| < 4.5 yd) to avoid linemen/QB/RB
    const eligible = offPts
      .filter((p) => Math.abs(p.y) >= 4.5)
      .sort((a, b) => Math.abs(b.y) - Math.abs(a.y))
      .slice(0, 3);

    if (eligible.length === 0) return;

    eligible.forEach((wr, i) => {
      const sideSign = wr.y >= 0 ? -1 : 1; // break slightly back inside or out depending on slot
      const sx = mapX(wr.dx);
      const sy = mapY(wr.dy);

      // Keep stems compact (6–13 yd) and curved — never straight 25 yd horizontal lines
      let ctrlX, ctrlY, endX, endY;
      if (i === 0) {
        // Out/corner stem
        ctrlX = mapX(Math.min(wr.dx + 6.5, losX + 12));
        ctrlY = mapY(wr.dy);
        endX = mapX(Math.min(wr.dx + 10.5, losX + 13.5));
        endY = mapY(wr.dy + sideSign * 3.8);
      } else if (i === 1) {
        // In-breaking dig/slant concept
        ctrlX = mapX(Math.min(wr.dx + 5.5, losX + 10));
        ctrlY = mapY(wr.dy);
        endX = mapX(Math.min(wr.dx + 9.2, losX + 11.5));
        endY = mapY(wr.dy + sideSign * 4.5);
      } else {
        // Hitch/curl stem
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
   * Renders the interactive-quality crisp SVG field diagram into `svgEl`.
   */
  function renderDiagramSvg(svgElTarget, data, opts) {
    if (!svgElTarget) return null;
    const options = Object.assign(
      { showZones: true, showRoutes: true, showLabels: true, covKey: null },
      opts || {}
    );

    const losX = Number.isFinite(Number(data && data.losX)) ? Number(data.losX) : 0;
    const { offPts, defPts } = extractPlayers(data);
    const geom = checkGeometryValidity(data);
    const win = computeFieldWindow(offPts, defPts, losX);
    const covKey = resolveCovKey(data, options);
    const yardsToGo = getYardsToGo(data);

    // Clear previous SVG content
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

    const mapX = (x) => FIELD_PAD_L + ((x - win.xMin) / (win.xMax - win.xMin)) * PLOT_W;
    const mapY = (y) => FIELD_PAD_T + ((y - win.yMin) / (win.yMax - win.yMin)) * PLOT_H;
    const pxPerYdX = PLOT_W / (win.xMax - win.xMin);
    const pxPerYdY = PLOT_H / (win.yMax - win.yMin);
    const isAnisotropic = pxPerYdX / pxPerYdY > 1.25;
    const fdX = yardsToGo !== null ? losX + yardsToGo : null;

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

    const outlierMarker = svgEl("marker", {
      id: "diagOutlierArrow",
      viewBox: "0 0 10 10",
      refX: "7",
      refY: "5",
      markerWidth: "5.5",
      markerHeight: "5.5",
      orient: "auto",
    }, defs);
    svgEl("path", { d: "M 0 1.5 L 8 5 L 0 8.5 z", fill: "#f59e0b", opacity: "0.82" }, outlierMarker);

    // Outer frame background (dark film room surround)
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

    // Turf stripes (every 5 yards)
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

    // 5-yard vertical lines & hash marks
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

    // Subtle 1-yard hash ticks along the two hash rows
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

    // Top/bottom sideline boundaries
    svgEl("rect", {
      x: FIELD_PAD_L,
      y: FIELD_PAD_T,
      width: PLOT_W,
      height: PLOT_H,
      fill: "none",
      stroke: "rgba(244, 241, 230, 0.55)",
      "stroke-width": "2",
    }, svgElTarget);

    // Yard line labels (top & bottom margins)
    if (options.showLabels) {
      for (let yx = startYard; yx <= endYard; yx += 5) {
        const px = mapX(yx);
        if (px < FIELD_PAD_L + 10 || px > VIEW_W - FIELD_PAD_R - 10) continue;
        const rel = yx - losX;
        const lbl = rel === 0 ? "LOS" : (rel > 0 ? `+${rel}` : `${rel}`);
        const tBot = svgEl("text", {
          x: px.toFixed(1),
          y: (VIEW_H - 12).toFixed(1),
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

    // Yellow first-down line (only when yardsToGo is present and valid)
    if (yardsToGo !== null) {
      const fdX = losX + yardsToGo;
      if (fdX <= win.xMax) {
        const fdPx = mapX(fdX);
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
            x: fdPx.toFixed(1),
            y: (FIELD_PAD_T - 10).toFixed(1),
            "text-anchor": "middle",
            fill: "#FFD400",
            "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
            "font-size": "10",
            "font-weight": "700",
          }, svgElTarget);
          fdLbl.textContent = "1ST";
        }
      }
    }

    // Apply display-only deterministic jitter for tightly overlapping trench players
    const jittered = applyDisplayJitter([...offPts, ...defPts]);
    const jOff = jittered.filter((p) => p.side === "off");
    const jDef = jittered.filter((p) => p.side === "def");

    // Precompute pixel coordinates for offensive & inset defensive markers (used by both zones & markers)
    const DEF_EDGE_PAD_PX = 14;
    const offMarkers = jOff.map((p) => ({ p, cx: mapX(p.dx), cy: mapY(p.dy) }));
    const defMarkers = jDef.map((p) => {
      const rawCx = mapX(p.dx);
      const rawCy = mapY(p.dy);
      const cx = clamp(rawCx, FIELD_PAD_L + DEF_EDGE_PAD_PX, FIELD_PAD_L + PLOT_W - DEF_EDGE_PAD_PX);
      const cy = clamp(rawCy, FIELD_PAD_T + DEF_EDGE_PAD_PX, FIELD_PAD_T + PLOT_H - DEF_EDGE_PAD_PX);
      const isClamped = Math.abs(cx - rawCx) > 2 || Math.abs(cy - rawCy) > 2;
      return { p, cx, cy, isClamped };
    });

    // Zones layer (under players & routes)
    if (options.showZones) {
      const zoneLayer = svgEl("g", { class: "diag-zones" }, fieldLayer);
      renderZones(zoneLayer, mapX, mapY, losX, win, covKey, geom.outlierDepth, fdX, [...offMarkers, ...defMarkers], options.showLabels);
    }

    // Routes layer (at most 3 curved stems for wide/slot receivers)
    if (options.showRoutes) {
      const routeLayer = svgEl("g", { class: "diag-routes" }, fieldLayer);
      renderRoutes(routeLayer, mapX, mapY, jOff, losX);
    }

    // Player markers layer (clipped to field frame; outliers inset by 14px so they never clip)
    const markerLayer = svgEl("g", { class: "diag-players", "clip-path": "url(#diagFieldClip)" }, svgElTarget);

    // Offense: yellow circle outline (r=8.5, stroke-width=2.2, dark fill) — NO digit 0 inside!
    jOff.forEach((p) => {
      const cx = mapX(p.dx);
      const cy = mapY(p.dy);
      const g = svgEl("g", { class: "diag-player diag-off" }, markerLayer);
      const title = svgEl("title", null, g);
      title.textContent = `Offense (${p.x.toFixed(1)}, ${p.y.toFixed(1)} yd)${p.role ? " · " + p.role : ""}`;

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

    // Defense: chalk crisp X (stroke-width=2.4) inside subtle dark halo circle
    defMarkers.forEach(({ p, cx, cy, isClamped }) => {
      const g = svgEl("g", { class: "diag-player diag-def" }, markerLayer);
      const title = svgEl("title", null, g);
      title.textContent = `Defense (${p.x.toFixed(1)}, ${p.y.toFixed(1)} yd)${isClamped ? " [clamped to window]" : ""}`;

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

    // Subtle top-left legend chip for route disclaimer when routes shown
    if (options.showRoutes && options.showLabels) {
      const note = svgEl("text", {
        x: FIELD_PAD_L + 4,
        y: 18,
        fill: "rgba(255, 212, 0, 0.78)",
        "font-family": "system-ui, -apple-system, sans-serif",
        "font-size": "10",
        "font-weight": "600",
      }, svgElTarget);
      note.textContent = "Dashed yellow: possible route families, not actual routes";
    }

    // Subtle top-right SVG warning pill when homography outlier > 22 yd
    if (geom.outlierDepth) {
      const pillText = "Homography outlier >22 yd — zones clamped";
      const pillW = 256;
      const pillH = 20;
      const pillX = VIEW_W - FIELD_PAD_R - pillW;
      const pillY = 8;
      svgEl("rect", {
        x: pillX,
        y: pillY,
        width: pillW,
        height: pillH,
        rx: 10,
        ry: 10,
        fill: "rgba(120, 53, 15, 0.88)",
        stroke: "#f59e0b",
        "stroke-width": "1",
      }, svgElTarget);
      const pt = svgEl("text", {
        x: pillX + pillW / 2,
        y: pillY + 13.5,
        "text-anchor": "middle",
        fill: "#fef3c7",
        "font-family": "system-ui, -apple-system, sans-serif",
        "font-size": "10",
        "font-weight": "700",
      }, svgElTarget);
      pt.textContent = pillText;

      // Subtle amber callout arrow from pill toward the clamped edge X marker
      const outlierTarget = defMarkers
        .filter((m) => m.isClamped)
        .sort((a, b) => (b.p.x - losX) - (a.p.x - losX))[0]
        || defMarkers
          .filter((m) => m.p.x - losX > OUTLIER_DEPTH_YD)
          .sort((a, b) => (b.p.x - losX) - (a.p.x - losX))[0];

      if (outlierTarget) {
        const startX = pillX + pillW - 18;
        const startY = pillY + pillH;
        const nearTop = outlierTarget.cy < FIELD_PAD_T + 36;
        const endX = nearTop ? outlierTarget.cx - 12 : outlierTarget.cx;
        const endY = nearTop ? outlierTarget.cy : outlierTarget.cy - 12.5;
        const ctrlX = nearTop ? Math.min(startX, outlierTarget.cx - 28) : Math.max(startX, outlierTarget.cx);
        const ctrlY = nearTop ? Math.max(startY + 10, outlierTarget.cy - 6) : startY + (endY - startY) * 0.45;
        svgEl("path", {
          d: `M ${startX.toFixed(1)} ${startY.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${endX.toFixed(1)} ${endY.toFixed(1)}`,
          fill: "none",
          stroke: "#f59e0b",
          "stroke-width": "1.35",
          "stroke-dasharray": "3,2.5",
          "stroke-opacity": "0.75",
          "marker-end": "url(#diagOutlierArrow)",
        }, svgElTarget);
      }
    }

    // Equal-scale honesty caption when X is stretched relative to Y
    if (isAnisotropic) {
      const scaleNote = "Not to 1:1 scale (X stretched for legibility)";
      const snW = 236;
      const snH = 17;
      const snX = FIELD_PAD_L + PLOT_W - snW - 6;
      const snY = FIELD_PAD_T + PLOT_H - snH - 6;
      svgEl("rect", {
        x: snX.toFixed(1),
        y: snY.toFixed(1),
        width: snW,
        height: snH,
        rx: 4,
        ry: 4,
        fill: "rgba(13, 27, 20, 0.78)",
      }, svgElTarget);
      const st = svgEl("text", {
        x: (snX + snW - 6).toFixed(1),
        y: (snY + 12).toFixed(1),
        "text-anchor": "end",
        fill: "rgba(244, 241, 230, 0.74)",
        "font-family": "system-ui, -apple-system, sans-serif",
        "font-size": "9.5",
        "font-weight": "500",
      }, svgElTarget);
      st.textContent = scaleNote;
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
    });
  }

  root.DiagramRenderer = {
    checkShellCoherence,
    checkGeometryValidity,
    computeFieldWindow,
    renderDiagramSvg,
    render,
  };
})(typeof window !== "undefined" ? window : globalThis);
