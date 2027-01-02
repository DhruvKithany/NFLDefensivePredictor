/* PRE-SNAP // Film Room — Pure URL Hash & State Module */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.VisualizerState = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  const COVERAGE_OPTIONS = Object.freeze([
    "Cover-0",
    "Cover-1",
    "Cover-2",
    "Cover-3",
    "Cover-6",
    "Quarters",
  ]);

  const PLAY_OPTIONS = Object.freeze([
    "Deep Pass",
    "Play Action Pass",
    "Short Pass",
    "Inside Run",
    "Outside Run",
  ]);

  const VALID_VIEWS = Object.freeze(["frame", "diagram", "split"]);
  const VALID_FILTERS = Object.freeze(["all", "real", "synthetic", "degraded"]);
  const RESERVED_HASHES = Object.freeze([
    "",
    "top",
    "main",
    "main-content",
    "run-locally",
    "stagePanel",
  ]);

  const VALID_HASH_KEYS = Object.freeze(["play", "call", "cov", "view", "filter"]);
  const RESERVED_HASH_SET = new Set(RESERVED_HASHES);
  const VALID_HASH_KEY_SET = new Set(VALID_HASH_KEYS);

  const COVERAGE_BY_LOWER = new Map(COVERAGE_OPTIONS.map((v) => [v.toLowerCase(), v]));
  const PLAY_BY_LOWER = new Map(PLAY_OPTIONS.map((v) => [v.toLowerCase(), v]));
  const VIEW_BY_LOWER = new Map(VALID_VIEWS.map((v) => [v.toLowerCase(), v]));
  const FILTER_BY_LOWER = new Map(VALID_FILTERS.map((v) => [v.toLowerCase(), v]));

  function getPlaySlug(play) {
    if (!play || typeof play !== "object") return "";
    if (typeof play.id === "string" && play.id.trim()) return play.id.trim();
    return String(play.name || "").replace(/\.(jpg|jpeg|png|webp)$/i, "");
  }

  function isDegradedPlay(play) {
    if (!play || typeof play !== "object") return false;
    const det = play.detection;
    if (!det || typeof det !== "object") return false;
    return det.nOffense !== 11 || det.nDefense !== 11;
  }

  function playMatchesFilter(play, filter) {
    if (!play || typeof play !== "object") return false;
    if (filter === "real") return play.source === "broadcast";
    if (filter === "synthetic") return play.source !== "broadcast";
    if (filter === "degraded") return isDegradedPlay(play);
    return true;
  }

  function getDefaultCoverageForPlay(play) {
    const covMap =
      play &&
      play.model &&
      play.model.defensiveLook &&
      play.model.defensiveLook.coverage &&
      typeof play.model.defensiveLook.coverage === "object"
        ? play.model.defensiveLook.coverage
        : {};

    let bestCov = null;
    let bestProb = -Infinity;
    for (const option of COVERAGE_OPTIONS) {
      if (!Object.prototype.hasOwnProperty.call(covMap, option)) continue;
      const prob = Number(covMap[option]);
      if (Number.isFinite(prob) && prob > bestProb) {
        bestProb = prob;
        bestCov = option;
      }
    }
    if (bestCov) return bestCov;

    // Fallback: check case-insensitive keys excluding "Other"
    for (const [k, v] of Object.entries(covMap)) {
      if (k.toLowerCase() === "other") continue;
      const canon = COVERAGE_BY_LOWER.get(k.toLowerCase());
      if (!canon) continue;
      const prob = Number(v);
      if (Number.isFinite(prob) && prob > bestProb) {
        bestProb = prob;
        bestCov = canon;
      }
    }
    return bestCov || "Cover-3";
  }

  function getDefaultCallForPlay(play) {
    const ranked =
      play && play.model && Array.isArray(play.model.rankedPlays)
        ? play.model.rankedPlays
        : [];
    if (ranked.length > 0 && typeof ranked[0].playType === "string") {
      const canon = PLAY_BY_LOWER.get(ranked[0].playType.toLowerCase());
      if (canon) return canon;
    }
    return PLAY_OPTIONS[0];
  }

  function getDefaultViewForPlay(play) {
    return play && play.source === "broadcast" ? "frame" : "diagram";
  }

  function defaultStateForPlay(play, playIndex, filter) {
    const idx = Number.isInteger(playIndex) && playIndex >= 0 ? playIndex : 0;
    const resolvedFilter = VALID_FILTERS.includes(filter) ? filter : "all";
    return {
      play: getPlaySlug(play),
      playIndex: idx,
      call: getDefaultCallForPlay(play),
      cov: getDefaultCoverageForPlay(play),
      view: getDefaultViewForPlay(play),
      filter: resolvedFilter,
    };
  }

  function decodePart(raw) {
    return decodeURIComponent(String(raw).replace(/\+/g, " "));
  }

  function normalizeEnum(key, val) {
    const lower = val.toLowerCase();
    if (key === "cov") return COVERAGE_BY_LOWER.get(lower) || null;
    if (key === "call") return PLAY_BY_LOWER.get(lower) || null;
    if (key === "view") return VIEW_BY_LOWER.get(lower) || null;
    if (key === "filter") return FILTER_BY_LOWER.get(lower) || null;
    return val;
  }

  function parseHash(rawHash) {
    const raw = String(rawHash ?? "").replace(/^#/, "");
    const issues = [];

    if (raw === "") {
      return { kind: "empty", values: {}, issues };
    }

    if (RESERVED_HASH_SET.has(raw)) {
      return { kind: "reserved", hash: raw, values: {}, issues };
    }

    if (!raw.includes("=")) {
      issues.push({
        code: "malformed-hash",
        key: null,
        raw,
        message: "Unrecognized link hash — showing default play.",
      });
      return { kind: "malformed", values: {}, issues };
    }

    const values = {};
    const seen = new Map();
    const conflictedKeys = new Set();
    const segments = raw.split("&");

    for (const seg of segments) {
      if (!seg) continue;
      const eqIdx = seg.indexOf("=");
      if (eqIdx === -1) {
        issues.push({
          code: "malformed-hash",
          key: null,
          raw: seg,
          message: `Ignored malformed link segment "${seg}".`,
        });
        continue;
      }

      const rawKey = seg.slice(0, eqIdx);
      const rawVal = seg.slice(eqIdx + 1);

      let decodedKey;
      let decodedVal;
      try {
        decodedKey = decodePart(rawKey);
        decodedVal = decodePart(rawVal);
      } catch {
        issues.push({
          code: "bad-encoding",
          key: rawKey.toLowerCase() || null,
          raw: seg,
          message: `Invalid URL encoding in link parameter "${rawKey}".`,
        });
        continue;
      }

      const lowerKey = decodedKey.toLowerCase();
      if (decodedKey !== lowerKey) {
        issues.push({
          code: "key-case-normalized",
          key: lowerKey,
          raw: decodedKey,
          message: `Normalized link parameter "${decodedKey}" to "${lowerKey}".`,
        });
      }

      if (!VALID_HASH_KEY_SET.has(lowerKey)) {
        issues.push({
          code: "unknown-key",
          key: lowerKey,
          raw: decodedVal,
          message: `Ignored unknown link parameter "${lowerKey}".`,
        });
        continue;
      }

      const trimmedVal = decodedVal.trim();
      const isEmpty = trimmedVal === "";
      const canonical = isEmpty
        ? null
        : (lowerKey === "play" ? trimmedVal : normalizeEnum(lowerKey, trimmedVal));
      const isValid = !isEmpty && canonical !== null;
      const compareToken = isEmpty
        ? ""
        : (isValid ? canonical : trimmedVal.toLowerCase());

      if (seen.has(lowerKey)) {
        const prev = seen.get(lowerKey);
        if (prev.compareToken === compareToken) {
          issues.push({
            code: "duplicate-key-same-value",
            key: lowerKey,
            raw: decodedVal,
            message: `Repeated link parameter "${lowerKey}" had the same value.`,
          });
        } else {
          conflictedKeys.add(lowerKey);
          delete values[lowerKey];
          issues.push({
            code: "duplicate-key-conflict",
            key: lowerKey,
            raw: decodedVal,
            message: `Conflicting values for link parameter "${lowerKey}" — using default.`,
          });
        }
        continue;
      }

      seen.set(lowerKey, { compareToken, isValid, canonical });

      if (isEmpty) {
        issues.push({
          code: "empty-value",
          key: lowerKey,
          raw: decodedVal,
          message: `Empty value for link parameter "${lowerKey}" — using default.`,
        });
        continue;
      }

      if (!isValid) {
        issues.push({
          code: "invalid-value",
          key: lowerKey,
          raw: decodedVal,
          message: `Invalid value "${trimmedVal}" for "${lowerKey}" — using default.`,
        });
        continue;
      }

      if (!conflictedKeys.has(lowerKey)) {
        values[lowerKey] = canonical;
      }
    }

    return { kind: "params", values, issues };
  }

  function serializeHashState(s) {
    if (!s || typeof s !== "object") return "";
    const params = new URLSearchParams();
    params.set("play", String(s.play ?? ""));
    params.set("call", String(s.call ?? ""));
    params.set("cov", String(s.cov ?? ""));
    params.set("view", String(s.view ?? ""));
    params.set("filter", String(s.filter ?? "all"));
    return `#${params.toString()}`;
  }

  function findPlayIndexByKey(plays, playKey) {
    if (!playKey || !Array.isArray(plays)) return -1;
    return plays.findIndex((p) => getPlaySlug(p) === playKey || p.name === playKey || p.id === playKey);
  }

  function resolveHashState(parsed, plays) {
    if (parsed && parsed.kind === "reserved") {
      return { kind: "reserved", issues: [] };
    }

    const list = Array.isArray(plays) ? plays : [];
    const issues = parsed && Array.isArray(parsed.issues) ? [...parsed.issues] : [];

    if (list.length === 0) {
      return {
        kind: parsed ? parsed.kind : "empty",
        state: null,
        canonicalHash: "",
        issues,
      };
    }

    if (!parsed || parsed.kind === "empty" || parsed.kind === "malformed") {
      const heroState = defaultStateForPlay(list[0], 0, "all");
      return {
        kind: parsed ? parsed.kind : "empty",
        state: heroState,
        canonicalHash: serializeHashState(heroState),
        issues,
      };
    }

    const v = parsed.values || {};
    const requestedFilter = VALID_FILTERS.includes(v.filter) ? v.filter : "all";

    let playIndex = 0;
    if (typeof v.play === "string" && v.play.length > 0) {
      const found = findPlayIndexByKey(list, v.play);
      if (found >= 0) {
        playIndex = found;
      } else {
        playIndex = 0;
        issues.push({
          code: "unknown-play",
          key: "play",
          raw: v.play,
          message: `Unrecognized play "${v.play}" in link — showing default play.`,
        });
      }
    } else if (requestedFilter !== "all") {
      const matchIdx = list.findIndex((p) => playMatchesFilter(p, requestedFilter));
      playIndex = matchIdx >= 0 ? matchIdx : 0;
    }

    const play = list[playIndex];
    let filter = requestedFilter;
    if (filter !== "all" && !playMatchesFilter(play, filter)) {
      filter = "all";
      issues.push({
        code: "filter-play-mismatch",
        key: "filter",
        raw: requestedFilter,
        message: `Filter "${requestedFilter}" did not match this play — reset to All.`,
      });
    }

    const call = PLAY_OPTIONS.includes(v.call) ? v.call : getDefaultCallForPlay(play);
    const cov = COVERAGE_OPTIONS.includes(v.cov) ? v.cov : getDefaultCoverageForPlay(play);
    // cov alone MUST NOT imply diagram; omitted view uses the play's native default view.
    const view = VALID_VIEWS.includes(v.view) ? v.view : getDefaultViewForPlay(play);

    const state = {
      play: getPlaySlug(play),
      playIndex,
      call,
      cov,
      view,
      filter,
    };

    return {
      kind: "params",
      state,
      canonicalHash: serializeHashState(state),
      issues,
    };
  }

  return {
    COVERAGE_OPTIONS,
    PLAY_OPTIONS,
    VALID_VIEWS,
    VALID_FILTERS,
    RESERVED_HASHES,
    VALID_HASH_KEYS,
    getPlaySlug,
    isDegradedPlay,
    playMatchesFilter,
    getDefaultCoverageForPlay,
    getDefaultCallForPlay,
    getDefaultViewForPlay,
    defaultStateForPlay,
    parseHash,
    resolveHashState,
    serializeHashState,
  };
});
