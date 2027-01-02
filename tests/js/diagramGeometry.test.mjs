import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const diagramPath = path.resolve(__dirname, "../../docs/visualizer/diagram.js");

function loadDiagramRenderer() {
  const code = fs.readFileSync(diagramPath, "utf8");
  const context = { globalThis: {} };
  context.globalThis = context;
  vm.runInNewContext(code, context, { filename: diagramPath });
  return context.DiagramRenderer;
}

const DR = loadDiagramRenderer();
const {
  checkShellCoherence,
  checkGeometryValidity,
  computeFieldWindow,
  getCoverageZones,
  getCoverageAnnotations,
  layoutZoneLabels,
  constants,
} = DR;

function makeStandardPlayers(losX = 0) {
  const offPts = [
    { x: losX - 4.5, y: 0, side: "off", role: "QB" },
    { x: losX - 6.0, y: 1.5, side: "off", role: "RB" },
    { x: losX - 0.8, y: 0, side: "off" },
    { x: losX - 0.8, y: -1.4, side: "off" },
    { x: losX - 0.8, y: 1.4, side: "off" },
    { x: losX - 0.8, y: -2.8, side: "off" },
    { x: losX - 0.8, y: 2.8, side: "off" },
    { x: losX - 1.0, y: -11.5, side: "off", role: "WR" },
    { x: losX - 1.2, y: -6.5, side: "off", role: "WR" },
    { x: losX - 1.0, y: 11.2, side: "off", role: "WR" },
    { x: losX - 1.5, y: 5.5, side: "off", role: "TE" },
  ];
  const defPts = [
    { x: losX + 1.2, y: -3.2, side: "def" },
    { x: losX + 1.1, y: -1.1, side: "def" },
    { x: losX + 1.1, y: 1.1, side: "def" },
    { x: losX + 1.3, y: 3.1, side: "def" },
    { x: losX + 4.2, y: -5.4, side: "def" },
    { x: losX + 4.5, y: 0.2, side: "def" },
    { x: losX + 4.3, y: 5.1, side: "def" },
    { x: losX + 6.5, y: -11.4, side: "def" },
    { x: losX + 6.8, y: 11.0, side: "def" },
    { x: losX + 12.2, y: -5.8, side: "def" },
    { x: losX + 12.4, y: 5.9, side: "def" },
  ];
  return { offPts, defPts };
}

test("exports exact viewBox, margin, plot, and outlier constants", () => {
  assert.equal(constants.VIEW_W, 760);
  assert.equal(constants.VIEW_H, 500);
  assert.equal(constants.FIELD_PAD_L, 38);
  assert.equal(constants.FIELD_PAD_R, 30);
  assert.equal(constants.FIELD_PAD_T, 48);
  assert.equal(constants.FIELD_PAD_B, 42);
  assert.equal(constants.PLOT_W, 692);
  assert.equal(constants.PLOT_H, 410);
  assert.equal(constants.OUTLIER_DEPTH_YD, 22);
});

test("computeFieldWindow uses tight default bounds and ignores single backfield outlier", () => {
  const { offPts, defPts } = makeStandardPlayers(10);
  // Add an extreme backfield outlier
  offPts[0] = { x: -12, y: 0, side: "off" };

  const win = computeFieldWindow(offPts, defPts, 10);
  assert.equal(win.xMin, 2); // los - 8, never expanded for single backfield outlier
  assert.equal(win.xMax, 33); // los + 23 default
  assert.equal(win.yMin, -15.5);
  assert.equal(win.yMax, 15.5);
  assert.equal(win.losX, 10);
  assert.equal(win.deepOutlierCount, 0);
  assert.ok(win.pxPerYdX > 0 && win.pxPerYdY > 0);
  assert.ok(Math.abs(win.anisotropy - win.pxPerYdX / win.pxPerYdY) < 1e-9);
});

test("computeFieldWindow expands gently for non-outlier depth and deep clusters", () => {
  const { offPts, defPts } = makeStandardPlayers(0);
  // Non-outlier defender at 20.5 => los + clamp(max(23, 20.5 + 4), 23, 25) = 24.5
  defPts[10] = { x: 20.5, y: 4, side: "def" };
  const winNonOutlier = computeFieldWindow(offPts, defPts, 0);
  assert.equal(winNonOutlier.xMax, 24.5);
  assert.equal(winNonOutlier.deepOutlierCount, 0);

  // Single deep outlier (>22 yd) should not blow out xMax beyond +25
  defPts[10] = { x: 40, y: 4, side: "def" };
  const winSingleOutlier = computeFieldWindow(offPts, defPts, 0);
  assert.equal(winSingleOutlier.xMax, 23);
  assert.equal(winSingleOutlier.deepOutlierCount, 1);

  // Cluster of 3 deep defenders (>22 yd) => clamp(max + 3, 26, 30)
  defPts[8] = { x: 24, y: -5, side: "def" };
  defPts[9] = { x: 25, y: 0, side: "def" };
  defPts[10] = { x: 26, y: 5, side: "def" };
  const winCluster = computeFieldWindow(offPts, defPts, 0);
  assert.equal(winCluster.xMax, 29);
  assert.equal(winCluster.deepOutlierCount, 3);

  // Extreme lateral players clamp yHalf to 20
  defPts[0] = { x: 2, y: 24, side: "def" };
  const winWide = computeFieldWindow(offPts, defPts, 0);
  assert.equal(winWide.yMax, 20);
  assert.equal(winWide.yMin, -20);
});

test("getCoverageZones returns exact counts and valid bounds for all 6 coverages", () => {
  const expectedCounts = {
    "Cover-0": 0,
    "Cover-1": 4,
    "Cover-2": 7,
    "Cover-3": 8,
    Quarters: 7,
    "Cover-6": 8,
  };
  const win = computeFieldWindow([], [], 0);

  for (const [cov, count] of Object.entries(expectedCounts)) {
    const zones = getCoverageZones(cov, 0, win);
    assert.equal(zones.length, count, `${cov} zone count`);
    for (const z of zones) {
      assert.equal(z.coverage, cov);
      assert.ok(z.x0 >= 0 && z.x1 <= win.xMax, `${cov}/${z.id} x out of bounds`);
      assert.ok(z.y0 >= win.yMin && z.y1 <= win.yMax, `${cov}/${z.id} y out of bounds`);
      assert.ok(z.x1 > z.x0, `${cov}/${z.id} invalid x span`);
      assert.ok(z.y1 > z.y0, `${cov}/${z.id} invalid y span`);
      assert.ok(z.id && z.label && z.compactLabel);
    }
  }
});

test("coverage zones satisfy exact mirror symmetry and 0.35 yd underneath gaps", () => {
  const win = computeFieldWindow([], [], 0);
  const eps = 1e-6;

  // Cover-2 exact symmetry across y=0
  const c2 = getCoverageZones("Cover-2", 0, win);
  const halfTop = c2.find((z) => z.id === "deep-half-top");
  const halfBot = c2.find((z) => z.id === "deep-half-bottom");
  assert.ok(Math.abs(halfTop.y0 + halfBot.y1) < eps);
  assert.ok(Math.abs(halfTop.y1 + halfBot.y0) < eps);

  const flatTop = c2.find((z) => z.id === "under-flat-top");
  const curlTop = c2.find((z) => z.id === "under-curl-top");
  const hook = c2.find((z) => z.id === "under-hook");
  const curlBot = c2.find((z) => z.id === "under-curl-bottom");
  const flatBot = c2.find((z) => z.id === "under-flat-bottom");

  assert.ok(Math.abs(flatTop.y0 + flatBot.y1) < eps);
  assert.ok(Math.abs(flatTop.y1 + flatBot.y0) < eps);
  assert.ok(Math.abs(curlTop.y0 + curlBot.y1) < eps);
  assert.ok(Math.abs(curlTop.y1 + curlBot.y0) < eps);
  assert.ok(Math.abs(hook.y0 + hook.y1) < eps);

  assert.ok(Math.abs((curlTop.y0 - flatTop.y1) - 0.35) < eps);
  assert.ok(Math.abs((hook.y0 - curlTop.y1) - 0.35) < eps);
  assert.ok(Math.abs((curlBot.y0 - hook.y1) - 0.35) < eps);
  assert.ok(Math.abs((flatBot.y0 - curlBot.y1) - 0.35) < eps);

  // Cover-6 exact midpoint for bottom quarters
  const c6 = getCoverageZones("Cover-6", 0, win);
  const q1 = c6.find((z) => z.id === "deep-quarter-bottom-1");
  const q2 = c6.find((z) => z.id === "deep-quarter-bottom-2");
  assert.ok(Math.abs((q1.y1 - q1.y0) - (q2.y1 - q2.y0)) < eps);
  assert.ok(Math.abs((q2.y0 - q1.y1) - 0.35) < eps);
});

test("Cover-0 annotations originate from actual nearest defenders (no fixed y=-7,-2.5,2.5,7)", () => {
  const { offPts, defPts } = makeStandardPlayers(0);
  // Shift defensive front to asymmetric y coordinates
  defPts[0] = { x: 1.0, y: -4.4, side: "def" };
  defPts[1] = { x: 1.1, y: -0.9, side: "def" };
  defPts[2] = { x: 1.2, y: 1.7, side: "def" };
  defPts[3] = { x: 1.3, y: 3.9, side: "def" };
  defPts[4] = { x: 3.2, y: -6.1, side: "def" };
  const win = computeFieldWindow(offPts, defPts, 0);

  const anns = getCoverageAnnotations("Cover-0", 0, win, offPts, defPts);
  const manLabel = anns.find((a) => a.type === "man-label");
  const blitzes = anns.filter((a) => a.type === "blitz");
  const links = anns.filter((a) => a.type === "man-link");

  assert.ok(manLabel);
  assert.equal(manLabel.label, "MAN / BLITZ");
  assert.ok(blitzes.length >= 3 && blitzes.length <= 5);
  assert.ok(links.length <= 5);

  const actualDefSet = new Set(defPts.map((d) => `${d.x},${d.y}`));
  for (const b of blitzes) {
    assert.ok(actualDefSet.has(`${b.from.x},${b.from.y}`), "blitz arrow must start at an actual defender");
  }
  assert.ok(blitzes.some((b) => b.from.y === -4.4 && b.from.x === 1.0));

  // Cover-1 returns man links and no blitz arrows
  const c1Anns = getCoverageAnnotations("Cover-1", 0, win, offPts, defPts);
  assert.equal(c1Anns.filter((a) => a.type === "blitz").length, 0);
  assert.ok(c1Anns.filter((a) => a.type === "man-link").length > 0);

  // Zone coverages return empty annotations
  assert.equal(getCoverageAnnotations("Cover-2", 0, win, offPts, defPts).length, 0);
  assert.equal(getCoverageAnnotations("Cover-3", 0, win, offPts, defPts).length, 0);
  assert.equal(getCoverageAnnotations("Quarters", 0, win, offPts, defPts).length, 0);
  assert.equal(getCoverageAnnotations("Cover-6", 0, win, offPts, defPts).length, 0);
});

test("layoutZoneLabels uses compact labels, avoids 1ST line, and prevents overlaps", () => {
  const win = computeFieldWindow([], [], 0);
  const zones = getCoverageZones("Cover-3", 0, win);
  const mapX = (x) => constants.FIELD_PAD_L + ((x - win.xMin) / (win.xMax - win.xMin)) * constants.PLOT_W;
  const mapY = (y) => constants.FIELD_PAD_T + ((y - win.yMin) / (win.yMax - win.yMin)) * constants.PLOT_H;
  const fdPx = mapX(10);

  const labels = layoutZoneLabels(zones, {
    mapX,
    mapY,
    plotBounds: { x: constants.FIELD_PAD_L, y: constants.FIELD_PAD_T, width: constants.PLOT_W, height: constants.PLOT_H },
    firstDownPx: fdPx,
    playerMarkers: [{ cx: mapX(17), cy: mapY(0), r: 10 }],
    compact: true,
  });

  assert.equal(labels.length, zones.length);
  assert.ok(labels.some((l) => l.text === "1/3"));
  assert.ok(labels.every((l) => l.placed && Number.isFinite(l.x) && Number.isFinite(l.y) && l.width > 0));

  for (let i = 0; i < labels.length; i++) {
    for (let j = i + 1; j < labels.length; j++) {
      const a = labels[i].bbox;
      const b = labels[j].bbox;
      const overlap = !(a.x1 <= b.x0 || b.x1 <= a.x0 || a.y1 <= b.y0 || b.y1 <= a.y0);
      assert.equal(overlap, false, `labels ${labels[i].zoneId} and ${labels[j].zoneId} should not overlap`);
    }
  }
});

test("supports Schema v2 and legacy flat formats in validation and coherence checks", () => {
  const { offPts, defPts } = makeStandardPlayers(0);
  const v2Play = {
    detection: { coordinates: { offense: offPts, defense: defPts } },
    model: {
      defensiveLook: {
        coverage: { "Cover-2": 0.72, "Cover-3": 0.28 },
        shell: { "Single-High": 0.65, "Two-High": 0.35 },
      },
    },
  };
  const v2Geom = checkGeometryValidity(v2Play);
  assert.equal(v2Geom.valid, true);
  assert.equal(v2Geom.countOk, true);
  assert.equal(v2Geom.deepOutlierCount, 0);

  const v2Coh = checkShellCoherence(v2Play);
  assert.equal(v2Coh.conflict, true);
  assert.equal(v2Coh.covTop, "Cover-2");
  assert.equal(v2Coh.shellTop, "Single-High");

  // Legacy flat format with outlier
  const defOutlier = defPts.slice();
  defOutlier[10] = { x: 29.5, y: 3, side: "def" };
  const legacyPlay = { offense: offPts, defense: defOutlier };
  const legacyGeom = checkGeometryValidity(legacyPlay);
  assert.equal(legacyGeom.valid, false);
  assert.equal(legacyGeom.outlierDepth, true);
  assert.equal(legacyGeom.deepOutlierCount, 1);
});
