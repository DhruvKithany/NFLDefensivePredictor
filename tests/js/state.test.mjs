import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const VS = require("../../docs/visualizer/state.js");

const SAMPLE_PLAYS = [
  {
    id: "ten_lv_3rd_and_6",
    name: "ten_lv_3rd_and_6.jpg",
    source: "broadcast",
    detection: { nOffense: 11, nDefense: 11 },
    model: {
      defensiveLook: {
        coverage: { "Cover-3": 0.42, "Cover-1": 0.25, Other: 0.55 },
      },
      rankedPlays: [
        { playType: "Short Pass" },
        { playType: "Deep Pass" },
      ],
    },
  },
  {
    id: "play_01",
    name: "play_01.png",
    source: "synthetic",
    detection: { nOffense: 11, nDefense: 11 },
    model: {
      defensiveLook: {
        coverage: { "Cover-2": 0.48, Quarters: 0.22 },
      },
      rankedPlays: [
        { playType: "Play Action Pass" },
        { playType: "Inside Run" },
      ],
    },
  },
  {
    id: "play_02",
    name: "play_02.png",
    source: "synthetic",
    detection: { nOffense: 10, nDefense: 11 },
    model: {
      defensiveLook: {
        coverage: { "Cover-1": 0.35, Quarters: 0.35, "Cover-6": 0.1 },
      },
      rankedPlays: [
        { playType: "Outside Run" },
        { playType: "Short Pass" },
      ],
    },
  },
];

function issueCodes(result) {
  return result.issues.map((i) => i.code);
}

test("1. empty hash resolves to default hero play with no issues", () => {
  for (const raw of ["", "#"]) {
    const res = VS.resolveHashState(VS.parseHash(raw), SAMPLE_PLAYS);
    assert.equal(res.kind, "empty");
    assert.equal(res.issues.length, 0);
    assert.deepEqual(res.state, {
      play: "ten_lv_3rd_and_6",
      playIndex: 0,
      call: "Short Pass",
      cov: "Cover-3", // ignores Other (0.55)
      view: "frame",
      filter: "all",
    });
  }
});

test("2. malformed hash without = falls back to default hero with malformed-hash issue", () => {
  const res = VS.resolveHashState(VS.parseHash("#not-a-query"), SAMPLE_PLAYS);
  assert.equal(res.kind, "malformed");
  assert.equal(res.state.play, "ten_lv_3rd_and_6");
  assert.equal(res.state.view, "frame");
  assert.ok(issueCodes(res).includes("malformed-hash"));
});

test("3. reserved hash #stagePanel returns reserved with no issues", () => {
  for (const anchor of ["#stagePanel", "#top", "#main", "#main-content", "#run-locally"]) {
    const res = VS.resolveHashState(VS.parseHash(anchor), SAMPLE_PLAYS);
    assert.deepEqual(res, { kind: "reserved", issues: [] });
  }
});

test("4. canonical 5-key hash round-trips cleanly", () => {
  const original = {
    play: "play_01",
    playIndex: 1,
    call: "Play Action Pass",
    cov: "Quarters",
    view: "split",
    filter: "synthetic",
  };
  const serialized = VS.serializeHashState(original);
  const res = VS.resolveHashState(VS.parseHash(serialized), SAMPLE_PLAYS);
  assert.equal(res.issues.length, 0);
  assert.deepEqual(res.state, original);
  assert.equal(res.canonicalHash, serialized);
});

test("5. omitted view on broadcast hero defaults to frame", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=ten_lv_3rd_and_6"), SAMPLE_PLAYS);
  assert.equal(res.state.view, "frame");
});

test("6. omitted view on synthetic play defaults to diagram", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01"), SAMPLE_PLAYS);
  assert.equal(res.state.view, "diagram");
});

test("7. omitted filter defaults to all", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01"), SAMPLE_PLAYS);
  assert.equal(res.state.filter, "all");
});

test("8. filter-only synthetic selects first matching synthetic play", () => {
  const res = VS.resolveHashState(VS.parseHash("#filter=synthetic"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "play_01");
  assert.equal(res.state.playIndex, 1);
  assert.equal(res.state.filter, "synthetic");
  assert.equal(res.state.view, "diagram");
});

test("9. filter-only degraded selects first play without 11v11 detection", () => {
  const res = VS.resolveHashState(VS.parseHash("#filter=degraded"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "play_02");
  assert.equal(res.state.playIndex, 2);
  assert.equal(res.state.filter, "degraded");
});

test("10. filter mismatch resets filter to all and records filter-play-mismatch", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=ten_lv_3rd_and_6&filter=synthetic"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "ten_lv_3rd_and_6");
  assert.equal(res.state.filter, "all");
  assert.ok(issueCodes(res).includes("filter-play-mismatch"));
});

test("11. unknown play falls back to hero play and records unknown-play", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=missing_play"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "ten_lv_3rd_and_6");
  assert.equal(res.state.playIndex, 0);
  assert.ok(issueCodes(res).includes("unknown-play"));
});

test("12. invalid cov falls back to play default and records invalid-value", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&cov=Cover-99"), SAMPLE_PLAYS);
  assert.equal(res.state.cov, "Cover-2");
  assert.ok(issueCodes(res).includes("invalid-value"));
});

test("13. invalid call falls back to rankedPlays[0].playType and records invalid-value", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&call=Hail+Mary"), SAMPLE_PLAYS);
  assert.equal(res.state.call, "Play Action Pass");
  assert.ok(issueCodes(res).includes("invalid-value"));
});

test("14. invalid view falls back to play native default and records invalid-value", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=ten_lv_3rd_and_6&view=panorama"), SAMPLE_PLAYS);
  assert.equal(res.state.view, "frame");
  assert.ok(issueCodes(res).includes("invalid-value"));
});

test("15. invalid filter falls back to all and records invalid-value", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&filter=invalid"), SAMPLE_PLAYS);
  assert.equal(res.state.filter, "all");
  assert.ok(issueCodes(res).includes("invalid-value"));
});

test("16. duplicate identical play preserves value and records duplicate-key-same-value", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&play=play_01"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "play_01");
  assert.ok(issueCodes(res).includes("duplicate-key-same-value"));
  assert.ok(!issueCodes(res).includes("duplicate-key-conflict"));
});

test("17. duplicate conflicting play rejects field (never first-win) and records duplicate-key-conflict", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&play=play_02"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "ten_lv_3rd_and_6");
  assert.equal(res.state.playIndex, 0);
  assert.ok(issueCodes(res).includes("duplicate-key-conflict"));
});

test("18. duplicate identical cov preserves value and records duplicate-key-same-value", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&cov=Cover-0&cov=Cover-0"), SAMPLE_PLAYS);
  assert.equal(res.state.cov, "Cover-0");
  assert.ok(issueCodes(res).includes("duplicate-key-same-value"));
});

test("19. duplicate conflicting cov rejects field (never first-win) and records duplicate-key-conflict", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&cov=Cover-0&cov=Cover-6"), SAMPLE_PLAYS);
  assert.equal(res.state.cov, "Cover-2"); // play_01 default
  assert.ok(issueCodes(res).includes("duplicate-key-conflict"));
});

test("20. unknown key is ignored and recorded while valid keys resolve", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&foo=bar"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "play_01");
  assert.ok(issueCodes(res).includes("unknown-key"));
});

test("21. uppercase keys and enum values normalize cleanly", () => {
  const res = VS.resolveHashState(
    VS.parseHash("#PLAY=play_01&CALL=deep+pass&COV=cover-6&VIEW=SPLIT&FILTER=SYNTHETIC"),
    SAMPLE_PLAYS,
  );
  assert.equal(res.state.play, "play_01");
  assert.equal(res.state.call, "Deep Pass");
  assert.equal(res.state.cov, "Cover-6");
  assert.equal(res.state.view, "split");
  assert.equal(res.state.filter, "synthetic");
  assert.ok(issueCodes(res).includes("key-case-normalized"));
});

test("22. bad percent encoding is caught and records bad-encoding", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=%E0%A4%A&cov=Cover-1"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "ten_lv_3rd_and_6");
  assert.equal(res.state.cov, "Cover-1");
  assert.ok(issueCodes(res).includes("bad-encoding"));
});

test("23. empty value falls back to default and records empty-value", () => {
  const res = VS.resolveHashState(VS.parseHash("#play=play_01&cov="), SAMPLE_PLAYS);
  assert.equal(res.state.play, "play_01");
  assert.equal(res.state.cov, "Cover-2");
  assert.ok(issueCodes(res).includes("empty-value"));
});

test("24. cov alone on broadcast hero does NOT imply diagram view", () => {
  const res = VS.resolveHashState(VS.parseHash("#cov=Cover-2"), SAMPLE_PLAYS);
  assert.equal(res.state.play, "ten_lv_3rd_and_6");
  assert.equal(res.state.cov, "Cover-2");
  assert.equal(res.state.view, "frame");
});

test("25. serializeHashState emits exact 5-key order play, call, cov, view, filter", () => {
  const hash = VS.serializeHashState({
    filter: "synthetic",
    view: "split",
    cov: "Cover-3",
    call: "Short Pass",
    play: "play_01",
  });
  const params = new URLSearchParams(hash.slice(1));
  assert.deepEqual([...params.keys()], ["play", "call", "cov", "view", "filter"]);
});

test("26. coverage default ignores Other and tie-breaks in COVERAGE_OPTIONS order", () => {
  assert.equal(VS.getDefaultCoverageForPlay(SAMPLE_PLAYS[0]), "Cover-3");
  assert.equal(VS.getDefaultCoverageForPlay(SAMPLE_PLAYS[2]), "Cover-1"); // Cover-1 before Quarters in COVERAGE_OPTIONS
});
