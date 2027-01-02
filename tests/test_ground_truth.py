import json
import os


DATA_JSON_PATH = os.path.join("docs", "visualizer", "data.json")
SCANNED_PATHS = (
  DATA_JSON_PATH,
  os.path.join("docs", "visualizer", "app.js"),
  os.path.join("docs", "visualizer", "diagram.js"),
  os.path.join("docs", "visualizer", "style.css"),
  os.path.join("docs", "index.html"),
  os.path.join("src", "exportStaticVisualizer.py"),
  "README.md",
)
FORBIDDEN_STRINGS = (
  "Q3 4:12",
  "TEN 20",
  "LV 34",
  "Short Pass (completion, 5 yd gain)",
  "data snapshot 5062a36",
  "Ayomanor",
  "Pollard",
  "Crosby",
  "Chinn",
  "Ridley",
  "D. White",
  "D White",
  "fumble",
  "LV 40",
  "4th & 12",
  "Dike",
  "Chimere Dike",
  "incomplete deep left",
  "Cover-2 (Two-High)",
)
ESPN_GAME_ID = "401873152"
PFR_GAME_ID = "202612270rai"
SOURCE_ACCESSED_DATE = "2027-01-01"
COVERAGE_GROUND_TRUTH = "Not charted in public play-by-play"

DUPLICATED_TOP_LEVEL_KEYS = (
  "actualPlay",
  "actualResult",
  "nextPlay",
  "coverageGroundTruth",
  "formationTag",
  "framePath",
  "overlayPath",
  "thumbPath",
  "evidence",
  "offCoords",
  "defCoords",
  "sourceUrls",
  "sourceAccessedDate",
  "gameDate",
  "venue",
  "broadcast",
  "finalScore",
  "possession",
)

EXPECTED_PLAY_IDS = [
  "ten_lv_3rd_and_6",
  "ten_lv_3rd_and_1",
  "ten_lv_1st_and_10",
  *[f"play_{i:02d}" for i in range(1, 9)],
]

PINNED_GROUND_TRUTH = {
  "ten_lv_3rd_and_6": {
    "name": "ten_lv_3rd_and_6.jpg",
    "down": 3,
    "yardsToGo": 6,
    "yardline100": 46,
    "yardlineDisplay": "LV 46",
    "possession": "TEN",
    "scoreDiff": -10,
    "scoreDisplay": "TEN 0, LV 10",
    "clockDisplay": "Q2 8:58",
    "gameSecondsRemaining": 2338,
    "finalScore": "LV 16, TEN 10",
    "gameDate": "Sunday, December 27, 2026",
    "venue": "Allegiant Stadium, Las Vegas, NV",
    "broadcast": "FOX NFL",
    "formationTag": "No-huddle, shotgun",
    "actualPlay": "Cam Ward sacked by Adam Butler for -7 yds",
    "actualResult": "4th & 13 at TEN 47",
    "nextPlay": "Q2 8:15: Thomas Morstead punted 35 yds, fair catch at LV 18",
    "coverageGroundTruth": COVERAGE_GROUND_TRUTH,
  },
  "ten_lv_3rd_and_1": {
    "name": "ten_lv_3rd_and_1.jpg",
    "down": 3,
    "yardsToGo": 1,
    "yardline100": 39,
    "yardlineDisplay": "TEN 39",
    "possession": "LV",
    "scoreDiff": 0,
    "scoreDisplay": "TEN 0, LV 0",
    "clockDisplay": "Q1 12:46",
    "gameSecondsRemaining": 3466,
    "finalScore": "LV 16, TEN 10",
    "gameDate": "Sunday, December 27, 2026",
    "venue": "Allegiant Stadium, Las Vegas, NV",
    "broadcast": "FOX NFL",
    "formationTag": "Shotgun",
    "actualPlay": "Ashton Jeanty up the middle for 12 yds",
    "actualResult": "1st & 10 at TEN 27",
    "nextPlay": "Q1 12:09: Frame 3 (1st & 10 at TEN 27)",
    "coverageGroundTruth": COVERAGE_GROUND_TRUTH,
  },
  "ten_lv_1st_and_10": {
    "name": "ten_lv_1st_and_10.jpg",
    "down": 1,
    "yardsToGo": 10,
    "yardline100": 27,
    "yardlineDisplay": "TEN 27",
    "possession": "LV",
    "scoreDiff": 0,
    "scoreDisplay": "TEN 0, LV 0",
    "clockDisplay": "Q1 12:09",
    "gameSecondsRemaining": 3429,
    "finalScore": "LV 16, TEN 10",
    "gameDate": "Sunday, December 27, 2026",
    "venue": "Allegiant Stadium, Las Vegas, NV",
    "broadcast": "FOX NFL",
    "formationTag": "Wildcat / off-ball",
    "actualPlay": "Ashton Jeanty right end for -2 yds",
    "actualResult": "2nd & 12 at TEN 29",
    "nextPlay": "Q1 11:29: Fernando Mendoza scrambled up the middle for 2 yds",
    "coverageGroundTruth": COVERAGE_GROUND_TRUTH,
  },
}


def _load_payload():
  with open(DATA_JSON_PATH, "r", encoding="utf-8") as f:
    payload = json.load(f)
  plays = payload.get("plays", [])
  broadcast_plays = [p for p in plays if p.get("source") == "broadcast"]
  by_id = {p["id"]: p for p in broadcast_plays}
  return payload, plays, broadcast_plays, by_id


def test_no_build_sha_and_exact_schema_v2():
  payload, plays, _, _ = _load_payload()
  assert "buildSha" not in payload
  assert payload["schemaVersion"] == 2
  assert [p["id"] for p in plays] == EXPECTED_PLAY_IDS


def test_all_three_broadcast_plays_present_without_duplication():
  _, plays, broadcast_plays, by_id = _load_payload()
  assert len(broadcast_plays) == 3
  assert set(by_id.keys()) == set(PINNED_GROUND_TRUTH.keys())
  for play in plays:
    for bad_key in DUPLICATED_TOP_LEVEL_KEYS:
      assert bad_key not in play, f"{play['id']} has duplicated top-level key {bad_key!r}"


def test_broadcast_plays_match_pinned_ground_truth():
  _, _, _, by_id = _load_payload()
  for play_id, expected in PINNED_GROUND_TRUTH.items():
    play = by_id[play_id]
    assert play["name"] == expected["name"]
    sit = play["situation"]
    for key, val in expected.items():
      if key == "name":
        continue
      assert sit[key] == val, f"{play_id} situation.{key}: expected {val!r}, got {sit.get(key)!r}"


def test_synthetic_plays_have_placeholder_context_and_no_outcome_fields():
  _, plays, _, _ = _load_payload()
  synthetic = [p for p in plays if p["source"] == "synthetic"]
  assert len(synthetic) == 8
  for play in synthetic:
    sit = play["situation"]
    assert sit.get("isPlaceholderContext") is True
    assert sit["down"] == 2
    assert sit["yardsToGo"] == 7
    assert sit["yardline100"] == 45
    assert sit["gameSecondsRemaining"] == 1800
    assert sit["scoreDiff"] == 0
    for forbidden in ("actualPlay", "actualResult", "nextPlay", "finalScore", "scoreDisplay", "clockDisplay"):
      assert forbidden not in sit, f"{play['id']} synthetic situation must not include {forbidden!r}"
    assert play["provenance"] == {
      "sourceUrls": None,
      "sourceAccessedDate": None,
      "displayCrop": None,
    }


def test_play_3_formation_tag_no_spoiler():
  _, _, _, by_id = _load_payload()
  assert "Jeanty" not in by_id["ten_lv_1st_and_10"]["situation"]["formationTag"]


def test_source_urls_and_accessed_date():
  _, _, _, by_id = _load_payload()
  for play_id in PINNED_GROUND_TRUTH:
    prov = by_id[play_id]["provenance"]
    urls = prov["sourceUrls"]
    assert ESPN_GAME_ID in urls["espn"], f"{play_id} missing ESPN game ID"
    assert PFR_GAME_ID in urls["pfr"], f"{play_id} missing PFR game ID"
    assert prov["sourceAccessedDate"] == SOURCE_ACCESSED_DATE
    assert isinstance(prov["displayCrop"], list) and len(prov["displayCrop"]) == 4


def test_no_forbidden_wrong_game_strings():
  for path in SCANNED_PATHS:
    with open(path, "r", encoding="utf-8") as f:
      content = f.read()
    for bad in FORBIDDEN_STRINGS:
      assert bad not in content, f"Forbidden string {bad!r} found in {path}"
