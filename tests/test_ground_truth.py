import json
import os
import re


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
FORBIDDEN_NAMES = ("Ayomanor", "Pollard", "Crosby", "Chinn", "Ridley")
ESPN_GAME_ID = "401873152"
PFR_GAME_ID = "202612270rai"
SOURCE_ACCESSED_DATE = "2027-01-01"
PARITY_KEYS = (
  "actualPlay",
  "actualResult",
  "nextPlay",
  "coverageGroundTruth",
  "formationTag",
)

PINNED_GROUND_TRUTH = {
  "ten_lv_3rd_and_6.jpg": {
    "down": 3,
    "yardsToGo": 6,
    "yardline100": 46,
    "formationTag": "No-huddle, shotgun",
    "actualPlay": "Cam Ward sacked by Adam Butler for -7 yds",
    "actualResult": "4th & 13 at TEN 47",
    "nextPlayContains": ("Morstead", "35", "punt", "fair catch at LV 18"),
    "coverageContains": "not charted",
  },
  "ten_lv_3rd_and_1.jpg": {
    "down": 3,
    "yardsToGo": 1,
    "yardline100": 39,
    "formationTag": "Shotgun",
    "actualPlay": "Ashton Jeanty up the middle for 12 yds",
    "actualResult": "1st & 10 at TEN 27",
    "nextPlayContains": ("12:09", "Frame 3"),
    "coverageContains": "not charted",
  },
  "ten_lv_1st_and_10.jpg": {
    "down": 1,
    "yardsToGo": 10,
    "yardline100": 27,
    "formationTag": "Wildcat / off-ball",
    "actualPlay": "Ashton Jeanty right end for -2 yds",
    "actualResult": "2nd & 12 at TEN 29",
    "nextPlayContains": ("Mendoza",),
    "coverageContains": "not charted",
  },
}


def _load_broadcast_plays():
  with open(DATA_JSON_PATH, "r", encoding="utf-8") as f:
    payload = json.load(f)
  broadcast_plays = [
    p for p in payload.get("plays", [])
    if p.get("source") == "broadcast"
  ]
  by_name = {p["name"]: p for p in broadcast_plays}
  return payload, broadcast_plays, by_name


def test_build_sha_is_valid_git_hex():
  payload, _, _ = _load_broadcast_plays()
  build_sha = payload.get("buildSha", "")
  assert re.match(r"^[0-9a-f]{7,40}$", build_sha), f"Expected git hex buildSha, got {build_sha!r}"


def test_all_three_broadcast_plays_present():
  _, broadcast_plays, by_name = _load_broadcast_plays()
  assert len(broadcast_plays) == 3, f"Expected 3 broadcast plays, got {len(broadcast_plays)}"
  assert set(by_name.keys()) == set(PINNED_GROUND_TRUTH.keys())


def test_broadcast_plays_match_pinned_ground_truth():
  _, _, by_name = _load_broadcast_plays()
  for name, expected in PINNED_GROUND_TRUTH.items():
    play = by_name[name]
    sit = play["situation"]
    assert sit["down"] == expected["down"], name
    assert sit["yardsToGo"] == expected["yardsToGo"], name
    assert sit["yardline100"] == expected["yardline100"], name
    assert play["formationTag"] == expected["formationTag"], name
    assert sit["formationTag"] == expected["formationTag"], name
    assert play["actualPlay"] == expected["actualPlay"], name
    assert sit["actualPlay"] == expected["actualPlay"], name
    assert play["actualResult"] == expected["actualResult"], name
    assert sit["actualResult"] == expected["actualResult"], name
    for token in expected["nextPlayContains"]:
      assert token.lower() in play["nextPlay"].lower(), f"{name} nextPlay missing {token!r}"
      assert token.lower() in sit["nextPlay"].lower(), f"{name} situation.nextPlay missing {token!r}"
    assert expected["coverageContains"] in play["coverageGroundTruth"].lower(), name
    assert expected["coverageContains"] in sit["coverageGroundTruth"].lower(), name


def test_top_level_and_situation_parity():
  _, broadcast_plays, _ = _load_broadcast_plays()
  for play in broadcast_plays:
    name = play["name"]
    sit = play.get("situation", {})
    for key in PARITY_KEYS:
      if key in play and key in sit:
        assert play[key] == sit[key], (
          f"{name} mismatch for {key}: top-level {play[key]!r} != situation {sit[key]!r}"
        )


def test_play_3_formation_tag_no_spoiler():
  _, _, by_name = _load_broadcast_plays()
  play = by_name["ten_lv_1st_and_10.jpg"]
  assert "Jeanty" not in play.get("formationTag", "")
  assert "Jeanty" not in play["situation"].get("formationTag", "")


def test_source_urls_and_accessed_date():
  _, _, by_name = _load_broadcast_plays()
  for name in PINNED_GROUND_TRUTH:
    play = by_name[name]
    urls = play.get("sourceUrls", {})
    assert ESPN_GAME_ID in urls.get("espn", ""), f"{name} missing ESPN game ID"
    assert PFR_GAME_ID in urls.get("pfr", ""), f"{name} missing PFR game ID"
    assert play.get("sourceAccessedDate") == SOURCE_ACCESSED_DATE
    assert play["situation"].get("sourceUrls") == urls
    assert play["situation"].get("sourceAccessedDate") == SOURCE_ACCESSED_DATE


def test_no_conflicting_invented_names():
  for path in SCANNED_PATHS:
    with open(path, "r", encoding="utf-8") as f:
      content = f.read()
    for bad in FORBIDDEN_NAMES:
      assert bad not in content, f"Forbidden conflicting name {bad!r} found in {path}"
