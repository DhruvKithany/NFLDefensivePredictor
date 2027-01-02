import json
import os
import re

from src.exportStaticVisualizer import REAL_BROADCAST_EXAMPLES


DATA_JSON_PATH = os.path.join("docs", "visualizer", "data.json")
SCANNED_PATHS = (
  DATA_JSON_PATH,
  os.path.join("docs", "visualizer", "app.js"),
  os.path.join("docs", "index.html"),
)
FORBIDDEN_NAMES = ("Ayomanor", "Pollard", "Crosby", "Chinn")
ESPN_GAME_ID = "401873152"
PFR_GAME_ID = "202612270rai"
SOURCE_ACCESSED_DATE = "2027-01-01"


def _examples_by_name():
  return {os.path.basename(item["path"]): item for item in REAL_BROADCAST_EXAMPLES}


def _load_broadcast_plays():
  with open(DATA_JSON_PATH, "r", encoding="utf-8") as f:
    payload = json.load(f)
  by_name = {
    p["name"]: p
    for p in payload.get("plays", [])
    if p.get("source") == "broadcast"
  }
  return payload, by_name


def test_build_sha_is_valid_git_hex():
  payload, _ = _load_broadcast_plays()
  build_sha = payload.get("buildSha", "")
  assert re.match(r"^[0-9a-f]{7,40}$", build_sha), f"Expected git hex buildSha, got {build_sha!r}"


def test_all_three_broadcast_plays_present():
  _, by_name = _load_broadcast_plays()
  expected = set(_examples_by_name().keys())
  assert expected.issubset(by_name.keys())


def test_broadcast_plays_match_exporter_ground_truth():
  _, by_name = _load_broadcast_plays()
  for name, item in _examples_by_name().items():
    play = by_name[name]
    sit = play["situation"]
    expected_sit = item["situation"]
    assert sit["down"] == expected_sit["down"]
    assert sit["yardsToGo"] == expected_sit["yardsToGo"]
    assert sit["yardline100"] == expected_sit["yardline100"]
    assert play["formationTag"] == expected_sit["formationTag"]
    assert play["actualPlay"] == expected_sit["actualPlay"]
    assert play["actualResult"] == expected_sit["actualResult"]
    assert play["nextPlay"] == expected_sit["nextPlay"]
    assert play["coverageGroundTruth"] == expected_sit["coverageGroundTruth"]


def test_play_3_formation_tag_no_spoiler():
  _, by_name = _load_broadcast_plays()
  play = by_name["ten_lv_1st_and_10.jpg"]
  assert "Jeanty" not in play.get("formationTag", "")
  assert "Jeanty" not in play["situation"].get("formationTag", "")


def test_source_urls_and_accessed_date():
  _, by_name = _load_broadcast_plays()
  for name in _examples_by_name():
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
