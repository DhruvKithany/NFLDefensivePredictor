import json
import os


DATA_JSON_PATH = os.path.join("docs", "visualizer", "data.json")
FORBIDDEN_NAMES = ("Ayomanor", "Chinn", "Crosby")
ESPN_GAME_ID = "401873152"
PFR_GAME_ID = "202612270rai"
SOURCE_ACCESSED_DATE = "2027-01-01"


def _load_broadcast_plays():
  with open(DATA_JSON_PATH, "r", encoding="utf-8") as f:
    payload = json.load(f)
  by_name = {
    p["name"]: p
    for p in payload.get("plays", [])
    if p.get("source") == "broadcast"
  }
  return payload, by_name


def test_build_sha_is_updated():
  payload, _ = _load_broadcast_plays()
  build_sha = payload.get("buildSha", "")
  assert build_sha == "712aca0", f"Expected buildSha '712aca0', got {build_sha!r}"


def test_all_three_broadcast_plays_present():
  _, by_name = _load_broadcast_plays()
  expected = {
    "ten_lv_3rd_and_6.jpg",
    "ten_lv_3rd_and_1.jpg",
    "ten_lv_1st_and_10.jpg",
  }
  assert expected.issubset(by_name.keys())


def test_ten_lv_3rd_and_6_ground_truth():
  _, by_name = _load_broadcast_plays()
  play = by_name["ten_lv_3rd_and_6.jpg"]
  sit = play["situation"]
  assert sit["down"] == 3
  assert sit["yardsToGo"] == 6
  assert sit["yardline100"] == 46
  assert play["actualPlay"] == "Cam Ward sacked by Adam Butler for -7 yds"
  assert play["actualResult"] == "4th & 13 at TEN 47"
  assert "punt" in play["nextPlay"].lower()
  assert "Not charted" in play["coverageGroundTruth"]
  assert play["coverageGroundTruth"] == "Not charted in public play-by-play"


def test_ten_lv_3rd_and_1_ground_truth():
  _, by_name = _load_broadcast_plays()
  play = by_name["ten_lv_3rd_and_1.jpg"]
  sit = play["situation"]
  assert sit["down"] == 3
  assert sit["yardsToGo"] == 1
  assert sit["yardline100"] == 39
  assert "Jeanty" in play["actualPlay"]
  assert "12" in play["actualPlay"]
  assert "TEN 27" in play["actualResult"]
  assert "not charted" in play["coverageGroundTruth"].lower()


def test_ten_lv_1st_and_10_ground_truth():
  _, by_name = _load_broadcast_plays()
  play = by_name["ten_lv_1st_and_10.jpg"]
  sit = play["situation"]
  assert sit["down"] == 1
  assert sit["yardsToGo"] == 10
  assert sit["yardline100"] == 27
  assert "Jeanty" in play["actualPlay"]
  assert "-2" in play["actualPlay"]
  assert "2nd & 12" in play["actualResult"]
  assert "TEN 29" in play["actualResult"]
  assert "not charted" in play["coverageGroundTruth"].lower()


def test_source_urls_and_accessed_date():
  _, by_name = _load_broadcast_plays()
  for name in (
    "ten_lv_3rd_and_6.jpg",
    "ten_lv_3rd_and_1.jpg",
    "ten_lv_1st_and_10.jpg",
  ):
    play = by_name[name]
    urls = play.get("sourceUrls", {})
    assert ESPN_GAME_ID in urls.get("espn", ""), f"{name} missing ESPN game ID"
    assert PFR_GAME_ID in urls.get("pfr", ""), f"{name} missing PFR game ID"
    assert play.get("sourceAccessedDate") == SOURCE_ACCESSED_DATE
    assert play["situation"].get("sourceUrls") == urls
    assert play["situation"].get("sourceAccessedDate") == SOURCE_ACCESSED_DATE


def test_no_conflicting_invented_names():
  _, by_name = _load_broadcast_plays()
  for name, play in by_name.items():
    blob = json.dumps(play)
    for bad in FORBIDDEN_NAMES:
      assert bad not in blob, f"Forbidden conflicting name {bad!r} found in {name}"
