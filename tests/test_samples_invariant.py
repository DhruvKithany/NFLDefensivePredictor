import glob
import json
import os


def testAllGeneratedSamplesAre11v11():
  imgFiles=sorted(glob.glob(os.path.join("samples", "play_*.png")))
  assert len(imgFiles) >= 1, "No generated sample images found in samples/"
  for imgPath in imgFiles:
    jsonPath=os.path.splitext(imgPath)[0] + ".json"
    assert os.path.exists(jsonPath), f"Missing ground truth JSON for {imgPath}"
    with open(jsonPath, "r", encoding="utf-8") as f:
      data=json.load(f)
    assert len(data["offense"]) == 11, f"{jsonPath} has {len(data['offense'])} offense (expected 11)"
    assert len(data["defense"]) == 11, f"{jsonPath} has {len(data['defense'])} defense (expected 11)"
