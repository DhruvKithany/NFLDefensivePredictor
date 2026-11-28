import numpy as np
from src.phase3Vision import (
  computeFieldHomography,
  projectPointsToField,
  renderSyntheticFieldImage,
  runVisionPipeline,
)


def testHomographyRoundTrip():
  imgPts=[[100, 100], [500, 100], [500, 400], [100, 400]]
  fieldPts=[[50.0, 53.333], [70.0, 53.333], [70.0, 0.0], [50.0, 0.0]]
  H=computeFieldHomography(imgPts, fieldPts)
  mapped=projectPointsToField([[300, 250]], H)
  assert np.allclose(mapped[0], [60.0, 26.6665], atol=0.1)


def testVisionPipelineOnSyntheticRender(tmp_path):
  offC=np.array([
    [-1.0, -2.0], [-1.0, -1.0], [-1.0, 0.0], [-1.0, 1.0], [-1.0, 2.0],
    [-5.0, 0.0], [-2.0, -12.0], [-1.5, 14.0], [-1.5, 8.0], [-3.0, -4.0], [-6.0, 1.5]
  ])
  defC=np.array([
    [1.0, -3.0], [1.0, -1.0], [1.0, 1.0], [1.0, 3.0],
    [4.0, -2.0], [4.0, 2.0], [3.5, -12.0], [3.5, 14.0],
    [6.0, 7.0], [12.0, -5.0], [13.0, 5.0]
  ])
  img=renderSyntheticFieldImage(offC, defC, outPath=str(tmp_path / "syn.png"))
  cfgP3={"detectorModel": "yolov8n.pt", "confThreshold": 0.25, "minPlayers": 10, "minLines": 4}
  res=runVisionPipeline(img, cfgP3, allowSyntheticFallback=True, overlayOutPath=str(tmp_path / "ov.png"))
  assert res["ok"] is True
  assert res["nPlayers"] >= 10
  assert res["nLines"] >= 4


def testVisionPipelineRejectsBlankImage():
  blank=np.zeros((480, 640, 3), dtype=np.uint8)
  cfgP3={"detectorModel": "yolov8n.pt", "confThreshold": 0.25, "minPlayers": 10, "minLines": 4}
  res=runVisionPipeline(blank, cfgP3, allowSyntheticFallback=False)
  assert res["ok"] is False
  assert "Too few yard lines" in res["error"]
