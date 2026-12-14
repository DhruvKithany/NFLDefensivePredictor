import cv2
from src.configLoader import loadConfig
from src.pipeline.detect import detectPlayersStage, nmsBoxes
from src.pipeline.ingest import ingestImage
from src.pipeline.track import trackVideoFrames
from src.predictorPipeline import DefensivePredictorPipeline


def testIngestValidAndInvalid():
  bad=ingestImage(filePath="samples/does_not_exist.png")
  assert bad["ok"] is False
  good=ingestImage(filePath="samples/play_01.png")
  assert good["ok"] is True
  assert good["confidence"] == 1.0


def testNmsDeduplication():
  boxes=[(10, 10, 50, 50), (12, 12, 52, 52), (100, 100, 140, 140)]
  scores=[0.9, 0.7, 0.85]
  keep=nmsBoxes(boxes, scores, iouThresh=0.45)
  assert keep == [0, 2]


def testTrackVideoStub():
  res=trackVideoFrames([])
  assert res["ok"] is False
  assert res["confidence"] == 0.0


def testPipelineEvidenceFields():
  cfg=loadConfig("config.yaml")
  pipe=DefensivePredictorPipeline(cfg)
  img=cv2.imread("samples/play_01.png")
  res=pipe.predictFromImage(img, {"down": 2, "yardsToGo": 7, "yardline100": 45})
  assert res["ok"] is True
  assert "evidence" in res
  assert "countsText" in res["evidence"]
  assert "stageConfidences" in res["evidence"]
  assert "rationale" in res and len(res["rationale"]) == 4
  assert "offCoords" in res and "defCoords" in res
