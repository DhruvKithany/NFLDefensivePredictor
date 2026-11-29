import cv2
from src.configLoader import loadConfig
from src.predictorPipeline import DefensivePredictorPipeline


def testEndToEndSyntheticPrediction():
  cfg=loadConfig("config.yaml")
  pipe=DefensivePredictorPipeline(cfg)
  img=cv2.imread("samples/synthetic_play_1.png")
  assert img is not None
  situation={
    "down": 2,
    "yardsToGo": 7,
    "yardline100": 45,
    "scoreDiff": 0,
    "gameSecondsRemaining": 1800,
    "posWinProb": 0.5,
    "offenseFormation": "SHOTGUN",
    "receiverAlignment": "2x2",
    "defensiveTeam": "UNK",
    "hasMotionAtSnap": 0,
    "hasShiftSinceLineset": 0,
    "hasMotionSinceLineset": 0,
  }
  res=pipe.predictFromImage(img, situation)
  assert res["ok"] is True
  assert "Pass" in res["runPass"]
  assert len(res["rankedPlays"]) == 5
  assert res["rankedPlays"][0]["expectedEpa"] >= res["rankedPlays"][-1]["expectedEpa"]
