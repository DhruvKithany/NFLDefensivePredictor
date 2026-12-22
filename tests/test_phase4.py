import cv2
import numpy as np
from src.autoSituation import autoExtractSituation, inferFormationFromOffCoords, parseScorebugText
from src.configLoader import loadConfig
from src.predictorPipeline import DefensivePredictorPipeline


def testAutoSituationFormationAndScorebug():
  offC=np.array([
    [-1.0, -2.0], [-1.0, -1.0], [-1.0, 0.0], [-1.0, 1.0], [-1.0, 2.0],
    [-5.0, 0.0], [-5.5, 1.5], [-1.0, -12.0], [-1.0, -6.0], [-1.0, 6.0], [-1.0, 12.0]
  ])
  form, align=inferFormationFromOffCoords(offC)
  assert form in {"SHOTGUN", "PISTOL", "SINGLEBACK", "EMPTY", "I_FORM"}
  assert align == "2x2"
  parsed=parseScorebugText(["KC 21", "BUF 17", "3RD & 4", "Q4 02:15"])
  assert parsed["down"] == 3
  assert parsed["yardsToGo"] == 4
  assert parsed["gameSecondsRemaining"] == 135
  parsedSnf=parseScorebugText(["LV", "10", "12:40", "3RD", "08", "10", "CLE", "2ND & 11"])
  assert parsedSnf["down"] == 2
  assert parsedSnf["yardsToGo"] == 11
  assert parsedSnf["gameSecondsRemaining"] == 1660


def testEndToEndSyntheticPrediction():
  cfg=loadConfig("config.yaml")
  pipe=DefensivePredictorPipeline(cfg)
  img=cv2.imread("samples/play_01.png")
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
