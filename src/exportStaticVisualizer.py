import glob
import json
import os
import cv2
from src.configLoader import loadConfig
from src.pipeline.ingest import ingestImage
from src.predictorPipeline import DefensivePredictorPipeline


def exportVisualizerData(cfg, outDir="docs/visualizer"):
  overlaysDir=os.path.join(outDir, "overlays")
  os.makedirs(overlaysDir, exist_ok=True)

  samplesDir=cfg["paths"]["samplesDir"]
  samplePaths=sorted(glob.glob(os.path.join(samplesDir, "play_*.png")))
  if not samplePaths:
    raise FileNotFoundError(f"No sample PNGs found in {samplesDir}")

  pipe=DefensivePredictorPipeline(cfg)
  baseSituation={
    "down": 2,
    "yardsToGo": 7,
    "yardline100": 45,
    "scoreDiff": 0,
    "gameSecondsRemaining": 1800,
    "posWinProb": 0.50,
    "offenseFormation": "SHOTGUN",
    "receiverAlignment": "2x2",
    "defensiveTeam": "UNK",
    "hasMotionAtSnap": 0,
    "hasShiftSinceLineset": 0,
    "hasMotionSinceLineset": 0,
  }

  records=[]
  for path in samplePaths:
    name=os.path.basename(path)
    ing=ingestImage(filePath=path)
    if not ing["ok"]:
      continue
    res=pipe.predictFromImage(ing["imgBgr"], baseSituation, quietStyle=True, autoExtract=True)
    if not res["ok"]:
      continue

    overlayName=os.path.splitext(name)[0] + "_overlay.png"
    overlayPath=os.path.join(overlaysDir, overlayName)
    cv2.imwrite(overlayPath, res["overlay"])

    metaPath=os.path.splitext(path)[0] + ".json"
    gameId=None
    playId=None
    if os.path.exists(metaPath):
      with open(metaPath, "r", encoding="utf-8") as mf:
        meta=json.load(mf)
      gameId=meta.get("gameId")
      playId=meta.get("playId")

    autoSit=res.get("autoSituation", baseSituation)
    records.append({
      "name": name,
      "gameId": gameId,
      "playId": playId,
      "overlayPath": f"visualizer/overlays/{overlayName}",
      "situation": {
        "down": autoSit.get("down", 2),
        "yardsToGo": autoSit.get("yardsToGo", 7),
        "yardline100": autoSit.get("yardline100", 45),
        "yardlineExtracted": autoSit.get("yardlineExtracted", False),
        "scoreDiff": autoSit.get("scoreDiff", 0),
        "gameSecondsRemaining": autoSit.get("gameSecondsRemaining", 1800),
        "posWinProb": autoSit.get("posWinProb", 0.5),
        "offenseFormation": autoSit.get("offenseFormation", "SHOTGUN"),
        "receiverAlignment": autoSit.get("receiverAlignment", "2x2"),
      },
      "nPlayers": res["nPlayers"],
      "nLines": res["nLines"],
      "nOffense": res["nOffense"],
      "nDefense": res["nDefense"],
      "exact11v11": res["exact11v11"],
      "countWarning": res["countWarning"],
      "runPass": res["runPass"],
      "defensiveLook": res["defensiveLook"],
      "rankedPlays": res["rankedPlays"],
      "rationale": res["rationale"],
      "offCoords": res["offCoords"],
      "defCoords": res["defCoords"],
      "evidence": res["evidence"],
    })

  visionMetricsPath=os.path.join(cfg["paths"]["modelsDir"], "visionEvalMetrics.json")
  visionSummary={}
  if os.path.exists(visionMetricsPath):
    with open(visionMetricsPath, "r", encoding="utf-8") as f:
      visionSummary=json.load(f)

  payload={
    "mode": "recorded-visualizer",
    "sampleCount": len(records),
    "visionSummary": visionSummary,
    "plays": records,
  }
  outJson=os.path.join(outDir, "data.json")
  with open(outJson, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
  print(f"Exported {len(records)} recorded plays to {outJson}")


def main():
  cfg=loadConfig("config.yaml")
  exportVisualizerData(cfg)


if __name__ == "__main__":
  main()
