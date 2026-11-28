import argparse
import json
import os
import cv2
import numpy as np
import pandas as pd
from src.configLoader import loadConfig, setSeeds
from src.phase2Features import normalizePlayCoords
from src.phase3Vision import renderSyntheticFieldImage, runVisionPipeline


def runPhase3Demo(cfg):
  setSeeds(cfg["seed"])
  samplesDir=cfg["paths"]["samplesDir"]
  overlaysDir=cfg["paths"]["overlaysDir"]
  modelsDir=cfg["paths"]["modelsDir"]
  os.makedirs(samplesDir, exist_ok=True)
  os.makedirs(overlaysDir, exist_ok=True)
  os.makedirs(modelsDir, exist_ok=True)

  playsDf=pd.read_csv(os.path.join(cfg["paths"]["rawDir"], "plays.csv"), usecols=["gameId", "playId", "possessionTeam"])
  snapDf=pd.read_parquet(cfg["paths"]["snapParquet"], columns=["gameId", "playId", "club", "playDirection", "x", "y"])
  posMap=playsDf.set_index(["gameId", "playId"])["possessionTeam"].to_dict()

  renderedCount=0
  successCount=0
  playerCounts=[]
  lineCounts=[]

  for (gId, pId), grp in snapDf.groupby(["gameId", "playId"], sort=False):
    if renderedCount >= 5:
      break
    posTeam=posMap.get((gId, pId))
    if posTeam is None or len(grp[grp["club"] != "football"]) < 20:
      continue
    ballRows=grp[grp["club"] == "football"]
    ballX=float(ballRows["x"].iloc[0]) if len(ballRows) > 0 else float(grp["x"].median())
    ballY=float(ballRows["y"].iloc[0]) if len(ballRows) > 0 else 26.666
    pDir=str(grp["playDirection"].iloc[0])
    players=grp[grp["club"] != "football"]
    rx, ry=normalizePlayCoords(players["x"].values.astype(float), players["y"].values.astype(float), pDir, ballX, ballY)
    isOff=(players["club"].values == posTeam)
    offC=np.column_stack([rx[isOff], ry[isOff]])
    defC=np.column_stack([rx[~isOff], ry[~isOff]])

    synPath=os.path.join(samplesDir, f"synthetic_play_{renderedCount + 1}.png")
    ovPath=os.path.join(overlaysDir, f"overlay_play_{renderedCount + 1}.png")
    img=renderSyntheticFieldImage(offC, defC, outPath=synPath)
    res=runVisionPipeline(img, cfg["phase3"], allowSyntheticFallback=True, overlayOutPath=ovPath)
    if res["ok"]:
      successCount += 1
      playerCounts.append(res["nPlayers"])
      lineCounts.append(res["nLines"])
    renderedCount += 1

  # log one explicit failure case
  failImg=np.zeros((480, 640, 3), dtype=np.uint8)
  failRes=runVisionPipeline(
    failImg, cfg["phase3"], allowSyntheticFallback=False,
    overlayOutPath=os.path.join(overlaysDir, "failure_case_blank.png")
  )

  metrics={
    "syntheticTested": renderedCount,
    "syntheticSucceeded": successCount,
    "avgPlayersDetected": round(float(np.mean(playerCounts)), 2) if playerCounts else 0.0,
    "avgLinesDetected": round(float(np.mean(lineCounts)), 2) if lineCounts else 0.0,
    "failureCaseRejected": (not failRes["ok"]),
    "failureCaseError": failRes.get("error", ""),
    "realBroadcastTested": False,
  }
  with open(os.path.join(modelsDir, "phase3Metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
  print(json.dumps(metrics, indent=2))
  return metrics


def main():
  parser=argparse.ArgumentParser(description="Run Phase 3 vision pipeline on synthetic samples")
  parser.add_argument("--config", default="config.yaml")
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  runPhase3Demo(cfg)


if __name__ == "__main__":
  main()
