import argparse
import glob
import json
import os
import cv2
import numpy as np
import pandas as pd
from src.configLoader import loadConfig, setSeeds
from src.phase2Features import normalizePlayCoords
from src.utils import splitByGame


def getStrict11v11Plays(rawDir, snapParquetPath):
  playsDf=pd.read_csv(os.path.join(rawDir, "plays.csv"), usecols=["gameId", "playId", "possessionTeam", "down", "yardsToGo", "offenseFormation"])
  snapDf=pd.read_parquet(snapParquetPath, columns=["gameId", "playId", "nflId", "position", "club", "playDirection", "x", "y"])
  posMap=playsDf.set_index(["gameId", "playId"])["possessionTeam"].to_dict()
  playMeta=playsDf.set_index(["gameId", "playId"]).to_dict("index")

  validPlays=[]
  for (gId, pId), grp in snapDf.groupby(["gameId", "playId"], sort=False):
    posTeam=posMap.get((gId, pId))
    if posTeam is None:
      continue
    meta=playMeta.get((gId, pId), {})
    if pd.isna(meta.get("offenseFormation")):
      continue
    players=grp[grp["club"] != "football"]
    if len(players) != 22:
      continue
    isOff=(players["club"].values == posTeam)
    if int(np.sum(isOff)) != 11 or int(np.sum(~isOff)) != 11:
      continue

    ballRows=grp[grp["club"] == "football"]
    ballX=float(ballRows["x"].iloc[0]) if len(ballRows) > 0 else float(players["x"].median())
    ballY=float(ballRows["y"].iloc[0]) if len(ballRows) > 0 else 26.666
    pDir=str(players["playDirection"].iloc[0])
    rx, ry=normalizePlayCoords(players["x"].values.astype(float), players["y"].values.astype(float), pDir, ballX, ballY)

    offList=[]
    defList=[]
    for i, (_, row) in enumerate(players.iterrows()):
      rec={
        "nflId": int(row["nflId"]) if pd.notna(row["nflId"]) else -1,
        "position": str(row["position"]) if pd.notna(row["position"]) else "UNK",
        "x": round(float(row["x"]), 3),
        "y": round(float(row["y"]), 3),
        "relX": round(float(rx[i]), 3),
        "relY": round(float(ry[i]), 3),
      }
      if isOff[i]:
        offList.append(rec)
      else:
        defList.append(rec)

    validPlays.append({
      "gameId": int(gId),
      "playId": int(pId),
      "offense": offList,
      "defense": defList,
    })
  return validPlays


def renderCleanSample(playRec, outImgPath, width=1280, height=720):
  img=np.zeros((height, width, 3), dtype=np.uint8)
  img[:, :]=(38, 122, 48)

  def toPx(rx, ry):
    px=int((rx + 18.0) / 46.0 * (width - 120) + 60)
    py=int((ry + 28.0) / 56.0 * (height - 100) + 50)
    return px, py

  cv2.line(img, toPx(-18.0, -26.6), toPx(28.0, -26.6), (255, 255, 255), 3)
  cv2.line(img, toPx(-18.0, 26.6), toPx(28.0, 26.6), (255, 255, 255), 3)
  for yx in range(-15, 26, 5):
    cv2.line(img, toPx(yx, -26.6), toPx(yx, 26.6), (255, 255, 255), 2)
  for yx in range(-15, 26, 1):
    for hy in [-3.1, 3.1]:
      cv2.line(img, toPx(yx, hy - 0.3), toPx(yx, hy + 0.3), (255, 255, 255), 1)

  for p in playRec["offense"]:
    px, py=toPx(p["relX"], p["relY"])
    cv2.rectangle(img, (px - 6, py - 11), (px + 6, py + 11), (185, 125, 70), -1)
    cv2.circle(img, (px, py - 13), 4, (200, 220, 255), -1)

  for p in playRec["defense"]:
    px, py=toPx(p["relX"], p["relY"])
    cv2.rectangle(img, (px - 6, py - 11), (px + 6, py + 11), (85, 90, 190), -1)
    cv2.circle(img, (px, py - 13), 4, (200, 220, 255), -1)

  os.makedirs(os.path.dirname(outImgPath), exist_ok=True)
  cv2.imwrite(outImgPath, img)


def regenerateSamples(cfg, nSamples=8):
  setSeeds(cfg["seed"])
  samplesDir=cfg["paths"]["samplesDir"]
  os.makedirs(samplesDir, exist_ok=True)

  # Remove old samples
  for old in glob.glob(os.path.join(samplesDir, "*.*")):
    if os.path.isfile(old):
      os.remove(old)

  plays=getStrict11v11Plays(cfg["paths"]["rawDir"], cfg["paths"]["snapParquet"])
  playsDf=pd.DataFrame([{"gameId": p["gameId"], "idx": i} for i, p in enumerate(plays)])
  _, _, testDf=splitByGame(playsDf, gameCol="gameId", trainFrac=cfg["data"]["trainFrac"], valFrac=cfg["data"]["valFrac"], seed=cfg["seed"])
  testIndices=testDf["idx"].tolist()

  chosen=testIndices[:nSamples]
  for i, pIdx in enumerate(chosen, start=1):
    rec=plays[pIdx]
    imgPath=os.path.join(samplesDir, f"play_{i:02d}.png")
    jsonPath=os.path.join(samplesDir, f"play_{i:02d}.json")
    renderCleanSample(rec, imgPath)
    with open(jsonPath, "w", encoding="utf-8") as f:
      json.dump(rec, f, indent=2)
  print(f"Regenerated {len(chosen)} strict 11v11 samples in {samplesDir} (from {len(plays)} valid 11v11 plays).")


def main():
  parser=argparse.ArgumentParser(description="Regenerate strict 11v11 samples with JSON labels")
  parser.add_argument("--config", default="config.yaml")
  parser.add_argument("--n", type=int, default=8)
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  regenerateSamples(cfg, nSamples=args.n)


if __name__ == "__main__":
  main()
