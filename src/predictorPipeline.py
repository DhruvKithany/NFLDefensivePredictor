import argparse
import json
import os
import cv2
import joblib
import numpy as np
import pandas as pd
from src.configLoader import loadConfig
from src.phase2Features import extractPositionFeatures
from src.phase3Vision import runVisionPipeline


class DefensivePredictorPipeline:
  def __init__(self, cfg):
    self.cfg=cfg
    modelsDir=cfg["paths"]["modelsDir"]
    self.p1=joblib.load(os.path.join(modelsDir, "phase1Bundle.joblib"))
    self.p2=joblib.load(os.path.join(modelsDir, "phase2Bundle.joblib"))

  def buildSituationRow(self, situation):
    row={}
    for col in [
      "down", "yardsToGo", "yardline100", "scoreDiff",
      "gameSecondsRemaining", "posWinProb",
      "hasMotionAtSnap", "hasShiftSinceLineset", "hasMotionSinceLineset"
    ]:
      row[col]=float(situation.get(col, 0.0))

    defTeam=situation.get("defensiveTeam", "UNK")
    for tCol, tObj in self.p1["tendencyMaps"].items():
      row[tCol]=float(tObj["map"].get(defTeam, tObj["prior"]))

    for cCol in ["offenseFormation", "receiverAlignment"]:
      val=str(situation.get(cCol, "UNKNOWN"))
      cMap=self.p1["catEncoders"][cCol]
      row[cCol + "_enc"]=int(cMap.get(val, -1))
    return row

  def predictFromImage(self, imgBgr, situation, overlayOutPath=None, quietStyle=False):
    visRes=runVisionPipeline(
      imgBgr, self.cfg["phase3"], allowSyntheticFallback=True,
      overlayOutPath=overlayOutPath, quietStyle=quietStyle
    )
    if not visRes["ok"]:
      return visRes

    posFeats=extractPositionFeatures(visRes["offCoords"], visRes["defCoords"])
    posDf=pd.DataFrame([posFeats])[self.p2["featCols"]]

    defProbs={}
    for name, obj in self.p2["models"].items():
      probs=obj["model"].predict_proba(posDf)[0]
      defProbs[name]={cls: round(float(p), 4) for cls, p in zip(obj["classes"], probs)}

    sitRow=self.buildSituationRow(situation)
    sitDf=pd.DataFrame([sitRow])[self.p1["featCols"]]
    rpProbs=self.p1["modelA"].predict_proba(sitDf)[0]
    runPass={"Run": round(float(rpProbs[0]), 4), "Pass": round(float(rpProbs[1]), 4)}

    # Rank offensive play types by marginalizing Model C over predicted defensive looks
    mzProbs=defProbs["manZone"]
    covProbs=defProbs["coverage"]
    blitzProb=defProbs["blitz"].get("Blitz", 0.25)

    mzEnc=self.p1["catEncoders"]["manZoneGroup"]
    covEnc=self.p1["catEncoders"]["coverageGroup"]
    playEnc=self.p1["catEncoders"]["offPlayType"]

    # Top-3 coverage hypotheses x Man/Zone x Blitz={0,1}
    topCovs=sorted(covProbs.items(), key=lambda x: x[1], reverse=True)[:3]
    covSum=sum(p for _, p in topCovs) or 1.0
    topCovs=[(c, p / covSum) for c, p in topCovs]

    rankedPlays=[]
    for playType in self.p1["offPlayTypes"]:
      epas=[]
      weights=[]
      for mzLabel, mzP in mzProbs.items():
        if mzP < 0.01:
          continue
        for covLabel, covP in topCovs:
          for bFlag, bP in [(0, 1.0 - blitzProb), (1, blitzProb)]:
            w=mzP * covP * bP
            cRow=dict(sitRow)
            cRow["manZoneGroup_enc"]=int(mzEnc.get(mzLabel, -1))
            cRow["coverageGroup_enc"]=int(covEnc.get(covLabel, -1))
            cRow["offPlayType_enc"]=int(playEnc.get(playType, -1))
            cRow["isBlitz"]=bFlag
            cDf=pd.DataFrame([cRow])[self.p1["cFeatCols"]]
            epaPred=float(self.p1["modelC_epa"].predict(cDf)[0])
            epas.append(epaPred)
            weights.append(w)

      wArr=np.array(weights, dtype=float)
      wArr=wArr / (np.sum(wArr) or 1.0)
      eArr=np.array(epas, dtype=float)
      meanEpa=float(np.sum(wArr * eArr))
      stdEpa=float(np.sqrt(np.sum(wArr * (eArr - meanEpa) ** 2)))
      rankedPlays.append({
        "playType": playType,
        "expectedEpa": round(meanEpa, 4),
        "uncertaintyStd": round(stdEpa, 4),
      })

    rankedPlays.sort(key=lambda x: x["expectedEpa"], reverse=True)
    return {
      "ok": True,
      "nPlayers": visRes["nPlayers"],
      "nLines": visRes["nLines"],
      "usedFallback": visRes["usedFallback"],
      "overlay": visRes["overlay"],
      "runPass": runPass,
      "defensiveLook": defProbs,
      "rankedPlays": rankedPlays,
    }


def main():
  parser=argparse.ArgumentParser(description="Run end-to-end prediction on a pre-snap image")
  parser.add_argument("--config", default="config.yaml")
  parser.add_argument("--image", default="samples/synthetic_play_1.png")
  parser.add_argument("--down", type=int, default=2)
  parser.add_argument("--distance", type=int, default=7)
  parser.add_argument("--yardline", type=int, default=45)
  args=parser.parse_args()

  cfg=loadConfig(args.config)
  img=cv2.imread(args.image)
  if img is None:
    raise FileNotFoundError(f"Could not read image: {args.image}")

  situation={
    "down": args.down,
    "yardsToGo": args.distance,
    "yardline100": args.yardline,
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
  pipe=DefensivePredictorPipeline(cfg)
  res=pipe.predictFromImage(img, situation)
  out={k: v for k, v in res.items() if k != "overlay"}
  print(json.dumps(out, indent=2))


if __name__ == "__main__":
  main()
