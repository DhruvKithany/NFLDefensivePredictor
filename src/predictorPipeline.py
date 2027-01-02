import argparse
import json
import os
import cv2
import joblib
from src.configLoader import loadConfig
from src.pipeline.defense import predictDefenseStage
from src.pipeline.detect import detectPlayersStage
from src.pipeline.explain import generateRationaleBullets
from src.pipeline.fieldMap import mapFieldStage
from src.pipeline.formation import extractFormationStage
from src.pipeline.ingest import ingestImage, maskBroadcastOverlays
from src.pipeline.recommend import recommendPlaysStage


class DefensivePredictorPipeline:
  def __init__(self, cfg):
    self.cfg=cfg
    modelsDir=cfg["paths"]["modelsDir"]
    self.p1=joblib.load(os.path.join(modelsDir, "phase1Bundle.joblib"))
    self.p2=joblib.load(os.path.join(modelsDir, "phase2Bundle.joblib"))

  def predictFromImage(self, imgBgr, situation, overlayOutPath=None, quietStyle=True, autoExtract=False, calibPts=None):
    if imgBgr is None or imgBgr.size == 0:
      return {"ok": False, "error": "Empty image."}

    if not autoExtract:
      bottomFrac=float(self.cfg["phase3"].get("broadcastBottomMaskFrac", 0.15))
      detectImg, _maskMeta=maskBroadcastOverlays(imgBgr, bottomFrac=bottomFrac)
    else:
      detectImg=imgBgr

    det=detectPlayersStage(detectImg, self.cfg["phase3"])
    if not det["ok"]:
      return {"ok": False, "error": det["error"]}

    fmap=mapFieldStage(imgBgr, det, self.cfg["phase3"], quietStyle=quietStyle, calibPts=calibPts)
    if not fmap["ok"]:
      return {"ok": False, "error": fmap["error"], "overlay": fmap.get("overlay")}

    if overlayOutPath:
      os.makedirs(os.path.dirname(overlayOutPath), exist_ok=True)
      cv2.imwrite(overlayOutPath, fmap["overlay"])

    form=extractFormationStage(
      imgBgr, fmap["offCoords"], fmap["defCoords"],
      self.p2["featCols"], autoExtract=autoExtract
    )
    if autoExtract and form["autoSituation"] is not None:
      situation=dict(situation)
      for k in [
        "down", "yardsToGo", "yardline100", "scoreDiff",
        "gameSecondsRemaining", "posWinProb", "offenseFormation", "receiverAlignment"
      ]:
        situation[k]=form["autoSituation"][k]

    defRes=predictDefenseStage(form["posDf"], self.p2)
    topK=int(self.cfg.get("phase4", {}).get("topKPlays", 5))
    recRes=recommendPlaysStage(situation, defRes["defensiveLook"], self.p1, topKPlays=topK)
    rationale=generateRationaleBullets(form["posFeats"], defRes["defensiveLook"], recRes["runPass"], situation)

    evidence={
      "countsText": f"{fmap['nOffense']} offense, {fmap['nDefense']} defense",
      "nOffense": fmap["nOffense"],
      "nDefense": fmap["nDefense"],
      "exact11v11": fmap["exact11v11"],
      "countWarning": fmap["countWarning"],
      "usedRecovery": det.get("usedRecovery", False),
      "modelIdentity": det.get("modelIdentity"),
      "stageUsed": det.get("stageUsed"),
      "qualityGate": det.get("qualityGate"),
      "meanConf": det.get("meanConf"),
      "minConf": det.get("minConf"),
      "rejectReason": det.get("rejectReason", ""),
      "degraded": bool(det.get("degraded", False)),
      "teamMarginMean": fmap.get("teamMarginMean"),
      "teamLowMarginCount": fmap.get("teamLowMarginCount"),
      "teamUnknownCount": fmap.get("teamUnknownCount"),
      "mappingMethod": fmap["mappingMethod"],
      "mappingErrEstYards": fmap["mappingErrEstYards"],
      "mappingErrP90Yards": fmap.get("mappingErrP90Yards"),
      "mappingErrLabel": fmap.get("mappingErrLabel"),
      "stageConfidences": {
        "detect": det["confidence"],
        "fieldMap": fmap["confidence"],
        "formation": form["confidence"],
        "defense": defRes["confidence"],
        "recommend": recRes["confidence"],
      },
      "defenseConfidences": defRes["confidences"],
    }

    out={
      "ok": True,
      "nPlayers": fmap["nPlayers"],
      "nLines": fmap["nLines"],
      "nOffense": fmap["nOffense"],
      "nDefense": fmap["nDefense"],
      "exact11v11": fmap["exact11v11"],
      "countWarning": fmap["countWarning"],
      "overlay": fmap["overlay"],
      "runPass": recRes["runPass"],
      "defensiveLook": defRes["defensiveLook"],
      "rankedPlays": recRes["rankedPlays"],
      "rationale": rationale,
      "offCoords": fmap["offCoords"].round(2).tolist(),
      "defCoords": fmap["defCoords"].round(2).tolist(),
      "boxCoords": {
        "imgW": fmap.get("imgW"),
        "imgH": fmap.get("imgH"),
        "boxes": fmap.get("boxes", []),
        "isOff": fmap.get("isOff", []),
      },
      "evidence": evidence,
    }
    if autoExtract and form["autoSituation"] is not None:
      out["autoSituation"]=form["autoSituation"]
    return out


def main():
  parser=argparse.ArgumentParser(description="Run end-to-end prediction on a pre-snap image")
  parser.add_argument("--config", default="config.yaml")
  parser.add_argument("--image", default="samples/play_01.png")
  parser.add_argument("--down", type=int, default=2)
  parser.add_argument("--distance", type=int, default=7)
  parser.add_argument("--yardline", type=int, default=45)
  args=parser.parse_args()

  cfg=loadConfig(args.config)
  ing=ingestImage(filePath=args.image)
  if not ing["ok"]:
    raise FileNotFoundError(ing["error"])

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
  res=pipe.predictFromImage(ing["imgBgr"], situation)
  out={k: v for k, v in res.items() if k != "overlay"}
  print(json.dumps(out, indent=2))


if __name__ == "__main__":
  main()
