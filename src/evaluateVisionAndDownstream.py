import argparse
import json
import os
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from src.configLoader import loadConfig, setSeeds
from src.phase1Features import buildPhase1Table
from src.phase2Features import deriveFrontLabel, deriveShellLabel, extractPositionFeatures
from src.pipeline.detect import detectPlayersStage
from src.pipeline.fieldMap import mapFieldStage
from src.sampleGenerator import getStrict11v11Plays


def computeNearestNeighborFieldError(predOff, predDef, trueOff, trueDef):
  errs=[]
  for pArr, tArr in [(predOff, trueOff), (predDef, trueDef)]:
    if len(pArr) == 0 or len(tArr) == 0:
      continue
    for pt in pArr:
      dists=np.linalg.norm(tArr - pt, axis=1)
      errs.append(float(np.min(dists)))
  return errs


def runEvaluation(cfg, nEval=40):
  setSeeds(cfg["seed"])
  os.makedirs("docs/failures", exist_ok=True)
  kpTestPath=os.path.join("data", "rendered", "keypoints_test.json")
  with open(kpTestPath, "r", encoding="utf-8") as f:
    kpTest=json.load(f)

  plays=getStrict11v11Plays(cfg["paths"]["rawDir"], cfg["paths"]["snapParquet"])
  playMap={(p["gameId"], p["playId"]): p for p in plays}

  playsDf=buildPhase1Table(cfg["paths"]["rawDir"])
  playsDf["shellLabel"]=deriveShellLabel(playsDf["pff_passCoverage"])
  metaMap=playsDf.set_index(["gameId", "playId"]).to_dict("index")
  p2=joblib.load(os.path.join(cfg["paths"]["modelsDir"], "phase2Bundle.joblib"))

  exact11v11Count=0
  evaluatedCount=0
  allFieldErrs=[]
  savedFailures=0

  trueShell, predShellTrue, predShellDet=[], [], []
  trueMz, predMzTrue, predMzDet=[], [], []
  trueBlitz, predBlitzTrue, predBlitzDet=[], [], []

  for rec in kpTest[:nEval]:
    img=cv2.imread(rec["image"])
    key=(rec["gameId"], rec["playId"])
    if img is None or key not in playMap or key not in metaMap:
      continue
    pTrue=playMap[key]
    meta=metaMap[key]

    det=detectPlayersStage(img, cfg["phase3"])
    if not det["ok"]:
      if savedFailures < 3:
        cv2.imwrite(f"docs/failures/setA_fail_{savedFailures + 1}.png", img)
        savedFailures += 1
      continue

    fmap=mapFieldStage(img, det, cfg["phase3"], quietStyle=True)
    if not fmap["ok"]:
      if savedFailures < 3:
        cv2.imwrite(f"docs/failures/setA_mapfail_{savedFailures + 1}.png", fmap["overlay"])
        savedFailures += 1
      continue

    evaluatedCount += 1
    if fmap["exact11v11"]:
      exact11v11Count += 1
    elif savedFailures < 3:
      cv2.imwrite(f"docs/failures/setA_count_mismatch_{savedFailures + 1}.png", fmap["overlay"])
      savedFailures += 1

    trueOff=np.array([[p["relX"], p["relY"]] for p in pTrue["offense"]], dtype=float)
    trueDef=np.array([[p["relX"], p["relY"]] for p in pTrue["defense"]], dtype=float)
    allFieldErrs.extend(computeNearestNeighborFieldError(fmap["offCoords"], fmap["defCoords"], trueOff, trueDef))

    # Downstream Phase 2 comparison on dropbacks
    if meta.get("isDropback"):
      featsTrue=pd.DataFrame([extractPositionFeatures(trueOff, trueDef)])[p2["featCols"]]
      featsDet=pd.DataFrame([extractPositionFeatures(fmap["offCoords"], fmap["defCoords"])])[p2["featCols"]]

      for tgtCol, modelKey, yArr, pTrueArr, pDetArr in [
        ("shellLabel", "shell", trueShell, predShellTrue, predShellDet),
        ("manZoneGroup", "manZone", trueMz, predMzTrue, predMzDet),
      ]:
        clsList=p2["models"][modelKey]["classes"]
        m=p2["models"][modelKey]["model"]
        yArr.append(str(meta[tgtCol]))
        pTrueArr.append(clsList[int(np.argmax(m.predict_proba(featsTrue)[0]))])
        pDetArr.append(clsList[int(np.argmax(m.predict_proba(featsDet)[0]))])

      trueBlitz.append(int(meta["isBlitz"]))
      mB=p2["models"]["blitz"]["model"]
      predBlitzTrue.append(int(np.argmax(mB.predict_proba(featsTrue)[0])))
      predBlitzDet.append(int(np.argmax(mB.predict_proba(featsDet)[0])))

  # Real broadcast sample check
  realImgPath="docs/samples_real/real_broadcast_practice.jpg"
  realStats={"tested": False}
  if os.path.exists(realImgPath):
    rImg=cv2.imread(realImgPath)
    rDet=detectPlayersStage(rImg, cfg["phase3"])
    rMap=mapFieldStage(rImg, rDet, cfg["phase3"], quietStyle=True) if rDet["ok"] else {"ok": False}
    if rMap.get("ok") and not rMap.get("exact11v11"):
      cv2.imwrite("docs/failures/real_broadcast_count_mismatch.png", rMap["overlay"])
    realStats={
      "tested": True,
      "ok": bool(rMap.get("ok")),
      "nOffense": rMap.get("nOffense", 0),
      "nDefense": rMap.get("nDefense", 0),
      "exact11v11": bool(rMap.get("exact11v11", False)),
    }

  detMetricsPath=os.path.join(cfg["paths"]["modelsDir"], "setA_detector_metrics.json")
  detMetrics={}
  if os.path.exists(detMetricsPath):
    with open(detMetricsPath, "r", encoding="utf-8") as f:
      detMetrics=json.load(f)

  out={
    "setA_detection": detMetrics,
    "setA_evaluatedPlays": evaluatedCount,
    "setA_exact11v11Share": round(exact11v11Count / max(1, evaluatedCount), 4),
    "setA_mappingErrorMeanYards": round(float(np.mean(allFieldErrs)), 3) if allFieldErrs else None,
    "setA_mappingErrorP90Yards": round(float(np.percentile(allFieldErrs, 90)), 3) if allFieldErrs else None,
    "downstream_dropbacks": len(trueShell),
    "downstream_shellAcc_truePos": round(float(accuracy_score(trueShell, predShellTrue)), 4) if trueShell else None,
    "downstream_shellAcc_visionPos": round(float(accuracy_score(trueShell, predShellDet)), 4) if trueShell else None,
    "downstream_manZoneAcc_truePos": round(float(accuracy_score(trueMz, predMzTrue)), 4) if trueMz else None,
    "downstream_manZoneAcc_visionPos": round(float(accuracy_score(trueMz, predMzDet)), 4) if trueMz else None,
    "downstream_blitzAcc_truePos": round(float(accuracy_score(trueBlitz, predBlitzTrue)), 4) if trueBlitz else None,
    "downstream_blitzAcc_visionPos": round(float(accuracy_score(trueBlitz, predBlitzDet)), 4) if trueBlitz else None,
    "realBroadcastSample": realStats,
  }
  with open(os.path.join(cfg["paths"]["modelsDir"], "visionEvalMetrics.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
  print(json.dumps(out, indent=2))
  return out


def main():
  parser=argparse.ArgumentParser(description="Evaluate Set A detection, mapping, and downstream Phase 2")
  parser.add_argument("--config", default="config.yaml")
  parser.add_argument("--n-eval", type=int, default=40)
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  runEvaluation(cfg, nEval=args.n_eval)


if __name__ == "__main__":
  main()
