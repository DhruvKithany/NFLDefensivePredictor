import numpy as np
import pandas as pd


def computeClockFields(gameSecRemaining, scoreDiff):
  gs=float(np.clip(gameSecRemaining, 0.0, 3600.0))
  if gs > 2700.0:
    qtr=1
    halfSec=gs - 1800.0
  elif gs > 1800.0:
    qtr=2
    halfSec=gs - 1800.0
  elif gs > 900.0:
    qtr=3
    halfSec=gs
  else:
    qtr=4
    halfSec=gs
  twoMin=1 if (qtr in (2, 4) and halfSec <= 120.0) else 0
  endHalf=1 if (qtr == 2 and halfSec <= 120.0) else 0
  endGame=1 if (qtr == 4 and halfSec <= 120.0) else 0
  pressure=abs(float(scoreDiff)) / max(1.0, halfSec / 60.0)
  return {
    "quarterNum": float(qtr),
    "halfSecondsRemaining": float(halfSec),
    "isTwoMinWarning": float(twoMin),
    "isEndOfHalf": float(endHalf),
    "isEndOfGame": float(endGame),
    "clockPressure": float(pressure),
  }


def recommendPlaysStage(situation, defProbs, p1Bundle, topKPlays=5):
  row={}
  for col in [
    "down", "yardsToGo", "yardline100", "scoreDiff",
    "gameSecondsRemaining", "posWinProb",
    "hasMotionAtSnap", "hasShiftSinceLineset", "hasMotionSinceLineset"
  ]:
    row[col]=float(situation.get(col, 0.0))

  row.update(computeClockFields(row["gameSecondsRemaining"], row["scoreDiff"]))

  defTeam=situation.get("defensiveTeam", "UNK")
  for tCol, tObj in p1Bundle["tendencyMaps"].items():
    row[tCol]=float(tObj["map"].get(defTeam, tObj["prior"]))

  for cCol in ["offenseFormation", "receiverAlignment"]:
    val=str(situation.get(cCol, "UNKNOWN"))
    cMap=p1Bundle["catEncoders"][cCol]
    row[cCol + "_enc"]=int(cMap.get(val, -1))

  sitDf=pd.DataFrame([row])[p1Bundle["featCols"]]
  rpProbs=p1Bundle["modelA"].predict_proba(sitDf)[0]
  runPass={"Run": round(float(rpProbs[0]), 4), "Pass": round(float(rpProbs[1]), 4)}

  mzProbs=defProbs["manZone"]
  covProbs=defProbs["coverage"]
  blitzProb=defProbs["blitz"].get("Blitz", 0.25)

  mzEnc=p1Bundle["catEncoders"]["manZoneGroup"]
  covEnc=p1Bundle["catEncoders"]["coverageGroup"]
  playEnc=p1Bundle["catEncoders"]["offPlayType"]

  topCovs=sorted(covProbs.items(), key=lambda x: x[1], reverse=True)[:3]
  covSum=sum(p for _, p in topCovs) or 1.0
  topCovs=[(c, p / covSum) for c, p in topCovs]

  rankedPlays=[]
  for playType in p1Bundle["offPlayTypes"]:
    epas=[]
    weights=[]
    for mzLabel, mzP in mzProbs.items():
      if mzP < 0.01:
        continue
      for covLabel, covP in topCovs:
        for bFlag, bP in [(0, 1.0 - blitzProb), (1, blitzProb)]:
          w=mzP * covP * bP
          cRow=dict(row)
          cRow["manZoneGroup_enc"]=int(mzEnc.get(mzLabel, -1))
          cRow["coverageGroup_enc"]=int(covEnc.get(covLabel, -1))
          cRow["offPlayType_enc"]=int(playEnc.get(playType, -1))
          cRow["isBlitz"]=bFlag
          cDf=pd.DataFrame([cRow])[p1Bundle["cFeatCols"]]
          epaPred=float(p1Bundle["modelC_epa"].predict(cDf)[0])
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
  if topKPlays is not None and topKPlays > 0:
    rankedPlays=rankedPlays[:topKPlays]
  return {
    "ok": True,
    "runPass": runPass,
    "rankedPlays": rankedPlays,
    "confidence": round(float(max(rpProbs)), 4),
  }
