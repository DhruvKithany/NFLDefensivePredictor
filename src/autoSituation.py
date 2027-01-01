import re
import cv2
import numpy as np


def inferFormationFromOffCoords(offCoords):
  if offCoords is None or len(offCoords) < 5:
    return "SHOTGUN", "2x2"

  # OL roughly within relX in [-2.5, 0.5], abs(relY) <= 5.5
  olMask=(offCoords[:, 0] >= -2.5) & (np.abs(offCoords[:, 1]) <= 5.5)
  nonOl=offCoords[~olMask]

  # Receivers / wide skill players: abs(relY) > 4.0 and relX >= -3.5
  wideMask=(np.abs(nonOl[:, 1]) > 4.0) & (nonOl[:, 0] >= -3.5)
  wide=nonOl[wideMask]
  leftCnt=int(np.sum(wide[:, 1] < 0))
  rightCnt=int(np.sum(wide[:, 1] > 0))
  hi=max(leftCnt, rightCnt, 1)
  lo=min(leftCnt, rightCnt)
  align=f"{hi}x{lo}"
  validAligns={"2x2", "3x1", "2x1", "3x2", "1x1", "4x1"}
  if align not in validAligns:
    align="3x1" if hi >= 3 else "2x2"

  # Backfield players: relX < -2.0 and abs(relY) <= 4.0
  backMask=(nonOl[:, 0] < -2.0) & (np.abs(nonOl[:, 1]) <= 4.0)
  backs=nonOl[backMask]
  nBacks=len(backs)
  if nBacks <= 1:
    formation="EMPTY" if (nBacks == 1 and backs[0, 0] < -3.5 and (leftCnt + rightCnt) >= 4) else "SHOTGUN"
  elif nBacks == 2:
    minX=float(np.min(backs[:, 0]))
    maxX=float(np.max(backs[:, 0]))
    if maxX > -3.0:
      formation="SINGLEBACK"
    elif abs(backs[0, 1] - backs[1, 1]) < 1.2 and minX < -6.5:
      formation="PISTOL"
    else:
      formation="SHOTGUN"
  else:
    maxX=float(np.max(backs[:, 0]))
    formation="I_FORM" if maxX > -3.0 else "SHOTGUN"

  return formation, align


def estimateWinProb(scoreDiff, gameSecRemaining, yardline100, down, yardsToGo):
  # Simple logistic approximation based on score diff, time left, and field position
  timeElapsedFrac=1.0 - np.clip(gameSecRemaining / 3600.0, 0.0, 1.0)
  scoreWeight=0.14 + 0.30 * timeElapsedFrac
  fpBonus=(50.0 - yardline100) * 0.015
  downPenalty=-0.12 * max(0, down - 1) - 0.02 * max(0, yardsToGo - 5)
  logit=scoreWeight * scoreDiff + fpBonus + downPenalty
  wp=1.0 / (1.0 + np.exp(-np.clip(logit, -8.0, 8.0)))
  return round(float(np.clip(wp, 0.01, 0.99)), 2)


def parseScorebugText(textLines):
  joined=" | ".join(textLines).upper()
  # normalize common OCR confusion (IST -> 1ST)
  joined=re.sub(r"\b[IL]ST\b", "1ST", joined)
  parsed={}

  # Down and distance, e.g. 1ST & 10, 2ND & 7, 3RD & GOAL
  ddMatch=re.search(r"\b([1-4])(?:ST|ND|RD|TH)?\s*(?:&|AND)\s*(\d+|GOAL)\b", joined)
  if ddMatch:
    parsed["down"]=int(ddMatch.group(1))
    distStr=ddMatch.group(2)
    parsed["yardsToGo"]=5 if distStr == "GOAL" else int(np.clip(int(distStr), 1, 25))

  # Clock MM:SS
  clkMatch=re.search(r"\b(\d{1,2}):([0-5]\d)\b", joined)
  qtrMatch=re.search(r"\b(?:Q|QTR)\s*([1-4])\b|\b([1-4])(?:ST|ND|RD|TH)\b(?!\s*(?:&|AND))", joined)
  if clkMatch:
    mins=int(clkMatch.group(1))
    secs=int(clkMatch.group(2))
    qtr=int(qtrMatch.group(1) or qtrMatch.group(2)) if qtrMatch else 2
    parsed["gameSecondsRemaining"]=int(np.clip((4 - qtr)*900 + mins*60 + secs, 0, 3600))

  # Standalone team scores (excluding down/distance and clock numbers)
  scoreNums=[]
  for tok in textLines:
    t=tok.strip()
    if re.fullmatch(r"\d{1,2}", t):
      val=int(t)
      if 0 <= val <= 65:
        scoreNums.append(val)
  if len(scoreNums) >= 2:
    parsed["scoreDiff"]=int(np.clip(scoreNums[0] - scoreNums[1], -28, 28))

  return parsed


_OCR_READER=None


def getOcrReader():
  global _OCR_READER
  if _OCR_READER is None:
    import easyocr
    _OCR_READER=easyocr.Reader(["en"], gpu=False, verbose=False)
  return _OCR_READER


def runScorebugOcr(imgBgr):
  try:
    reader=getOcrReader()
  except Exception:
    return {}

  h, w=imgBgr.shape[:2]
  botCrop=imgBgr[int(0.75 * h):h, :]
  botCropUp=cv2.resize(botCrop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
  topCrop=imgBgr[0:int(0.14 * h), :]

  botTexts=[]
  resBot=reader.readtext(botCropUp, detail=0)
  if resBot:
    botTexts=[str(t).strip() for t in resBot if str(t).strip()]

  topTexts=[]
  resTop=reader.readtext(topCrop, detail=0)
  if resTop:
    topTexts=[str(t).strip() for t in resTop if str(t).strip()]

  # Only parse scorebug from bottom bar if bottom bar has down/distance or clock, avoiding top-corner final scores of other games
  texts=botTexts if botTexts else topTexts
  if not texts:
    return {}
  return parseScorebugOcrResult(texts)


def parseScorebugOcrResult(texts):
  return parseScorebugText(texts)


def autoExtractSituation(imgBgr, offCoords):
  formation, align=inferFormationFromOffCoords(offCoords)
  ocrInfo=runScorebugOcr(imgBgr)

  down=ocrInfo.get("down", 2)
  yardsToGo=ocrInfo.get("yardsToGo", 7)
  yardline100=ocrInfo.get("yardline100", 45)
  scoreDiff=ocrInfo.get("scoreDiff", 0)
  gameSec=ocrInfo.get("gameSecondsRemaining", 1800)
  winProb=estimateWinProb(scoreDiff, gameSec, yardline100, down, yardsToGo)

  sources={
    "offenseFormation": "auto-geometry",
    "receiverAlignment": "auto-geometry",
    "posWinProb": "auto-formula",
    "down": "scorebug-ocr" if "down" in ocrInfo else "default",
    "yardsToGo": "scorebug-ocr" if "yardsToGo" in ocrInfo else "default",
    "scoreDiff": "scorebug-ocr" if "scoreDiff" in ocrInfo else "default",
    "gameSecondsRemaining": "scorebug-ocr" if "gameSecondsRemaining" in ocrInfo else "default",
    "yardline100": "scorebug-ocr" if "yardline100" in ocrInfo else "default (45 — not in OCR)",
    "motion": "unavailable (static image)",
  }

  return {
    "down": down,
    "yardsToGo": yardsToGo,
    "yardline100": yardline100,
    "yardlineExtracted": "yardline100" in ocrInfo,
    "scoreDiff": scoreDiff,
    "gameSecondsRemaining": gameSec,
    "posWinProb": winProb,
    "offenseFormation": formation,
    "receiverAlignment": align,
    "hasMotionAtSnap": 0,
    "hasShiftSinceLineset": 0,
    "hasMotionSinceLineset": 0,
    "sources": sources,
  }
