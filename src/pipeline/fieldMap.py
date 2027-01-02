import json
import os
import cv2
import numpy as np
import torch
from src.phase3Vision import (
  clusterJerseyTeamsWithMargins,
  computeFieldHomography,
  drawDebugOverlay,
  estimateHomographyFromLines,
  projectPointsToField,
)
from src.trainKeypointModel import FieldKeypointNet


_KP_MODEL=None
_ERR_BAND_CACHE=None


def getEmpiricalMappingErrorBand(metricsPath="models/visionEvalMetrics.json"):
  global _ERR_BAND_CACHE
  if _ERR_BAND_CACHE is not None:
    return _ERR_BAND_CACHE
  if os.path.exists(metricsPath):
    try:
      with open(metricsPath, "r", encoding="utf-8") as f:
        data=json.load(f)
      meanYds=data.get("setA_mappingErrorMeanYards")
      p90Yds=data.get("setA_mappingErrorP90Yards")
      nPlays=data.get("setA_evaluatedPlays")
      if meanYds is not None and p90Yds is not None:
        _ERR_BAND_CACHE={
          "mean": float(meanYds),
          "p90": float(p90Yds),
          "nPlays": int(nPlays) if nPlays is not None else None,
        }
        return _ERR_BAND_CACHE
    except Exception:
      pass
  return {"mean": None, "p90": None, "nPlays": None}


def getKeypointModel(weightsPath="models/fieldKeypoints.pt"):
  global _KP_MODEL
  if _KP_MODEL is None and os.path.exists(weightsPath):
    net=FieldKeypointNet()
    net.load_state_dict(torch.load(weightsPath, map_location="cpu"))
    net.eval()
    _KP_MODEL=net
  return _KP_MODEL


def estimateHomographyFromKeypoints(imgBgr):
  net=getKeypointModel()
  if net is None:
    return None
  h, w=imgBgr.shape[:2]
  inp=cv2.resize(imgBgr, (192, 108))
  inp=cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
  t=torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0)
  with torch.no_grad():
    pred=net(t).squeeze(0).numpy().reshape(4, 2)
  imgPts=pred * np.array([[w, h]], dtype=np.float32)
  fieldPts=np.array([[-10.0, -15.0], [15.0, -15.0], [15.0, 15.0], [-10.0, 15.0]], dtype=np.float32)
  return computeFieldHomography(imgPts, fieldPts)


def orderQuadPoints(pts):
  arr=np.asarray(pts, dtype=np.float32)
  # Sort by y into top 2 and bottom 2, then by x into TL, TR, BR, BL
  byY=arr[np.argsort(arr[:, 1])]
  top=byY[:2][np.argsort(byY[:2, 0])]
  bot=byY[2:][np.argsort(byY[2:, 0])]
  return np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float32)


def capTopPlayers(indices, scores, fieldPts, maxCount=11):
  if len(indices) <= maxCount:
    return indices
  med=np.median(fieldPts[indices], axis=0)
  dists=np.hypot(fieldPts[indices, 0] - med[0], fieldPts[indices, 1] - med[1])
  ranked=sorted(range(len(indices)), key=lambda k: (-float(scores[indices[k]]), float(dists[k])))
  kept=sorted(ranked[:maxCount])
  return indices[kept]


def mapFieldStage(imgBgr, detectRes, cfgP3, quietStyle=True, calibPts=None):
  boxes=detectRes["boxes"]
  vertLines, horizLines=[], []
  band=getEmpiricalMappingErrorBand()
  autoErrMean=band["mean"]
  autoErrP90=band["p90"]
  autoErrLabel=(
    f"Set A mean {autoErrMean:.3f} yd, p90 {autoErrP90:.3f} yd"
    if autoErrMean is not None and autoErrP90 is not None
    else "Set A error band unavailable"
  )

  if calibPts is not None and len(calibPts) == 4:
    ordered=orderQuadPoints(calibPts)
    # 4 corners of the visible field window (~20 yds deep x ~36 yds wide)
    fieldPts=np.array([[45.0, 44.6], [65.0, 44.6], [65.0, 8.6], [45.0, 8.6]], dtype=np.float32)
    H=computeFieldHomography(ordered, fieldPts)
    method="manual-4pt"
    mapConf=0.98
    errEst=None
    errP90=None
    errLabel="manual 4-pt calibration (unmeasured on Set A)"
  else:
    H_hough, lineErr, vertLines, horizLines=estimateHomographyFromLines(imgBgr, minLines=cfgP3["minLines"])
    if H_hough is not None and len(vertLines) >= 4:
      H=H_hough
      method="hough-lines"
      mapConf=0.85
      errEst=autoErrMean
      errP90=autoErrP90
      errLabel=autoErrLabel
    else:
      H=estimateHomographyFromKeypoints(imgBgr)
      method="keypoint-net"
      mapConf=0.78
      errEst=autoErrMean
      errP90=autoErrP90
      errLabel=autoErrLabel
      if H is None:
        H=H_hough
        method="hough-lines"
        mapConf=0.70
        errEst=autoErrMean
        errP90=autoErrP90
        errLabel=autoErrLabel

  if H is None:
    overlay=drawDebugOverlay(imgBgr, boxes, None, vertLines, horizLines, errMsg=lineErr, quietStyle=quietStyle)
    return {"ok": False, "error": lineErr or "Homography estimation failed.", "overlay": overlay, "confidence": 0.0}

  feetPts=np.array([[(x1 + x2) / 2.0, float(y2)] for (x1, y1, x2, y2) in boxes], dtype=np.float32)
  fieldPts=projectPointsToField(feetPts, H)

  isOff=detectRes.get("isOff")
  colorIsOff, jerseyMargins, jerseyLowMargin=clusterJerseyTeamsWithMargins(imgBgr, boxes, fieldPts)
  if isOff is None:
    isOff=colorIsOff
  else:
    # Align jersey-color clusters with detector majority so same-jersey players share one team
    agreeSame=int(np.sum(colorIsOff == isOff))
    agreeFlip=int(np.sum((~colorIsOff) == isOff))
    isOff=colorIsOff if agreeSame >= agreeFlip else (~colorIsOff)

  # Cap each side of the ball to the top 11 most confident detections
  scores=detectRes.get("scores")
  if scores is None or len(scores) != len(boxes):
    scores=[0.5] * len(boxes)
  offIdx=capTopPlayers(np.where(isOff)[0], scores, fieldPts, maxCount=11)
  defIdx=capTopPlayers(np.where(~isOff)[0], scores, fieldPts, maxCount=11)
  keptIdx=np.sort(np.concatenate([offIdx, defIdx]))
  boxes=[boxes[int(i)] for i in keptIdx]
  fieldPts=fieldPts[keptIdx]
  isOff=isOff[keptIdx]
  keptMargins=jerseyMargins[keptIdx]
  keptLowMargin=jerseyLowMargin[keptIdx]
  teamMarginMean=round(float(np.mean(keptMargins)), 4) if len(keptMargins) > 0 else 0.0
  teamLowMarginCount=int(np.sum(keptLowMargin))
  teamUnknownCount=teamLowMarginCount

  offRaw=fieldPts[isOff]
  defRaw=fieldPts[~isOff]
  # Ensure +x always points from offense toward defense before estimating LOS
  if len(offRaw) > 0 and len(defRaw) > 0 and float(np.mean(defRaw[:, 0])) < float(np.mean(offRaw[:, 0])):
    offRaw=-offRaw
    defRaw=-defRaw

  losX=float(np.percentile(offRaw[:, 0], 85)) + 0.5 if len(offRaw) > 0 else 60.0
  losY=float(np.median(offRaw[:, 1])) if len(offRaw) > 0 else 26.666

  offNorm=np.column_stack([offRaw[:, 0] - losX, offRaw[:, 1] - losY]) if len(offRaw) > 0 else np.zeros((0, 2))
  defNorm=np.column_stack([defRaw[:, 0] - losX, defRaw[:, 1] - losY]) if len(defRaw) > 0 else np.zeros((0, 2))

  nOff=int(np.sum(isOff))
  nDef=int(np.sum(~isOff))
  exact=(nOff == 11 and nDef == 11)
  warn="" if exact else f"Detected {nOff} offense and {nDef} defense (expected 11 and 11)."

  overlay=drawDebugOverlay(imgBgr, boxes, isOff, vertLines, horizLines, quietStyle=quietStyle)
  return {
    "ok": True,
    "offCoords": offNorm,
    "defCoords": defNorm,
    "nOffense": nOff,
    "nDefense": nDef,
    "nPlayers": len(boxes),
    "nLines": len(vertLines),
    "exact11v11": exact,
    "countWarning": warn,
    "mappingMethod": method,
    "mappingErrEstYards": errEst,
    "mappingErrP90Yards": errP90,
    "mappingErrLabel": errLabel,
    "teamMarginMean": teamMarginMean,
    "teamLowMarginCount": teamLowMarginCount,
    "teamUnknownCount": teamUnknownCount,
    "overlay": overlay,
    "confidence": mapConf,
    "boxes": [[int(x1), int(y1), int(x2), int(y2)] for (x1, y1, x2, y2) in boxes],
    "isOff": [bool(v) for v in isOff],
    "imgW": int(imgBgr.shape[1]),
    "imgH": int(imgBgr.shape[0]),
  }
