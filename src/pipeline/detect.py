import os
import cv2
import numpy as np
from src.phase3Vision import detectPlayersColorFallback, filterOnFieldBoxes


def nmsBoxes(boxes, scores, iouThresh=0.55, clsIds=None):
  if len(boxes) == 0:
    return []
  arr=np.array(boxes, dtype=np.float32)
  sc=np.array(scores, dtype=np.float32)
  x1, y1, x2, y2=arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
  areas=(x2 - x1 + 1) * (y2 - y1 + 1)

  if clsIds is None:
    order=sc.argsort()[::-1]
    keep=[]
    while order.size > 0:
      i=order[0]
      keep.append(int(i))
      xx1=np.maximum(x1[i], x1[order[1:]])
      yy1=np.maximum(y1[i], y1[order[1:]])
      xx2=np.minimum(x2[i], x2[order[1:]])
      yy2=np.minimum(y2[i], y2[order[1:]])
      w=np.maximum(0.0, xx2 - xx1 + 1)
      h=np.maximum(0.0, yy2 - yy1 + 1)
      inter=w * h
      iou=inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
      inds=np.where(iou <= iouThresh)[0]
      order=order[inds + 1]
    return keep

  clsArr=np.array(clsIds)
  keep=[]
  for cid in np.unique(clsArr):
    idxs=np.where(clsArr == cid)[0]
    subOrder=idxs[sc[idxs].argsort()[::-1]]
    while subOrder.size > 0:
      i=subOrder[0]
      keep.append(int(i))
      xx1=np.maximum(x1[i], x1[subOrder[1:]])
      yy1=np.maximum(y1[i], y1[subOrder[1:]])
      xx2=np.minimum(x2[i], x2[subOrder[1:]])
      yy2=np.minimum(y2[i], y2[subOrder[1:]])
      w=np.maximum(0.0, xx2 - xx1 + 1)
      h=np.maximum(0.0, yy2 - yy1 + 1)
      inter=w * h
      iou=inter / (areas[i] + areas[subOrder[1:]] - inter + 1e-6)
      inds=np.where(iou <= iouThresh)[0]
      subOrder=subOrder[inds + 1]
  keep.sort(key=lambda idx: float(sc[idx]), reverse=True)
  return keep


def _countByClass(clsIds, names):
  counts={}
  for c in clsIds:
    cname=str(names[int(c)]) if names and int(c) in names else str(int(c))
    counts[cname]=counts.get(cname, 0) + 1
  return counts


def _scoreStats(scores):
  if not scores:
    return 0.0, 0.0
  arr=np.array(scores, dtype=np.float32)
  return round(float(np.mean(arr)), 4), round(float(np.min(arr)), 4)


def _qualityTelemetry(nBoxes, minPlayers, minAcceptedBoxes, maxAcceptedBoxes, degraded, defaultReason=""):
  if nBoxes < minPlayers:
    return "insufficient-evidence", f"too few players detected ({nBoxes} < {minPlayers})"
  if degraded:
    if defaultReason:
      return "degraded", defaultReason
    if not (minAcceptedBoxes <= nBoxes <= maxAcceptedBoxes):
      return "degraded", f"count out of {minAcceptedBoxes}-{maxAcceptedBoxes} gate"
    return "degraded", "degraded detection stage"
  if minAcceptedBoxes <= nBoxes <= maxAcceptedBoxes:
    return "pass", ""
  return "degraded", f"count out of {minAcceptedBoxes}-{maxAcceptedBoxes} gate"


def runYoloWithRecovery(
  model,
  imgBgr,
  conf=0.25,
  imgsz=640,
  isTwoClass=True,
  iouThresh=0.55,
  tileTriggerBoxes=19,
  tileConf=0.14,
  tileOverlap=0.25,
  nmsIou=0.55,
):
  h, w=imgBgr.shape[:2]
  preds=model.predict(
    imgBgr,
    conf=conf,
    imgsz=imgsz,
    iou=iouThresh,
    agnostic_nms=(not isTwoClass),
    verbose=False,
  )[0]
  boxes=[]
  scores=[]
  clsIds=[]
  names=preds.names
  if preds.boxes is not None:
    for b, s, c in zip(preds.boxes.xyxy.cpu().numpy(), preds.boxes.conf.cpu().numpy(), preds.boxes.cls.cpu().numpy()):
      cname=str(names[int(c)])
      if cname == "ref":
        continue
      boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
      scores.append(float(s))
      clsIds.append(int(c))

  paired=list(zip(clsIds, scores))
  boxes, paired=filterOnFieldBoxes(boxes, imgBgr, paired)
  clsIds=[p[0] for p in paired]
  scores=[p[1] for p in paired]

  usedRecovery=False
  # Tiled recovery + lower threshold if missing players after on-field filtering
  if len(boxes) < int(tileTriggerBoxes):
    usedRecovery=True
    lowConf=min(float(conf), float(tileConf))
    tileFrac=max(0.55, min(0.70, 0.5 + float(tileOverlap) / 2.0))
    tw=int(round(w * tileFrac))
    th=int(round(h * tileFrac))
    tiles=[
      (0, 0, tw, th),
      (w - tw, 0, w, th),
      (0, h - th, tw, h),
      (w - tw, h - th, w, h),
    ]
    tileImgsz=min(int(imgsz), 640)
    for tx1, ty1, tx2, ty2 in tiles:
      crop=imgBgr[ty1:ty2, tx1:tx2]
      tPred=model.predict(
        crop,
        conf=lowConf,
        imgsz=tileImgsz,
        iou=iouThresh,
        agnostic_nms=(not isTwoClass),
        verbose=False,
      )[0]
      if tPred.boxes is not None:
        for b, s, c in zip(tPred.boxes.xyxy.cpu().numpy(), tPred.boxes.conf.cpu().numpy(), tPred.boxes.cls.cpu().numpy()):
          cname=str(tPred.names[int(c)])
          if cname == "ref":
            continue
          boxes.append((int(b[0]) + tx1, int(b[1]) + ty1, int(b[2]) + tx1, int(b[3]) + ty1))
          scores.append(float(s))
          clsIds.append(int(c))

    paired=list(zip(clsIds, scores))
    boxes, paired=filterOnFieldBoxes(boxes, imgBgr, paired)
    clsIds=[p[0] for p in paired]
    scores=[p[1] for p in paired]
    keep=nmsBoxes(boxes, scores, iouThresh=float(nmsIou), clsIds=clsIds if isTwoClass else None)
    boxes=[boxes[k] for k in keep]
    clsIds=[clsIds[k] for k in keep]
    scores=[scores[k] for k in keep]

  return boxes, scores, clsIds, names, usedRecovery


_YOLO_CACHE={}


def getCachedYolo(path):
  from ultralytics import YOLO
  if path not in _YOLO_CACHE:
    _YOLO_CACHE[path]=YOLO(path)
  return _YOLO_CACHE[path]


def detectPlayersStage(imgBgr, cfgP3):
  setAPath=cfgP3.get("setADetectorModel", "models/setA_detector.pt")
  gridPath=cfgP3.get("detectorModel", "models/gridiron_yolov8.pt")
  minPlayers=int(cfgP3.get("minPlayers", 10))
  setAConf=float(cfgP3.get("setAConf", 0.25))
  setAImgsz=int(cfgP3.get("setAImgsz", 480))
  setAMeanConfMin=float(cfgP3.get("setAMeanConfMin", 0.72))
  gridironConf=float(cfgP3.get("gridironConf", 0.16))
  gridironImgsz=int(cfgP3.get("gridironImgsz", 1280))
  gridironIou=float(cfgP3.get("gridironIou", 0.62))
  tileTriggerBoxes=int(cfgP3.get("tileTriggerBoxes", 19))
  tileConf=float(cfgP3.get("tileConf", 0.14))
  tileOverlap=float(cfgP3.get("tileOverlap", 0.25))
  nmsIou=float(cfgP3.get("nmsIou", 0.55))
  minAcceptedBoxes=int(cfgP3.get("minAcceptedBoxes", 18))
  maxAcceptedBoxes=int(cfgP3.get("maxAcceptedBoxes", 24))
  lopsidedMaxDiff=int(cfgP3.get("lopsidedMaxDiff", 4))

  if os.path.exists(setAPath):
    model=getCachedYolo(setAPath)
    boxes, scores, clsIds, names, usedRec=runYoloWithRecovery(
      model,
      imgBgr,
      conf=setAConf,
      imgsz=setAImgsz,
      isTwoClass=True,
      iouThresh=nmsIou,
      tileTriggerBoxes=tileTriggerBoxes,
      tileConf=tileConf,
      tileOverlap=tileOverlap,
      nmsIou=nmsIou,
    )
    if len(boxes) >= minPlayers:
      isOff=np.array([str(names[c]) == "offense" for c in clsIds], dtype=bool)
      nOff=int(np.sum(isOff))
      nDef=int(np.sum(~isOff))
      meanConf, minConf=_scoreStats(scores)
      lopsided=(nOff > 11 or nDef > 11 or abs(nOff - nDef) > lopsidedMaxDiff or meanConf < setAMeanConfMin)
      if not (lopsided and os.path.exists(gridPath)):
        exact=(nOff == 11 and nDef == 11)
        warn="" if exact else f"Detected {nOff} offense and {nDef} defense (expected 11 and 11)."
        degraded=bool(lopsided or not (minAcceptedBoxes <= len(boxes) <= maxAcceptedBoxes))
        defaultReason=""
        if lopsided:
          defaultReason=f"setA lopsided or low mean conf ({nOff} off, {nDef} def, meanConf={meanConf})"
        qualityGate, rejectReason=_qualityTelemetry(
          len(boxes), minPlayers, minAcceptedBoxes, maxAcceptedBoxes, degraded, defaultReason=defaultReason
        )
        return {
          "ok": True,
          "boxes": boxes,
          "scores": scores,
          "isOff": isOff,
          "nOffense": nOff,
          "nDefense": nDef,
          "exact11v11": exact,
          "usedRecovery": usedRec,
          "warning": warn,
          "confidence": meanConf,
          "stageUsed": "setA",
          "modelIdentity": setAPath,
          "degraded": degraded,
          "qualityGate": qualityGate,
          "meanConf": meanConf,
          "minConf": minConf,
          "rawCount": len(boxes),
          "countsPerClass": _countByClass(clsIds, names),
          "rejectReason": rejectReason,
        }

  # Fallback to broadcast gridiron detector or color contour fallback
  if os.path.exists(gridPath):
    model=getCachedYolo(gridPath)
    boxes, scores, clsIds, names, usedRec=runYoloWithRecovery(
      model,
      imgBgr,
      conf=gridironConf,
      imgsz=gridironImgsz,
      isTwoClass=False,
      iouThresh=gridironIou,
      tileTriggerBoxes=tileTriggerBoxes,
      tileConf=tileConf,
      tileOverlap=tileOverlap,
      nmsIou=nmsIou,
    )
    if len(boxes) >= minPlayers:
      meanConf, minConf=_scoreStats(scores)
      degraded=not (minAcceptedBoxes <= len(boxes) <= maxAcceptedBoxes)
      qualityGate, rejectReason=_qualityTelemetry(
        len(boxes), minPlayers, minAcceptedBoxes, maxAcceptedBoxes, degraded
      )
      return {
        "ok": True,
        "boxes": boxes,
        "scores": scores,
        "isOff": None,
        "nOffense": 0,
        "nDefense": 0,
        "exact11v11": False,
        "usedRecovery": usedRec,
        "warning": "",
        "confidence": meanConf,
        "stageUsed": "gridiron",
        "modelIdentity": gridPath,
        "degraded": degraded,
        "qualityGate": qualityGate,
        "meanConf": meanConf,
        "minConf": minConf,
        "rawCount": len(boxes),
        "countsPerClass": _countByClass(clsIds, names),
        "rejectReason": rejectReason,
      }

  fbBoxes=detectPlayersColorFallback(imgBgr)
  if len(fbBoxes) < minPlayers:
    qualityGate, rejectReason=_qualityTelemetry(
      len(fbBoxes), minPlayers, minAcceptedBoxes, maxAcceptedBoxes, True
    )
    return {
      "ok": False,
      "error": f"Too few players detected ({len(fbBoxes)} < {minPlayers}).",
      "boxes": fbBoxes,
      "confidence": 0.0,
      "stageUsed": "reject",
      "modelIdentity": "color-contour-fallback",
      "degraded": True,
      "qualityGate": qualityGate,
      "meanConf": 0.0,
      "minConf": 0.0,
      "rawCount": len(fbBoxes),
      "countsPerClass": {"hsv-contour": len(fbBoxes)},
      "rejectReason": rejectReason,
    }
  fbScores=[0.5] * len(fbBoxes)
  meanConf, minConf=_scoreStats(fbScores)
  qualityGate, rejectReason=_qualityTelemetry(
    len(fbBoxes), minPlayers, minAcceptedBoxes, maxAcceptedBoxes, True, defaultReason="hsv synthetic-only fallback"
  )
  return {
    "ok": True,
    "boxes": fbBoxes,
    "scores": fbScores,
    "isOff": None,
    "nOffense": 0,
    "nDefense": 0,
    "exact11v11": False,
    "usedRecovery": True,
    "warning": "Detector weights unavailable or insufficient detections; using color-contour fallback.",
    "confidence": meanConf,
    "stageUsed": "hsv-fallback",
    "modelIdentity": "color-contour-fallback",
    "degraded": True,
    "qualityGate": qualityGate,
    "meanConf": meanConf,
    "minConf": minConf,
    "rawCount": len(fbBoxes),
    "countsPerClass": {"hsv-contour": len(fbBoxes)},
    "rejectReason": rejectReason,
  }
