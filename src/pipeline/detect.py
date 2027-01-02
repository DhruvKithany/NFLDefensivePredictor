import os
import cv2
import numpy as np
from src.phase3Vision import detectPlayersColorFallback, filterOnFieldBoxes


def nmsBoxes(boxes, scores, iouThresh=0.45):
  if len(boxes) == 0:
    return []
  arr=np.array(boxes, dtype=np.float32)
  sc=np.array(scores, dtype=np.float32)
  x1, y1, x2, y2=arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
  areas=(x2 - x1 + 1) * (y2 - y1 + 1)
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


def runYoloWithRecovery(model, imgBgr, conf=0.25, imgsz=640, isTwoClass=True, iouThresh=0.55):
  h, w=imgBgr.shape[:2]
  preds=model.predict(imgBgr, conf=conf, imgsz=imgsz, iou=iouThresh, agnostic_nms=True, verbose=False)[0]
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
  if len(boxes) < 19:
    usedRecovery=True
    lowConf=min(conf, 0.14)
    tiles=[
      (0, 0, int(w * 0.6), int(h * 0.6)),
      (int(w * 0.4), 0, w, int(h * 0.6)),
      (0, int(h * 0.4), int(w * 0.6), h),
      (int(w * 0.4), int(h * 0.4), w, h),
    ]
    tileImgsz=min(imgsz, 640)
    for tx1, ty1, tx2, ty2 in tiles:
      crop=imgBgr[ty1:ty2, tx1:tx2]
      tPred=model.predict(crop, conf=lowConf, imgsz=tileImgsz, iou=iouThresh, agnostic_nms=True, verbose=False)[0]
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
    keep=nmsBoxes(boxes, scores, iouThresh=0.45)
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
  if os.path.exists(setAPath):
    model=getCachedYolo(setAPath)
    boxes, scores, clsIds, names, usedRec=runYoloWithRecovery(model, imgBgr, conf=0.25, imgsz=480, isTwoClass=True)
    if len(boxes) >= cfgP3["minPlayers"]:
      isOff=np.array([str(names[c]) == "offense" for c in clsIds], dtype=bool)
      nOff=int(np.sum(isOff))
      nDef=int(np.sum(~isOff))
      confMean=float(np.mean(scores)) if scores else 0.7
      lopsided=(nOff > 11 or nDef > 11 or abs(nOff - nDef) > 4 or confMean < 0.72)
      if not (lopsided and os.path.exists(gridPath)):
        exact=(nOff == 11 and nDef == 11)
        warn="" if exact else f"Detected {nOff} offense and {nDef} defense (expected 11 and 11)."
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
          "confidence": round(confMean, 4),
          "modelIdentity": os.path.basename(setAPath),
          "degraded": False,
        }

  # Fallback to broadcast gridiron detector or color contour fallback
  if os.path.exists(gridPath):
    model=getCachedYolo(gridPath)
    boxes, scores, clsIds, names, usedRec=runYoloWithRecovery(model, imgBgr, conf=0.16, imgsz=1280, isTwoClass=False, iouThresh=0.62)
    if len(boxes) >= cfgP3["minPlayers"]:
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
        "confidence": round(float(np.mean(scores)) if scores else 0.65, 4),
        "modelIdentity": os.path.basename(gridPath),
        "degraded": not os.path.exists(setAPath),
      }

  fbBoxes=detectPlayersColorFallback(imgBgr)
  if len(fbBoxes) < cfgP3["minPlayers"]:
    return {
      "ok": False,
      "error": f"Too few players detected ({len(fbBoxes)} < {cfgP3['minPlayers']}).",
      "boxes": fbBoxes,
      "confidence": 0.0,
      "modelIdentity": "color-contour-fallback",
      "degraded": True,
    }
  return {
    "ok": True,
    "boxes": fbBoxes,
    "scores": [0.5] * len(fbBoxes),
    "isOff": None,
    "nOffense": 0,
    "nDefense": 0,
    "exact11v11": False,
    "usedRecovery": True,
    "warning": "Detector weights unavailable or insufficient detections; using color-contour fallback.",
    "confidence": 0.55,
    "modelIdentity": "color-contour-fallback",
    "degraded": True,
  }
