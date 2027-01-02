import os
import cv2
import numpy as np
from sklearn.cluster import KMeans


def computeFieldHomography(imgPts, fieldPts):
  src=np.asarray(imgPts, dtype=np.float32)
  dst=np.asarray(fieldPts, dtype=np.float32)
  if len(src) < 4 or len(dst) < 4 or len(src) != len(dst):
    raise ValueError("Need at least 4 matching point pairs for homography")
  H, mask=cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
  if H is None:
    raise ValueError("Homography estimation failed")
  return H


def projectPointsToField(imgPts, H):
  pts=np.asarray(imgPts, dtype=np.float32).reshape(-1, 1, 2)
  mapped=cv2.perspectiveTransform(pts, H)
  return mapped.reshape(-1, 2)


def getFieldMask(imgBgr):
  hsv=cv2.cvtColor(imgBgr, cv2.COLOR_BGR2HSV)
  greenMask=cv2.inRange(hsv, np.array([28, 30, 30]), np.array([95, 255, 255]))
  kernel=np.ones((9, 9), np.uint8)
  closed=cv2.morphologyEx(greenMask, cv2.MORPH_CLOSE, kernel, iterations=2)
  numLabels, labels, stats, _=cv2.connectedComponentsWithStats(closed)
  if numLabels > 1:
    # keep largest green region (the playing field)
    largest=1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fieldArea=(labels == largest).astype(np.uint8) * 255
  else:
    fieldArea=closed
  fieldArea=cv2.dilate(fieldArea, np.ones((7, 7), np.uint8), iterations=2)
  return hsv, fieldArea


def detectYardLinesAndSidelines(imgBgr, minLines=4):
  hsv, fieldArea=getFieldMask(imgBgr)
  whiteMask=cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 75, 255]))
  lineMask=cv2.bitwise_and(whiteMask, fieldArea)

  edges=cv2.Canny(lineMask, 40, 140)
  lines=cv2.HoughLinesP(edges, 1, np.pi/180, threshold=40, minLineLength=50, maxLineGap=40)
  if lines is None:
    return [], [], lineMask

  h, w=imgBgr.shape[:2]
  midY=0.5 * h
  vertLines=[]
  horizLines=[]
  minYardLen=max(50, int(0.22 * h))
  for l in lines.reshape(-1, 4):
    x1, y1, x2, y2=int(l[0]), int(l[1]), int(l[2]), int(l[3])
    dx=abs(x2 - x1)
    dy=abs(y2 - y1)
    if dy > 1.1 * dx and dy > minYardLen:
      if y2 != y1:
        xMid=x1 + (midY - y1) * (x2 - x1) / float(y2 - y1)
      else:
        xMid=(x1 + x2) / 2.0
      vertLines.append((x1, y1, x2, y2, xMid))
    elif dx > 2 * dy and dx > 60:
      horizLines.append((x1, y1, x2, y2))

  # cluster vertical yard lines by x-intercept at midY
  minGapPx=max(45.0, 0.06 * w)
  vertLines.sort(key=lambda t: t[4])
  clusteredVert=[]
  for seg in vertLines:
    if not clusteredVert or abs(seg[4] - clusteredVert[-1][4]) > minGapPx:
      clusteredVert.append(seg)
  clusteredVert=[(s[0], s[1], s[2], s[3]) for s in clusteredVert]

  horizLines.sort(key=lambda t: (t[1] + t[3]) / 2.0)
  clusteredHoriz=[]
  for seg in horizLines:
    my=(seg[1] + seg[3]) / 2.0
    if not clusteredHoriz or abs(my - ((clusteredHoriz[-1][1] + clusteredHoriz[-1][3]) / 2.0)) > 25:
      clusteredHoriz.append(seg)

  return clusteredVert, clusteredHoriz, lineMask


def estimateHomographyFromLines(imgBgr, minLines=4):
  vertLines, horizLines, _=detectYardLinesAndSidelines(imgBgr, minLines=minLines)
  if len(vertLines) < minLines:
    return None, f"Too few yard lines detected ({len(vertLines)} < {minLines})", vertLines, horizLines

  # Use raw green field bounds for top/bottom sidelines
  hsv=cv2.cvtColor(imgBgr, cv2.COLOR_BGR2HSV)
  rawGreen=cv2.inRange(hsv, np.array([28, 35, 35]), np.array([95, 255, 255]))
  h, w=imgBgr.shape[:2]
  rowGreen=np.mean(rawGreen > 0, axis=1)
  greenRows=np.where(rowGreen > 0.55)[0]
  if len(greenRows) > 10:
    topY=float(greenRows[0])
    botY=float(greenRows[-1])
  else:
    topY=0.14 * h
    botY=0.82 * h

  midY=0.5 * (topY + botY)
  # Project each vertical segment to topY and botY, filter by consistent perspective slope
  projLines=[]
  for (x1, y1, x2, y2) in vertLines:
    if abs(y2 - y1) < 10:
      continue
    dxdy=(x2 - x1) / float(y2 - y1)
    topX=x1 + (topY - y1) * dxdy
    botX=x1 + (botY - y1) * dxdy
    midX=x1 + (midY - y1) * dxdy
    projLines.append((topX, botX, midX, dxdy))

  if len(projLines) < minLines:
    return None, f"Too few valid yard lines ({len(projLines)} < {minLines})", vertLines, horizLines

  projLines.sort(key=lambda t: t[2])
  # Deduplicate by midX using median spacing to avoid double-counted lines
  diffs=[projLines[i+1][2] - projLines[i][2] for i in range(len(projLines)-1)]
  medGap=float(np.median(diffs)) if diffs else 80.0
  minSpacing=max(45.0, 0.65 * medGap)
  cleanLines=[projLines[0]]
  for item in projLines[1:]:
    if item[2] - cleanLines[-1][2] >= minSpacing:
      cleanLines.append(item)

  if len(cleanLines) < minLines:
    return None, f"Too few spaced yard lines ({len(cleanLines)} < {minLines})", vertLines, horizLines

  # Estimate 5-yard steps using median gap at midY
  cleanDiffs=[cleanLines[i+1][2] - cleanLines[i][2] for i in range(len(cleanLines)-1)]
  stepPx=float(np.median(cleanDiffs)) if cleanDiffs else 100.0

  imgPts=[]
  fieldPts=[]
  curYard=50.0
  for i, (topX, botX, midX, _) in enumerate(cleanLines):
    if i > 0:
      nSteps=max(1, int(round((midX - cleanLines[i-1][2]) / max(20.0, stepPx))))
      curYard += nSteps * 5.0
    imgPts.append([topX, topY])
    fieldPts.append([curYard, 42.0])
    imgPts.append([botX, botY])
    fieldPts.append([curYard, 10.0])

  H=computeFieldHomography(imgPts, fieldPts)
  return H, None, vertLines, horizLines


def clusterJerseyTeamsWithMargins(imgBgr, boxes, fieldPts, lowMarginThresh=0.12):
  if len(boxes) < 2:
    n=len(boxes)
    return np.ones(n, dtype=bool), np.zeros(n, dtype=np.float32), np.ones(n, dtype=bool)

  hsvImg=cv2.cvtColor(imgBgr, cv2.COLOR_BGR2HSV)
  labImg=cv2.cvtColor(imgBgr, cv2.COLOR_BGR2LAB)
  greenMask=cv2.inRange(hsvImg, np.array([28, 30, 30]), np.array([95, 255, 255]))

  colors=[]
  for (x1, y1, x2, y2) in boxes:
    bh=max(1, y2 - y1)
    bw=max(1, x2 - x1)
    cy1=max(0, int(y1 + 0.22*bh))
    cy2=min(imgBgr.shape[0], int(y1 + 0.52*bh))
    cx1=max(0, int(x1 + 0.28*bw))
    cx2=min(imgBgr.shape[1], int(x1 + 0.72*bw))
    cropLab=labImg[cy1:cy2, cx1:cx2]
    cropGreen=greenMask[cy1:cy2, cx1:cx2]
    if cropLab.size == 0:
      colors.append([128.0, 128.0, 128.0])
    else:
      fgMask=(cropGreen == 0)
      if np.sum(fgMask) >= 6:
        fgPixels=cropLab[fgMask][:, 0:3]
      else:
        fgPixels=cropLab.reshape(-1, 3)[:, 0:3]
      colors.append(np.median(fgPixels, axis=0))

  colorsArr=np.array(colors, dtype=np.float32)
  km=KMeans(n_clusters=2, n_init=10, random_state=42)
  labels=km.fit_predict(colorsArr)
  c0, c1=km.cluster_centers_[0], km.cluster_centers_[1]

  # Full 3-channel Lab Euclidean distance separates white vs black cleanly
  d0=np.linalg.norm(colorsArr - c0, axis=1)
  d1=np.linalg.norm(colorsArr - c1, axis=1)
  rawMargin=d1 - d0
  margins=(np.abs(d1 - d0) / (d1 + d0 + 1e-6)).astype(np.float32)
  isLowMargin=(margins < float(lowMarginThresh))

  # Only rebalance if a cluster exceeds 11 players
  if np.sum(labels == 0) > 11:
    order=np.argsort(-rawMargin)
    labels=np.ones(len(boxes), dtype=int)
    labels[order[:11]]=0
  elif np.sum(labels == 1) > 11:
    order=np.argsort(rawMargin)
    labels=np.zeros(len(boxes), dtype=int)
    labels[order[:11]]=1

  # Deepest player from global median X is typically a safety on defense
  medX=float(np.median(fieldPts[:, 0]))
  maxDist0=float(np.max(np.abs(fieldPts[labels == 0, 0] - medX))) if np.any(labels == 0) else 0.0
  maxDist1=float(np.max(np.abs(fieldPts[labels == 1, 0] - medX))) if np.any(labels == 1) else 0.0
  defCluster=0 if maxDist0 >= maxDist1 else 1
  isOff=(labels != defCluster)
  return isOff, margins, isLowMargin


def clusterJerseyTeams(imgBgr, boxes, fieldPts):
  isOff, _, _=clusterJerseyTeamsWithMargins(imgBgr, boxes, fieldPts)
  return isOff


def detectPlayersYolo(imgBgr, modelPath="models/gridiron_yolov8.pt", conf=0.25):
  from ultralytics import YOLO
  actualPath=modelPath if os.path.exists(modelPath) else "yolov8n.pt"
  model=YOLO(actualPath)
  isGridiron=("gridiron" in os.path.basename(actualPath).lower())
  if isGridiron:
    preds=model.predict(imgBgr, conf=conf, imgsz=1280, iou=0.45, agnostic_nms=True, verbose=False)
  else:
    preds=model.predict(imgBgr, conf=min(conf, 0.15), imgsz=1280, iou=0.45, agnostic_nms=True, classes=[0], verbose=False)

  boxes=[]
  clsNames=[]
  if preds and len(preds) > 0 and preds[0].boxes is not None:
    xyxy=preds[0].boxes.xyxy.cpu().numpy()
    clss=preds[0].boxes.cls.cpu().numpy()
    names=preds[0].names
    for b, c in zip(xyxy, clss):
      cname=str(names[int(c)])
      if cname == "ref":
        continue
      boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
      clsNames.append(cname)
  return boxes, clsNames


def detectPlayersColorFallback(imgBgr):
  # fallback for synthetic top-down renders where YOLO person detector may not fire
  hsv=cv2.cvtColor(imgBgr, cv2.COLOR_BGR2HSV)
  greenMask=cv2.inRange(hsv, np.array([30, 35, 35]), np.array([95, 255, 255]))
  whiteMask=cv2.inRange(hsv, np.array([0, 0, 195]), np.array([180, 50, 255]))
  nonField=cv2.bitwise_not(cv2.bitwise_or(greenMask, whiteMask))
  kernel=np.ones((3, 3), np.uint8)
  clean=cv2.morphologyEx(nonField, cv2.MORPH_OPEN, kernel)
  contours, _=cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  boxes=[]
  for c in contours:
    area=cv2.contourArea(c)
    if 60 <= area <= 8000:
      x, y, w, h=cv2.boundingRect(c)
      if w > 22:
        nSplit=max(2, int(round(w / 14.0)))
        step=w / float(nSplit)
        for i in range(nSplit):
          sx=int(x + i*step)
          ex=int(x + (i + 1)*step)
          boxes.append((sx, y, ex, y + h))
      else:
        boxes.append((x, y, x + w, y + h))
  return boxes


def drawDebugOverlay(imgBgr, boxes, isOff, vertLines, horizLines, errMsg=None, quietStyle=False):
  vis=imgBgr.copy()
  vCol=(165, 175, 165) if quietStyle else (0, 255, 255)
  hCol=(180, 185, 180) if quietStyle else (255, 255, 0)
  lineThick=1 if quietStyle else 2
  for (x1, y1, x2, y2) in vertLines:
    cv2.line(vis, (x1, y1), (x2, y2), vCol, lineThick)
  for (x1, y1, x2, y2) in horizLines:
    cv2.line(vis, (x1, y1), (x2, y2), hCol, lineThick)

  offCol=(185, 125, 70) if quietStyle else (255, 160, 0)
  defCol=(85, 90, 190) if quietStyle else (0, 60, 255)
  boxThick=1 if quietStyle else 2
  fontScale=0.35 if quietStyle else 0.4

  for idx, (x1, y1, x2, y2) in enumerate(boxes):
    color=offCol if (isOff is not None and isOff[idx]) else defCol
    label="OFF" if (isOff is not None and isOff[idx]) else "DEF"
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, boxThick)
    cv2.putText(vis, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, fontScale, color, 1)

  if errMsg:
    cv2.putText(vis, f"ERROR: {errMsg}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
  return vis


def filterOnFieldBoxes(boxes, imgBgr, clsNames=None):
  hsv=cv2.cvtColor(imgBgr, cv2.COLOR_BGR2HSV)
  rawGreen=cv2.inRange(hsv, np.array([28, 35, 35]), np.array([95, 255, 255]))
  h, w=rawGreen.shape[:2]
  rowGreen=np.mean(rawGreen > 0, axis=1)
  greenRows=np.where(rowGreen > 0.55)[0]
  if len(greenRows) == 0:
    return (boxes, clsNames) if clsNames is not None else boxes
  topBound=int(greenRows[0]) + 28
  botBound=int(greenRows[-1]) - 10
  filtered=[]
  filteredCls=[]
  for i, (x1, y1, x2, y2) in enumerate(boxes):
    fy=int(np.clip(y2 - 2, 0, h - 1))
    if topBound < fy < botBound and y1 > int(greenRows[0]):
      filtered.append((x1, y1, x2, y2))
      if clsNames is not None:
        filteredCls.append(clsNames[i])
  if clsNames is not None:
    return filtered, filteredCls
  return filtered


def runVisionPipeline(imgBgr, cfgP3, allowSyntheticFallback=True, overlayOutPath=None, quietStyle=False):
  H, lineErr, vertLines, horizLines=estimateHomographyFromLines(imgBgr, minLines=cfgP3["minLines"])
  if lineErr is not None:
    overlay=drawDebugOverlay(imgBgr, [], None, vertLines, horizLines, errMsg=lineErr, quietStyle=quietStyle)
    if overlayOutPath:
      os.makedirs(os.path.dirname(overlayOutPath), exist_ok=True)
      cv2.imwrite(overlayOutPath, overlay)
    return {"ok": False, "error": lineErr, "overlay": overlay}

  usedFallback=False
  clsNames=[]
  try:
    boxes, clsNames=detectPlayersYolo(imgBgr, modelPath=cfgP3["detectorModel"], conf=float(cfgP3.get("confThreshold", 0.25)))
    boxes, clsNames=filterOnFieldBoxes(boxes, imgBgr, clsNames)
  except Exception:
    boxes=[]
    clsNames=[]

  if len(boxes) < cfgP3["minPlayers"] and allowSyntheticFallback:
    fbBoxes=detectPlayersColorFallback(imgBgr)
    if len(fbBoxes) >= len(boxes):
      boxes=fbBoxes
      clsNames=[]
      usedFallback=True

  if len(boxes) < cfgP3["minPlayers"]:
    err=f"Too few players detected ({len(boxes)} < {cfgP3['minPlayers']})"
    overlay=drawDebugOverlay(imgBgr, boxes, None, vertLines, horizLines, errMsg=err, quietStyle=quietStyle)
    if overlayOutPath:
      os.makedirs(os.path.dirname(overlayOutPath), exist_ok=True)
      cv2.imwrite(overlayOutPath, overlay)
    return {"ok": False, "error": err, "overlay": overlay}

  feetPts=np.array([[(x1 + x2) / 2.0, float(y2)] for (x1, y1, x2, y2) in boxes], dtype=np.float32)
  fieldPts=projectPointsToField(feetPts, H)
  isOff=clusterJerseyTeams(imgBgr, boxes, fieldPts)

  # If gridiron classes are available, align cluster polarity with offense/defense class majority
  offClasses={"oline", "qb", "running_back", "tight_end", "wide_receiver"}
  if clsNames and len(clsNames) == len(isOff):
    offVotesClusterTrue=sum(1 for c, o in zip(clsNames, isOff) if o and c in offClasses)
    offVotesClusterFalse=sum(1 for c, o in zip(clsNames, isOff) if (not o) and c in offClasses)
    if offVotesClusterFalse > offVotesClusterTrue:
      isOff=~isOff

  # center on estimated LOS (median offense x + 1.0 yard)
  offRaw=fieldPts[isOff]
  defRaw=fieldPts[~isOff]
  losX=float(np.median(offRaw[:, 0])) + 1.0 if len(offRaw) > 0 else 60.0
  losY=26.666
  offNorm=np.column_stack([offRaw[:, 0] - losX, offRaw[:, 1] - losY])
  defNorm=np.column_stack([defRaw[:, 0] - losX, defRaw[:, 1] - losY])

  overlay=drawDebugOverlay(imgBgr, boxes, isOff, vertLines, horizLines, quietStyle=quietStyle)
  if overlayOutPath:
    os.makedirs(os.path.dirname(overlayOutPath), exist_ok=True)
    cv2.imwrite(overlayOutPath, overlay)

  return {
    "ok": True,
    "offCoords": offNorm,
    "defCoords": defNorm,
    "nPlayers": len(boxes),
    "nLines": len(vertLines),
    "usedFallback": usedFallback,
    "overlay": overlay,
  }


def renderSyntheticFieldImage(offCoords, defCoords, outPath=None, width=1280, height=720):
  img=np.zeros((height, width, 3), dtype=np.uint8)
  img[:, :]=(38, 122, 48)  # turf green BGR

  # perspective-free clean field view mapping relX in [-18, 28], relY in [-28, 28]
  def toPx(rx, ry):
    px=int((rx + 18.0) / 46.0 * (width - 120) + 60)
    py=int((ry + 28.0) / 56.0 * (height - 100) + 50)
    return px, py

  # sidelines
  topL, topR=toPx(-18.0, -26.6), toPx(28.0, -26.6)
  botL, botR=toPx(-18.0, 26.6), toPx(28.0, 26.6)
  cv2.line(img, topL, topR, (255, 255, 255), 3)
  cv2.line(img, botL, botR, (255, 255, 255), 3)

  # yard lines every 5 yards
  for yx in range(-15, 26, 5):
    p1=toPx(yx, -26.6)
    p2=toPx(yx, 26.6)
    cv2.line(img, p1, p2, (255, 255, 255), 2)

  # hash marks
  for yx in range(-15, 26, 1):
    for hy in [-3.1, 3.1]:
      p1=toPx(yx, hy - 0.3)
      p2=toPx(yx, hy + 0.3)
      cv2.line(img, p1, p2, (255, 255, 255), 1)

  # draw players: offense = #467db9 (BGR 185, 125, 70), defense = #be5a55 (BGR 85, 90, 190)
  for rx, ry in offCoords:
    px, py=toPx(rx, ry)
    cv2.rectangle(img, (px - 7, py - 12), (px + 7, py + 12), (185, 125, 70), -1)
    cv2.circle(img, (px, py - 14), 5, (200, 220, 255), -1)

  for rx, ry in defCoords:
    px, py=toPx(rx, ry)
    cv2.rectangle(img, (px - 7, py - 12), (px + 7, py + 12), (85, 90, 190), -1)
    cv2.circle(img, (px, py - 14), 5, (200, 220, 255), -1)

  if outPath:
    os.makedirs(os.path.dirname(outPath), exist_ok=True)
    cv2.imwrite(outPath, img)
  return img
