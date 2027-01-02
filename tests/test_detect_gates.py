import os
import cv2
import numpy as np
from src.phase3Vision import clusterJerseyTeamsWithMargins
from src.pipeline.detect import detectPlayersStage, nmsBoxes
from src.pipeline.ingest import maskBroadcastOverlays


def testFullLabSeparatesWhiteVsBlackJerseys():
  h, w=400, 800
  img=np.full((h, w, 3), (38, 122, 48), dtype=np.uint8)  # green turf BGR
  boxes=[]
  fieldPts=[]
  # 5 white jerseys on the left
  for i in range(5):
    x1=80 + i * 50
    y1=140
    x2=x1 + 30
    y2=220
    cv2.rectangle(img, (x1, y1), (x2, y2), (245, 245, 245), -1)
    boxes.append((x1, y1, x2, y2))
    fieldPts.append([float(x1 + 15) / 10.0, 20.0])
  # 5 black jerseys on the right
  for i in range(5):
    x1=460 + i * 50
    y1=140
    x2=x1 + 30
    y2=220
    cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), -1)
    boxes.append((x1, y1, x2, y2))
    fieldPts.append([float(x1 + 15) / 10.0, 20.0])

  isOff, margins, isLowMargin=clusterJerseyTeamsWithMargins(
    img, boxes, np.array(fieldPts, dtype=np.float32)
  )
  assert len(isOff) == 10
  assert int(np.sum(isOff)) == 5
  assert int(np.sum(~isOff)) == 5
  assert np.all(isOff[:5] == isOff[0])
  assert np.all(isOff[5:] == (~isOff[0]))
  assert float(np.mean(margins)) > 0.7
  assert int(np.sum(isLowMargin)) == 0


def testMaskBroadcastOverlaysPreservesOriginal():
  img=np.full((200, 300, 3), 120, dtype=np.uint8)
  orig=img.copy()
  masked, meta=maskBroadcastOverlays(img)
  cutoff=int(200 * 0.85)
  assert np.array_equal(img, orig)
  assert meta["maskedRows"] == 30
  assert np.all(masked[cutoff:, :, :] == 0)
  assert np.all(masked[:cutoff, :, :] == 120)


def testClassAwareNmsPreservesOverlapAcrossClasses():
  boxes=[(100, 100, 140, 200), (100, 100, 140, 200)]
  scores=[0.9, 0.7]
  keepDiff=nmsBoxes(boxes, scores, iouThresh=0.45, clsIds=[0, 1])
  assert sorted(keepDiff) == [0, 1]
  keepSame=nmsBoxes(boxes, scores, iouThresh=0.45, clsIds=[0, 0])
  assert keepSame == [0]


def testDetectReturnsStageAttribution():
  cfgP3={"detectorModel": "models/gridiron_yolov8.pt", "setADetectorModel": "models/setA_detector.pt", "minPlayers": 10}
  requiredKeys={"stageUsed", "modelIdentity", "degraded", "qualityGate", "meanConf", "minConf"}

  blank=np.zeros((480, 640, 3), dtype=np.uint8)
  blankRes=detectPlayersStage(blank, cfgP3)
  assert blankRes["ok"] is False
  assert requiredKeys.issubset(blankRes.keys())

  samplePath=os.path.join("samples", "play_01.png")
  if os.path.exists(samplePath):
    img=cv2.imread(samplePath)
    res=detectPlayersStage(img, cfgP3)
    assert requiredKeys.issubset(res.keys())
