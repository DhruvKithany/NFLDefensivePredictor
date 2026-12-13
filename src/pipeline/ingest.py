import os
import cv2
import numpy as np


def ingestImage(imageBytes=None, filePath=None):
  imgBgr=None
  if imageBytes is not None:
    arr=np.frombuffer(imageBytes, dtype=np.uint8)
    imgBgr=cv2.imdecode(arr, cv2.IMREAD_COLOR)
  elif filePath and os.path.exists(filePath):
    imgBgr=cv2.imread(filePath)

  if imgBgr is None or imgBgr.size == 0:
    return {"ok": False, "error": "Could not decode image.", "imgBgr": None, "confidence": 0.0}

  h, w=imgBgr.shape[:2]
  if h < 120 or w < 160:
    return {"ok": False, "error": "Image resolution is too small.", "imgBgr": None, "confidence": 0.0}

  return {"ok": True, "imgBgr": imgBgr, "width": w, "height": h, "confidence": 1.0}
