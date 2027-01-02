import os
import cv2
import numpy as np


def ingestImage(imageBytes=None, filePath=None, minWidth=160, minHeight=120):
  imgBgr=None
  if imageBytes is not None:
    arr=np.frombuffer(imageBytes, dtype=np.uint8)
    imgBgr=cv2.imdecode(arr, cv2.IMREAD_COLOR)
  elif filePath and os.path.exists(filePath):
    imgBgr=cv2.imread(filePath)

  if imgBgr is None or imgBgr.size == 0:
    return {
      "ok": False,
      "error": "Could not decode image.",
      "imgBgr": None,
      "width": 0,
      "height": 0,
      "channels": 0,
      "confidence": 0.0,
    }

  h, w=imgBgr.shape[:2]
  channels=int(imgBgr.shape[2]) if imgBgr.ndim == 3 else 1
  if h < int(minHeight) or w < int(minWidth):
    return {
      "ok": False,
      "error": "Image resolution is too small.",
      "imgBgr": None,
      "width": w,
      "height": h,
      "channels": channels,
      "confidence": 0.0,
    }

  return {
    "ok": True,
    "imgBgr": imgBgr,
    "width": w,
    "height": h,
    "channels": channels,
    "confidence": 1.0,
  }


def maskBroadcastOverlays(imgBgr, bottomFrac=0.15):
  frac=max(0.0, min(float(bottomFrac), 1.0))
  masked=imgBgr.copy()
  h=masked.shape[0]
  maskedRows=int(round(h * frac))
  if maskedRows > 0:
    masked[h - maskedRows:h, :]=0
  maskMeta={
    "bottomFrac": frac,
    "maskedRows": maskedRows,
    "version": "bottom-band-v1",
  }
  return masked, maskMeta
