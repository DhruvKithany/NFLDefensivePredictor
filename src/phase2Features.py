import numpy as np
import pandas as pd


def normalizePlayCoords(xArr, yArr, playDirection, ballX, ballY, fieldLen=120.0, fieldWid=53.333):
  if playDirection == "left":
    nx=fieldLen - xArr
    ny=fieldWid - yArr
    nbx=fieldLen - ballX
    nby=fieldWid - ballY
  else:
    nx=xArr
    ny=yArr
    nbx=ballX
    nby=ballY
  return nx - nbx, ny - nby


def applyPositionAugmentation(offCoords, defCoords, rng, noiseStd=1.4, dropoutProb=0.20, farDist=16.0, losDropProb=0.0):
  oC=offCoords.copy()
  dC=defCoords.copy()
  if len(oC) > 0:
    oC=oC + rng.normal(0.0, noiseStd, size=oC.shape)
    dists=np.hypot(oC[:, 0], oC[:, 1])
    inLos=(np.abs(oC[:, 0]) < 3.0) & (np.abs(oC[:, 1]) < 5.0)
    keep=((dists < farDist) | (rng.random(len(oC)) >= dropoutProb)) & ((~inLos) | (rng.random(len(oC)) >= losDropProb))
    if np.sum(keep) >= 5:
      oC=oC[keep]
  if len(dC) > 0:
    dC=dC + rng.normal(0.0, noiseStd, size=dC.shape)
    dists=np.hypot(dC[:, 0], dC[:, 1])
    inLos=(np.abs(dC[:, 0]) < 3.5) & (np.abs(dC[:, 1]) < 5.5)
    keep=((dists < farDist) | (rng.random(len(dC)) >= dropoutProb)) & ((~inLos) | (rng.random(len(dC)) >= losDropProb))
    if np.sum(keep) >= 5:
      dC=dC[keep]
  return oC, dC


def extractPositionFeatures(offCoords, defCoords):
  feats={}

  # Offensive line group vs skill players
  if len(offCoords) > 0:
    olMask=(offCoords[:, 0] >= -2.5) & (np.abs(offCoords[:, 1]) <= 5.5)
    ol=offCoords[olMask]
    skill=offCoords[~olMask]
  else:
    ol=np.zeros((0, 2))
    skill=np.zeros((0, 2))

  feats["olCount"]=float(len(ol))
  feats["olMeanX"]=float(np.mean(ol[:, 0])) if len(ol) > 0 else -1.0
  feats["olWidthY"]=float(np.max(ol[:, 1]) - np.min(ol[:, 1])) if len(ol) > 1 else 0.0
  feats["olStdY"]=float(np.std(ol[:, 1])) if len(ol) > 1 else 0.0

  # Canonical sorted offensive skill slots (by relY, then relX)
  if len(skill) > 0:
    order=np.lexsort((skill[:, 0], skill[:, 1]))
    skill=skill[order]
  for i in range(6):
    if i < len(skill):
      feats[f"offSkillX_{i}"]=float(skill[i, 0])
      feats[f"offSkillY_{i}"]=float(skill[i, 1])
    else:
      feats[f"offSkillX_{i}"]=np.nan
      feats[f"offSkillY_{i}"]=np.nan

  if len(offCoords) > 0:
    clampedY=np.clip(offCoords[:, 1], -26.6, 26.6)
    feats["offMaxSplitLeft"]=float(np.min(clampedY))
    feats["offMaxSplitRight"]=float(np.max(clampedY))
    feats["offSpreadWidth"]=min(53.3, feats["offMaxSplitRight"] - feats["offMaxSplitLeft"])
    feats["offBackfieldCount"]=float(np.sum(offCoords[:, 0] < -3.0))
  else:
    feats["offMaxSplitLeft"]=0.0
    feats["offMaxSplitRight"]=0.0
    feats["offSpreadWidth"]=0.0
    feats["offBackfieldCount"]=0.0

  # Defensive line group vs LB/DB slots
  if len(defCoords) > 0:
    dlMask=(defCoords[:, 0] <= 2.5) & (np.abs(defCoords[:, 1]) <= 6.0)
    dl=defCoords[dlMask]
    back=defCoords[~dlMask]
  else:
    dl=np.zeros((0, 2))
    back=np.zeros((0, 2))

  feats["dlCount"]=float(len(dl))
  feats["dlMeanX"]=float(np.mean(dl[:, 0])) if len(dl) > 0 else 1.2
  feats["dlWidthY"]=float(np.max(dl[:, 1]) - np.min(dl[:, 1])) if len(dl) > 1 else 0.0
  feats["dlStdY"]=float(np.std(dl[:, 1])) if len(dl) > 1 else 0.0

  # Canonical sorted defensive back/LB slots (by relX, then relY)
  if len(back) > 0:
    order=np.lexsort((back[:, 1], back[:, 0]))
    back=back[order]
  for i in range(8):
    if i < len(back):
      feats[f"defBackX_{i}"]=float(back[i, 0])
      feats[f"defBackY_{i}"]=float(back[i, 1])
    else:
      feats[f"defBackX_{i}"]=np.nan
      feats[f"defBackY_{i}"]=np.nan

  if len(defCoords) > 0:
    boxMask=(defCoords[:, 0] <= 5.0) & (np.abs(defCoords[:, 1]) <= 6.5)
    feats["boxCount"]=float(np.sum(boxMask))
    sortedX=np.sort(defCoords[:, 0])
    feats["safetyDepthMax"]=float(sortedX[-1])
    feats["safetyDepthMean2"]=float(np.mean(sortedX[-2:])) if len(sortedX) >= 2 else float(sortedX[-1])
    feats["deepCount8"]=float(np.sum(defCoords[:, 0] >= 8.0))
    feats["deepCount10"]=float(np.sum(defCoords[:, 0] >= 10.0))
    feats["cbWidthLeft"]=float(np.min(defCoords[:, 1]))
    feats["cbWidthRight"]=float(np.max(defCoords[:, 1]))
    feats["defWidthTotal"]=feats["cbWidthRight"] - feats["cbWidthLeft"]
    feats["defAvgDepth"]=float(np.mean(defCoords[:, 0]))
    feats["defStdDepth"]=float(np.std(defCoords[:, 0]))
  else:
    for k in [
      "boxCount", "safetyDepthMax", "safetyDepthMean2", "deepCount8",
      "deepCount10", "cbWidthLeft", "cbWidthRight", "defWidthTotal",
      "defAvgDepth", "defStdDepth"
    ]:
      feats[k]=0.0

  return feats


def deriveShellLabel(covSeries):
  cov=covSeries.fillna("Other").astype(str)
  singleHigh={
    "Cover-1", "Cover-1 Double", "Cover-3", "Cover-3 Seam",
    "Cover-3 Cloud Left", "Cover-3 Cloud Right", "Cover-3 Double Cloud"
  }
  twoHigh={"Cover-2", "Quarters", "Cover 6-Left", "Cover-6 Right", "2-Man"}
  out=[]
  for c in cov:
    if c in singleHigh:
      out.append("Single-High")
    elif c in twoHigh:
      out.append("Two-High")
    else:
      out.append("Other")
  return pd.Series(out, index=covSeries.index)


def deriveFrontLabel(dlCount, boxCount):
  if dlCount >= 5:
    return "5-Down"
  elif dlCount == 4:
    return "4-Down"
  else:
    return "3-Down"
