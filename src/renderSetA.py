import argparse
import json
import os
import cv2
import numpy as np
import pandas as pd
from src.configLoader import loadConfig, setSeeds
from src.sampleGenerator import getStrict11v11Plays
from src.utils import splitByGame


def sampleRandomHomography(rng, width, height):
  # Field window: relX in [-16, 24], relY in [-24, 24]
  srcPts=np.array([
    [-10.0, -15.0],
    [15.0, -15.0],
    [15.0, 15.0],
    [-10.0, 15.0],
  ], dtype=np.float32)

  camType=rng.choice(["sideline_high", "sideline_low", "oblique", "endzone"], p=[0.35, 0.30, 0.25, 0.10])
  if camType == "endzone":
    # rotate 90 deg so offense moves bottom-to-top
    dstPts=np.array([
      [width * rng.uniform(0.24, 0.30), height * rng.uniform(0.68, 0.78)],
      [width * rng.uniform(0.32, 0.38), height * rng.uniform(0.22, 0.30)],
      [width * rng.uniform(0.62, 0.68), height * rng.uniform(0.22, 0.30)],
      [width * rng.uniform(0.70, 0.76), height * rng.uniform(0.68, 0.78)],
    ], dtype=np.float32)
  elif camType == "sideline_low":
    dstPts=np.array([
      [width * rng.uniform(0.20, 0.28), height * rng.uniform(0.20, 0.28)],
      [width * rng.uniform(0.72, 0.80), height * rng.uniform(0.20, 0.28)],
      [width * rng.uniform(0.82, 0.90), height * rng.uniform(0.74, 0.84)],
      [width * rng.uniform(0.10, 0.18), height * rng.uniform(0.74, 0.84)],
    ], dtype=np.float32)
  elif camType == "oblique":
    dstPts=np.array([
      [width * rng.uniform(0.22, 0.32), height * rng.uniform(0.18, 0.28)],
      [width * rng.uniform(0.74, 0.84), height * rng.uniform(0.24, 0.34)],
      [width * rng.uniform(0.76, 0.86), height * rng.uniform(0.76, 0.86)],
      [width * rng.uniform(0.12, 0.22), height * rng.uniform(0.70, 0.80)],
    ], dtype=np.float32)
  else:
    dstPts=np.array([
      [width * rng.uniform(0.18, 0.24), height * rng.uniform(0.18, 0.24)],
      [width * rng.uniform(0.76, 0.82), height * rng.uniform(0.18, 0.24)],
      [width * rng.uniform(0.80, 0.86), height * rng.uniform(0.76, 0.82)],
      [width * rng.uniform(0.14, 0.20), height * rng.uniform(0.76, 0.82)],
    ], dtype=np.float32)

  H=cv2.getPerspectiveTransform(srcPts, dstPts)
  return H, srcPts, dstPts


def projectPts(pts, H):
  arr=np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
  out=cv2.perspectiveTransform(arr, H)
  return out.reshape(-1, 2)


def renderAugmentedPlay(playRec, rng, outImgPath, outLabelPath, width=960, height=540):
  # Turf base with subtle mowing stripes and grain
  baseG=int(rng.integers(95, 138))
  baseR=int(baseG * rng.uniform(0.30, 0.45))
  baseB=int(baseG * rng.uniform(0.28, 0.44))
  img=np.full((height, width, 3), (baseB, baseG, baseR), dtype=np.uint8)

  H, kpField, kpImg=sampleRandomHomography(rng, width, height)

  # Mowing stripes
  for sIdx, yx in enumerate(range(-20, 31, 5)):
    if sIdx % 2 == 0:
      poly=projectPts([[yx, -26.6], [yx + 5, -26.6], [yx + 5, 26.6], [yx, 26.6]], H).astype(np.int32)
      overlay=img.copy()
      cv2.fillPoly(overlay, [poly], (max(0, baseB - 6), max(0, baseG - 10), max(0, baseR - 5)))
      img=cv2.addWeighted(overlay, 0.4, img, 0.6, 0)

  # Yard lines and hash marks
  lineGray=int(rng.integers(210, 250))
  lineCol=(lineGray, lineGray, lineGray)
  for yx in range(-15, 26, 5):
    pts=projectPts([[yx, -26.6], [yx, 26.6]], H).astype(np.int32)
    cv2.line(img, tuple(pts[0]), tuple(pts[1]), lineCol, int(rng.choice([1, 2])))
  for yx in range(-15, 26, 1):
    for hy in [-3.1, 3.1]:
      pts=projectPts([[yx, hy - 0.3], [yx, hy + 0.3]], H).astype(np.int32)
      cv2.line(img, tuple(pts[0]), tuple(pts[1]), lineCol, 1)

  # Distinct jersey colors (BGR)
  palette=[
    (235, 235, 235), (30, 75, 220), (190, 60, 20), (30, 140, 40),
    (35, 190, 230), (35, 35, 45), (140, 40, 120)
  ]
  idx0, idx1=rng.choice(len(palette), size=2, replace=False)
  offCol=palette[idx0]
  defCol=palette[idx1]
  helmetOff=palette[int(rng.integers(0, len(palette)))]
  helmetDef=palette[int(rng.integers(0, len(palette)))]

  allPlayers=[]
  for p in playRec["offense"]:
    allPlayers.append((0, p["relX"], p["relY"], offCol, helmetOff))
  for p in playRec["defense"]:
    allPlayers.append((1, p["relX"], p["relY"], defCol, helmetDef))

  # Sort back-to-front by screen Y for natural occlusion
  projFeet=projectPts([[p[1], p[2]] for p in allPlayers], H)
  order=np.argsort(projFeet[:, 1])

  yoloLines=[]
  scaleFactor=rng.uniform(0.85, 1.18)
  for idx in order:
    clsId, rx, ry, jCol, hCol=allPlayers[idx]
    fx, fy=float(projFeet[idx, 0]), float(projFeet[idx, 1])
    if fx < 8 or fx > width - 8 or fy < 16 or fy > height - 4:
      continue
    # Perspective height based on vertical position
    pH=int(np.clip((18.0 + 26.0 * (fy / float(height))) * scaleFactor, 16, 48))
    pW=int(max(8, pH * 0.45))

    x1=int(fx - pW / 2)
    y1=int(fy - pH)
    x2=int(fx + pW / 2)
    y2=int(fy)

    # Draw pants, jersey, helmet
    cv2.rectangle(img, (x1 + 1, int(y1 + 0.55 * pH)), (x2 - 1, y2), (230, 230, 230), -1)
    cv2.rectangle(img, (x1, int(y1 + 0.22 * pH)), (x2, int(y1 + 0.60 * pH)), jCol, -1)
    cv2.circle(img, (int(fx), int(y1 + 0.14 * pH)), max(3, int(pW * 0.34)), hCol, -1)

    cxNorm=np.clip(((x1 + x2) / 2.0) / width, 0.0, 1.0)
    cyNorm=np.clip(((y1 + y2) / 2.0) / height, 0.0, 1.0)
    wNorm=np.clip((x2 - x1) / float(width), 0.005, 1.0)
    hNorm=np.clip((y2 - y1) / float(height), 0.005, 1.0)
    yoloLines.append(f"{clsId} {cxNorm:.6f} {cyNorm:.6f} {wNorm:.6f} {hNorm:.6f}")

  # Lighting, grain, optional motion blur, JPEG compression
  alpha=float(rng.uniform(0.82, 1.18))
  beta=float(rng.uniform(-12, 12))
  img=np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
  if rng.random() < 0.30:
    kSize=int(rng.choice([3, 5]))
    kernel=np.zeros((kSize, kSize), dtype=np.float32)
    kernel[kSize // 2, :]=1.0 / kSize
    img=cv2.filter2D(img, -1, kernel)
  noise=rng.normal(0, 3.5, size=img.shape).astype(np.float32)
  img=np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

  os.makedirs(os.path.dirname(outImgPath), exist_ok=True)
  os.makedirs(os.path.dirname(outLabelPath), exist_ok=True)
  q=int(rng.integers(55, 96))
  cv2.imwrite(outImgPath, img, [cv2.IMWRITE_JPEG_QUALITY, q])
  with open(outLabelPath, "w", encoding="utf-8") as f:
    f.write("\n".join(yoloLines))

  kpNorm=(kpImg / np.array([[width, height]], dtype=np.float32)).reshape(-1).tolist()
  return kpNorm


def buildSetA(cfg, nTrain=1000, nVal=200, nTest=200):
  setSeeds(cfg["seed"])
  rng=np.random.default_rng(cfg["seed"])
  outRoot=os.path.join("data", "rendered")
  os.makedirs(outRoot, exist_ok=True)

  plays=getStrict11v11Plays(cfg["paths"]["rawDir"], cfg["paths"]["snapParquet"])
  playsDf=pd.DataFrame([{"gameId": p["gameId"], "idx": i} for i, p in enumerate(plays)])
  trainDf, valDf, testDf=splitByGame(
    playsDf, gameCol="gameId",
    trainFrac=cfg["data"]["trainFrac"],
    valFrac=cfg["data"]["valFrac"],
    seed=cfg["seed"]
  )

  splits=[
    ("train", trainDf["idx"].tolist(), nTrain),
    ("val", valDf["idx"].tolist(), nVal),
    ("test", testDf["idx"].tolist(), nTest),
  ]

  for splitName, idxList, targetN in splits:
    chosen=rng.choice(idxList, size=min(targetN, len(idxList)), replace=False)
    kpRecords=[]
    for i, pIdx in enumerate(chosen):
      rec=plays[pIdx]
      imgPath=os.path.join(outRoot, "images", splitName, f"{splitName}_{i:05d}.jpg")
      lblPath=os.path.join(outRoot, "labels", splitName, f"{splitName}_{i:05d}.txt")
      kpNorm=renderAugmentedPlay(rec, rng, imgPath, lblPath)
      kpRecords.append({"image": imgPath, "keypoints": kpNorm, "gameId": rec["gameId"], "playId": rec["playId"]})
    with open(os.path.join(outRoot, f"keypoints_{splitName}.json"), "w", encoding="utf-8") as f:
      json.dump(kpRecords, f)
    print(f"Rendered {len(chosen)} {splitName} images.")

  yamlPath=os.path.join(outRoot, "dataset.yaml")
  absRoot=os.path.abspath(outRoot).replace("\\", "/")
  with open(yamlPath, "w", encoding="utf-8") as f:
    f.write(f"path: {absRoot}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 2\nnames: ['offense', 'defense']\n")
  print("Wrote", yamlPath)


def main():
  parser=argparse.ArgumentParser(description="Render Set A synthetic broadcast dataset")
  parser.add_argument("--config", default="config.yaml")
  parser.add_argument("--n-train", type=int, default=1000)
  parser.add_argument("--n-val", type=int, default=200)
  parser.add_argument("--n-test", type=int, default=200)
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  buildSetA(cfg, nTrain=args.n_train, nVal=args.n_val, nTest=args.n_test)


if __name__ == "__main__":
  main()
