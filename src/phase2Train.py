import argparse
import json
import os
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from src.configLoader import loadConfig, setSeeds
from src.phase1Features import buildPhase1Table
from src.phase2Features import (
  applyPositionAugmentation,
  deriveFrontLabel,
  deriveShellLabel,
  extractPositionFeatures,
  normalizePlayCoords,
)
from src.utils import evaluateClassification, splitByGame


def buildPlayCoordIndex(snapParquetPath, playsMetaDf):
  snapDf=pd.read_parquet(snapParquetPath, columns=["gameId", "playId", "club", "playDirection", "x", "y"])
  posMap=playsMetaDf.set_index(["gameId", "playId"])["possessionTeam"].to_dict()

  records={}
  for (gId, pId), grp in snapDf.groupby(["gameId", "playId"], sort=False):
    posTeam=posMap.get((gId, pId))
    if posTeam is None:
      continue
    ballRows=grp[grp["club"] == "football"]
    if len(ballRows) > 0:
      ballX=float(ballRows["x"].iloc[0])
      ballY=float(ballRows["y"].iloc[0])
    else:
      ballX=float(grp["x"].median())
      ballY=26.666
    pDir=str(grp["playDirection"].iloc[0])
    players=grp[grp["club"] != "football"]
    if len(players) < 10:
      continue
    rx, ry=normalizePlayCoords(
      players["x"].values.astype(float),
      players["y"].values.astype(float),
      pDir, ballX, ballY
    )
    isOff=(players["club"].values == posTeam)
    offCoords=np.column_stack([rx[isOff], ry[isOff]])
    defCoords=np.column_stack([rx[~isOff], ry[~isOff]])
    records[(gId, pId)]=(offCoords, defCoords)
  return records


def makeFeatureMatrix(df, coordIndex, rng=None, augment=False, cfgP2=None):
  rows=[]
  validIdx=[]
  for idx, row in df.iterrows():
    key=(row["gameId"], row["playId"])
    if key not in coordIndex:
      continue
    offC, defC=coordIndex[key]
    if augment and rng is not None and cfgP2 is not None:
      offC, defC=applyPositionAugmentation(
        offC, defC, rng,
        noiseStd=cfgP2["posNoiseStd"],
        dropoutProb=cfgP2["farFieldDropoutProb"],
        farDist=cfgP2["farFieldDistYards"],
        losDropProb=0.25
      )
    feats=extractPositionFeatures(offC, defC)
    rows.append(feats)
    validIdx.append(idx)
  featDf=pd.DataFrame(rows, index=validIdx)
  return featDf


def trainLgb(XTrain, yTrain, XVal, yVal, nClasses, cfgP2, seed):
  params={
    "n_estimators": cfgP2["nEstimators"],
    "learning_rate": cfgP2["learningRate"],
    "num_leaves": cfgP2["numLeaves"],
    "min_child_samples": cfgP2["minChildSamples"],
    "random_state": seed,
    "verbose": -1,
    "n_jobs": -1,
  }
  if nClasses == 2:
    params["objective"]="binary"
  else:
    params["objective"]="multiclass"
    params["num_class"]=nClasses
  m=lgb.LGBMClassifier(**params)
  m.fit(XTrain, yTrain, eval_set=[(XVal, yVal)], callbacks=[lgb.early_stopping(30, verbose=False)])
  return m


def trainPhase2(cfg):
  setSeeds(cfg["seed"])
  rng=np.random.default_rng(cfg["seed"])
  modelsDir=cfg["paths"]["modelsDir"]
  os.makedirs(modelsDir, exist_ok=True)

  playsDf=buildPhase1Table(cfg["paths"]["rawDir"])
  playsDf["shellLabel"]=deriveShellLabel(playsDf["pff_passCoverage"])
  coordIndex=buildPlayCoordIndex(cfg["paths"]["snapParquet"], playsDf)

  # compute clean position-derived run targets (boxBucket, frontLabel)
  cleanAllFeats=makeFeatureMatrix(playsDf, coordIndex, augment=False)
  playsDf=playsDf.loc[cleanAllFeats.index].copy()
  playsDf["trueBoxCount"]=cleanAllFeats["boxCount"].values
  playsDf["boxBucket"]=np.where(
    playsDf["trueBoxCount"] <= 6, "Light(<=6)",
    np.where(playsDf["trueBoxCount"] == 7, "Standard(7)", "Heavy(8+)")
  )
  playsDf["frontLabel"]=[
    deriveFrontLabel(dlC, bxC)
    for dlC, bxC in zip(cleanAllFeats["dlCount"].values, cleanAllFeats["boxCount"].values)
  ]

  trainDf, valDf, testDf=splitByGame(
    playsDf, gameCol="gameId",
    trainFrac=cfg["data"]["trainFrac"],
    valFrac=cfg["data"]["valFrac"],
    seed=cfg["seed"]
  )

  XTrainClean=cleanAllFeats.loc[trainDf.index]
  XValClean=cleanAllFeats.loc[valDf.index]
  XTestClean=cleanAllFeats.loc[testDf.index]

  # Build augmented training set and noisy test set
  augParts=[XTrainClean]
  augTargets=[trainDf]
  for _ in range(cfg["phase2"]["augCopies"]):
    augParts.append(makeFeatureMatrix(trainDf, coordIndex, rng=rng, augment=True, cfgP2=cfg["phase2"]))
    augTargets.append(trainDf)
  XTrainAug=pd.concat(augParts, axis=0)
  trainAugDf=pd.concat(augTargets, axis=0)
  XTestNoisy=makeFeatureMatrix(testDf, coordIndex, rng=rng, augment=True, cfgP2=cfg["phase2"])

  featCols=list(XTrainClean.columns)
  results={}
  trainedModels={}

  # Dropback targets: shell, manZoneGroup, coverageGroup, isBlitz
  dropTrainMask=(trainDf["isDropback"] == True)
  dropTrainAugMask=(trainAugDf["isDropback"] == True)
  dropValMask=(valDf["isDropback"] == True)
  dropTestMask=(testDf["isDropback"] == True)

  dropTargets=[
    ("shell", "shellLabel", None),
    ("manZone", "manZoneGroup", None),
    ("coverage", "coverageGroup", None),
    ("blitz", "isBlitz", 2),
  ]

  for name, col, fixedN in dropTargets:
    if fixedN == 2:
      yTrC=trainDf.loc[dropTrainMask, col].values.astype(int)
      yTrA=trainAugDf.loc[dropTrainAugMask, col].values.astype(int)
      yVa=valDf.loc[dropValMask, col].values.astype(int)
      yTe=testDf.loc[dropTestMask, col].values.astype(int)
      classes=["NoBlitz", "Blitz"]
      nCls=2
    else:
      classes=sorted(trainDf.loc[dropTrainMask, col].unique())
      cMap={c: i for i, c in enumerate(classes)}
      yTrC=trainDf.loc[dropTrainMask, col].map(cMap).values
      yTrA=trainAugDf.loc[dropTrainAugMask, col].map(cMap).values
      yVa=valDf.loc[dropValMask, col].map(cMap).values
      yTe=testDf.loc[dropTestMask, col].map(cMap).values
      nCls=len(classes)

    mClean=trainLgb(XTrainClean.loc[dropTrainMask, featCols], yTrC, XValClean.loc[dropValMask, featCols], yVa, nCls, cfg["phase2"], cfg["seed"])
    mAug=trainLgb(XTrainAug.loc[dropTrainAugMask, featCols], yTrA, XValClean.loc[dropValMask, featCols], yVa, nCls, cfg["phase2"], cfg["seed"])

    results[f"{name}_noAug_cleanTest"]=evaluateClassification(yTe, mClean.predict_proba(XTestClean.loc[dropTestMask, featCols]), nClasses=nCls)
    results[f"{name}_noAug_noisyTest"]=evaluateClassification(yTe, mClean.predict_proba(XTestNoisy.loc[dropTestMask, featCols]), nClasses=nCls)
    results[f"{name}_withAug_cleanTest"]=evaluateClassification(yTe, mAug.predict_proba(XTestClean.loc[dropTestMask, featCols]), nClasses=nCls)
    results[f"{name}_withAug_noisyTest"]=evaluateClassification(yTe, mAug.predict_proba(XTestNoisy.loc[dropTestMask, featCols]), nClasses=nCls)
    results[f"{name}_classes"]=classes
    trainedModels[name]={"model": mAug, "classes": classes}

  # Run targets: boxBucket, frontLabel (evaluate on run plays)
  runTrainMask=(trainDf["isPass"] == 0)
  runTrainAugMask=(trainAugDf["isPass"] == 0)
  runValMask=(valDf["isPass"] == 0)
  runTestMask=(testDf["isPass"] == 0)

  for name, col in [("runBox", "boxBucket"), ("runFront", "frontLabel")]:
    classes=sorted(trainDf.loc[runTrainMask, col].unique())
    cMap={c: i for i, c in enumerate(classes)}
    yTrC=trainDf.loc[runTrainMask, col].map(cMap).values
    yTrA=trainAugDf.loc[runTrainAugMask, col].map(cMap).values
    yVa=valDf.loc[runValMask, col].map(cMap).values
    yTe=testDf.loc[runTestMask, col].map(cMap).values
    nCls=len(classes)

    mClean=trainLgb(XTrainClean.loc[runTrainMask, featCols], yTrC, XValClean.loc[runValMask, featCols], yVa, nCls, cfg["phase2"], cfg["seed"])
    mAug=trainLgb(XTrainAug.loc[runTrainAugMask, featCols], yTrA, XValClean.loc[runValMask, featCols], yVa, nCls, cfg["phase2"], cfg["seed"])

    results[f"{name}_noAug_cleanTest"]=evaluateClassification(yTe, mClean.predict_proba(XTestClean.loc[runTestMask, featCols]), nClasses=nCls)
    results[f"{name}_noAug_noisyTest"]=evaluateClassification(yTe, mClean.predict_proba(XTestNoisy.loc[runTestMask, featCols]), nClasses=nCls)
    results[f"{name}_withAug_cleanTest"]=evaluateClassification(yTe, mAug.predict_proba(XTestClean.loc[runTestMask, featCols]), nClasses=nCls)
    results[f"{name}_withAug_noisyTest"]=evaluateClassification(yTe, mAug.predict_proba(XTestNoisy.loc[runTestMask, featCols]), nClasses=nCls)
    results[f"{name}_classes"]=classes
    trainedModels[name]={"model": mAug, "classes": classes}

  bundle={"models": trainedModels, "featCols": featCols}
  joblib.dump(bundle, os.path.join(modelsDir, "phase2Bundle.joblib"))
  with open(os.path.join(modelsDir, "phase2Metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

  print(json.dumps(results, indent=2))
  return results


def main():
  parser=argparse.ArgumentParser(description="Train Phase 2 position-based defense models")
  parser.add_argument("--config", default="config.yaml")
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  trainPhase2(cfg)


if __name__ == "__main__":
  main()
