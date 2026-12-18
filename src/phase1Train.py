import argparse
import json
import os
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from src.configLoader import loadConfig, setSeeds
from src.phase1Features import buildPhase1Table
from src.utils import applyShrinkageMap, evaluateClassification, fitShrinkageMap, splitByGame


SITUATION_NUM_COLS=[
  "down", "yardsToGo", "yardline100", "scoreDiff",
  "gameSecondsRemaining", "quarterNum", "halfSecondsRemaining",
  "isTwoMinWarning", "isEndOfHalf", "isEndOfGame", "clockPressure",
  "posWinProb",
  "hasMotionAtSnap", "hasShiftSinceLineset", "hasMotionSinceLineset",
  "defPassRate", "defBlitzRate", "defManRate", "defCover3Rate"
]
SITUATION_CAT_COLS=["offenseFormation", "receiverAlignment"]


def addTeamTendencies(trainDf, valDf, testDf, mVal=30.0):
  tendencySpecs=[
    ("defPassRate", "isPass", None),
    ("defBlitzRate", "isBlitz", trainDf["isDropback"] == True),
    ("defManRate", (trainDf["manZoneGroup"] == "Man").astype(float), trainDf["isDropback"] == True),
    ("defCover3Rate", (trainDf["coverageGroup"] == "Cover-3").astype(float), trainDf["isDropback"] == True),
  ]
  maps={}
  for featName, targetSpec, subMask in tendencySpecs:
    if isinstance(targetSpec, str):
      tSeries=trainDf[targetSpec].astype(float)
    else:
      tSeries=targetSpec
    if subMask is not None:
      tSub=trainDf.loc[subMask]
      sSub=tSeries.loc[subMask]
      rMap, gMean=fitShrinkageMap(tSub, "defensiveTeam", sSub, mVal=mVal)
    else:
      rMap, gMean=fitShrinkageMap(trainDf, "defensiveTeam", tSeries, mVal=mVal)
    maps[featName]={"map": rMap, "prior": gMean}
    for d in [trainDf, valDf, testDf]:
      d[featName]=applyShrinkageMap(d, "defensiveTeam", rMap, gMean)
  return maps


def encodeCats(trainDf, valDf, testDf, catCols):
  encoders={}
  for col in catCols:
    cats=sorted(trainDf[col].astype(str).unique())
    catMap={c: i for i, c in enumerate(cats)}
    encoders[col]=catMap
    for d in [trainDf, valDf, testDf]:
      d[col + "_enc"]=d[col].astype(str).map(catMap).fillna(-1).astype(int)
  return encoders


def trainLgbClassifier(XTrain, yTrain, XVal, yVal, nClasses, cfgP1, seed):
  params={
    "n_estimators": cfgP1["nEstimators"],
    "learning_rate": cfgP1["learningRate"],
    "num_leaves": cfgP1["numLeaves"],
    "min_child_samples": cfgP1["minChildSamples"],
    "subsample": cfgP1["subsample"],
    "colsample_bytree": cfgP1["colsampleBytree"],
    "random_state": seed,
    "verbose": -1,
    "n_jobs": -1,
  }
  if nClasses == 2:
    params["objective"]="binary"
  else:
    params["objective"]="multiclass"
    params["num_class"]=nClasses

  model=lgb.LGBMClassifier(**params)
  model.fit(
    XTrain, yTrain,
    eval_set=[(XVal, yVal)],
    callbacks=[lgb.early_stopping(30, verbose=False)]
  )
  return model


def trainPhase1(cfg):
  setSeeds(cfg["seed"])
  modelsDir=cfg["paths"]["modelsDir"]
  os.makedirs(modelsDir, exist_ok=True)

  df=buildPhase1Table(cfg["paths"]["rawDir"])
  trainDf, valDf, testDf=splitByGame(
    df, gameCol="gameId",
    trainFrac=cfg["data"]["trainFrac"],
    valFrac=cfg["data"]["valFrac"],
    seed=cfg["seed"]
  )

  tendencyMaps=addTeamTendencies(trainDf, valDf, testDf, mVal=cfg["data"]["shrinkageM"])
  catEncoders=encodeCats(trainDf, valDf, testDf, SITUATION_CAT_COLS)

  featCols=[c for c in SITUATION_NUM_COLS] + [c + "_enc" for c in SITUATION_CAT_COLS]
  results={}

  # Model A: Run vs Pass
  mA=trainLgbClassifier(
    trainDf[featCols], trainDf["isPass"].values,
    valDf[featCols], valDf["isPass"].values,
    2, cfg["phase1"], cfg["seed"]
  )
  probATest=mA.predict_proba(testDf[featCols])
  results["modelA_runVsPass"]=evaluateClassification(testDf["isPass"].values, probATest, nClasses=2)

  # Model B: Dropback defensive predictions (Man/Zone, Coverage, Blitz)
  dropTrain=trainDf[trainDf["isDropback"] == True].copy()
  dropVal=valDf[valDf["isDropback"] == True].copy()
  dropTest=testDf[testDf["isDropback"] == True].copy()

  # B1: Man vs Zone (filter out rare Other or keep 3-class)
  mzClasses=sorted(dropTrain["manZoneGroup"].unique())
  mzMap={c: i for i, c in enumerate(mzClasses)}
  mB_mz=trainLgbClassifier(
    dropTrain[featCols], dropTrain["manZoneGroup"].map(mzMap).values,
    dropVal[featCols], dropVal["manZoneGroup"].map(mzMap).values,
    len(mzClasses), cfg["phase1"], cfg["seed"]
  )
  probMz=mB_mz.predict_proba(dropTest[featCols])
  results["modelB_manZone"]=evaluateClassification(
    dropTest["manZoneGroup"].map(mzMap).values, probMz, nClasses=len(mzClasses)
  )
  results["modelB_manZone"]["classes"]=mzClasses

  # B2: Coverage type
  covClasses=sorted(dropTrain["coverageGroup"].unique())
  covMap={c: i for i, c in enumerate(covClasses)}
  mB_cov=trainLgbClassifier(
    dropTrain[featCols], dropTrain["coverageGroup"].map(covMap).values,
    dropVal[featCols], dropVal["coverageGroup"].map(covMap).values,
    len(covClasses), cfg["phase1"], cfg["seed"]
  )
  probCov=mB_cov.predict_proba(dropTest[featCols])
  results["modelB_coverage"]=evaluateClassification(
    dropTest["coverageGroup"].map(covMap).values, probCov, nClasses=len(covClasses)
  )
  results["modelB_coverage"]["classes"]=covClasses

  # B3: Blitz
  mB_blitz=trainLgbClassifier(
    dropTrain[featCols], dropTrain["isBlitz"].values,
    dropVal[featCols], dropVal["isBlitz"].values,
    2, cfg["phase1"], cfg["seed"]
  )
  probBlitz=mB_blitz.predict_proba(dropTest[featCols])
  results["modelB_blitz"]=evaluateClassification(dropTest["isBlitz"].values, probBlitz, nClasses=2)

  # Model C: Expected EPA by offensive play type given situation + defensive look
  cCatCols=SITUATION_CAT_COLS + ["manZoneGroup", "coverageGroup", "offPlayType"]
  cEncoders=encodeCats(trainDf, valDf, testDf, ["manZoneGroup", "coverageGroup", "offPlayType"])
  cFeatCols=featCols + ["manZoneGroup_enc", "coverageGroup_enc", "offPlayType_enc", "isBlitz"]

  mC_epa=lgb.LGBMRegressor(
    n_estimators=cfg["phase1"]["nEstimators"],
    learning_rate=cfg["phase1"]["learningRate"],
    num_leaves=cfg["phase1"]["numLeaves"],
    min_child_samples=cfg["phase1"]["minChildSamples"],
    subsample=cfg["phase1"]["subsample"],
    colsample_bytree=cfg["phase1"]["colsampleBytree"],
    random_state=cfg["seed"],
    verbose=-1,
    n_jobs=-1,
  )
  mC_epa.fit(
    trainDf[cFeatCols], trainDf["expectedPointsAdded"].values,
    eval_set=[(valDf[cFeatCols], valDf["expectedPointsAdded"].values)],
    callbacks=[lgb.early_stopping(30, verbose=False)]
  )
  predEpa=mC_epa.predict(testDf[cFeatCols])
  yTestEpa=testDf["expectedPointsAdded"].values
  meanEpaBase=np.full_like(yTestEpa, float(trainDf["expectedPointsAdded"].mean()), dtype=float)
  results["modelC_epa"]={
    "rmse": round(float(root_mean_squared_error(yTestEpa, predEpa)), 4),
    "mae": round(float(mean_absolute_error(yTestEpa, predEpa)), 4),
    "baselineRmse": round(float(root_mean_squared_error(yTestEpa, meanEpaBase)), 4),
    "baselineMae": round(float(mean_absolute_error(yTestEpa, meanEpaBase)), 4),
    "nSamples": int(len(yTestEpa))
  }

  # Save artifacts
  bundle={
    "modelA": mA,
    "modelB_mz": mB_mz,
    "modelB_cov": mB_cov,
    "modelB_blitz": mB_blitz,
    "modelC_epa": mC_epa,
    "featCols": featCols,
    "cFeatCols": cFeatCols,
    "mzClasses": mzClasses,
    "covClasses": covClasses,
    "offPlayTypes": sorted(trainDf["offPlayType"].unique()),
    "catEncoders": {**catEncoders, **cEncoders},
    "tendencyMaps": tendencyMaps,
  }
  joblib.dump(bundle, os.path.join(modelsDir, "phase1Bundle.joblib"))
  with open(os.path.join(modelsDir, "phase1Metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

  print(json.dumps(results, indent=2))
  return results


def main():
  parser=argparse.ArgumentParser(description="Train Phase 1 tabular LightGBM models")
  parser.add_argument("--config", default="config.yaml")
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  trainPhase1(cfg)


if __name__ == "__main__":
  main()
