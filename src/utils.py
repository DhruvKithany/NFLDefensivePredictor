import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss


def splitByGame(df, gameCol="gameId", trainFrac=0.70, valFrac=0.15, seed=42):
  uniqueGames=np.array(sorted(df[gameCol].dropna().unique()))
  rng = np.random.default_rng(seed)
  rng.shuffle(uniqueGames)

  nGames=len(uniqueGames)
  nTrain = int(nGames*trainFrac)
  nVal=int(nGames * valFrac)

  trainGames=set(uniqueGames[:nTrain])
  valGames = set(uniqueGames[nTrain:nTrain+nVal])
  testGames=set(uniqueGames[nTrain + nVal:])

  trainDf = df[df[gameCol].isin(trainGames)].copy()
  valDf=df[df[gameCol].isin(valGames)].copy()
  testDf = df[df[gameCol].isin(testGames)].copy()
  return trainDf, valDf, testDf


def fitShrinkageMap(trainDf, groupCol, targetSeries, mVal=30.0):
  validMask=targetSeries.notna() & trainDf[groupCol].notna()
  sub=trainDf.loc[validMask, [groupCol]].copy()
  sub["_target"] = targetSeries.loc[validMask].astype(float)
  globalMean=float(sub["_target"].mean()) if len(sub) > 0 else 0.5

  stats=sub.groupby(groupCol)["_target"].agg(["count", "mean"])
  shrunk=(stats["count"]*stats["mean"]+mVal*globalMean)/(stats["count"]+mVal)
  return shrunk.to_dict(), globalMean


def applyShrinkageMap(df, groupCol, rateMap, globalMean):
  return df[groupCol].map(rateMap).fillna(globalMean).astype(float)


def computeEce(yTrueIdx, yProb, nBins=10):
  if yProb.ndim == 1:
    conf=np.maximum(yProb, 1.0-yProb)
    pred=(yProb >= 0.5).astype(int)
  else:
    conf = np.max(yProb, axis=1)
    pred=np.argmax(yProb, axis=1)
  correct = (pred == yTrueIdx).astype(float)

  bins=np.linspace(0.0, 1.0, nBins + 1)
  ece=0.0
  n = len(yTrueIdx)
  if n == 0:
    return 0.0
  for i in range(nBins):
    if i == nBins-1:
      mask=(conf >= bins[i]) & (conf <= bins[i+1])
    else:
      mask=(conf >= bins[i]) & (conf < bins[i+1])
    if np.any(mask):
      ece += (np.sum(mask)/n)*abs(float(np.mean(correct[mask]))-float(np.mean(conf[mask])))
  return float(ece)


def evaluateClassification(yTrueIdx, yProb, nClasses=2):
  if nClasses == 2 and yProb.ndim == 2:
    pPos=yProb[:, 1]
    preds=(pPos >= 0.5).astype(int)
    probForLoss=np.clip(yProb, 1e-7, 1.0 - 1e-7)
  elif nClasses == 2:
    preds=(yProb >= 0.5).astype(int)
    probForLoss=np.column_stack([1.0-yProb, yProb])
    probForLoss = np.clip(probForLoss, 1e-7, 1.0-1e-7)
  else:
    preds=np.argmax(yProb, axis=1)
    probForLoss=np.clip(yProb, 1e-7, 1.0 - 1e-7)

  acc=float(accuracy_score(yTrueIdx, preds))
  ll=float(log_loss(yTrueIdx, probForLoss, labels=list(range(nClasses))))
  ece = computeEce(yTrueIdx, probForLoss if nClasses > 2 else probForLoss[:, 1])

  counts=np.bincount(yTrueIdx, minlength=nClasses)
  majClass=int(np.argmax(counts))
  majAcc=float(counts[majClass]/max(1, len(yTrueIdx)))
  majFreqs=np.clip(counts/max(1, len(yTrueIdx)), 1e-7, 1.0-1e-7)
  majProbs=np.tile(majFreqs, (len(yTrueIdx), 1))
  majLl=float(log_loss(yTrueIdx, majProbs, labels=list(range(nClasses))))

  return {
    "accuracy": round(acc, 4),
    "logLoss": round(ll, 4),
    "ece": round(ece, 4),
    "baselineAccuracy": round(majAcc, 4),
    "baselineLogLoss": round(majLl, 4),
    "nSamples": int(len(yTrueIdx))
  }
