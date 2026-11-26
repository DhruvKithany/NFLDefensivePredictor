import numpy as np
import pandas as pd
from src.utils import applyShrinkageMap, evaluateClassification, fitShrinkageMap, splitByGame


def testSplitByGameNoLeakage():
  df=pd.DataFrame({
    "gameId": np.repeat(np.arange(20), 10),
    "playId": np.arange(200),
    "val": np.random.randn(200)
  })
  trainDf, valDf, testDf=splitByGame(df, gameCol="gameId", trainFrac=0.7, valFrac=0.15, seed=42)
  trainGames=set(trainDf["gameId"].unique())
  valGames=set(valDf["gameId"].unique())
  testGames=set(testDf["gameId"].unique())
  assert len(trainGames & valGames) == 0
  assert len(trainGames & testGames) == 0
  assert len(valGames & testGames) == 0
  assert len(trainDf) + len(valDf) + len(testDf) == len(df)


def testShrinkageTowardPrior():
  df=pd.DataFrame({
    "team": ["A"]*100 + ["B"]*2,
    "target": [1.0]*100 + [0.0]*2
  })
  rateMap, gMean=fitShrinkageMap(df, "team", df["target"], mVal=30.0)
  mapped=applyShrinkageMap(pd.DataFrame({"team": ["A", "B", "NEW"]}), "team", rateMap, gMean)
  assert mapped.iloc[0] > 0.95
  # B has only 2 samples of 0.0, so it shrinks strongly toward gMean (~0.98)
  assert mapped.iloc[1] > 0.85
  assert np.isclose(mapped.iloc[2], gMean)


def testEvaluateClassificationMetrics():
  yTrue=np.array([0, 0, 1, 1, 1])
  yProb=np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9], [0.3, 0.7]])
  res=evaluateClassification(yTrue, yProb, nClasses=2)
  assert res["accuracy"] == 1.0
  assert res["baselineAccuracy"] == 0.6
  assert res["logLoss"] < res["baselineLogLoss"]
