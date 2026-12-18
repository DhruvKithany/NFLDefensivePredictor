import numpy as np
import pandas as pd
from src.phase1Features import computeYardline100, mapCoverageGroup, parseGameClockSeconds
from src.pipeline.recommend import computeClockFields


def testClockFieldsTwoMinuteWarning():
  # Q2 with 1:17 left -> gameSecondsRemaining = 1877
  q2=computeClockFields(1877, -7)
  assert q2["quarterNum"] == 2.0
  assert q2["halfSecondsRemaining"] == 77.0
  assert q2["isTwoMinWarning"] == 1.0
  assert q2["isEndOfHalf"] == 1.0
  assert q2["isEndOfGame"] == 0.0
  # Q4 with 0:50 left -> gameSecondsRemaining = 50
  q4=computeClockFields(50, -3)
  assert q4["quarterNum"] == 4.0
  assert q4["isTwoMinWarning"] == 1.0
  assert q4["isEndOfGame"] == 1.0


def testParseGameClockSeconds():
  assert parseGameClockSeconds("12:34") == 754
  assert parseGameClockSeconds("00:05") == 5
  assert parseGameClockSeconds("bad") == 0


def testComputeYardline100():
  df=pd.DataFrame({
    "yardlineSide": ["KC", "BUF", None],
    "yardlineNumber": [25, 30, 50],
    "possessionTeam": ["KC", "KC", "KC"]
  })
  yl=computeYardline100(df)
  assert np.allclose(yl, [75.0, 30.0, 50.0])


def testMapCoverageGroup():
  s=pd.Series(["Cover-3", "Cover-3 Seam", "Cover-6 Right", "Prevent", None])
  mapped=mapCoverageGroup(s).tolist()
  assert mapped == ["Cover-3", "Cover-3", "Cover-6", "Other", "Other"]
