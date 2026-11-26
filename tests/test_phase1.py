import numpy as np
import pandas as pd
from src.phase1Features import computeYardline100, mapCoverageGroup, parseGameClockSeconds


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
