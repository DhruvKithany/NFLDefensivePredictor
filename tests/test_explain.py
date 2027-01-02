import re
from src.pipeline.explain import buildCoverageTop5PlusOther, generateRationaleBullets


def _baseSituation():
  return {
    "down": 3,
    "yardsToGo": 6,
    "gameSecondsRemaining": 2338,
    "offenseFormation": "SHOTGUN",
    "receiverAlignment": "2x2",
  }


def _baseDefProbs(runBox=None, coverage=None):
  return {
    "shell": {"Single-High": 0.60, "Two-High": 0.30, "Other": 0.10},
    "coverage": coverage or {
      "Cover-0": 0.05,
      "Cover-1": 0.25,
      "Cover-2": 0.18,
      "Cover-3": 0.30,
      "Cover-6": 0.07,
      "Quarters": 0.10,
      "Other": 0.05,
    },
    "blitz": {"NoBlitz": 0.65, "Blitz": 0.35},
    "runBox": runBox or {"Light(<=6)": 0.15, "Standard(7)": 0.70, "Heavy(8+)": 0.15},
    "runFront": {"3-Down": 0.25, "4-Down": 0.60, "5-Down": 0.15},
  }


def testNeverEmitsImpossibleRbCounts():
  rbPattern=re.compile(r"\b([3-9]|\d{2,})\s+RBs\b", re.IGNORECASE)
  for backCnt in range(0, 12):
    posFeats={
      "deepCount8": 2,
      "safetyDepthMax": 12.0,
      "boxCount": 7,
      "dlCount": 4,
      "offSpreadWidth": 30.0,
      "offBackfieldCount": backCnt,
    }
    bullets=generateRationaleBullets(posFeats, _baseDefProbs(), {"Pass": 0.6}, _baseSituation())
    joined=" ".join(bullets)
    assert not rbPattern.search(joined), f"Impossible RB count emitted for offBackfieldCount={backCnt}: {joined}"
    for bad in ("3 RBs", "6 RBs", "8 RBs"):
      assert bad not in joined


def testSafetyDepthOutlierFlagged():
  posFeats={
    "deepCount8": 2,
    "safetyDepthMax": 38.4,
    "boxCount": 7,
    "dlCount": 4,
    "offSpreadWidth": 28.0,
    "offBackfieldCount": 2,
  }
  bullets=generateRationaleBullets(posFeats, _baseDefProbs(), {"Pass": 0.55}, _baseSituation())
  assert "outlier" in bullets[0].lower()
  assert "homography" in bullets[0].lower()


def testNoContradictionWhenBoxCountDiffersFromTopClass():
  posFeats={
    "deepCount8": 1,
    "safetyDepthMax": 13.0,
    "boxCount": 8,
    "dlCount": 4,
    "offSpreadWidth": 28.0,
    "offBackfieldCount": 2,
  }
  defProbs=_baseDefProbs(runBox={"Light(<=6)": 0.10, "Standard(7)": 0.75, "Heavy(8+)": 0.15})
  bullets=generateRationaleBullets(posFeats, defProbs, {"Pass": 0.62}, _baseSituation())
  boxBullet=bullets[1]
  assert "8 defenders sit in the tackle box" not in boxBullet
  assert "near the box (~8 mapped)" in boxBullet.lower()
  assert "Standard(7)" in boxBullet


def testCoverageTop5PlusOtherSumsTo100Percent():
  cov={
    "Cover-0": 0.0312,
    "Cover-1": 0.2411,
    "Cover-2": 0.1755,
    "Cover-3": 0.3124,
    "Cover-6": 0.0689,
    "Quarters": 0.1199,
    "Other": 0.0510,
  }
  top5=buildCoverageTop5PlusOther(cov)
  pctSum=sum(top5.values()) * 100.0
  assert abs(pctSum - 100.0) <= 0.1, f"Expected 100.0 ± 0.1%, got {pctSum:.4f}%"
  assert "Other" in top5


def testImpossibleFormationSuppressed():
  posFeats={
    "deepCount8": 2,
    "safetyDepthMax": 12.0,
    "boxCount": 7,
    "dlCount": 4,
    "offSpreadWidth": 25.0,
    "olCount": 2,
    "offBackfieldCount": 6,
  }
  bullets=generateRationaleBullets(posFeats, _baseDefProbs(), {"Pass": 0.6}, _baseSituation())
  joined=" ".join(bullets).lower()
  assert "matching" not in joined
  assert "degraded" in joined
  assert "suppressed" in joined


def testPerClassBaseRatesSumToOne():
  from src.exportStaticVisualizer import PER_CLASS_BASE_RATES

  assert len(PER_CLASS_BASE_RATES) > 0
  for target, entry in PER_CLASS_BASE_RATES.items():
    rates=entry["rates"] if isinstance(entry, dict) and "rates" in entry else entry
    total=sum(rates.values())
    assert abs(total - 1.0) <= 0.002, f"{target} base rates sum to {total:.4f}, expected 1.0 ± 0.002"


def testBuildCoverageTop5PlusOtherEmptyReturnsEmpty():
  assert buildCoverageTop5PlusOther({}) == {}


def testBuildCoverageTop5PlusOtherZeroTotalReturnsEmpty():
  assert buildCoverageTop5PlusOther({"Cover-1": 0.0, "Cover-2": 0.0}) == {}


def testBuildCoverageTop5PlusOtherClampsNegativesAndNonFinite():
  res=buildCoverageTop5PlusOther({
    "Cover-1": -0.2,
    "Cover-2": 0.8,
    "Cover-3": 0.4,
    "Cover-4": float("nan"),
    "Cover-6": float("inf"),
  })
  assert res["Cover-1"] == 0.0
  assert res["Cover-4"] == 0.0
  assert res["Cover-6"] == 0.0
  assert abs(res["Cover-2"] - 0.6667) <= 0.001
  assert abs(res["Cover-3"] - 0.3333) <= 0.001
  assert abs(sum(res.values()) * 100.0 - 100.0) <= 0.1


def testBuildCoverageTop5PlusOtherTailMergeSixRowsEndingInOther():
  cov={
    "Cover-0": 0.05,
    "Cover-1": 0.22,
    "Cover-2": 0.15,
    "Cover-3": 0.30,
    "Cover-4": 0.10,
    "Cover-6": 0.08,
    "Quarters": 0.06,
    "Other": 0.04,
  }
  res=buildCoverageTop5PlusOther(cov)
  keys=list(res.keys())
  assert len(keys) == 6, f"Expected 6 rows, got {len(keys)}: {keys}"
  assert keys[-1] == "Other"
  assert abs(sum(res.values()) * 100.0 - 100.0) <= 0.1
