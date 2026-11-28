import numpy as np
import pandas as pd
from src.phase2Features import (
  applyPositionAugmentation,
  deriveShellLabel,
  extractPositionFeatures,
  normalizePlayCoords,
)


def testNormalizePlayCoordsFlip():
  rx, ry=normalizePlayCoords(np.array([70.0]), np.array([20.0]), "left", 75.0, 26.666)
  # flipped: x = 120 - 70 = 50, ballX = 120 - 75 = 45 -> relX = +5.0
  assert np.isclose(rx[0], 5.0)


def testExtractPositionFeaturesBoxAndSafeties():
  offC=np.array([
    [-1.0, -2.0], [-1.0, -1.0], [-1.0, 0.0], [-1.0, 1.0], [-1.0, 2.0],
    [-5.0, 0.0], [-1.0, -10.0], [-1.0, 12.0]
  ])
  defC=np.array([
    [1.0, -3.0], [1.0, -1.0], [1.0, 1.0], [1.0, 3.0],
    [4.0, -2.0], [4.0, 2.0],
    [12.0, -5.0], [13.0, 5.0]
  ])
  feats=extractPositionFeatures(offC, defC)
  assert feats["olCount"] == 5.0
  assert feats["dlCount"] == 4.0
  assert feats["boxCount"] == 6.0
  assert feats["deepCount10"] == 2.0
  assert np.isclose(feats["safetyDepthMax"], 13.0)


def testPositionAugmentationPreservesMinPlayers():
  rng=np.random.default_rng(42)
  offC=np.zeros((11, 2))
  defC=np.full((11, 2), 25.0)
  oAug, dAug=applyPositionAugmentation(offC, defC, rng, noiseStd=0.5, dropoutProb=0.9, farDist=10.0)
  assert len(oAug) == 11
  assert len(dAug) >= 5


def testDeriveShellLabel():
  s=pd.Series(["Cover-3", "Cover-1", "Cover-2", "Quarters", "Cover-0"])
  assert deriveShellLabel(s).tolist() == ["Single-High", "Single-High", "Two-High", "Two-High", "Other"]
