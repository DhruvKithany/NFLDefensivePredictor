import pandas as pd
from src.autoSituation import autoExtractSituation
from src.phase2Features import extractPositionFeatures


def extractFormationStage(imgBgr, offCoords, defCoords, featCols, autoExtract=False):
  posFeats=extractPositionFeatures(offCoords, defCoords)
  posDf=pd.DataFrame([posFeats])[featCols]
  autoSit=autoExtractSituation(imgBgr, offCoords) if autoExtract else None
  conf=min(1.0, (len(offCoords) + len(defCoords)) / 22.0)
  return {
    "ok": True,
    "posFeats": posFeats,
    "posDf": posDf,
    "autoSituation": autoSit,
    "confidence": round(float(conf), 3),
  }
