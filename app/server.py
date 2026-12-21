import base64
import glob
import json
import os
from typing import Optional
import cv2
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from src.configLoader import loadConfig
from src.pipeline.ingest import ingestImage
from src.predictorPipeline import DefensivePredictorPipeline


app=FastAPI(title="Pre-Snap Defensive Predictor")
_pipeline=None


def getPipeline():
  global _pipeline
  if _pipeline is None:
    cfg=loadConfig("config.yaml")
    _pipeline=DefensivePredictorPipeline(cfg)
  return _pipeline


def listSampleFiles():
  samplesDir=getPipeline().cfg["paths"]["samplesDir"]
  if not os.path.exists(samplesDir):
    return []
  files=sorted(glob.glob(os.path.join(samplesDir, "*.*")))
  out=[os.path.basename(f) for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))]
  return out


@app.get("/api/samples")
def getSamples():
  return {"samples": listSampleFiles()}


@app.post("/api/predict")
async def postPredict(
  image: Optional[UploadFile] = File(default=None),
  sampleName: Optional[str] = Form(default=None),
  autoExtract: bool = Form(default=False),
  down: int = Form(default=2),
  yardsToGo: int = Form(default=7),
  yardline100: int = Form(default=45),
  scoreDiff: int = Form(default=0),
  gameSecondsRemaining: int = Form(default=1800),
  posWinProb: float = Form(default=0.50),
  offenseFormation: str = Form(default="SHOTGUN"),
  receiverAlignment: str = Form(default="2x2"),
  hasMotionAtSnap: int = Form(default=0),
  hasShiftSinceLineset: int = Form(default=0),
  calibPtsJson: Optional[str] = Form(default=None),
):
  pipe=getPipeline()
  ing={"ok": False, "error": "No valid image or sample provided."}

  if image is not None:
    rawBytes=await image.read()
    ing=ingestImage(imageBytes=rawBytes)
  elif sampleName:
    safeName=os.path.basename(sampleName)
    sPath=os.path.join(pipe.cfg["paths"]["samplesDir"], safeName)
    ing=ingestImage(filePath=sPath)

  if not ing["ok"]:
    return {"ok": False, "error": ing["error"]}

  situation={
    "down": down,
    "yardsToGo": yardsToGo,
    "yardline100": yardline100,
    "scoreDiff": scoreDiff,
    "gameSecondsRemaining": gameSecondsRemaining,
    "posWinProb": posWinProb,
    "offenseFormation": offenseFormation,
    "receiverAlignment": receiverAlignment,
    "defensiveTeam": "UNK",
    "hasMotionAtSnap": hasMotionAtSnap,
    "hasShiftSinceLineset": hasShiftSinceLineset,
    "hasMotionSinceLineset": hasMotionAtSnap,
  }

  calibPts=None
  if calibPtsJson:
    try:
      parsed=json.loads(calibPtsJson)
      if isinstance(parsed, list) and len(parsed) == 4:
        calibPts=parsed
    except Exception:
      calibPts=None

  res=pipe.predictFromImage(ing["imgBgr"], situation, quietStyle=True, autoExtract=autoExtract, calibPts=calibPts)
  if not res["ok"]:
    return {"ok": False, "error": res["error"]}

  okEnc, buf=cv2.imencode(".png", res["overlay"])
  overlayB64=base64.b64encode(buf.tobytes()).decode("ascii") if okEnc else ""

  payload={
    "ok": True,
    "nPlayers": res["nPlayers"],
    "nLines": res["nLines"],
    "nOffense": res["nOffense"],
    "nDefense": res["nDefense"],
    "exact11v11": res["exact11v11"],
    "countWarning": res["countWarning"],
    "overlayBase64": overlayB64,
    "runPass": res["runPass"],
    "defensiveLook": res["defensiveLook"],
    "rankedPlays": res["rankedPlays"],
    "rationale": res["rationale"],
    "offCoords": res["offCoords"],
    "defCoords": res["defCoords"],
    "evidence": res["evidence"],
  }
  if "autoSituation" in res:
    payload["autoSituation"]=res["autoSituation"]
  return payload


if os.path.exists("web"):
  app.mount("/static", StaticFiles(directory="web"), name="static")


@app.get("/")
def serveIndex():
  return FileResponse("web/index.html")
