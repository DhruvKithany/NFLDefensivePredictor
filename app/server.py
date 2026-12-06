import base64
import glob
import os
from typing import Optional
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from src.autoSituation import autoExtractSituation
from src.configLoader import loadConfig
from src.phase3Vision import runVisionPipeline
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
):
  pipe=getPipeline()
  imgBgr=None

  if image is not None:
    rawBytes=await image.read()
    arr=np.frombuffer(rawBytes, dtype=np.uint8)
    imgBgr=cv2.imdecode(arr, cv2.IMREAD_COLOR)
  elif sampleName:
    safeName=os.path.basename(sampleName)
    sPath=os.path.join(pipe.cfg["paths"]["samplesDir"], safeName)
    if os.path.exists(sPath):
      imgBgr=cv2.imread(sPath)

  if imgBgr is None:
    return {"ok": False, "error": "No valid image or sample provided."}

  autoSit=None
  if autoExtract:
    visPre=runVisionPipeline(imgBgr, pipe.cfg["phase3"], allowSyntheticFallback=True, quietStyle=True)
    offC=visPre["offCoords"] if visPre["ok"] else None
    autoSit=autoExtractSituation(imgBgr, offC)
    down=autoSit["down"]
    yardsToGo=autoSit["yardsToGo"]
    yardline100=autoSit["yardline100"]
    scoreDiff=autoSit["scoreDiff"]
    gameSecondsRemaining=autoSit["gameSecondsRemaining"]
    posWinProb=autoSit["posWinProb"]
    offenseFormation=autoSit["offenseFormation"]
    receiverAlignment=autoSit["receiverAlignment"]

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

  res=pipe.predictFromImage(imgBgr, situation, quietStyle=True)
  if not res["ok"]:
    return {"ok": False, "error": res["error"]}

  okEnc, buf=cv2.imencode(".png", res["overlay"])
  overlayB64=base64.b64encode(buf.tobytes()).decode("ascii") if okEnc else ""

  payload={
    "ok": True,
    "nPlayers": res["nPlayers"],
    "nLines": res["nLines"],
    "overlayBase64": overlayB64,
    "runPass": res["runPass"],
    "defensiveLook": res["defensiveLook"],
    "rankedPlays": res["rankedPlays"],
  }
  if autoSit is not None:
    payload["autoSituation"]=autoSit
  return payload


if os.path.exists("web"):
  app.mount("/static", StaticFiles(directory="web"), name="static")


@app.get("/")
def serveIndex():
  return FileResponse("web/index.html")
