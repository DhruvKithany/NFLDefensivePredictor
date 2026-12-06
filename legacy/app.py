import glob
import hashlib
import os
import cv2
import numpy as np
import streamlit as st
from src.autoSituation import autoExtractSituation
from src.configLoader import loadConfig
from src.phase3Vision import runVisionPipeline
from src.predictorPipeline import DefensivePredictorPipeline
from ui.components import (
  injectStyles,
  renderControlHeader,
  renderDefensiveLookSection,
  renderFooter,
  renderHero,
  renderQuietError,
  renderRankedPlaysSection,
  renderRunPassSection,
  renderSectionHeader,
  renderTopBar,
  renderVisionSection,
)


st.set_page_config(page_title="Pre-Snap Defensive Predictor", layout="wide")
injectStyles("assets/style.css")


@st.cache_resource
def getPipeline():
  cfg=loadConfig("config.yaml")
  return DefensivePredictorPipeline(cfg)


pipe=getPipeline()
renderTopBar("Pre-Snap Defensive Predictor")
renderHero()

# Upload control and inline sample toggle
uploaded=st.file_uploader(
  "Drop a pre-snap image here, or choose a file (PNG or JPG).",
  type=["png", "jpg", "jpeg"],
)

if "showSamples" not in st.session_state:
  st.session_state["showSamples"]=False

if st.button("or use a sample", type="tertiary"):
  st.session_state["showSamples"]=not st.session_state["showSamples"]

selectedSample="None"
if st.session_state["showSamples"]:
  sampleFiles=sorted(glob.glob(os.path.join("samples", "*.*")))
  sampleFiles=[f for f in sampleFiles if f.lower().endswith((".png", ".jpg", ".jpeg"))]
  selectedSample=st.selectbox("Sample image", ["None"] + sampleFiles, label_visibility="collapsed")

imgBgr=None
imgKey=None
if uploaded is not None:
  rawBytes=uploaded.read()
  imgKey=hashlib.md5(rawBytes).hexdigest()
  fileBytes=np.asarray(bytearray(rawBytes), dtype=np.uint8)
  imgBgr=cv2.imdecode(fileBytes, cv2.IMREAD_COLOR)
elif selectedSample != "None" and os.path.exists(selectedSample):
  with open(selectedSample, "rb") as f:
    rawBytes=f.read()
  imgKey=hashlib.md5(rawBytes).hexdigest()
  imgBgr=cv2.imread(selectedSample)

if imgBgr is not None and st.session_state.get("lastImgKey") != imgKey:
  prog=st.progress(0.25, text="Reading pre-snap image...")
  visPre=runVisionPipeline(imgBgr, pipe.cfg["phase3"], allowSyntheticFallback=True, quietStyle=True)
  prog.progress(0.65, text="Extracting situation...")
  offC=visPre["offCoords"] if visPre["ok"] else None
  autoSit=autoExtractSituation(imgBgr, offC)
  st.session_state["lastImgKey"]=imgKey
  st.session_state["down"]=autoSit["down"]
  st.session_state["yardsToGo"]=autoSit["yardsToGo"]
  st.session_state["yardline100"]=autoSit["yardline100"]
  st.session_state["scoreDiff"]=autoSit["scoreDiff"]
  st.session_state["gameSec"]=autoSit["gameSecondsRemaining"]
  st.session_state["winProb"]=autoSit["posWinProb"]
  st.session_state["offForm"]=autoSit["offenseFormation"]
  st.session_state["recAlign"]=autoSit["receiverAlignment"]
  st.session_state["motionSnap"]=False
  st.session_state["shiftLineset"]=False
  prog.empty()

# Game situation two-column hairline form
renderSectionHeader("Game situation", "Situation")

colLeft, colRight=st.columns(2, gap="large")
with colLeft:
  downOpts=[1, 2, 3, 4]
  curDown=int(st.session_state.get("down", 2))
  if curDown not in downOpts:
    curDown=2
  renderControlHeader("Down", str(curDown))
  down=st.segmented_control("Down", downOpts, default=curDown, label_visibility="collapsed")
  if down is None:
    down=curDown

  renderControlHeader("Yards to go", str(int(st.session_state.get("yardsToGo", 7))))
  yardsToGo=st.slider("Yards to go", 1, 25, int(st.session_state.get("yardsToGo", 7)), label_visibility="collapsed")

  renderControlHeader("Yards to endzone", str(int(st.session_state.get("yardline100", 45))))
  yardline100=st.slider("Yards to endzone", 1, 99, int(st.session_state.get("yardline100", 45)), label_visibility="collapsed")

  renderControlHeader("Score differential", f"{int(st.session_state.get('scoreDiff', 0)):+d}")
  scoreDiff=st.slider("Score differential", -28, 28, int(st.session_state.get("scoreDiff", 0)), label_visibility="collapsed")

with colRight:
  formOpts=["SHOTGUN", "SINGLEBACK", "EMPTY", "I_FORM", "PISTOL"]
  curForm=st.session_state.get("offForm", "SHOTGUN")
  if curForm not in formOpts:
    curForm="SHOTGUN"
  renderControlHeader("Formation", curForm.replace("_", " ").title())
  offForm=st.segmented_control("Formation", formOpts, default=curForm, label_visibility="collapsed")
  if offForm is None:
    offForm=curForm

  alignOpts=["2x2", "3x1", "2x1", "3x2", "1x1", "4x1"]
  curAlign=st.session_state.get("recAlign", "2x2")
  alignIdx=alignOpts.index(curAlign) if curAlign in alignOpts else 0
  renderControlHeader("Receiver alignment", curAlign)
  recAlign=st.selectbox("Receiver alignment", alignOpts, index=alignIdx, label_visibility="collapsed")

  curSec=int(st.session_state.get("gameSec", 1800))
  renderControlHeader("Seconds remaining", f"{curSec}s")
  gameSec=st.slider("Seconds remaining", 0, 3600, curSec, step=30, label_visibility="collapsed")

  curWp=float(st.session_state.get("winProb", 0.50))
  renderControlHeader("Win probability", f"{curWp*100:.0f}%")
  winProb=st.slider("Win probability", 0.01, 0.99, curWp, step=0.01, label_visibility="collapsed")

  cChk1, cChk2=st.columns(2)
  with cChk1:
    motionSnap=st.checkbox("Motion at snap", value=bool(st.session_state.get("motionSnap", False)))
  with cChk2:
    shiftLineset=st.checkbox("Shift since lineset", value=bool(st.session_state.get("shiftLineset", False)))

# Results stack
if imgBgr is not None:
  situation={
    "down": down,
    "yardsToGo": yardsToGo,
    "yardline100": yardline100,
    "scoreDiff": scoreDiff,
    "gameSecondsRemaining": gameSec,
    "posWinProb": winProb,
    "offenseFormation": offForm,
    "receiverAlignment": recAlign,
    "defensiveTeam": "UNK",
    "hasMotionAtSnap": int(motionSnap),
    "hasShiftSinceLineset": int(shiftLineset),
    "hasMotionSinceLineset": int(motionSnap),
  }
  res=pipe.predictFromImage(imgBgr, situation, quietStyle=True)

  if not res["ok"]:
    renderSectionHeader("Vision", "Field detection")
    renderQuietError(res["error"])
  else:
    renderVisionSection(res["overlay"], res["nPlayers"], res["nLines"])
    renderRunPassSection(res["runPass"])
    renderDefensiveLookSection(res["defensiveLook"])
    renderRankedPlaysSection(res["rankedPlays"])

renderFooter()
