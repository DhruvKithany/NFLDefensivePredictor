import glob
import hashlib
import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from src.autoSituation import autoExtractSituation
from src.configLoader import loadConfig
from src.phase3Vision import runVisionPipeline
from src.predictorPipeline import DefensivePredictorPipeline


st.set_page_config(page_title="NFL Pre-Snap Defensive Predictor", layout="wide")
st.title("NFL Pre-Snap Defensive Look and Play Value Predictor")
st.caption(
  "Disclaimer: Play-calling value estimates are heuristics derived from observational NFL play-by-play data, "
  "which contains selection bias (teams call plays based on unrecorded pre-snap reads and personnel matchups)."
)


@st.cache_resource
def getPipeline():
  cfg=loadConfig("config.yaml")
  return DefensivePredictorPipeline(cfg)


pipe=getPipeline()

st.subheader("1. Upload Pre-Snap Screengrab or Select a Synthetic Sample")
colUp, colSample=st.columns(2)
with colUp:
  uploaded=st.file_uploader("Upload PNG/JPG image", type=["png", "jpg", "jpeg"])
with colSample:
  sampleFiles=sorted(glob.glob(os.path.join("samples", "*.png")))
  selectedSample=st.selectbox("Or choose a sample image", ["None"] + sampleFiles)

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

# Auto-populate sidebar situation whenever a new image is loaded
visRes=None
if imgBgr is not None:
  visRes=runVisionPipeline(imgBgr, pipe.cfg["phase3"], allowSyntheticFallback=True)
  if st.session_state.get("lastImgKey") != imgKey:
    offC=visRes["offCoords"] if visRes["ok"] else None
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
    st.session_state["autoSources"]=autoSit["sources"]

with st.sidebar:
  st.header("Game Situation (Auto-Detected)")
  downOptions=[1, 2, 3, 4]
  downIdx=downOptions.index(st.session_state.get("down", 2)) if st.session_state.get("down", 2) in downOptions else 1
  down=st.selectbox("Down", downOptions, index=downIdx)
  yardsToGo=st.slider("Yards to Go", 1, 25, int(st.session_state.get("yardsToGo", 7)))
  yardline100=st.slider("Yards to Opponent Endzone", 1, 99, int(st.session_state.get("yardline100", 45)))
  scoreDiff=st.slider("Score Differential (Off - Def)", -28, 28, int(st.session_state.get("scoreDiff", 0)))
  gameSec=st.slider("Game Seconds Remaining", 0, 3600, int(st.session_state.get("gameSec", 1800)), step=30)
  winProb=st.slider("Offense Win Probability", 0.01, 0.99, float(st.session_state.get("winProb", 0.50)), step=0.01)

  formOptions=["SHOTGUN", "SINGLEBACK", "EMPTY", "I_FORM", "PISTOL", "JUMBO", "WILDCAT"]
  formVal=st.session_state.get("offForm", "SHOTGUN")
  formIdx=formOptions.index(formVal) if formVal in formOptions else 0
  offForm=st.selectbox("Offense Formation", formOptions, index=formIdx)

  alignOptions=["2x2", "3x1", "2x1", "3x2", "1x1", "4x1"]
  alignVal=st.session_state.get("recAlign", "2x2")
  alignIdx=alignOptions.index(alignVal) if alignVal in alignOptions else 0
  recAlign=st.selectbox("Receiver Alignment", alignOptions, index=alignIdx)

  motionSnap=st.checkbox("Motion at Snap", value=bool(st.session_state.get("motionSnap", False)))
  shiftLineset=st.checkbox("Shift Since Lineset", value=bool(st.session_state.get("shiftLineset", False)))

  if "autoSources" in st.session_state:
    with st.expander("Auto-Detection Sources", expanded=False):
      for k, v in st.session_state["autoSources"].items():
        st.caption(f"{k}: {v}")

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
  res=pipe.predictFromImage(imgBgr, situation)

  if not res["ok"]:
    st.error(f"Vision pipeline rejected image: {res['error']}")
    st.image(cv2.cvtColor(res["overlay"], cv2.COLOR_BGR2RGB), caption="Debug Overlay (Error)", use_container_width=True)
  else:
    colImg, colPred=st.columns([1.2, 1.0])
    with colImg:
      st.subheader("2. Vision Detection Overlay")
      st.image(
        cv2.cvtColor(res["overlay"], cv2.COLOR_BGR2RGB),
        caption=f"Detected {res['nPlayers']} players and {res['nLines']} yard lines",
        use_container_width=True
      )
    with colPred:
      st.subheader("3. Situation Run vs Pass")
      rp=res["runPass"]
      c1, c2=st.columns(2)
      c1.metric("Pass Probability", f"{rp['Pass']*100:.1f}%")
      c2.metric("Run Probability", f"{rp['Run']*100:.1f}%")

      st.subheader("4. Predicted Defensive Look")
      dl=res["defensiveLook"]
      st.write("Shell:", dl["shell"])
      st.write("Man vs Zone:", dl["manZone"])
      st.write("Coverage Type:", dl["coverage"])
      st.write("Blitz:", dl["blitz"])
      st.write("Run Box:", dl["runBox"])
      st.write("Run Front:", dl["runFront"])

    st.subheader("5. Ranked Offensive Play Types (Expected EPA +/- Uncertainty)")
    playDf=pd.DataFrame(res["rankedPlays"])
    st.dataframe(playDf, use_container_width=True)
else:
  st.info("Upload a pre-snap image or select a synthetic sample above to run the pipeline.")
