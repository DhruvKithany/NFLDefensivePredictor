import glob
import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from src.configLoader import loadConfig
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

with st.sidebar:
  st.header("Game Situation")
  down=st.selectbox("Down", [1, 2, 3, 4], index=1)
  yardsToGo=st.slider("Yards to Go", 1, 25, 7)
  yardline100=st.slider("Yards to Opponent Endzone", 1, 99, 45)
  scoreDiff=st.slider("Score Differential (Off - Def)", -28, 28, 0)
  gameSec=st.slider("Game Seconds Remaining", 0, 3600, 1800, step=30)
  winProb=st.slider("Offense Win Probability", 0.01, 0.99, 0.50, step=0.01)
  offForm=st.selectbox(
    "Offense Formation",
    ["SHOTGUN", "SINGLEBACK", "EMPTY", "I_FORM", "PISTOL", "JUMBO", "WILDCAT"],
    index=0
  )
  recAlign=st.selectbox("Receiver Alignment", ["2x2", "3x1", "2x1", "3x2", "1x1", "4x1"], index=0)
  motionSnap=st.checkbox("Motion at Snap", value=False)
  shiftLineset=st.checkbox("Shift Since Lineset", value=False)

st.subheader("1. Upload Pre-Snap Screengrab or Select a Synthetic Sample")
colUp, colSample=st.columns(2)
with colUp:
  uploaded=st.file_uploader("Upload PNG/JPG image", type=["png", "jpg", "jpeg"])
with colSample:
  sampleFiles=sorted(glob.glob(os.path.join("samples", "*.png")))
  selectedSample=st.selectbox("Or choose a sample image", ["None"] + sampleFiles)

imgBgr=None
if uploaded is not None:
  fileBytes=np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
  imgBgr=cv2.imdecode(fileBytes, cv2.IMREAD_COLOR)
elif selectedSample != "None" and os.path.exists(selectedSample):
  imgBgr=cv2.imread(selectedSample)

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
