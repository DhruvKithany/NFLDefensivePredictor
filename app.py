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

st.markdown(
  """
  <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }
    .kpi-card {
      background: #161b22;
      border: 1px solid #30363d;
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 10px;
    }
    .kpi-label { font-size: 0.78rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-value { font-size: 1.45rem; font-weight: 700; color: #f0f6fc; margin-top: 2px; }
    .kpi-sub { font-size: 0.82rem; color: #58a6ff; margin-top: 2px; }
    .bar-row { margin-bottom: 8px; }
    .bar-header { display: flex; justify-content: space-between; font-size: 0.86rem; color: #e6edf3; margin-bottom: 3px; }
    .bar-track { background: #21262d; border-radius: 6px; height: 8px; overflow: hidden; }
    .bar-fill { background: linear-gradient(90deg, #1f6feb, #58a6ff); height: 100%; border-radius: 6px; }
    .bar-fill-warn { background: linear-gradient(90deg, #d29922, #f85149); height: 100%; border-radius: 6px; }
    .section-title { font-size: 1.05rem; font-weight: 600; color: #f0f6fc; margin: 0.4rem 0 0.6rem 0; }
  </style>
  """,
  unsafe_allow_html=True,
)


def renderProbBars(probDict, warnKeys=None, topN=None):
  items=sorted(probDict.items(), key=lambda x: x[1], reverse=True)
  if topN is not None:
    items=items[:topN]
  warnKeys=warnKeys or set()
  html=[]
  for label, prob in items:
    pct=max(0.0, min(100.0, prob * 100.0))
    fillCls="bar-fill-warn" if label in warnKeys else "bar-fill"
    html.append(
      f'<div class="bar-row">'
      f'<div class="bar-header"><span>{label}</span><span>{pct:.1f}%</span></div>'
      f'<div class="bar-track"><div class="{fillCls}" style="width:{pct:.1f}%"></div></div>'
      f'</div>'
    )
  st.markdown("".join(html), unsafe_allow_html=True)


def renderKpiCard(label, value, sub=""):
  subHtml=f'<div class="kpi-sub">{sub}</div>' if sub else ""
  st.markdown(
    f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
    f'<div class="kpi-value">{value}</div>{subHtml}</div>',
    unsafe_allow_html=True,
  )


@st.cache_resource
def getPipeline():
  cfg=loadConfig("config.yaml")
  return DefensivePredictorPipeline(cfg)


pipe=getPipeline()

st.markdown("## NFL Pre-Snap Defensive Look and Play Value Predictor")
st.caption(
  "Disclaimer: Play-calling value estimates are heuristics derived from observational NFL play-by-play data, "
  "which contains selection bias (teams call plays based on unrecorded pre-snap reads and personnel matchups)."
)

colUp, colSample=st.columns([1.2, 1.0])
with colUp:
  uploaded=st.file_uploader("Upload Pre-Snap Screengrab (PNG/JPG)", type=["png", "jpg", "jpeg"])
with colSample:
  sampleFiles=sorted(glob.glob(os.path.join("samples", "*.png")))
  selectedSample=st.selectbox("Or Select a Sample Field Image", ["None"] + sampleFiles)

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
  st.header("Game Situation")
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
    rp=res["runPass"]
    dl=res["defensiveLook"]
    topShell=max(dl["shell"].items(), key=lambda x: x[1])
    topMz=max(dl["manZone"].items(), key=lambda x: x[1])
    topCov=max(dl["coverage"].items(), key=lambda x: x[1])
    blitzP=dl["blitz"].get("Blitz", 0.0)
    topBox=max(dl["runBox"].items(), key=lambda x: x[1])
    topFront=max(dl["runFront"].items(), key=lambda x: x[1])

    k1, k2, k3, k4, k5=st.columns(5)
    with k1:
      lean="Pass" if rp["Pass"] >= rp["Run"] else "Run"
      renderKpiCard("Situation Lean", f"{lean} ({max(rp['Pass'], rp['Run'])*100:.1f}%)", f"Pass {rp['Pass']*100:.0f}% / Run {rp['Run']*100:.0f}%")
    with k2:
      renderKpiCard("Safety Shell", topShell[0], f"{topShell[1]*100:.1f}% confidence")
    with k3:
      renderKpiCard("Man vs Zone", topMz[0], f"{topMz[1]*100:.1f}% confidence")
    with k4:
      renderKpiCard("Likely Coverage", topCov[0], f"{topCov[1]*100:.1f}% confidence")
    with k5:
      renderKpiCard("Blitz / Box", f"{blitzP*100:.1f}% Blitz", f"{topBox[0]} | {topFront[0]}")

    colImg, colRight=st.columns([1.25, 1.0])
    with colImg:
      st.markdown('<div class="section-title">Vision Detection Overlay</div>', unsafe_allow_html=True)
      st.image(
        cv2.cvtColor(res["overlay"], cv2.COLOR_BGR2RGB),
        caption=f"Detected {res['nPlayers']} players and {res['nLines']} yard lines",
        use_container_width=True,
      )

      st.markdown('<div class="section-title">Ranked Offensive Play Types (Expected EPA)</div>', unsafe_allow_html=True)
      playRows=[]
      for idx, p in enumerate(res["rankedPlays"], start=1):
        playRows.append({
          "Rank": idx,
          "Play Type": p["playType"],
          "Expected EPA": f"{p['expectedEpa']:+.4f}",
          "Uncertainty (+/-)": f"{p['uncertaintyStd']:.4f}",
        })
      st.dataframe(pd.DataFrame(playRows), hide_index=True, use_container_width=True)

    with colRight:
      st.markdown('<div class="section-title">Coverage Breakdown</div>', unsafe_allow_html=True)
      renderProbBars(dl["coverage"], topN=5)

      st.markdown('<div class="section-title">Shell and Man/Zone</div>', unsafe_allow_html=True)
      cSub1, cSub2=st.columns(2)
      with cSub1:
        renderProbBars(dl["shell"])
      with cSub2:
        renderProbBars(dl["manZone"])

      st.markdown('<div class="section-title">Pressure and Run Front</div>', unsafe_allow_html=True)
      cSub3, cSub4=st.columns(2)
      with cSub3:
        renderProbBars(dl["blitz"], warnKeys={"Blitz"})
        renderProbBars(dl["runFront"])
      with cSub4:
        renderProbBars(dl["runBox"])
else:
  st.info("Upload a pre-snap image or select a synthetic sample above to run the pipeline.")
