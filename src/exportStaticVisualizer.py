import glob
import json
import os
import cv2
from src.configLoader import loadConfig
from src.pipeline.ingest import ingestImage
from src.predictorPipeline import DefensivePredictorPipeline


REAL_BROADCAST_EXAMPLES=[
  {
    "path": "docs/samples_real/ten_lv_3rd_and_6.jpg",
    "label": "TEN @ LV · 3rd & 6 (Q2 8:58)",
    "source": "broadcast",
    "situation": {
      "down": 3,
      "yardsToGo": 6,
      "yardline100": 47,
      "scoreDiff": -10,
      "gameSecondsRemaining": 2338,
      "posWinProb": 0.24,
      "offenseFormation": "SHOTGUN",
      "receiverAlignment": "2x2",
      "defensiveTeam": "UNK",
      "hasMotionAtSnap": 0,
      "hasShiftSinceLineset": 0,
      "hasMotionSinceLineset": 0,
    },
  },
  {
    "path": "docs/samples_real/ten_lv_3rd_and_1.jpg",
    "label": "TEN @ LV · 3rd & 1 (Q1 12:46)",
    "source": "broadcast",
    "situation": {
      "down": 3,
      "yardsToGo": 1,
      "yardline100": 41,
      "scoreDiff": 0,
      "gameSecondsRemaining": 3466,
      "posWinProb": 0.52,
      "offenseFormation": "SHOTGUN",
      "receiverAlignment": "2x2",
      "defensiveTeam": "UNK",
      "hasMotionAtSnap": 0,
      "hasShiftSinceLineset": 0,
      "hasMotionSinceLineset": 0,
    },
  },
  {
    "path": "docs/samples_real/ten_lv_1st_and_10.jpg",
    "label": "TEN @ LV · 1st & 10 (Q1 12:09)",
    "source": "broadcast",
    "situation": {
      "down": 1,
      "yardsToGo": 10,
      "yardline100": 27,
      "scoreDiff": 0,
      "gameSecondsRemaining": 3429,
      "posWinProb": 0.58,
      "offenseFormation": "SHOTGUN",
      "receiverAlignment": "2x2",
      "defensiveTeam": "UNK",
      "hasMotionAtSnap": 0,
      "hasShiftSinceLineset": 0,
      "hasMotionSinceLineset": 0,
    },
  },
]


def buildRecord(pipe, path, situation, label, source, overlayName, outDir, gameId=None, playId=None, autoExtract=True):
  ing=ingestImage(filePath=path)
  if not ing["ok"]:
    print(f"Skipping {path}: {ing.get('error')}")
    return None
  res=pipe.predictFromImage(ing["imgBgr"], situation, quietStyle=True, autoExtract=autoExtract)
  if not res["ok"]:
    print(f"Failed pipeline on {path}: {res.get('error')}")
    return None

  overlaysDir=os.path.join(outDir, "overlays")
  overlayPath=os.path.join(overlaysDir, overlayName)
  cv2.imwrite(overlayPath, res["overlay"])

  sitOut=res.get("autoSituation", situation) if autoExtract else situation
  return {
    "name": os.path.basename(path),
    "label": label,
    "source": source,
    "gameId": gameId,
    "playId": playId,
    "overlayPath": f"visualizer/overlays/{overlayName}",
    "situation": {
      "down": sitOut.get("down", situation["down"]),
      "yardsToGo": sitOut.get("yardsToGo", situation["yardsToGo"]),
      "yardline100": sitOut.get("yardline100", situation["yardline100"]),
      "yardlineExtracted": sitOut.get("yardlineExtracted", not autoExtract),
      "scoreDiff": sitOut.get("scoreDiff", situation["scoreDiff"]),
      "gameSecondsRemaining": sitOut.get("gameSecondsRemaining", situation["gameSecondsRemaining"]),
      "posWinProb": sitOut.get("posWinProb", situation["posWinProb"]),
      "offenseFormation": sitOut.get("offenseFormation", situation["offenseFormation"]),
      "receiverAlignment": sitOut.get("receiverAlignment", situation["receiverAlignment"]),
    },
    "nPlayers": res["nPlayers"],
    "nLines": res["nLines"],
    "nOffense": res["nOffense"],
    "nDefense": res["nDefense"],
    "exact11v11": res["exact11v11"],
    "countWarning": res["countWarning"],
    "runPass": res["runPass"],
    "defensiveLook": res["defensiveLook"],
    "rankedPlays": res["rankedPlays"],
    "rationale": res["rationale"],
    "offCoords": res["offCoords"],
    "defCoords": res["defCoords"],
    "evidence": res["evidence"],
  }


def exportVisualizerData(cfg, outDir="docs/visualizer"):
  overlaysDir=os.path.join(outDir, "overlays")
  os.makedirs(overlaysDir, exist_ok=True)
  pipe=DefensivePredictorPipeline(cfg)
  records=[]

  # Put the 3 real broadcast game examples first so visitors see real film immediately
  for item in REAL_BROADCAST_EXAMPLES:
    if not os.path.exists(item["path"]):
      continue
    stem=os.path.splitext(os.path.basename(item["path"]))[0]
    rec=buildRecord(
      pipe, item["path"], item["situation"], item["label"], item["source"],
      f"{stem}_overlay.png", outDir, autoExtract=False,
    )
    if rec:
      print(f"Broadcast {stem}: {rec['nOffense']} off / {rec['nDefense']} def, {rec['nLines']} lines, {rec['evidence']['mappingMethod']}")
      records.append(rec)

  # Followed by the 8 strict 11v11 synthetic held-out plays
  samplesDir=cfg["paths"]["samplesDir"]
  samplePaths=sorted(glob.glob(os.path.join(samplesDir, "play_*.png")))
  baseSituation={
    "down": 2,
    "yardsToGo": 7,
    "yardline100": 45,
    "scoreDiff": 0,
    "gameSecondsRemaining": 1800,
    "posWinProb": 0.50,
    "offenseFormation": "SHOTGUN",
    "receiverAlignment": "2x2",
    "defensiveTeam": "UNK",
    "hasMotionAtSnap": 0,
    "hasShiftSinceLineset": 0,
    "hasMotionSinceLineset": 0,
  }
  for path in samplePaths:
    name=os.path.basename(path)
    metaPath=os.path.splitext(path)[0] + ".json"
    gameId=None
    playId=None
    if os.path.exists(metaPath):
      with open(metaPath, "r", encoding="utf-8") as mf:
        meta=json.load(mf)
      gameId=meta.get("gameId")
      playId=meta.get("playId")
    stem=os.path.splitext(name)[0]
    label=f"{name} · play {playId}" if playId else name
    rec=buildRecord(
      pipe, path, baseSituation, label, "synthetic",
      f"{stem}_overlay.png", outDir, gameId=gameId, playId=playId, autoExtract=True,
    )
    if rec:
      records.append(rec)

  visionMetricsPath=os.path.join(cfg["paths"]["modelsDir"], "visionEvalMetrics.json")
  visionSummary={}
  if os.path.exists(visionMetricsPath):
    with open(visionMetricsPath, "r", encoding="utf-8") as f:
      visionSummary=json.load(f)

  payload={
    "mode": "recorded-visualizer",
    "sampleCount": len(records),
    "broadcastCount": sum(1 for r in records if r["source"] == "broadcast"),
    "syntheticCount": sum(1 for r in records if r["source"] == "synthetic"),
    "visionSummary": visionSummary,
    "plays": records,
  }
  outJson=os.path.join(outDir, "data.json")
  with open(outJson, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
  print(f"Exported {len(records)} recorded plays ({payload['broadcastCount']} broadcast, {payload['syntheticCount']} synthetic) to {outJson}")


def main():
  cfg=loadConfig("config.yaml")
  exportVisualizerData(cfg)


if __name__ == "__main__":
  main()
