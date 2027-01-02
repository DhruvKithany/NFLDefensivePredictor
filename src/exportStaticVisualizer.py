import glob
import json
import os
import subprocess
import cv2
from src.configLoader import loadConfig
from src.pipeline.explain import buildCoverageTop5PlusOther
from src.pipeline.ingest import ingestImage
from src.predictorPipeline import DefensivePredictorPipeline


BASE_RATES={
  "shell": 0.5391,
  "manZone": 0.6975,
  "coverage": 0.3292,
  "blitz": 0.7269,
  "runBox": 0.5862,
  "runFront": 0.5691,
  "nDropbacks": 1534,
  "nRuns": 998,
}

PER_CLASS_BASE_RATES={
  "isPass": {"Pass": 0.6058, "Run": 0.3942},
  "manZone": {"Zone": 0.6975, "Man": 0.2568, "Other": 0.0456},
  "coverage": {
    "Cover-3": 0.3292,
    "Cover-1": 0.2099,
    "Quarters": 0.1525,
    "Cover-2": 0.1428,
    "Cover-6": 0.0730,
    "Other": 0.0535,
    "Cover-0": 0.0391,
  },
  "blitz": {"NoBlitz": 0.7269, "Blitz": 0.2731},
  "shell": {"Single-High": 0.5391, "Two-High": 0.3761, "Other": 0.0847},
  "runBox": {"Light(<=6)": 0.5862, "Standard(7)": 0.2675, "Heavy(8+)": 0.1463},
  "runFront": {"4-Down": 0.5691, "5-Down": 0.2295, "3-Down": 0.2014},
}


def _getBuildSha():
  # Captures the parent snapshot commit SHA (git rev-parse HEAD before committing the export).
  try:
    sha=subprocess.check_output(
      ["git", "rev-parse", "--short", "HEAD"],
      text=True,
      stderr=subprocess.DEVNULL,
    ).strip()
    return sha or "unknown"
  except Exception:
    return "unknown"


REAL_BROADCAST_EXAMPLES=[
  {
    "path": "docs/samples_real/ten_lv_3rd_and_6.jpg",
    "label": "TEN @ LV · 3rd & 6 (Q2 8:58)",
    "source": "broadcast",
    "situation": {
      "down": 3,
      "yardsToGo": 6,
      "yardline100": 46,
      "possession": "TEN",
      "scoreDiff": -10,
      "gameSecondsRemaining": 2338,
      "posWinProb": 0.24,
      "offenseFormation": "SHOTGUN",
      "receiverAlignment": "2x2",
      "defensiveTeam": "UNK",
      "hasMotionAtSnap": 0,
      "hasShiftSinceLineset": 0,
      "hasMotionSinceLineset": 0,
      "gameDate": "Sunday, December 27, 2026",
      "venue": "Allegiant Stadium, Las Vegas, NV",
      "broadcast": "FOX NFL",
      "finalScore": "LV 16, TEN 10",
      "formationTag": "No-huddle, shotgun",
      "actualPlay": "Cam Ward sacked by Adam Butler for -7 yds",
      "actualResult": "4th & 13 at TEN 47",
      "nextPlay": "Q2 8:15 — Thomas Morstead punted 35 yds, fair catch at LV 18",
      "coverageGroundTruth": "Not charted in public play-by-play",
      "sourceUrls": {
        "espn": "https://www.espn.com/nfl/playbyplay/_/gameId/401873152",
        "pfr": "https://www.pro-football-reference.com/boxscores/202612270rai.htm",
      },
      "sourceAccessedDate": "2027-01-01",
    },
  },
  {
    "path": "docs/samples_real/ten_lv_3rd_and_1.jpg",
    "label": "TEN @ LV · 3rd & 1 (Q1 12:46)",
    "source": "broadcast",
    "situation": {
      "down": 3,
      "yardsToGo": 1,
      "yardline100": 39,
      "possession": "LV",
      "scoreDiff": 0,
      "gameSecondsRemaining": 3466,
      "posWinProb": 0.52,
      "offenseFormation": "SHOTGUN",
      "receiverAlignment": "2x2",
      "defensiveTeam": "UNK",
      "hasMotionAtSnap": 0,
      "hasShiftSinceLineset": 0,
      "hasMotionSinceLineset": 0,
      "gameDate": "Sunday, December 27, 2026",
      "venue": "Allegiant Stadium, Las Vegas, NV",
      "broadcast": "FOX NFL",
      "finalScore": "LV 16, TEN 10",
      "formationTag": "Shotgun",
      "actualPlay": "Ashton Jeanty up the middle for 12 yds",
      "actualResult": "1st & 10 at TEN 27",
      "nextPlay": "Q1 12:09 — Frame 3 (1st & 10 at TEN 27)",
      "coverageGroundTruth": "Not applicable (run play); front not charted",
      "sourceUrls": {
        "espn": "https://www.espn.com/nfl/playbyplay/_/gameId/401873152",
        "pfr": "https://www.pro-football-reference.com/boxscores/202612270rai.htm",
      },
      "sourceAccessedDate": "2027-01-01",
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
      "possession": "LV",
      "scoreDiff": 0,
      "gameSecondsRemaining": 3429,
      "posWinProb": 0.58,
      "offenseFormation": "SHOTGUN",
      "receiverAlignment": "2x2",
      "defensiveTeam": "UNK",
      "hasMotionAtSnap": 0,
      "hasShiftSinceLineset": 0,
      "hasMotionSinceLineset": 0,
      "gameDate": "Sunday, December 27, 2026",
      "venue": "Allegiant Stadium, Las Vegas, NV",
      "broadcast": "FOX NFL",
      "finalScore": "LV 16, TEN 10",
      "formationTag": "Wildcat / off-ball",
      "actualPlay": "Ashton Jeanty right end for -2 yds",
      "actualResult": "2nd & 12 at TEN 29",
      "nextPlay": "Q1 11:29 — Fernando Mendoza scrambled up the middle for 2 yds",
      "coverageGroundTruth": "Not applicable (run play); front not charted",
      "sourceUrls": {
        "espn": "https://www.espn.com/nfl/playbyplay/_/gameId/401873152",
        "pfr": "https://www.pro-football-reference.com/boxscores/202612270rai.htm",
      },
      "sourceAccessedDate": "2027-01-01",
    },
  },
]


def saveWebp(imgBgr, outPath, maxWidth=1280, quality=80):
  h, w=imgBgr.shape[:2]
  if w > maxWidth:
    newW=int(maxWidth)
    newH=max(1, int(round(h * (newW / float(w)))))
    imgOut=cv2.resize(imgBgr, (newW, newH), interpolation=cv2.INTER_AREA)
  else:
    imgOut=imgBgr
  cv2.imwrite(outPath, imgOut, [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)])
  return os.path.getsize(outPath) if os.path.exists(outPath) else 0


def buildFieldProvenance(source, sitOut):
  if source == "broadcast":
    return {
      "down": "verified-pbp",
      "yardsToGo": "verified-pbp",
      "yardline100": "verified-pbp",
      "scoreDiff": "verified-pbp",
      "gameSecondsRemaining": "verified-pbp",
      "possession": "verified-pbp",
      "offenseFormation": "verified-pbp",
      "receiverAlignment": "default",
      "posWinProb": "default",
    }
  return {
    "down": "default",
    "yardsToGo": "default",
    "yardline100": "auto-geometry" if sitOut.get("yardlineExtracted") else "default",
    "scoreDiff": "default",
    "gameSecondsRemaining": "default",
    "posWinProb": "default",
    "offenseFormation": "auto-geometry",
    "receiverAlignment": "auto-geometry",
  }


def buildRecord(pipe, path, situation, label, source, overlayName, outDir, gameId=None, playId=None, autoExtract=True):
  ing=ingestImage(filePath=path)
  if not ing["ok"]:
    print(f"Skipping {path}: {ing.get('error')}")
    return None
  res=pipe.predictFromImage(ing["imgBgr"], situation, quietStyle=True, autoExtract=autoExtract)
  if not res["ok"]:
    print(f"Failed pipeline on {path}: {res.get('error')}")
    return None

  stem=os.path.splitext(os.path.basename(path))[0]
  framesDir=os.path.join(outDir, "frames")
  overlaysDir=os.path.join(outDir, "overlays")
  os.makedirs(framesDir, exist_ok=True)
  os.makedirs(overlaysDir, exist_ok=True)

  # Export WebP assets (max width 1280, quality 80) + 480w thumbnail
  frameWebpName=f"{stem}.webp"
  overlayWebpName=f"{stem}_overlay.webp"
  thumbWebpName=f"{stem}_thumb.webp"
  saveWebp(ing["imgBgr"], os.path.join(framesDir, frameWebpName), maxWidth=1280, quality=80)
  saveWebp(res["overlay"], os.path.join(overlaysDir, overlayWebpName), maxWidth=1280, quality=80)
  saveWebp(res["overlay"], os.path.join(overlaysDir, thumbWebpName), maxWidth=480, quality=80)

  sitOut=res.get("autoSituation", situation) if autoExtract else situation
  sitRecord={
    "down": sitOut.get("down", situation["down"]),
    "yardsToGo": sitOut.get("yardsToGo", situation["yardsToGo"]),
    "yardline100": sitOut.get("yardline100", situation["yardline100"]),
    "yardlineExtracted": sitOut.get("yardlineExtracted", not autoExtract),
    "scoreDiff": sitOut.get("scoreDiff", situation["scoreDiff"]),
    "gameSecondsRemaining": sitOut.get("gameSecondsRemaining", situation["gameSecondsRemaining"]),
    "posWinProb": sitOut.get("posWinProb", situation["posWinProb"]),
    "offenseFormation": sitOut.get("offenseFormation", situation["offenseFormation"]),
    "receiverAlignment": sitOut.get("receiverAlignment", situation["receiverAlignment"]),
  }
  for k in [
    "possession", "gameDate", "venue", "broadcast", "finalScore",
    "formationTag", "actualPlay", "actualResult", "nextPlay", "coverageGroundTruth",
    "sourceUrls", "sourceAccessedDate",
  ]:
    if k in situation:
      sitRecord[k]=situation[k]

  mirroredFields={}
  for k in [
    "actualPlay", "actualResult", "nextPlay", "coverageGroundTruth",
    "gameDate", "venue", "broadcast", "finalScore", "formationTag", "possession",
    "sourceUrls", "sourceAccessedDate",
  ]:
    if k in sitRecord:
      mirroredFields[k]=sitRecord[k]

  covTop5PlusOther=buildCoverageTop5PlusOther(res["defensiveLook"].get("coverage", {}))

  return {
    "name": os.path.basename(path),
    "label": label,
    "source": source,
    "gameId": gameId,
    "playId": playId,
    "framePath": f"visualizer/frames/{frameWebpName}",
    "overlayPath": f"visualizer/overlays/{overlayWebpName}",
    "thumbPath": f"visualizer/overlays/{thumbWebpName}",
    "situation": sitRecord,
    **mirroredFields,
    "fieldProvenance": buildFieldProvenance(source, sitOut),
    "nPlayers": res["nPlayers"],
    "nLines": res["nLines"],
    "nOffense": res["nOffense"],
    "nDefense": res["nDefense"],
    "exact11v11": res["exact11v11"],
    "countWarning": res["countWarning"],
    "runPass": res["runPass"],
    "defensiveLook": res["defensiveLook"],
    "coverageTop5PlusOther": covTop5PlusOther,
    "rankedPlays": res["rankedPlays"],
    "rationale": res["rationale"],
    "offCoords": res["offCoords"],
    "defCoords": res["defCoords"],
    "boxCoords": res.get("boxCoords"),
    "evidence": res["evidence"],
  }


def exportVisualizerData(cfg, outDir="docs/visualizer"):
  framesDir=os.path.join(outDir, "frames")
  overlaysDir=os.path.join(outDir, "overlays")
  os.makedirs(framesDir, exist_ok=True)
  os.makedirs(overlaysDir, exist_ok=True)
  pipe=DefensivePredictorPipeline(cfg)
  records=[]

  # Put the 3 real broadcast game examples first so visitors see real film immediately
  for item in REAL_BROADCAST_EXAMPLES:
    if not os.path.exists(item["path"]):
      raise FileNotFoundError(f"Missing real broadcast example: {item['path']}")
    stem=os.path.splitext(os.path.basename(item["path"]))[0]
    rec=buildRecord(
      pipe, item["path"], item["situation"], item["label"], item["source"],
      f"{stem}_overlay.webp", outDir, autoExtract=False,
    )
    if rec:
      print(f"Broadcast {stem}: {rec['nOffense']} off / {rec['nDefense']} def, {rec['nLines']} lines, {rec['evidence']['mappingMethod']}")
      records.append(rec)

  # Followed by up to 8 synthetic stress/incomplete-count sample plays
  samplesDir=cfg["paths"]["samplesDir"]
  samplePaths=sorted(glob.glob(os.path.join(samplesDir, "play_*.png")))[:8]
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
      f"{stem}_overlay.webp", outDir, gameId=gameId, playId=playId, autoExtract=True,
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
    "buildSha": _getBuildSha(),
    "sampleCount": len(records),
    "broadcastCount": sum(1 for r in records if r["source"] == "broadcast"),
    "syntheticCount": sum(1 for r in records if r["source"] == "synthetic"),
    "baseRates": BASE_RATES,
    "perClassBaseRates": PER_CLASS_BASE_RATES,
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
