import json
import os
import tempfile
import cv2
from src.configLoader import loadConfig
from src.pipeline.explain import buildCoverageTop5PlusOther
from src.pipeline.ingest import ingestImage
from src.predictorPipeline import DefensivePredictorPipeline


SCHEMA_VERSION = 2
RELEASE_ID_TOKEN = "__VISUALIZER_RELEASE_ID__"
EXPECTED_SYNTHETIC = tuple(f"play_{i:02d}.png" for i in range(1, 9))

N_DROPBACKS = 1534
N_RUNS = 998
N_ALL_PLAYS = N_DROPBACKS + N_RUNS  # 2532

SHARED_SITUATION_KEYS = (
  "down",
  "yardsToGo",
  "yardline100",
  "scoreDiff",
  "gameSecondsRemaining",
  "posWinProb",
  "offenseFormation",
  "receiverAlignment",
)

# Measured display-only crop boxes (x0, y0, x1, y1) applied AFTER detection and
# overlay rendering so model inputs stay uncropped while published WebPs remove
# top-edge UI artifacts (circled X, cut sideline legs) and bottom scorebugs.
DISPLAY_CROPS = {
  # 1024x523 -> 1024x422: removes top circled X (ends y=28) & cut legs; crops above blue 3RD & 6 bar (y=454) & C. WARD stat.
  "ten_lv_3rd_and_6": (0, 30, 1024, 452),
  # 1024x531 -> 1024x456: top turf clean; crops above black 3RD & 1 bar (y=459) & 3RD DOWN CONVERSION PCT graphic.
  "ten_lv_3rd_and_1": (0, 0, 1024, 456),
  # 1024x572 -> 1024x445: removes top cut sideline legs (ends y=9); crops above black 1ST & 10 bar (y=458) & F. MENDOZA stat.
  "ten_lv_1st_and_10": (0, 10, 1024, 455),
}

BASE_RATES = {
  "isPass": {"label": "Pass", "n": N_ALL_PLAYS, "rate": 0.6058},
  "manZone": {"label": "Zone", "n": N_DROPBACKS, "rate": 0.6975},
  "coverage": {"label": "Cover-3", "n": N_DROPBACKS, "rate": 0.3292},
  "blitz": {"label": "NoBlitz", "n": N_DROPBACKS, "rate": 0.7269},
  "shell": {"label": "Single-High", "n": N_DROPBACKS, "rate": 0.5391},
  "runBox": {"label": "Light(<=6)", "n": N_RUNS, "rate": 0.5862},
  "runFront": {"label": "4-Down", "n": N_RUNS, "rate": 0.5691},
}

PER_CLASS_BASE_RATES = {
  "isPass": {
    "n": N_ALL_PLAYS,
    "rates": {"Pass": 0.6058, "Run": 0.3942},
  },
  "manZone": {
    "n": N_DROPBACKS,
    "rates": {"Zone": 0.6975, "Man": 0.2568, "Other": 0.0456},
  },
  "coverage": {
    "n": N_DROPBACKS,
    "rates": {
      "Cover-3": 0.3292,
      "Cover-1": 0.2099,
      "Quarters": 0.1525,
      "Cover-2": 0.1428,
      "Cover-6": 0.0730,
      "Other": 0.0535,
      "Cover-0": 0.0391,
    },
  },
  "blitz": {
    "n": N_DROPBACKS,
    "rates": {"NoBlitz": 0.7269, "Blitz": 0.2731},
  },
  "shell": {
    "n": N_DROPBACKS,
    "rates": {"Single-High": 0.5391, "Two-High": 0.3761, "Other": 0.0847},
  },
  "runBox": {
    "n": N_RUNS,
    "rates": {"Light(<=6)": 0.5862, "Standard(7)": 0.2675, "Heavy(8+)": 0.1463},
  },
  "runFront": {
    "n": N_RUNS,
    "rates": {"4-Down": 0.5691, "5-Down": 0.2295, "3-Down": 0.2014},
  },
}

SOURCE_URLS = {
  "espn": "https://www.espn.com/nfl/playbyplay/_/gameId/401873152",
  "pfr": "https://www.pro-football-reference.com/boxscores/202612270rai.htm",
}
SOURCE_ACCESSED_DATE = "2027-01-01"

REAL_BROADCAST_EXAMPLES = [
  {
    "id": "ten_lv_3rd_and_6",
    "path": "docs/samples_real/ten_lv_3rd_and_6.jpg",
    "label": "TEN @ LV · 3rd & 6 (Q2 8:58)",
    "source": "broadcast",
    "situation": {
      "down": 3,
      "yardsToGo": 6,
      "yardline100": 46,
      "yardlineDisplay": "LV 46",
      "possession": "TEN",
      "scoreDiff": -10,
      "scoreDisplay": "TEN 0, LV 10",
      "clockDisplay": "Q2 8:58",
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
      "nextPlay": "Q2 8:15: Thomas Morstead punted 35 yds, fair catch at LV 18",
      "coverageGroundTruth": "Not charted in public play-by-play",
    },
    "provenance": {
      "sourceUrls": dict(SOURCE_URLS),
      "sourceAccessedDate": SOURCE_ACCESSED_DATE,
      "displayCrop": list(DISPLAY_CROPS["ten_lv_3rd_and_6"]),
    },
  },
  {
    "id": "ten_lv_3rd_and_1",
    "path": "docs/samples_real/ten_lv_3rd_and_1.jpg",
    "label": "TEN @ LV · 3rd & 1 (Q1 12:46)",
    "source": "broadcast",
    "situation": {
      "down": 3,
      "yardsToGo": 1,
      "yardline100": 39,
      "yardlineDisplay": "TEN 39",
      "possession": "LV",
      "scoreDiff": 0,
      "scoreDisplay": "TEN 0, LV 0",
      "clockDisplay": "Q1 12:46",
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
      "nextPlay": "Q1 12:09: Frame 3 (1st & 10 at TEN 27)",
      "coverageGroundTruth": "Not charted in public play-by-play",
    },
    "provenance": {
      "sourceUrls": dict(SOURCE_URLS),
      "sourceAccessedDate": SOURCE_ACCESSED_DATE,
      "displayCrop": list(DISPLAY_CROPS["ten_lv_3rd_and_1"]),
    },
  },
  {
    "id": "ten_lv_1st_and_10",
    "path": "docs/samples_real/ten_lv_1st_and_10.jpg",
    "label": "TEN @ LV · 1st & 10 (Q1 12:09)",
    "source": "broadcast",
    "situation": {
      "down": 1,
      "yardsToGo": 10,
      "yardline100": 27,
      "yardlineDisplay": "TEN 27",
      "possession": "LV",
      "scoreDiff": 0,
      "scoreDisplay": "TEN 0, LV 0",
      "clockDisplay": "Q1 12:09",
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
      "nextPlay": "Q1 11:29: Fernando Mendoza scrambled up the middle for 2 yds",
      "coverageGroundTruth": "Not charted in public play-by-play",
    },
    "provenance": {
      "sourceUrls": dict(SOURCE_URLS),
      "sourceAccessedDate": SOURCE_ACCESSED_DATE,
      "displayCrop": list(DISPLAY_CROPS["ten_lv_1st_and_10"]),
    },
  },
]


def _atomicWriteJson(outPath, payload):
  outDir = os.path.dirname(os.path.abspath(outPath))
  os.makedirs(outDir, exist_ok=True)
  raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
  fd, tmpPath = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=outDir)
  try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
      f.write(raw)
    os.replace(tmpPath, outPath)
  except Exception:
    if os.path.exists(tmpPath):
      os.remove(tmpPath)
    raise


def applyDisplayCrop(imgBgr, cropBox):
  if cropBox is None:
    return imgBgr
  x0, y0, x1, y1 = cropBox
  h, w = imgBgr.shape[:2]
  if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
    raise ValueError(f"Invalid displayCrop {cropBox} for image size {w}x{h}")
  return imgBgr[y0:y1, x0:x1]


def saveWebp(imgBgr, outPath, maxWidth=1280, quality=80):
  h, w = imgBgr.shape[:2]
  if w > maxWidth:
    newW = int(maxWidth)
    newH = max(1, int(round(h * (newW / float(w)))))
    imgOut = cv2.resize(imgBgr, (newW, newH), interpolation=cv2.INTER_AREA)
  else:
    imgOut = imgBgr
  ok = cv2.imwrite(outPath, imgOut, [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)])
  if not ok:
    raise RuntimeError(f"cv2.imwrite failed for {outPath}")
  size = os.path.getsize(outPath)
  if size <= 0:
    raise RuntimeError(f"Exported WebP is empty: {outPath}")
  return imgOut.shape[1], imgOut.shape[0]


def _ensureCoverageOtherAndSum(covProbs):
  cov = dict(buildCoverageTop5PlusOther(covProbs or {}))
  if "Other" not in cov:
    cov["Other"] = 0.0
  total = sum(cov.values())
  if abs(total - 1.0) > 0.002:
    raise ValueError(f"coverageTop5PlusOther sum {total:.4f} outside 1.0 +- 0.002: {cov}")
  return cov


def buildRecord(
  pipe,
  playIdKey,
  path,
  situation,
  label,
  source,
  outDir,
  provenance=None,
  gameId=None,
  playId=None,
  autoExtract=True,
):
  if not os.path.exists(path):
    raise FileNotFoundError(f"Missing frame file: {path}")

  if source == "broadcast" and autoExtract:
    raise ValueError(f"Broadcast play {playIdKey} must run with autoExtract=False")

  ing = ingestImage(filePath=path)
  if not ing["ok"]:
    raise RuntimeError(f"Failed to ingest {path}: {ing.get('error')}")

  sitInput = dict(situation)
  res = pipe.predictFromImage(ing["imgBgr"], sitInput, quietStyle=True, autoExtract=autoExtract)
  if not res["ok"]:
    raise RuntimeError(f"Failed pipeline on {path}: {res.get('error')}")

  if source == "broadcast":
    autoSit = res.get("autoSituation")
    if autoSit is not None:
      for k in SHARED_SITUATION_KEYS:
        if k in autoSit and k in situation and autoSit[k] != situation[k]:
          raise ValueError(
            f"Pipeline overrode broadcast situation field {k!r} for {playIdKey}: "
            f"expected {situation[k]!r}, got {autoSit[k]!r}"
          )
    for k in SHARED_SITUATION_KEYS:
      if sitInput[k] != situation[k]:
        raise ValueError(f"Broadcast situation input mutated for {playIdKey}: {k!r}")

  cropBox = tuple(provenance["displayCrop"]) if (provenance and provenance.get("displayCrop")) else None
  frameForSave = applyDisplayCrop(ing["imgBgr"], cropBox)
  overlayForSave = applyDisplayCrop(res["overlay"], cropBox)

  framesDir = os.path.join(outDir, "frames")
  overlaysDir = os.path.join(outDir, "overlays")
  os.makedirs(framesDir, exist_ok=True)
  os.makedirs(overlaysDir, exist_ok=True)

  frameWebpName = f"{playIdKey}.webp"
  overlayWebpName = f"{playIdKey}_overlay.webp"
  thumbWebpName = f"{playIdKey}_thumb.webp"
  imgW, imgH = saveWebp(frameForSave, os.path.join(framesDir, frameWebpName), maxWidth=1280, quality=80)
  saveWebp(overlayForSave, os.path.join(overlaysDir, overlayWebpName), maxWidth=1280, quality=80)
  saveWebp(overlayForSave, os.path.join(overlaysDir, thumbWebpName), maxWidth=480, quality=80)

  if source == "broadcast":
    sitRecord = {
      "down": situation["down"],
      "yardsToGo": situation["yardsToGo"],
      "yardline100": situation["yardline100"],
      "yardlineDisplay": situation["yardlineDisplay"],
      "yardlineExtracted": True,
      "possession": situation["possession"],
      "scoreDiff": situation["scoreDiff"],
      "scoreDisplay": situation["scoreDisplay"],
      "clockDisplay": situation["clockDisplay"],
      "gameSecondsRemaining": situation["gameSecondsRemaining"],
      "posWinProb": situation["posWinProb"],
      "offenseFormation": situation["offenseFormation"],
      "receiverAlignment": situation["receiverAlignment"],
      "defensiveTeam": situation["defensiveTeam"],
      "gameDate": situation["gameDate"],
      "venue": situation["venue"],
      "broadcast": situation["broadcast"],
      "finalScore": situation["finalScore"],
      "formationTag": situation["formationTag"],
      "actualPlay": situation["actualPlay"],
      "actualResult": situation["actualResult"],
      "nextPlay": situation["nextPlay"],
      "coverageGroundTruth": situation["coverageGroundTruth"],
    }
    provRecord = {
      "sourceUrls": dict(provenance["sourceUrls"]),
      "sourceAccessedDate": provenance["sourceAccessedDate"],
      "displayCrop": list(cropBox) if cropBox else None,
    }
  else:
    sitOut = res.get("autoSituation", situation) if autoExtract else situation
    sitRecord = {
      "isPlaceholderContext": True,
      "down": 2,
      "yardsToGo": 7,
      "yardline100": 45,
      "yardlineExtracted": bool(sitOut.get("yardlineExtracted", False)),
      "scoreDiff": 0,
      "gameSecondsRemaining": 1800,
      "posWinProb": sitOut.get("posWinProb", situation["posWinProb"]),
      "offenseFormation": sitOut.get("offenseFormation", situation["offenseFormation"]),
      "receiverAlignment": sitOut.get("receiverAlignment", situation["receiverAlignment"]),
      "gameId": gameId,
      "playId": playId,
    }
    provRecord = {
      "sourceUrls": None,
      "sourceAccessedDate": None,
      "displayCrop": None,
    }

  evidence = res["evidence"]
  covTop5PlusOther = _ensureCoverageOtherAndSum(res["defensiveLook"].get("coverage", {}))

  return {
    "id": playIdKey,
    "name": os.path.basename(path),
    "source": source,
    "label": label,
    "assets": {
      "framePath": f"visualizer/frames/{frameWebpName}",
      "overlayPath": f"visualizer/overlays/{overlayWebpName}",
      "thumbPath": f"visualizer/overlays/{thumbWebpName}",
      "imageWidth": imgW,
      "imageHeight": imgH,
    },
    "situation": sitRecord,
    "model": {
      "runPass": res["runPass"],
      "defensiveLook": res["defensiveLook"],
      "coverageTop5PlusOther": covTop5PlusOther,
      "rankedPlays": res["rankedPlays"],
      "rationale": res["rationale"],
    },
    "detection": {
      "nOffense": res["nOffense"],
      "nDefense": res["nDefense"],
      "nPlayers": res["nPlayers"],
      "exact11v11": res["exact11v11"],
      "degraded": bool(evidence.get("degraded", False)),
      "qualityGate": evidence.get("qualityGate"),
      "stageUsed": evidence.get("stageUsed"),
      "modelIdentity": evidence.get("modelIdentity"),
      "mappingMethod": evidence.get("mappingMethod"),
      "coordinates": {
        "off": res["offCoords"],
        "def": res["defCoords"],
        "box": res.get("boxCoords"),
      },
      "evidence": evidence,
    },
    "provenance": provRecord,
  }


def exportVisualizerData(cfg, outDir="docs/visualizer"):
  framesDir = os.path.join(outDir, "frames")
  overlaysDir = os.path.join(outDir, "overlays")
  os.makedirs(framesDir, exist_ok=True)
  os.makedirs(overlaysDir, exist_ok=True)
  pipe = DefensivePredictorPipeline(cfg)
  records = []

  for item in REAL_BROADCAST_EXAMPLES:
    if not os.path.exists(item["path"]):
      raise FileNotFoundError(f"Missing real broadcast example: {item['path']}")
    rec = buildRecord(
      pipe=pipe,
      playIdKey=item["id"],
      path=item["path"],
      situation=item["situation"],
      label=item["label"],
      source=item["source"],
      outDir=outDir,
      provenance=item["provenance"],
      autoExtract=False,
    )
    print(
      f"Broadcast {item['id']}: {rec['detection']['nOffense']} off / {rec['detection']['nDefense']} def, "
      f"{rec['assets']['imageWidth']}x{rec['assets']['imageHeight']}, {rec['detection']['mappingMethod']}"
    )
    records.append(rec)

  samplesDir = cfg["paths"]["samplesDir"]
  baseSituation = {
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
  for name in EXPECTED_SYNTHETIC:
    path = os.path.join(samplesDir, name)
    if not os.path.exists(path):
      raise FileNotFoundError(f"Missing expected synthetic sample: {path}")
    metaPath = os.path.splitext(path)[0] + ".json"
    gameId = None
    playId = None
    if os.path.exists(metaPath):
      with open(metaPath, "r", encoding="utf-8") as mf:
        meta = json.load(mf)
      gameId = meta.get("gameId")
      playId = meta.get("playId")
    stem = os.path.splitext(name)[0]
    label = f"{name} · play {playId}" if playId else name
    rec = buildRecord(
      pipe=pipe,
      playIdKey=stem,
      path=path,
      situation=baseSituation,
      label=label,
      source="synthetic",
      outDir=outDir,
      provenance=None,
      gameId=gameId,
      playId=playId,
      autoExtract=True,
    )
    records.append(rec)

  visionMetricsPath = os.path.join(cfg["paths"]["modelsDir"], "visionEvalMetrics.json")
  visionSummary = {}
  if os.path.exists(visionMetricsPath):
    with open(visionMetricsPath, "r", encoding="utf-8") as f:
      visionSummary = json.load(f)

  payload = {
    "schemaVersion": SCHEMA_VERSION,
    "releaseId": RELEASE_ID_TOKEN,
    "mode": "recorded-visualizer",
    "sampleCount": len(records),
    "broadcastCount": sum(1 for r in records if r["source"] == "broadcast"),
    "syntheticCount": sum(1 for r in records if r["source"] == "synthetic"),
    "baseRates": BASE_RATES,
    "perClassBaseRates": PER_CLASS_BASE_RATES,
    "visionSummary": visionSummary,
    "plays": records,
  }
  outJson = os.path.join(outDir, "data.json")
  _atomicWriteJson(outJson, payload)
  print(
    f"Exported schema v{SCHEMA_VERSION}: {len(records)} recorded plays "
    f"({payload['broadcastCount']} broadcast, {payload['syntheticCount']} synthetic) to {outJson}"
  )


def main():
  cfg = loadConfig("config.yaml")
  exportVisualizerData(cfg)


if __name__ == "__main__":
  main()
