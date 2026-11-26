import argparse
import os
import shutil
import subprocess
import sys
from src.configLoader import loadConfig


def checkDiskSpace(path=".", minFreeGb=12.0):
  usage=shutil.disk_usage(path)
  freeGb = usage.free/(1024**3)
  print(f"Free disk space: {freeGb:.2f} GB")
  if freeGb < minFreeGb:
    print(f"Warning: free space {freeGb:.2f} GB is below {minFreeGb} GB")
  return freeGb


def downloadKaggleDataset(datasetSlug, rawDir):
  os.makedirs(rawDir, exist_ok=True)
  expectedFlag=os.path.join(rawDir, "games.csv")
  if os.path.exists(expectedFlag):
    print("Kaggle raw files already present, skipping download.")
    return True

  kaggleExe=os.path.join(os.path.dirname(sys.executable), "kaggle.exe")
  if not os.path.exists(kaggleExe):
    kaggleExe="kaggle"

  cmd=[kaggleExe, "datasets", "download", "-d", datasetSlug, "-p", rawDir, "--unzip"]
  print("Running:", " ".join(cmd))
  res=subprocess.run(cmd, capture_output=True, text=True)
  if res.returncode == 0 and os.path.exists(expectedFlag):
    print("Kaggle CLI download succeeded.")
    return True

  print("Kaggle CLI failed:", res.stderr)
  try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi()
    api.authenticate()
    api.dataset_download_files(datasetSlug, path=rawDir, unzip=True)
    if os.path.exists(expectedFlag):
      print("Kaggle Python API download succeeded.")
      return True
  except Exception as err:
    print("Kaggle Python API fallback failed:", err)
  return False


def downloadNflverse(seasons, outPath):
  os.makedirs(os.path.dirname(outPath), exist_ok=True)
  if os.path.exists(outPath):
    print("nflverse parquet already present, skipping.")
    return True

  try:
    import nfl_data_py as nfl
    import pandas as pd

    print(f"Fetching nflverse pbp for seasons {seasons}...")
    pbpCols=[
      "game_id", "play_id", "season", "week", "posteam", "defteam",
      "down", "ydstogo", "yardline_100", "score_differential",
      "game_seconds_remaining", "wp", "play_type", "epa", "yards_gained",
      "pass", "rush", "shotgun", "no_huddle", "offense_formation",
      "offense_personnel", "defense_personnel", "defenders_in_box",
      "number_of_pass_rushers", "defense_coverage_type", "defense_man_zone_type"
    ]
    pbpDf=nfl.import_pbp_data(seasons, downcast=True)
    availCols=[c for c in pbpCols if c in pbpDf.columns]
    missingCols=[c for c in pbpCols if c not in pbpDf.columns]
    print("nflverse pbp columns found:", len(availCols), "missing:", missingCols)
    pbpSub=pbpDf[availCols].copy()

    try:
      partDf=nfl.import_participation_data(seasons)
      print("nflverse participation columns:", list(partDf.columns))
      joinKeys=[k for k in ["nflverse_game_id", "play_id"] if k in partDf.columns]
      if "nflverse_game_id" in partDf.columns:
        partDf=partDf.rename(columns={"nflverse_game_id": "game_id"})
      if "game_id" in partDf.columns and "play_id" in partDf.columns:
        partCols=[c for c in partDf.columns if c not in pbpSub.columns or c in ["game_id", "play_id"]]
        pbpSub=pbpSub.merge(partDf[partCols], on=["game_id", "play_id"], how="left")
    except Exception as partErr:
      print("nflverse participation fetch warning:", partErr)

    pbpSub.to_parquet(outPath, index=False)
    print(f"Saved nflverse data to {outPath} with shape {pbpSub.shape}")
    return True
  except Exception as err:
    print("nflverse download failed:", err)
    return False


def main():
  parser=argparse.ArgumentParser(description="Download Kaggle and nflverse datasets")
  parser.add_argument("--config", default="config.yaml")
  args=parser.parse_args()

  cfg=loadConfig(args.config)
  checkDiskSpace(".")
  okKaggle=downloadKaggleDataset(cfg["data"]["kaggleDataset"], cfg["paths"]["rawDir"])
  okNfl=downloadNflverse(cfg["data"]["nflverseSeasons"], cfg["paths"]["nflverseParquet"])
  if not okKaggle:
    print("ERROR: Kaggle download failed.")
    sys.exit(1)
  if not okNfl:
    print("WARNING: nflverse download failed.")


if __name__ == "__main__":
  main()
