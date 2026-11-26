import argparse
import glob
import os
import pandas as pd
from src.configLoader import loadConfig


def buildSnapTable(rawDir, outPath):
  os.makedirs(os.path.dirname(outPath), exist_ok=True)
  trackFiles=sorted(glob.glob(os.path.join(rawDir, "tracking_week_*.csv")))
  if not trackFiles:
    raise FileNotFoundError(f"No tracking_week_*.csv files found in {rawDir}")

  useCols=[
    "gameId", "playId", "nflId", "displayName", "frameId",
    "frameType", "jerseyNumber", "club", "playDirection",
    "x", "y", "s", "a", "dis", "o", "dir", "event"
  ]

  playersPath=os.path.join(rawDir, "players.csv")
  playersDf=pd.read_csv(playersPath, usecols=["nflId", "position", "weight"])

  snapChunks=[]
  for fpath in trackFiles:
    print(f"Processing {os.path.basename(fpath)}...")
    df=pd.read_csv(fpath, usecols=useCols, low_memory=False)
    snapMask=(df["frameType"] == "SNAP") | (df["event"] == "ball_snap")
    snapDf=df.loc[snapMask].copy()
    # keep one frame per playId if both SNAP and ball_snap match different frames
    firstFrame=snapDf.groupby(["gameId", "playId"])["frameId"].transform("min")
    snapDf=snapDf[snapDf["frameId"] == firstFrame].copy()
    snapChunks.append(snapDf)

  allSnap=pd.concat(snapChunks, ignore_index=True)
  allSnap=allSnap.merge(playersDf, on="nflId", how="left")
  allSnap.to_parquet(outPath, index=False)
  print(f"Saved snap-frame table to {outPath} with shape {allSnap.shape}")
  return allSnap


def main():
  parser=argparse.ArgumentParser(description="Build snap-frame table from tracking CSVs")
  parser.add_argument("--config", default="config.yaml")
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  buildSnapTable(cfg["paths"]["rawDir"], cfg["paths"]["snapParquet"])


if __name__ == "__main__":
  main()
