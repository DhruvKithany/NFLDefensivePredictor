import argparse
import glob
import os
import pandas as pd
from src.configLoader import loadConfig


def verifyRawData(rawDir):
  expectedCore=["games.csv", "plays.csv", "players.csv", "player_play.csv"]
  files=sorted(os.listdir(rawDir)) if os.path.exists(rawDir) else []
  print("Files in rawDir:", files)

  for fname in expectedCore:
    fpath=os.path.join(rawDir, fname)
    if not os.path.exists(fpath):
      print(f"MISSING: {fpath}")
      continue
    df=pd.read_csv(fpath, low_memory=False)
    nullRates=(df.isna().mean()*100).round(2).to_dict()
    print(f"\n=== {fname} shape={df.shape} ===")
    print("Columns & dtypes:", {k: str(v) for k, v in df.dtypes.items()})
    print("Null rates (%):", nullRates)

    if fname == "games.csv" and "season" in df.columns:
      print("Seasons in games.csv:", df["season"].value_counts().to_dict())
    if fname == "plays.csv":
      for col in ["pff_manZone", "pff_passCoverage", "passResult", "offenseFormation", "receiverAlignment"]:
        print(f"  {col} present={col in df.columns}")
        if col in df.columns:
          print(f"    top values: {df[col].value_counts(dropna=False).head(8).to_dict()}")

  trackFiles=sorted(glob.glob(os.path.join(rawDir, "tracking_week_*.csv")))
  print(f"\nFound {len(trackFiles)} tracking_week files.")
  if trackFiles:
    sampleDf=pd.read_csv(trackFiles[0], nrows=5000)
    print("Tracking sample columns:", list(sampleDf.columns))
    if "frameType" in sampleDf.columns:
      print("frameType values:", sampleDf["frameType"].value_counts(dropna=False).to_dict())
    if "event" in sampleDf.columns:
      print("event values (non-null):", sampleDf["event"].dropna().value_counts().head(10).to_dict())


def main():
  parser=argparse.ArgumentParser(description="Verify raw Kaggle dataset schemas and null rates")
  parser.add_argument("--config", default="config.yaml")
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  verifyRawData(cfg["paths"]["rawDir"])


if __name__ == "__main__":
  main()
