import os
import numpy as np
import pandas as pd


def parseGameClockSeconds(clockStr):
  if not isinstance(clockStr, str) or ":" not in clockStr:
    return 0
  parts=clockStr.split(":")
  try:
    return int(parts[0])*60 + int(parts[1])
  except ValueError:
    return 0


def computeYardline100(df):
  # distance from opponent endzone (1 to 99)
  side=df["yardlineSide"].fillna("")
  num=df["yardlineNumber"].fillna(50).astype(float)
  pos=df["possessionTeam"].fillna("")
  isOwn=(side == pos)
  yl100=np.where(isOwn, 100.0-num, num)
  return np.clip(yl100, 1.0, 99.0)


def mapCoverageGroup(covSeries):
  cov=covSeries.fillna("Other").astype(str)
  mapping={
    "Cover-3": "Cover-3",
    "Cover-3 Seam": "Cover-3",
    "Cover-3 Cloud Left": "Cover-3",
    "Cover-3 Cloud Right": "Cover-3",
    "Cover-3 Double Cloud": "Cover-3",
    "Cover-1": "Cover-1",
    "Cover-1 Double": "Cover-1",
    "Quarters": "Quarters",
    "Cover-2": "Cover-2",
    "Cover 6-Left": "Cover-6",
    "Cover-6 Right": "Cover-6",
    "Cover-0": "Cover-0",
  }
  return cov.map(lambda x: mapping.get(x, "Other"))


def deriveOffPlayType(df):
  isPass=(df["isPass"] == 1)
  pa=df["playAction"].fillna(False).astype(bool)
  pLen=df["passLength"].fillna(5.0).astype(float)
  rushLoc=df["rushLocationType"].fillna("INSIDE").astype(str)

  out=[]
  for p, isPa, pl, rl in zip(isPass, pa, pLen, rushLoc):
    if not p:
      if "OUTSIDE" in rl:
        out.append("Outside Run")
      else:
        out.append("Inside Run")
    else:
      if isPa:
        out.append("Play Action Pass")
      elif pl >= 10.0:
        out.append("Deep Pass")
      else:
        out.append("Short Pass")
  return pd.Series(out, index=df.index)


def buildPhase1Table(rawDir):
  gamesDf=pd.read_csv(os.path.join(rawDir, "games.csv"), usecols=["gameId", "homeTeamAbbr", "visitorTeamAbbr", "week"])
  playsDf=pd.read_csv(os.path.join(rawDir, "plays.csv"), low_memory=False)
  ppDf=pd.read_csv(
    os.path.join(rawDir, "player_play.csv"),
    usecols=[
      "gameId", "playId", "wasInitialPassRusher",
      "inMotionAtBallSnap", "shiftSinceLineset", "motionSinceLineset"
    ],
    low_memory=False
  )

  for col in ["wasInitialPassRusher", "inMotionAtBallSnap", "shiftSinceLineset", "motionSinceLineset"]:
    ppDf[col]=ppDf[col].fillna(0).astype(int)

  ppAgg=ppDf.groupby(["gameId", "playId"], as_index=False).agg(
    numPassRushers=("wasInitialPassRusher", "sum"),
    hasMotionAtSnap=("inMotionAtBallSnap", "max"),
    hasShiftSinceLineset=("shiftSinceLineset", "max"),
    hasMotionSinceLineset=("motionSinceLineset", "max"),
  )

  df=playsDf.merge(gamesDf, on="gameId", how="left").merge(ppAgg, on=["gameId", "playId"], how="left")
  for col in ["numPassRushers", "hasMotionAtSnap", "hasShiftSinceLineset", "hasMotionSinceLineset"]:
    df[col]=df[col].fillna(0).astype(int)

  # filter nullified penalties and spikes/kneels
  df=df[df["playNullifiedByPenalty"] != "Y"].copy()
  df=df[df["qbKneel"].fillna(0) == 0].copy()

  isHomePos=(df["possessionTeam"] == df["homeTeamAbbr"])
  df["scoreDiff"]=np.where(
    isHomePos,
    df["preSnapHomeScore"]-df["preSnapVisitorScore"],
    df["preSnapVisitorScore"] - df["preSnapHomeScore"]
  )
  df["posWinProb"]=np.where(
    isHomePos,
    df["preSnapHomeTeamWinProbability"],
    df["preSnapVisitorTeamWinProbability"]
  )
  df["yardline100"]=computeYardline100(df)

  clockSec=df["gameClock"].map(parseGameClockSeconds)
  qtr=df["quarter"].clip(1, 5)
  df["gameSecondsRemaining"]=np.where(qtr <= 4, (4-qtr)*900 + clockSec, clockSec)
  df["quarterNum"]=qtr
  df["halfSecondsRemaining"]=np.where(qtr <= 2, (2-qtr)*900 + clockSec, np.where(qtr <= 4, (4-qtr)*900 + clockSec, clockSec))
  df["isTwoMinWarning"]=((qtr.isin([2, 4])) & (df["halfSecondsRemaining"] <= 120)).astype(int)
  df["isEndOfHalf"]=((qtr == 2) & (df["halfSecondsRemaining"] <= 120)).astype(int)
  df["isEndOfGame"]=((qtr >= 4) & (df["halfSecondsRemaining"] <= 120)).astype(int)
  df["clockPressure"]=np.abs(df["scoreDiff"]) / np.maximum(1.0, df["halfSecondsRemaining"] / 60.0)

  df["isPass"]=df["passResult"].notna().astype(int)
  df["isBlitz"]=(df["numPassRushers"] >= 5).astype(int)
  df["manZoneGroup"]=df["pff_manZone"].fillna("Other").astype(str)
  df["coverageGroup"]=mapCoverageGroup(df["pff_passCoverage"])
  df["offPlayType"]=deriveOffPlayType(df)

  df["offenseFormation"]=df["offenseFormation"].fillna("UNKNOWN").astype(str)
  df["receiverAlignment"]=df["receiverAlignment"].fillna("UNKNOWN").astype(str)
  df["playActionFlag"]=df["playAction"].fillna(False).astype(int)
  return df
