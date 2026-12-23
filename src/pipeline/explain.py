def generateRationaleBullets(posFeats, defProbs, runPass, situation):
  bullets=[]

  deep8=int(round(posFeats.get("deepCount8", 0)))
  maxDepth=float(posFeats.get("safetyDepthMax", 0.0))
  topShell=max(defProbs.get("shell", {"Other": 1.0}).items(), key=lambda x: x[1])
  topCov=max(defProbs.get("coverage", {"Other": 1.0}).items(), key=lambda x: x[1])
  if deep8 >= 2:
    bullets.append(
      f"{deep8} defenders align 8+ yards deep (max depth {maxDepth:.1f} yds), "
      f"pointing to a {topShell[0]} shell ({topShell[1]*100:.1f}%) and {topCov[0]} ({topCov[1]*100:.1f}%)."
    )
  elif deep8 == 1:
    bullets.append(
      f"1 defender aligns 8+ yards deep (max depth {maxDepth:.1f} yds), "
      f"consistent with a {topShell[0]} shell ({topShell[1]*100:.1f}%) and {topCov[0]} ({topCov[1]*100:.1f}%)."
    )
  else:
    bullets.append(
      f"No defenders align beyond 8 yards (max depth {maxDepth:.1f} yds), "
      f"indicating {topShell[0]} pressure or tight coverage ({topCov[0]} {topCov[1]*100:.1f}%)."
    )

  boxCnt=int(round(posFeats.get("boxCount", 0)))
  dlCnt=int(round(posFeats.get("dlCount", 0)))
  topBox=max(defProbs.get("runBox", {"Standard(7)": 1.0}).items(), key=lambda x: x[1])
  topFront=max(defProbs.get("runFront", {"4-Down": 1.0}).items(), key=lambda x: x[1])
  blitzP=float(defProbs.get("blitz", {}).get("Blitz", 0.0)) * 100.0
  bullets.append(
    f"{boxCnt} defenders sit in the tackle box with {dlCnt} near the line, "
    f"reading as {topBox[0]} and {topFront[0]} ({topFront[1]*100:.1f}%) with {blitzP:.1f}% blitz probability."
  )

  spreadW=float(posFeats.get("offSpreadWidth", 0.0))
  backCnt=int(round(posFeats.get("offBackfieldCount", 0)))
  formName=str(situation.get("offenseFormation", "SHOTGUN")).replace("_", " ").title()
  alignName=str(situation.get("receiverAlignment", "2x2"))
  if backCnt == 0:
    backDesc="0 backs behind the line"
  elif backCnt == 1:
    backDesc="only the QB in the backfield"
  elif backCnt == 2:
    backDesc="1 RB in the backfield"
  else:
    backDesc=f"{backCnt - 1} RBs in the backfield"
  bullets.append(
    f"Offense spans {spreadW:.1f} yards wide with {backDesc}, "
    f"matching {formName} in a {alignName} alignment."
  )

  down=int(situation.get("down", 1))
  ytg=int(situation.get("yardsToGo", 10))
  gameSec=float(situation.get("gameSecondsRemaining", 1800))
  passP=float(runPass.get("Pass", 0.5)) * 100.0
  runP=100.0 - passP
  lean="Pass" if passP >= runP else "Run"

  clockNote=""
  if 1800.0 < gameSec <= 1920.0:
    clockNote=" in a Q2 two-minute drill before halftime"
  elif gameSec <= 120.0:
    clockNote=" in a Q4 two-minute drill"
  elif gameSec <= 900.0:
    clockNote=" in the 4th quarter"

  bullets.append(
    f"On down {down} with {ytg} yards to go{clockNote} against a {topBox[0]} box, "
    f"historical tendency leans {lean} ({max(passP, runP):.1f}%)."
  )

  return bullets
