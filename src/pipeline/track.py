def trackVideoFrames(frames, fps=10.0):
  # Video tracking interface for 10 Hz clips (Set B video download is blocked by 403)
  return {
    "ok": False,
    "tracks": [],
    "confidence": 0.0,
    "note": "Static image mode; Set B 10 Hz video clips unavailable (Kaggle 403).",
  }
