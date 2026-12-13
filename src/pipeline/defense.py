def predictDefenseStage(posDf, p2Bundle):
  defProbs={}
  confidences={}
  for name, obj in p2Bundle["models"].items():
    probs=obj["model"].predict_proba(posDf)[0]
    defProbs[name]={cls: round(float(p), 4) for cls, p in zip(obj["classes"], probs)}
    confidences[name]=round(float(max(probs)), 4)
  meanConf=sum(confidences.values()) / max(1, len(confidences))
  return {
    "ok": True,
    "defensiveLook": defProbs,
    "confidences": confidences,
    "confidence": round(float(meanConf), 4),
  }
