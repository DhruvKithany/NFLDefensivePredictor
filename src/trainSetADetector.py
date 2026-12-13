import argparse
import json
import os
import shutil
from ultralytics import YOLO
from src.configLoader import loadConfig, setSeeds


def trainDetector(cfg, epochs=6, imgsz=480):
  setSeeds(cfg["seed"])
  yamlPath=os.path.join("data", "rendered", "dataset.yaml")
  if not os.path.exists(yamlPath):
    raise FileNotFoundError(f"Missing {yamlPath}. Run python -m src.renderSetA first.")

  model=YOLO("yolov8n.pt")
  results=model.train(
    data=yamlPath,
    epochs=epochs,
    imgsz=imgsz,
    batch=16,
    device="cpu",
    workers=2,
    project="logs/yolo_setA",
    name="run1",
    exist_ok=True,
    seed=cfg["seed"],
    verbose=False,
  )

  bestSrc=os.path.join(str(results.save_dir), "weights", "best.pt")
  bestDst=os.path.join(cfg["paths"]["modelsDir"], "setA_detector.pt")
  os.makedirs(cfg["paths"]["modelsDir"], exist_ok=True)
  if os.path.exists(bestSrc):
    shutil.copy2(bestSrc, bestDst)

  # Evaluate on held-out test split
  trained=YOLO(bestDst if os.path.exists(bestDst) else "yolov8n.pt")
  valRes=trained.val(data=yamlPath, split="test", imgsz=imgsz, device="cpu", verbose=False)
  metrics={
    "precision": round(float(valRes.box.mp), 4),
    "recall": round(float(valRes.box.mr), 4),
    "mAP50": round(float(valRes.box.map50), 4),
    "mAP50_95": round(float(valRes.box.map), 4),
    "epochs": epochs,
    "imgsz": imgsz,
  }
  with open(os.path.join(cfg["paths"]["modelsDir"], "setA_detector_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
  print(json.dumps(metrics, indent=2))
  return metrics


def main():
  parser=argparse.ArgumentParser(description="Train 2-class YOLO detector on Set A")
  parser.add_argument("--config", default="config.yaml")
  parser.add_argument("--epochs", type=int, default=6)
  parser.add_argument("--imgsz", type=int, default=480)
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  trainDetector(cfg, epochs=args.epochs, imgsz=args.imgsz)


if __name__ == "__main__":
  main()
