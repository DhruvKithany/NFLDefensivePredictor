"""CPU-friendly 1-class YOLOv8n helmet detector fine-tune on Kaggle Set B.

Reads ONLY `train` and `val` from the frozen `helmet_stills.yaml` dataset
built by `scripts/kaggle_set_b_convert.py`. Never touches `test_gold`.
Weights are stored under gitignored `artifacts/kaggle_set_b/weights_local_only/`
pending owner terms and license review.
"""

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from ultralytics import YOLO


def _sha256(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def main():
  parser = argparse.ArgumentParser(description="Train 1-class YOLOv8n helmet detector on Set B stills")
  parser.add_argument("--data", default="data/processed/kaggle_set_b/helmet_stills_yolo/helmet_stills.yaml")
  parser.add_argument("--init-weights", default="yolov8n.pt")
  parser.add_argument("--epochs", type=int, default=8)
  parser.add_argument("--imgsz", type=int, default=640)
  parser.add_argument("--batch", type=int, default=16)
  parser.add_argument("--seed", type=int, default=20270102)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--workers", type=int, default=2)
  parser.add_argument("--project", default="runs/detector/part17")
  parser.add_argument("--name", default="f1_helmet_yolov8n_cpu")
  parser.add_argument("--out-weights", default="artifacts/kaggle_set_b/weights_local_only/setb_helmet_yolov8n.pt")
  parser.add_argument("--out-meta", default="reports/detector/f1_helmet_train_meta.json")
  args = parser.parse_args()

  if not os.path.exists(args.data):
    raise FileNotFoundError(f"Missing dataset YAML: {args.data}")
  if not os.path.exists(args.init_weights):
    raise FileNotFoundError(f"Missing init weights: {args.init_weights}")

  init_sha = _sha256(args.init_weights)
  t0 = time.time()
  model = YOLO(args.init_weights)
  results = model.train(
    data=args.data,
    epochs=args.epochs,
    imgsz=args.imgsz,
    batch=args.batch,
    device=args.device,
    workers=args.workers,
    project=args.project,
    name=args.name,
    exist_ok=True,
    seed=args.seed,
    mosaic=0.5,
    close_mosaic=min(2, args.epochs),
    mixup=0.0,
    copy_paste=0.0,
    fliplr=0.5,
    flipud=0.0,
    degrees=2.0,
    hsv_h=0.015,
    hsv_s=0.4,
    hsv_v=0.4,
    verbose=False,
  )
  elapsed_sec = round(time.time() - t0, 2)

  best_src = Path(str(results.save_dir)) / "weights" / "best.pt"
  out_w = Path(args.out_weights)
  out_w.parent.mkdir(parents=True, exist_ok=True)
  if best_src.is_file():
    shutil.copy2(best_src, out_w)
  else:
    raise RuntimeError(f"Expected trained checkpoint not found: {best_src}")

  weights_sha = _sha256(out_w)
  meta = {
    "schemaVersion": 1,
    "checkpointId": "detector_part17_f1_helmet_yolov8n_setb_s20270102",
    "task": "1-class on-field helmet detection (head boxes; NOT full-body player detection)",
    "weightsPathLocalOnly": str(out_w).replace("\\", "/"),
    "weightsBytes": out_w.stat().st_size,
    "weightsSha256": weights_sha,
    "initWeights": args.init_weights,
    "initWeightsSha256": init_sha,
    "datasetYaml": args.data,
    "trainSplitUsed": "train (413 imgs / 8110 boxes / 361 groups)",
    "valSplitUsed": "val (73 imgs / 1444 boxes / 60 groups)",
    "testGoldTouched": False,
    "epochs": args.epochs,
    "imgsz": args.imgsz,
    "batch": args.batch,
    "seed": args.seed,
    "device": args.device,
    "cpuLimited": args.device == "cpu",
    "trainingElapsedSec": elapsed_sec,
    "weightsRedistribution": "not_published_pending_terms_review",
    "licenseNote": "AGPL-3.0 obligations via Ultralytics; Kaggle Set B Competition-Use Only terms apply.",
  }
  out_m = Path(args.out_meta)
  out_m.parent.mkdir(parents=True, exist_ok=True)
  out_m.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
  print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
