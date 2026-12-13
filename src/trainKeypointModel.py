import argparse
import json
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from src.configLoader import loadConfig, setSeeds


class KeypointDataset(Dataset):
  def __init__(self, jsonPath, inW=192, inH=108):
    with open(jsonPath, "r", encoding="utf-8") as f:
      self.records=json.load(f)
    self.inW=inW
    self.inH=inH

  def __len__(self):
    return len(self.records)

  def __getitem__(self, idx):
    rec=self.records[idx]
    img=cv2.imread(rec["image"])
    img=cv2.resize(img, (self.inW, self.inH))
    img=cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensorImg=torch.from_numpy(img).permute(2, 0, 1)
    kp=torch.tensor(rec["keypoints"], dtype=torch.float32)
    return tensorImg, kp


class FieldKeypointNet(nn.Module):
  def __init__(self):
    super().__init__()
    self.backbone=nn.Sequential(
      nn.Conv2d(3, 16, 3, stride=2, padding=1),
      nn.BatchNorm2d(16),
      nn.ReLU(inplace=True),
      nn.Conv2d(16, 32, 3, stride=2, padding=1),
      nn.BatchNorm2d(32),
      nn.ReLU(inplace=True),
      nn.Conv2d(32, 64, 3, stride=2, padding=1),
      nn.BatchNorm2d(64),
      nn.ReLU(inplace=True),
      nn.Conv2d(64, 96, 3, stride=2, padding=1),
      nn.BatchNorm2d(96),
      nn.ReLU(inplace=True),
      nn.AdaptiveAvgPool2d((3, 5)),
    )
    self.head=nn.Sequential(
      nn.Flatten(),
      nn.Linear(96 * 3 * 5, 128),
      nn.ReLU(inplace=True),
      nn.Linear(128, 8),
      nn.Sigmoid(),
    )

  def forward(self, x):
    return self.head(self.backbone(x))


def trainKeypoints(cfg, epochs=12):
  setSeeds(cfg["seed"])
  torch.manual_seed(cfg["seed"])
  outRoot=os.path.join("data", "rendered")
  trainDs=KeypointDataset(os.path.join(outRoot, "keypoints_train.json"))
  valDs=KeypointDataset(os.path.join(outRoot, "keypoints_val.json"))

  trainLoader=DataLoader(trainDs, batch_size=32, shuffle=True)
  valLoader=DataLoader(valDs, batch_size=32, shuffle=False)

  model=FieldKeypointNet()
  opt=torch.optim.Adam(model.parameters(), lr=1e-3)
  lossFn=nn.SmoothL1Loss()

  bestVal=1e9
  bestState=None
  for ep in range(epochs):
    model.train()
    for xb, yb in trainLoader:
      opt.zero_grad()
      pred=model(xb)
      loss=lossFn(pred, yb)
      loss.backward()
      opt.step()

    model.eval()
    valLosses=[]
    with torch.no_grad():
      for xb, yb in valLoader:
        valLosses.append(float(lossFn(model(xb), yb).item()))
    meanVal=float(np.mean(valLosses))
    if meanVal < bestVal:
      bestVal=meanVal
      bestState={k: v.clone() for k, v in model.state_dict().items()}

  os.makedirs(cfg["paths"]["modelsDir"], exist_ok=True)
  outPath=os.path.join(cfg["paths"]["modelsDir"], "fieldKeypoints.pt")
  torch.save(bestState, outPath)
  print(f"Saved field keypoint model to {outPath} (best val SmoothL1={bestVal:.5f})")
  return outPath, bestVal


def main():
  parser=argparse.ArgumentParser(description="Train field keypoint homography model on Set A")
  parser.add_argument("--config", default="config.yaml")
  parser.add_argument("--epochs", type=int, default=12)
  args=parser.parse_args()
  cfg=loadConfig(args.config)
  trainKeypoints(cfg, epochs=args.epochs)


if __name__ == "__main__":
  main()
