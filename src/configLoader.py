import os
import random
import numpy as np
import yaml


def loadConfig(configPath="config.yaml"):
  with open(configPath, "r", encoding="utf-8") as f:
    cfg=yaml.safe_load(f)
  return cfg


def setSeeds(seedValue):
  random.seed(seedValue)
  np.random.seed(seedValue)
  os.environ["PYTHONHASHSEED"] = str(seedValue)
