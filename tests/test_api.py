from fastapi.testclient import TestClient
from app.server import app


client=TestClient(app)


def testGetSamples():
  resp=client.get("/api/samples")
  assert resp.status_code == 200
  data=resp.json()
  assert "samples" in data
  assert len(data["samples"]) >= 1


def testPostPredictWithSample():
  samplesResp=client.get("/api/samples").json()
  firstSample=samplesResp["samples"][0]
  resp=client.post(
    "/api/predict",
    data={
      "sampleName": firstSample,
      "autoExtract": "true",
      "down": "2",
      "yardsToGo": "7",
    },
  )
  assert resp.status_code == 200
  data=resp.json()
  assert data["ok"] is True
  assert data["nPlayers"] >= 10
  assert len(data["overlayBase64"]) > 100
  assert "Pass" in data["runPass"]
  assert len(data["rankedPlays"]) == 5
  assert "autoSituation" in data


def testPostPredictInvalidImage():
  resp=client.post("/api/predict", data={"sampleName": "nonexistent_file.png"})
  assert resp.status_code == 200
  data=resp.json()
  assert data["ok"] is False
  assert "error" in data
