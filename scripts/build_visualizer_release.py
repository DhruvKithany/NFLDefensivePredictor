"""Deterministic release stamper for the static Pre-Snap Film Room visualizer."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile


RELEASE_ID_TOKEN = "__VISUALIZER_RELEASE_ID__"
ASSET_VERSION_TOKEN = "__VISUALIZER_ASSET_VERSION__"
DATA_SHA256_TOKEN = "__VISUALIZER_DATA_SHA256__"

ASSET_REL_PATHS = (
  "index.html",
  "visualizer/app.js",
  "visualizer/diagram.js",
  "visualizer/style.css",
  "visualizer/state.js",
)
DATA_REL_PATH = "visualizer/data.json"
RELEASE_REL_PATH = "visualizer/release.json"

_RE_PART11_ID = re.compile(r"part11-[0-9a-f]{12}")
_RE_QUERY_V = re.compile(r"\?v=(?:[0-9a-f]{12}|\d+|__VISUALIZER_ASSET_VERSION__)")
_RE_DATA_SHA_META = re.compile(
  r'(<meta\s+name="visualizer-data-sha256"\s+content=")([^"]*)(")'
)
_RE_DATA_URL_META = re.compile(
  r'(<meta\s+name="visualizer-data-url"\s+content="visualizer/data\.json\?v=)([^"]*)(")'
)
_RE_RELEASE_ID_META = re.compile(
  r'(<meta\s+name="visualizer-release-id"\s+content=")([^"]*)(")'
)
_RE_ASSET_VERSION_META = re.compile(
  r'(<meta\s+name="visualizer-asset-version"\s+content=")([^"]*)(")'
)
_RE_DATA_URL_JS = re.compile(
  r'(visualizer/data\.json\?v=)(?:[0-9a-f]{12}|\d+|__VISUALIZER_DATA_SHA256__|__VISUALIZER_ASSET_VERSION__)'
)
_RE_JS_DATA_SHA_CONST = re.compile(
  r'((?:EXPECTED_DATA_SHA256|DATA_SHA256|VISUALIZER_DATA_SHA256|dataSha256)\s*[:=]\s*["\'])([0-9a-f]{64}|__VISUALIZER_DATA_SHA256__)(["\'])'
)
_RE_JS_ASSET_VERSION_CONST = re.compile(
  r'((?:EXPECTED_ASSET_VERSION|ASSET_VERSION|VISUALIZER_ASSET_VERSION|assetVersion)\s*[:=]\s*["\'])([0-9a-f]{12}|__VISUALIZER_ASSET_VERSION__)(["\'])'
)
_RE_JS_RELEASE_ID_CONST = re.compile(
  r'((?:EXPECTED_RELEASE_ID|RELEASE_ID|VISUALIZER_RELEASE_ID|releaseId)\s*[:=]\s*["\'])(part11-[0-9a-f]{12}|__VISUALIZER_RELEASE_ID__)(["\'])'
)


def _sha256Hex(rawBytes):
  return hashlib.sha256(rawBytes).hexdigest()


def _atomicWriteBytes(outPath, rawBytes):
  outDir = os.path.dirname(os.path.abspath(outPath))
  os.makedirs(outDir, exist_ok=True)
  fd, tmpPath = tempfile.mkstemp(prefix=".tmp_", suffix=".out", dir=outDir)
  try:
    with os.fdopen(fd, "wb") as f:
      f.write(rawBytes)
    os.replace(tmpPath, outPath)
  except Exception:
    if os.path.exists(tmpPath):
      os.remove(tmpPath)
    raise


def normalizeText(text, relPath):
  """Replace release tokens and previously stamped values with canonical tokens."""
  text = _RE_PART11_ID.sub(RELEASE_ID_TOKEN, text)
  if relPath == "index.html":
    text = _RE_DATA_SHA_META.sub(rf"\g<1>{DATA_SHA256_TOKEN}\g<3>", text)
    text = _RE_DATA_URL_META.sub(rf"\g<1>{DATA_SHA256_TOKEN}\g<3>", text)
    text = _RE_RELEASE_ID_META.sub(rf"\g<1>{RELEASE_ID_TOKEN}\g<3>", text)
    text = _RE_ASSET_VERSION_META.sub(rf"\g<1>{ASSET_VERSION_TOKEN}\g<3>", text)
  text = _RE_DATA_URL_JS.sub(rf"\g<1>{DATA_SHA256_TOKEN}", text)
  text = _RE_JS_DATA_SHA_CONST.sub(rf"\g<1>{DATA_SHA256_TOKEN}\g<3>", text)
  text = _RE_JS_ASSET_VERSION_CONST.sub(rf"\g<1>{ASSET_VERSION_TOKEN}\g<3>", text)
  text = _RE_JS_RELEASE_ID_CONST.sub(rf"\g<1>{RELEASE_ID_TOKEN}\g<3>", text)
  text = _RE_QUERY_V.sub(f"?v={ASSET_VERSION_TOKEN}", text)
  return text


def stampAssetText(text, relPath, releaseId, assetVersion, dataSha256):
  """Apply deterministic release identifiers to an asset file."""
  norm = normalizeText(text, relPath)
  out = norm
  if relPath == "index.html":
    out = _RE_DATA_SHA_META.sub(rf"\g<1>{dataSha256}\g<3>", out)
    out = _RE_DATA_URL_META.sub(rf"\g<1>{dataSha256[:12]}\g<3>", out)
    out = _RE_RELEASE_ID_META.sub(rf"\g<1>{releaseId}\g<3>", out)
    out = _RE_ASSET_VERSION_META.sub(rf"\g<1>{assetVersion}\g<3>", out)
  out = _RE_DATA_URL_JS.sub(rf"\g<1>{dataSha256[:12]}", out)
  out = _RE_JS_DATA_SHA_CONST.sub(rf"\g<1>{dataSha256}\g<3>", out)
  out = _RE_JS_ASSET_VERSION_CONST.sub(rf"\g<1>{assetVersion}\g<3>", out)
  out = _RE_JS_RELEASE_ID_CONST.sub(rf"\g<1>{releaseId}\g<3>", out)
  out = out.replace(f"?v={ASSET_VERSION_TOKEN}", f"?v={assetVersion}")
  out = out.replace(ASSET_VERSION_TOKEN, assetVersion)
  out = out.replace(DATA_SHA256_TOKEN, dataSha256)
  out = out.replace(RELEASE_ID_TOKEN, releaseId)
  return out


def _getCleanSourceCommit():
  """Return HEAD SHA only when the git working tree is clean, else None."""
  try:
    status = subprocess.check_output(
      ["git", "status", "--porcelain"],
      text=True,
      stderr=subprocess.DEVNULL,
    ).strip()
    if status:
      return None
    sha = subprocess.check_output(
      ["git", "rev-parse", "HEAD"],
      text=True,
      stderr=subprocess.DEVNULL,
    ).strip()
    return sha or None
  except Exception:
    return None


def computeAndRenderRelease(docsDir):
  """Compute hashes and rendered outputs for all visualizer release files."""
  dataPath = os.path.join(docsDir, DATA_REL_PATH)
  if not os.path.exists(dataPath):
    raise FileNotFoundError(f"Missing data.json: {dataPath}")

  with open(dataPath, "r", encoding="utf-8") as f:
    dataRaw = f.read()
  dataObj = json.loads(dataRaw)
  if dataObj.get("schemaVersion") != 2:
    raise ValueError(f"Expected schemaVersion=2 in {dataPath}, got {dataObj.get('schemaVersion')!r}")

  normDataObj = dict(dataObj)
  normDataObj["releaseId"] = RELEASE_ID_TOKEN
  normDataBytes = (
    json.dumps(normDataObj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
  ).encode("utf-8")
  dataContentHash = _sha256Hex(normDataBytes)

  assetTexts = {}
  assetHash = hashlib.sha256()
  for relPath in ASSET_REL_PATHS:
    fullPath = os.path.join(docsDir, relPath)
    if not os.path.exists(fullPath):
      if relPath == "visualizer/state.js":
        continue
      raise FileNotFoundError(f"Missing required visualizer asset: {fullPath}")
    with open(fullPath, "r", encoding="utf-8") as f:
      rawText = f.read()
    assetTexts[relPath] = rawText
    normText = normalizeText(rawText, relPath)
    assetHash.update(f"FILE:{relPath}\n".encode("utf-8"))
    assetHash.update(normText.replace("\r\n", "\n").encode("utf-8"))
    assetHash.update(b"\n")

  assetContentHash = assetHash.hexdigest()
  releaseId = "part11-" + _sha256Hex(f"{assetContentHash}:{dataContentHash}".encode("utf-8"))[:12]
  assetVersion = assetContentHash[:12]

  finalDataObj = dict(dataObj)
  finalDataObj["releaseId"] = releaseId
  finalDataBytes = (
    json.dumps(finalDataObj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
  ).encode("utf-8")
  dataSha256 = _sha256Hex(finalDataBytes)

  renderedFiles = {
    DATA_REL_PATH: finalDataBytes,
  }
  for relPath, rawText in assetTexts.items():
    stamped = stampAssetText(rawText, relPath, releaseId, assetVersion, dataSha256)
    renderedFiles[relPath] = stamped.encode("utf-8")

  releaseManifest = {
    "assetContentHash": assetContentHash,
    "assetVersion": assetVersion,
    "assets": sorted(assetTexts.keys()),
    "dataContentHash": dataContentHash,
    "dataSha256": dataSha256,
    "releaseId": releaseId,
    "schemaVersion": 2,
    "sourceCommit": _getCleanSourceCommit(),
  }
  renderedFiles[RELEASE_REL_PATH] = (
    json.dumps(releaseManifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
  ).encode("utf-8")

  return renderedFiles, releaseManifest


def buildRelease(docsDir="docs", check=False, dataAndManifestOnly=False):
  renderedFiles, manifest = computeAndRenderRelease(docsDir)
  allowedKeys = (
    {DATA_REL_PATH, RELEASE_REL_PATH}
    if dataAndManifestOnly
    else set(renderedFiles.keys())
  )
  drifted = []
  for relPath, expectedBytes in renderedFiles.items():
    if relPath not in allowedKeys:
      continue
    fullPath = os.path.join(docsDir, relPath)
    if not os.path.exists(fullPath):
      drifted.append(relPath)
      continue
    with open(fullPath, "rb") as f:
      currentBytes = f.read()
    if currentBytes != expectedBytes:
      drifted.append(relPath)

  if check:
    if drifted:
      print("Release drift detected in:", ", ".join(drifted), file=sys.stderr)
      return 1
    print(f"Release check OK: {manifest['releaseId']} (data sha256 {manifest['dataSha256'][:12]})")
    return 0

  for relPath, contentBytes in renderedFiles.items():
    if relPath not in allowedKeys:
      continue
    fullPath = os.path.join(docsDir, relPath)
    if os.path.exists(fullPath):
      with open(fullPath, "rb") as f:
        if f.read() == contentBytes:
          continue
    _atomicWriteBytes(fullPath, contentBytes)

  print(
    f"Built visualizer release {manifest['releaseId']} "
    f"(assetVersion={manifest['assetVersion']}, dataSha256={manifest['dataSha256'][:12]})"
  )
  return 0


def main():
  parser = argparse.ArgumentParser(description="Build or check static visualizer release manifest.")
  parser.add_argument("--docs-dir", default="docs", help="Path to docs directory (default: docs)")
  parser.add_argument("--check", action="store_true", help="Exit nonzero without writing if files differ")
  parser.add_argument(
    "--data-and-manifest-only",
    action="store_true",
    help="Only update data.json and release.json without modifying HTML/CSS/JS assets",
  )
  args = parser.parse_args()
  sys.exit(
    buildRelease(
      docsDir=args.docs_dir,
      check=args.check,
      dataAndManifestOnly=args.data_and_manifest_only,
    )
  )


if __name__ == "__main__":
  main()
