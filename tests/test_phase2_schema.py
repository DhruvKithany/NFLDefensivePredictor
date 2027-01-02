import json
from pathlib import Path

import joblib
import numpy as np

from src.phase2Features import extractPositionFeatures


REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "models" / "phase2FeatureSchema.json"
BUNDLE_PATH = REPO_ROOT / "models" / "phase2Bundle.joblib"
ONTOLOGY_PATH = REPO_ROOT / "docs" / "COVERAGE_LABEL_ONTOLOGY.md"


def test_schema_matches_bundle_and_code_verbatim():
  assert SCHEMA_PATH.exists()
  assert BUNDLE_PATH.exists()

  schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
  bundle = joblib.load(BUNDLE_PATH)

  assert schema["feature_count"] == 50
  assert len(schema["features"]) == 50

  schema_names = [f["name"] for f in schema["features"]]
  schema_indices = [f["index"] for f in schema["features"]]
  assert schema_indices == list(range(50))
  assert schema_names == list(bundle["featCols"])

  # Match extractPositionFeatures output order
  empty_keys = list(extractPositionFeatures(np.zeros((0, 2)), np.zeros((0, 2))).keys())
  assert schema_names == empty_keys

  # Verify required metadata on every feature
  for f in schema["features"]:
    assert f["unit"] in ("count", "yards")
    assert f["missing_policy"]
    assert f["group"]
    assert f["description"]
    assert len(f["sensitivity_tags"]) > 0

  # Verify bundle head label orders verbatim
  assert set(schema["bundle_heads"].keys()) == set(bundle["models"].keys())
  for head_name, head_obj in bundle["models"].items():
    meta = schema["bundle_heads"][head_name]
    assert meta["classes"] == [str(c) for c in head_obj["classes"]]
    assert meta["num_classes"] == len(head_obj["classes"])
    assert head_obj["model"].booster_.feature_name() == schema_names

  # Verify tautology flags for runBox and runFront
  by_name = {f["name"]: f for f in schema["features"]}
  assert "runBox" in by_name["boxCount"]["tautology_flags"]
  assert "runFront" in by_name["dlCount"]["tautology_flags"]
  assert schema["bundle_heads"]["runBox"]["tautology_warning"] is True
  assert schema["bundle_heads"]["runFront"]["tautology_warning"] is True
  assert schema["bundle_heads"]["shell"]["tautology_warning"] is False


def test_ontology_doc_matches_bundle_and_no_em_dashes():
  assert ONTOLOGY_PATH.exists()
  ontology_text = ONTOLOGY_PATH.read_text(encoding="utf-8")
  bundle = joblib.load(BUNDLE_PATH)

  for head_name, head_obj in bundle["models"].items():
    assert head_name in ontology_text
    for cls in head_obj["classes"]:
      assert cls in ontology_text

  # Key required topics
  lower = ontology_text.lower()
  assert "shown" in lower and "played" in lower
  assert "tautolog" in lower
  assert "wasinitialpassrusher" in lower
  assert "2-man" in lower

  # Verify zero em/en dashes across all files owned by Agent C
  owned_paths = [
    REPO_ROOT / "src" / "pipeline" / "fieldGeometry.py",
    REPO_ROOT / "src" / "pipeline" / "footpoints.py",
    REPO_ROOT / "src" / "setbCorruption.py",
    SCHEMA_PATH,
    ONTOLOGY_PATH,
    REPO_ROOT / "tests" / "test_field_geometry.py",
    REPO_ROOT / "tests" / "test_footpoints.py",
    REPO_ROOT / "tests" / "test_setb_corruption.py",
    REPO_ROOT / "tests" / "test_phase2_schema.py",
  ]
  for path in owned_paths:
    content = path.read_text(encoding="utf-8")
    assert "\u2014" not in content, f"Em dash found in {path}"
    assert "\u2013" not in content, f"En dash found in {path}"
