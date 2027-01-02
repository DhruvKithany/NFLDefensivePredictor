# Synthetic Data Plan (Part 4)

Reproducible synthetic data strategy for **NFLDefensivePredictor** detection, jersey/team classification, and homography robustness. Manifest generation is implemented in [`src/syntheticManifest.py`](../src/syntheticManifest.py) (pure Python stdlib, deterministic seed, zero template leakage across `train`/`val`/`test`).

## Tiered Roadmap

| Tier | Approach | Primary Use | Status / Gate |
| --- | --- | --- | --- |
| **Tier 0** | **Procedural 2.5D** (parametric turf, painted lines, broadcast/All-22 camera tilt, lighting, turf wear, formation templates, occlusion sprites, overlay masks) | Fast scale-up (`5k+` manifests), geometry/homography sanity checks, pretraining ablations | **Active baseline** (`licenseTag="procedural_self_owned"`) |
| **Tier 1** | **Rights-cleared copy-paste** (compositing verified/licensed player cutouts onto real empty or masked turf frames with matched shadows and scale) | Bridging jersey texture, motion blur, and broadcast compression gaps | Planned after Tier 0 ablation establishes baseline delta |
| **Tier 2** | **Kubric / Blender 3D** (physically shaded scenes, articulated player meshes, exact 2D/3D ground-truth boxes and field keypoints) | Hard occlusion (`los_pileup`, `heavy_overlap`) and extreme camera height bands | License-reviewed before use (see GPL note below) |
| **Tier 3** | **Diffusion-generated frames** | **Strictly gated last resort** for rare tail appearances (extreme weather/turf wear) | **Never hero data**; disabled unless Tier 0–2 fail a real held-out gate and provenance is verified |

## Ablation Arms

All experiments tag data with one of the controlled arms in `src/syntheticManifest.py`:

- `real_only` — Baseline using only real annotated frames.
- `procedural_only` — Pure Tier 0 procedural synthetic frames (sanity / sim-to-real gap probe).
- `pretrain_then_real` — Pretrain on synthetic, fine-tune on real.
- `mixed_1_1` — 1:1 synthetic-to-real ratio.
- `mixed_3_1` — 3:1 synthetic-to-real ratio.
- `mixed_10_1` — 10:1 synthetic-to-real ratio.
- `copy_paste_mixed` — Tier 1 rights-cleared copy-paste mixed with real.
- `diffusion_gated` — Tier 3 gated arm (run only after lower tiers pass/plateau).

## Acceptance / Validation Rule

> **Accept synthetic or mixed training ONLY when it beats `real_only` on real held-out games and broadcast networks.**

Do **not** promote a synthetic arm based on detection AP alone. Promotion requires beating `real_only` on the real held-out evaluation suite across:

1. **Exact 22 count rate** (fraction of frames with exactly 22 players localized).
2. **Team margin** (offense/defense separation accuracy and margin on real frames).
3. **Homography JaC / feet error** (field-line Jaccard / projection error in feet).
4. **Downstream delta** (measurable improvement in defensive predictor / formation output).

### Set A Sanity Check Disclaimer

The existing **Set A YOLOv8n `0.9624` mAP@0.5** result is a **rendered synthetic sanity check ONLY** — it is **NOT** real broadcast accuracy and must not be cited as real-world performance.

Any external synthetic-to-real detection benchmarks cited during planning are **external literature reference — NOT measured in this repo**.

## Dependency & License Table

| Package / Tool | License | Usage Note |
| --- | --- | --- |
| **OpenCV** | Apache-2.0 | Permissive; safe for synthetic rendering/image ops. |
| **Pillow** | HPND | Permissive; safe for 2D compositing. |
| **NumPy** | BSD-3-Clause | Permissive; safe for geometry and array ops. |
| **PyTorch** | BSD-3-Clause | Permissive; safe for training and inference. |
| **Albumentations** | MIT | Permissive; safe for photometric/blur augmentations. |
| **Ultralytics** | AGPL-3.0 | Copyleft; review distribution/commercial obligations before packaging. |
| **BlenderProc / Blender** | GPL-3.0 / GPL-2.0+ | Copyleft; keep Tier 2 data generation isolated as an offline tool so GPL does not taint core repo code. |
| **OpenPose** | Non-commercial / restricted | **Avoid**; do not integrate into this pipeline. |

## Manifest CLI

```powershell
.venv\Scripts\python.exe src\syntheticManifest.py --n 5000 --seed 42 --arm procedural_only --out artifacts\synthetic_manifest_5000.json
```

All generated manifests are stratified by `templateGameId` and checked via `checkNoLeakageByTemplate()` to guarantee zero template overlap across `train`, `val`, and `test`.
