"""Deterministic synthetic data manifest generator for NFLDefensivePredictor Part 4.

Pure Python stdlib module (zero image rendering required). Produces reproducible
JSON manifests stratified by ``templateGameId`` so no template or source game
leaks across train/val/test splits.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

CAMERA_HEIGHT_BANDS: tuple[str, ...] = (
    "low_sideline",
    "mid_all22",
    "high_all22",
    "elevated_endzone",
    "skycam_wide",
)

LIGHTING_PRESETS: tuple[str, ...] = (
    "day_clear",
    "day_overcast",
    "day_harsh_shadows",
    "dusk_mixed",
    "night_floodlights",
    "dome_uniform",
)

TURF_WEAR_PRESETS: tuple[str, ...] = (
    "pristine",
    "light_hash_wear",
    "heavy_center_wear",
    "wet_muddy",
    "snow_dusted",
)

FORMATION_FAMILIES: tuple[str, ...] = (
    "base_4_3",
    "base_3_4",
    "nickel_2_4_5",
    "nickel_3_3_5",
    "dime_4_1_6",
    "goal_line_heavy",
    "prevent_quarters",
)

OCCLUSION_PRESETS: tuple[str, ...] = (
    "none",
    "light_cluster",
    "los_pileup",
    "sideline_ref_block",
    "heavy_overlap",
)

ABLATION_ARMS: tuple[str, ...] = (
    "real_only",
    "procedural_only",
    "pretrain_then_real",
    "mixed_1_1",
    "mixed_3_1",
    "mixed_10_1",
    "copy_paste_mixed",
    "diffusion_gated",
)

DEFAULT_TEMPLATE_GAME_COUNT = 20
DEFAULT_SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train, val, test


def _partitionTemplateGames(
    templateGames: Sequence[str],
    rng: random.Random,
) -> dict[str, list[str]]:
    """Partition unique templateGameIds into disjoint train/val/test lists."""
    uniqueGames = list(dict.fromkeys(templateGames))
    if not uniqueGames:
        raise ValueError("templateGames must contain at least one game ID.")

    shuffled = list(uniqueGames)
    rng.shuffle(shuffled)
    total = len(shuffled)

    if total == 1:
        return {"train": shuffled, "val": [], "test": []}
    if total == 2:
        return {"train": [shuffled[0]], "val": [shuffled[1]], "test": []}

    nVal = max(1, round(total * DEFAULT_SPLIT_RATIOS[1]))
    nTest = max(1, round(total * DEFAULT_SPLIT_RATIOS[2]))
    nTrain = total - nVal - nTest
    if nTrain < 1:
        nTrain = 1
        remaining = total - nTrain
        nVal = max(1, remaining // 2)
        nTest = max(0, remaining - nVal)

    return {
        "train": shuffled[:nTrain],
        "val": shuffled[nTrain : nTrain + nVal],
        "test": shuffled[nTrain + nVal :],
    }


def _allocateSplitCounts(
    nSamples: int,
    splitGames: dict[str, list[str]],
) -> dict[str, int]:
    """Allocate sample counts proportionally to active splits."""
    activeSplits = [s for s in ("train", "val", "test") if splitGames[s]]
    if nSamples == 0:
        return {"train": 0, "val": 0, "test": 0}

    baseWeights = {
        "train": DEFAULT_SPLIT_RATIOS[0],
        "val": DEFAULT_SPLIT_RATIOS[1],
        "test": DEFAULT_SPLIT_RATIOS[2],
    }
    weightSum = sum(baseWeights[s] for s in activeSplits)

    counts = {"train": 0, "val": 0, "test": 0}
    assigned = 0
    for idx, split in enumerate(activeSplits):
        if idx == len(activeSplits) - 1:
            counts[split] = nSamples - assigned
        else:
            count = int(round(nSamples * (baseWeights[split] / weightSum)))
            count = min(count, nSamples - assigned)
            counts[split] = count
            assigned += count
    return counts


def buildSyntheticManifest(
    nSamples: int = 5000,
    seed: int = 42,
    arm: str = "procedural_only",
    realSourceGames: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build a deterministic synthetic manifest with zero template overlap across splits.

    Args:
        nSamples: Number of manifest records to emit.
        seed: PRNG seed controlling shuffling, split assignment, and randomization axes.
        arm: Ablation arm name; must be a member of ``ABLATION_ARMS``.
        realSourceGames: Optional sequence of source/template game IDs. When omitted,
            20 synthetic template IDs (``tmpl_game_001``..``tmpl_game_020``) are used.

    Returns:
        Deterministic list of manifest dictionaries.
    """
    if nSamples < 0:
        raise ValueError(f"nSamples must be >= 0, got {nSamples}.")
    if arm not in ABLATION_ARMS:
        raise ValueError(f"Invalid ablation arm {arm!r}. Expected one of {ABLATION_ARMS}.")

    rng = random.Random(seed)

    if realSourceGames is not None:
        templateGames = list(realSourceGames)
    else:
        templateGames = [
            f"tmpl_game_{i:03d}" for i in range(1, DEFAULT_TEMPLATE_GAME_COUNT + 1)
        ]

    splitGames = _partitionTemplateGames(templateGames, rng)
    splitCounts = _allocateSplitCounts(nSamples, splitGames)

    splitAssignments: list[str] = []
    for split in ("train", "val", "test"):
        splitAssignments.extend([split] * splitCounts[split])
    rng.shuffle(splitAssignments)

    manifest: list[dict[str, Any]] = []
    for idx, split in enumerate(splitAssignments):
        sampleSeed = rng.randrange(0, 2**31)
        templateGameId = rng.choice(splitGames[split])
        manifest.append(
            {
                "sampleId": f"{arm}_s{seed}_{idx:06d}",
                "seed": sampleSeed,
                "split": split,
                "templateGameId": templateGameId,
                "cameraHeightBand": rng.choice(CAMERA_HEIGHT_BANDS),
                "lightingPreset": rng.choice(LIGHTING_PRESETS),
                "turfWear": rng.choice(TURF_WEAR_PRESETS),
                "overlayMaskFlag": rng.random() < 0.35,
                "formationFamily": rng.choice(FORMATION_FAMILIES),
                "occlusionPreset": rng.choice(OCCLUSION_PRESETS),
                "ablationArm": arm,
                "synthetic": True,
                "licenseTag": "procedural_self_owned",
            }
        )

    return manifest


def checkNoLeakageByTemplate(
    manifest: Sequence[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    """Verify that no ``templateGameId`` appears in more than one split.

    Returns:
        Tuple of ``(passed, details)`` where ``passed`` is ``True`` iff zero
        template IDs overlap across splits.
    """
    templateToSplits: dict[str, set[str]] = defaultdict(set)
    splitTemplates: dict[str, set[str]] = defaultdict(set)
    splitSampleCounts: Counter[str] = Counter()

    for record in manifest:
        split = str(record["split"])
        templateId = str(record["templateGameId"])
        templateToSplits[templateId].add(split)
        splitTemplates[split].add(templateId)
        splitSampleCounts[split] += 1

    overlapping = {
        templateId: sorted(splits)
        for templateId, splits in sorted(templateToSplits.items())
        if len(splits) > 1
    }

    details: dict[str, Any] = {
        "totalSamples": len(manifest),
        "totalTemplates": len(templateToSplits),
        "splitSampleCounts": dict(sorted(splitSampleCounts.items())),
        "splitTemplateCounts": {
            split: len(templates) for split, templates in sorted(splitTemplates.items())
        },
        "overlappingTemplates": overlapping,
        "overlapCount": len(overlapping),
    }
    return len(overlapping) == 0, details


def saveManifest(
    path: str | Path,
    nSamples: int = 5000,
    seed: int = 42,
    arm: str = "procedural_only",
    realSourceGames: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate and persist a JSON synthetic manifest with metadata and summary counts."""
    manifest = buildSyntheticManifest(
        nSamples=nSamples,
        seed=seed,
        arm=arm,
        realSourceGames=realSourceGames,
    )
    noLeakage, leakageDetails = checkNoLeakageByTemplate(manifest)

    summary = {
        "bySplit": dict(sorted(Counter(r["split"] for r in manifest).items())),
        "byCameraHeightBand": dict(
            sorted(Counter(r["cameraHeightBand"] for r in manifest).items())
        ),
        "byLightingPreset": dict(
            sorted(Counter(r["lightingPreset"] for r in manifest).items())
        ),
        "byTurfWear": dict(sorted(Counter(r["turfWear"] for r in manifest).items())),
        "byFormationFamily": dict(
            sorted(Counter(r["formationFamily"] for r in manifest).items())
        ),
        "byOcclusionPreset": dict(
            sorted(Counter(r["occlusionPreset"] for r in manifest).items())
        ),
        "overlayMaskTrueCount": sum(1 for r in manifest if r["overlayMaskFlag"]),
    }

    payload: dict[str, Any] = {
        "metadata": {
            "nSamples": nSamples,
            "seed": seed,
            "arm": arm,
            "synthetic": True,
            "licenseTag": "procedural_self_owned",
            "ablationArmsAvailable": list(ABLATION_ARMS),
        },
        "leakageCheck": {
            "passed": noLeakage,
            "details": leakageDetails,
        },
        "summary": summary,
        "samples": manifest,
    }

    outPath = Path(path)
    outPath.parent.mkdir(parents=True, exist_ok=True)
    outPath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parseArgs(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic synthetic data manifest JSON."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=5000,
        help="Number of synthetic manifest samples to generate (default: 5000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible generation (default: 42).",
    )
    parser.add_argument(
        "--arm",
        type=str,
        default="procedural_only",
        choices=ABLATION_ARMS,
        help="Ablation arm tag (default: procedural_only).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output JSON file path.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parseArgs(argv)
    payload = saveManifest(
        path=args.out,
        nSamples=args.n,
        seed=args.seed,
        arm=args.arm,
    )
    passed = payload["leakageCheck"]["passed"]
    print(
        f"Saved {args.n} samples (arm={args.arm}, seed={args.seed}, "
        f"no_leakage={passed}) to {args.out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
