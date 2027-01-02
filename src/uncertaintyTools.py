"""Uncertainty, calibration, conformal prediction, and drift utilities.

Pure Python + NumPy helpers for DefensivePredictor Part 4.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _as_prob_matrix(probs: Any, eps: float = 1e-12) -> tuple[np.ndarray, bool]:
    """Validate and normalize probability input to a 2D float64 matrix.

    Returns ``(matrix, is_binary_1d)`` where ``is_binary_1d`` is True if the
    caller supplied a 1D array of positive-class probabilities.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size == 0:
            raise ValueError("probs must not be empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError("probs must contain only finite values")
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError("1D binary probs must be in [0, 1]")
        p1 = np.clip(arr, eps, 1.0 - eps)
        mat = np.column_stack([1.0 - p1, p1])
        return mat, True
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] < 2:
            raise ValueError("2D probs must have shape (n >= 1, k >= 2)")
        if not np.all(np.isfinite(arr)):
            raise ValueError("probs must contain only finite values")
        if np.any(arr < 0.0):
            raise ValueError("probs must be non-negative")
        clipped = np.clip(arr, eps, 1.0 - eps)
        row_sums = clipped.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0.0):
            raise ValueError("each probability row must have positive sum")
        return clipped / row_sums, False
    raise ValueError("probs must be a 1D or 2D array")


def _as_labels(labels: Any, n_samples: int, n_classes: int) -> np.ndarray:
    """Validate integer class labels in ``[0, n_classes)``."""
    arr = np.asarray(labels, dtype=np.int64)
    if arr.ndim != 1 or arr.shape[0] != n_samples:
        raise ValueError(f"labels must be 1D with length {n_samples}")
    if np.any(arr < 0) or np.any(arr >= n_classes):
        raise ValueError(f"labels must be integers in [0, {n_classes - 1}]")
    return arr


def computeEceAdaptive(probs: Any, labels: Any, nBins: int = 10) -> dict[str, Any]:
    """Compute equal-mass adaptive ECE, Brier score, log-loss, and bin summary.

    Supports both 1D binary probabilities (positive-class probability) and 2D
    multiclass probability matrices ``(n_samples, n_classes)``. Probabilities
    are clipped away from 0 and 1 before scoring.

    For 1D binary inputs, ``brier`` uses the standard binary formula
    ``mean((p - y)^2)``. For 2D multiclass inputs, ``brier`` uses the
    multiclass sum-over-classes formula ``mean(sum_c (p_c - y_c)^2)``.
    """
    if nBins <= 0:
        raise ValueError("nBins must be a positive integer")

    mat, is_binary_1d = _as_prob_matrix(probs)
    n_samples, n_classes = mat.shape
    y = _as_labels(labels, n_samples, n_classes)

    # Proper scoring rules
    p_true = mat[np.arange(n_samples), y]
    log_loss = float(-np.mean(np.log(p_true)))

    if is_binary_1d:
        p1 = mat[:, 1]
        brier = float(np.mean((p1 - y) ** 2))
    else:
        one_hot = np.zeros_like(mat)
        one_hot[np.arange(n_samples), y] = 1.0
        brier = float(np.mean(np.sum((mat - one_hot) ** 2, axis=1)))

    # Adaptive equal-mass bins sorted by predicted confidence
    conf = np.max(mat, axis=1)
    preds = np.argmax(mat, axis=1)
    correct = (preds == y).astype(np.float64)

    order = np.argsort(conf, kind="mergesort")
    actual_bins = min(int(nBins), n_samples)
    chunks = np.array_split(order, actual_bins)

    ece = 0.0
    bins: list[dict[str, float | int]] = []
    for bin_idx, idxs in enumerate(chunks):
        count = int(idxs.size)
        if count == 0:
            continue
        c_vals = conf[idxs]
        a_vals = correct[idxs]
        conf_mean = float(np.mean(c_vals))
        acc_mean = float(np.mean(a_vals))
        gap = abs(acc_mean - conf_mean)
        ece += (count / n_samples) * gap
        bins.append(
            {
                "bin": bin_idx,
                "count": count,
                "confMin": float(np.min(c_vals)),
                "confMax": float(np.max(c_vals)),
                "confMean": conf_mean,
                "accMean": acc_mean,
                "gap": float(gap),
            }
        )

    return {
        "ece": float(ece),
        "brier": brier,
        "logLoss": log_loss,
        "nSamples": int(n_samples),
        "nBins": len(bins),
        "bins": bins,
    }


def computeRapsConformalSets(
    probs: Any,
    calProbs: Any,
    calLabels: Any,
    alpha: float = 0.10,
    kReg: int = 2,
    lamReg: float = 0.05,
) -> dict[str, Any]:
    """Compute Regularized Adaptive Prediction Sets (RAPS) conformal sets.

    Uses the deterministic (non-randomized) RAPS nonconformity score:
    ``s(x, y) = sum_{j=1..rank(y)} p_(j)(x) + lamReg * max(rank(y) - kReg, 0)``
    with finite-sample conformal quantile level
    ``min(1.0, ceil((n_cal + 1) * (1 - alpha)) / n_cal)``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")
    if kReg < 0:
        raise ValueError("kReg must be non-negative")
    if lamReg < 0.0:
        raise ValueError("lamReg must be non-negative")

    p_test, _ = _as_prob_matrix(probs, eps=0.0)
    p_cal, _ = _as_prob_matrix(calProbs, eps=0.0)
    if p_test.shape[1] != p_cal.shape[1]:
        raise ValueError("probs and calProbs must have the same number of classes")

    n_cal, n_classes = p_cal.shape
    y_cal = _as_labels(calLabels, n_cal, n_classes)

    cal_scores = np.empty(n_cal, dtype=np.float64)
    for i in range(n_cal):
        row = p_cal[i]
        order = np.argsort(-row, kind="mergesort")
        rank = int(np.nonzero(order == y_cal[i])[0][0]) + 1  # 1-indexed
        cum_prob = float(np.sum(row[order[:rank]]))
        penalty = lamReg * max(rank - kReg, 0)
        cal_scores[i] = cum_prob + penalty

    q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    sorted_scores = np.sort(cal_scores)
    if q_level >= 1.0:
        q_hat = float(sorted_scores[-1])
    else:
        q_idx = min(n_cal - 1, max(0, int(math.ceil(q_level * n_cal)) - 1))
        q_hat = float(sorted_scores[q_idx])

    pred_sets: list[list[int]] = []
    for j in range(p_test.shape[0]):
        row = p_test[j]
        order = np.argsort(-row, kind="mergesort")
        cum_prob = 0.0
        included: list[int] = []
        for rank_idx, cls_idx in enumerate(order, start=1):
            cum_prob += float(row[cls_idx])
            penalty = lamReg * max(rank_idx - kReg, 0)
            included.append(int(cls_idx))
            if cum_prob + penalty >= q_hat:
                break
        pred_sets.append(included)

    sizes = np.array([len(s) for s in pred_sets], dtype=np.float64)
    return {
        "predictionSets": pred_sets,
        "singletonRate": float(np.mean(sizes == 1.0)),
        "meanSetSize": float(np.mean(sizes)),
        "medianSetSize": float(np.median(sizes)),
        "p90SetSize": float(np.percentile(sizes, 90)),
        "qHat": q_hat,
        "alpha": float(alpha),
        "kReg": int(kReg),
        "lamReg": float(lamReg),
        "nCal": int(n_cal),
    }


def computeSelectiveRiskCoverage(probs: Any, labels: Any) -> dict[str, Any]:
    """Compute risk-coverage curve, AURC, and accuracy at fixed coverages.

    Samples are sorted by maximum predicted probability descending. AURC is
    computed as the mean cumulative risk over prefixes ``1..n``, which is
    bounded in ``[0, 1]``.
    """
    mat, _ = _as_prob_matrix(probs)
    n_samples, n_classes = mat.shape
    y = _as_labels(labels, n_samples, n_classes)

    conf = np.max(mat, axis=1)
    preds = np.argmax(mat, axis=1)
    correct = (preds == y).astype(np.float64)

    order = np.argsort(-conf, kind="mergesort")
    sorted_correct = correct[order]
    counts = np.arange(1, n_samples + 1, dtype=np.float64)
    cum_acc = np.cumsum(sorted_correct) / counts
    coverages = counts / n_samples
    risks = 1.0 - cum_acc

    curve = [
        {
            "coverage": float(coverages[i]),
            "risk": float(risks[i]),
            "accuracy": float(cum_acc[i]),
            "count": int(i + 1),
        }
        for i in range(n_samples)
    ]

    aurc = float(np.mean(risks))

    accuracy_at_coverage: dict[str, float] = {}
    for pct in (50, 70, 80, 90, 100):
        k = max(1, min(n_samples, int(math.ceil((pct / 100.0) * n_samples))))
        accuracy_at_coverage[f"{pct}%"] = float(cum_acc[k - 1])

    return {
        "curve": curve,
        "aurc": aurc,
        "accuracyAtCoverage": accuracy_at_coverage,
        "nSamples": int(n_samples),
    }


def computePsi(expectedDist: Any, actualDist: Any, eps: float = 1e-6) -> float:
    """Compute Population Stability Index (PSI) between two distributions.

    Both inputs must be 1D nonnegative arrays of identical length with positive
    sums; they are normalized internally to sum to 1 before smoothing with
    ``eps``.
    """
    if eps <= 0.0:
        raise ValueError("eps must be strictly positive")

    exp = np.asarray(expectedDist, dtype=np.float64)
    act = np.asarray(actualDist, dtype=np.float64)
    if exp.ndim != 1 or act.ndim != 1:
        raise ValueError("expectedDist and actualDist must be 1D arrays")
    if exp.size == 0 or exp.shape != act.shape:
        raise ValueError("expectedDist and actualDist must be non-empty and equal length")
    if not (np.all(np.isfinite(exp)) and np.all(np.isfinite(act))):
        raise ValueError("distributions must contain only finite values")
    if np.any(exp < 0.0) or np.any(act < 0.0):
        raise ValueError("distributions must be non-negative")

    exp_sum = float(np.sum(exp))
    act_sum = float(np.sum(act))
    if exp_sum <= 0.0 or act_sum <= 0.0:
        raise ValueError("distributions must have positive total mass")

    e = exp / exp_sum
    a = act / act_sum
    e = np.clip(e, eps, None)
    a = np.clip(a, eps, None)
    e = e / np.sum(e)
    a = a / np.sum(a)

    return float(np.sum((a - e) * np.log(a / e)))


def groupedGameBootstrapCi(
    valuesByGame: Mapping[Any, Sequence[float]] | Sequence[Sequence[float]],
    nBoot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Compute a game-grouped cluster percentile bootstrap CI on the mean.

    Resamples whole games with replacement to preserve within-game correlation
    when estimating uncertainty across observations.
    """
    if nBoot <= 0:
        raise ValueError("nBoot must be a positive integer")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")

    groups = list(valuesByGame.values()) if isinstance(valuesByGame, Mapping) else list(valuesByGame)
    if not groups:
        raise ValueError("valuesByGame must contain at least one game")

    sums: list[float] = []
    counts: list[int] = []
    for g in groups:
        arr = np.asarray(g, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("each game must be a non-empty 1D sequence")
        if not np.all(np.isfinite(arr)):
            raise ValueError("game observations must be finite")
        sums.append(float(np.sum(arr)))
        counts.append(int(arr.size))

    game_sums = np.asarray(sums, dtype=np.float64)
    game_counts = np.asarray(counts, dtype=np.float64)
    n_games = int(game_sums.size)
    total_obs = int(np.sum(game_counts))
    point = float(np.sum(game_sums) / total_obs)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_games, size=(int(nBoot), n_games))
    boot_means = game_sums[idx].sum(axis=1) / game_counts[idx].sum(axis=1)

    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "point": point,
        "low": low,
        "high": high,
        "nGames": n_games,
        "nObs": total_obs,
        "nBoot": int(nBoot),
        "alpha": float(alpha),
    }


def decideAbstention(
    countOk: bool,
    homographyOk: bool,
    conformalSetSize: int,
    topProb: float,
    degraded: bool = False,
    driftFlag: bool = False,
    maxSetSize: int = 3,
    minTopProb: float = 0.35,
) -> dict[str, Any]:
    """Apply pre-snap abstention policy returning status and trigger reasons.

    Status precedence:
    - ``"ABSTAIN"`` when any input-quality or drift gate fails
      (``countOk``, ``homographyOk``, ``degraded``, ``driftFlag``).
    - ``"AMBIGUOUS"`` when inputs pass but uncertainty exceeds thresholds
      (``conformalSetSize > maxSetSize`` or ``topProb < minTopProb``).
    - ``"LEAN"`` otherwise.

    Both ``"ABSTAIN"`` and ``"AMBIGUOUS"`` set ``abstain=True``.
    """
    hard_reasons: list[str] = []
    if not countOk:
        hard_reasons.append("count_check_failed")
    if not homographyOk:
        hard_reasons.append("homography_failed")
    if degraded:
        hard_reasons.append("degraded_input")
    if driftFlag:
        hard_reasons.append("drift_detected")

    ambiguity_reasons: list[str] = []
    if conformalSetSize > maxSetSize:
        ambiguity_reasons.append("conformal_set_too_large")
    if topProb < minTopProb:
        ambiguity_reasons.append("low_top_probability")

    reasons = hard_reasons + ambiguity_reasons
    if hard_reasons:
        return {"abstain": True, "reasons": reasons, "status": "ABSTAIN"}
    if ambiguity_reasons:
        return {"abstain": True, "reasons": reasons, "status": "AMBIGUOUS"}
    return {"abstain": False, "reasons": [], "status": "LEAN"}
