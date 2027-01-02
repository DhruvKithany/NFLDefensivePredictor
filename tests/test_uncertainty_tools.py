"""Deterministic unit tests for src/uncertaintyTools.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.uncertaintyTools import (
    computeEceAdaptive,
    computePsi,
    computeRapsConformalSets,
    computeSelectiveRiskCoverage,
    decideAbstention,
    groupedGameBootstrapCi,
)


class TestComputeEceAdaptive:
    def test_perfect_calibration_near_zero_ece(self) -> None:
        # 4 confidence buckets where empirical accuracy matches predicted prob exactly
        probs = np.array([0.8] * 80 + [0.8] * 20 + [0.6] * 60 + [0.6] * 40, dtype=float)
        labels = np.array([1] * 80 + [0] * 20 + [1] * 60 + [0] * 40, dtype=int)
        res = computeEceAdaptive(probs, labels, nBins=2)
        assert res["ece"] == pytest.approx(0.0, abs=1e-9)
        assert res["brier"] >= 0.0
        assert res["logLoss"] >= 0.0
        assert res["nBins"] == 2
        assert sum(b["count"] for b in res["bins"]) == len(labels)

    def test_poor_calibration_higher_ece_than_good(self) -> None:
        good_probs = np.array(
            [
                [0.2, 0.8],
                [0.2, 0.8],
                [0.2, 0.8],
                [0.2, 0.8],
                [0.8, 0.2],
                [0.8, 0.2],
                [0.8, 0.2],
                [0.8, 0.2],
            ]
        )
        poor_probs = np.array(
            [
                [0.01, 0.99],
                [0.01, 0.99],
                [0.01, 0.99],
                [0.01, 0.99],
                [0.99, 0.01],
                [0.99, 0.01],
                [0.99, 0.01],
                [0.99, 0.01],
            ]
        )
        labels = np.array([1, 1, 1, 0, 0, 0, 0, 1])

        good = computeEceAdaptive(good_probs, labels, nBins=2)
        poor = computeEceAdaptive(poor_probs, labels, nBins=2)
        assert poor["ece"] > good["ece"]
        assert poor["logLoss"] > good["logLoss"]
        assert poor["brier"] > good["brier"]

    def test_clips_exact_zero_and_one(self) -> None:
        probs = np.array([[1.0, 0.0], [0.0, 1.0]])
        labels = np.array([1, 0])
        res = computeEceAdaptive(probs, labels, nBins=2)
        assert np.isfinite(res["logLoss"])
        assert np.isfinite(res["ece"])


class TestComputeRapsConformalSets:
    def test_empirical_coverage_and_size_stats(self) -> None:
        rng = np.random.default_rng(123)
        n_classes = 4
        n_cal = 300
        n_test = 300

        def make_data(n: int) -> tuple[np.ndarray, np.ndarray]:
            logits = rng.normal(0.0, 1.5, size=(n, n_classes))
            logits -= logits.max(axis=1, keepdims=True)
            exps = np.exp(logits)
            probs = exps / exps.sum(axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            u = rng.random(n)[:, None]
            labels = (u > cdf).sum(axis=1)
            labels = np.clip(labels, 0, n_classes - 1)
            return probs, labels

        cal_probs, cal_labels = make_data(n_cal)
        test_probs, test_labels = make_data(n_test)

        alpha = 0.10
        res = computeRapsConformalSets(
            test_probs, cal_probs, cal_labels, alpha=alpha, kReg=2, lamReg=0.05
        )
        sets = res["predictionSets"]
        assert len(sets) == n_test
        assert all(len(s) >= 1 for s in sets)

        covered = np.mean([int(test_labels[i] in sets[i]) for i in range(n_test)])
        # Finite-sample conformal guarantee on exchangeable data (allow tiny sampling slack)
        assert covered >= (1.0 - alpha) - 0.05

        assert 0.0 <= res["singletonRate"] <= 1.0
        assert 1.0 <= res["meanSetSize"] <= n_classes
        assert 1.0 <= res["medianSetSize"] <= n_classes
        assert res["p90SetSize"] >= res["medianSetSize"]
        assert res["qHat"] > 0.0


class TestComputeSelectiveRiskCoverage:
    def test_aurc_bounds_and_well_ordered_curve(self) -> None:
        # High-confidence predictions are all right; low-confidence predictions are wrong
        probs = np.array(
            [
                [0.05, 0.95],
                [0.10, 0.90],
                [0.15, 0.85],
                [0.20, 0.80],
                [0.25, 0.75],
                [0.35, 0.65],
                [0.40, 0.60],
                [0.45, 0.55],
                [0.48, 0.52],
                [0.49, 0.51],
            ]
        )
        labels = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])

        res = computeSelectiveRiskCoverage(probs, labels)
        assert 0.0 <= res["aurc"] <= 1.0
        assert len(res["curve"]) == len(labels)

        acc = res["accuracyAtCoverage"]
        assert set(acc.keys()) == {"50%", "70%", "80%", "90%", "100%"}
        assert acc["50%"] == pytest.approx(1.0)
        assert acc["100%"] == pytest.approx(0.6)
        assert acc["50%"] >= acc["70%"] >= acc["80%"] >= acc["90%"] >= acc["100%"]

        risks = [pt["risk"] for pt in res["curve"]]
        assert all(risks[i] <= risks[i + 1] + 1e-12 for i in range(len(risks) - 1))


class TestComputePsi:
    def test_identical_distributions_zero(self) -> None:
        dist = [0.1, 0.25, 0.4, 0.25]
        assert computePsi(dist, dist) == pytest.approx(0.0, abs=1e-12)

    def test_unnormalized_identical_distributions_zero(self) -> None:
        assert computePsi([10, 20, 70], [1, 2, 7]) == pytest.approx(0.0, abs=1e-12)

    def test_large_shift_above_threshold(self) -> None:
        expected = [0.50, 0.30, 0.15, 0.05]
        actual = [0.15, 0.20, 0.35, 0.30]
        assert computePsi(expected, actual) > 0.2


class TestGroupedGameBootstrapCi:
    def test_determinism_and_ordering(self) -> None:
        games = {
            "g1": [0.5, 0.6, 0.7],
            "g2": [0.4, 0.45, 0.5, 0.55],
            "g3": [0.8, 0.85, 0.9],
            "g4": [0.6, 0.65],
            "g5": [0.3, 0.35, 0.4],
        }
        res1 = groupedGameBootstrapCi(games, nBoot=1000, seed=42, alpha=0.05)
        res2 = groupedGameBootstrapCi(games, nBoot=1000, seed=42, alpha=0.05)

        assert res1 == res2
        assert res1["nGames"] == 5
        assert res1["nObs"] == 15
        assert res1["low"] <= res1["point"] <= res1["high"]

    def test_sequence_input_matches_dict_input(self) -> None:
        seqs = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        mapping = {f"game_{i}": s for i, s in enumerate(seqs)}
        assert groupedGameBootstrapCi(seqs, nBoot=500, seed=7) == groupedGameBootstrapCi(
            mapping, nBoot=500, seed=7
        )


class TestDecideAbstention:
    def test_lean_when_all_checks_pass(self) -> None:
        res = decideAbstention(
            countOk=True,
            homographyOk=True,
            conformalSetSize=1,
            topProb=0.72,
        )
        assert res == {"abstain": False, "reasons": [], "status": "LEAN"}

    @pytest.mark.parametrize(
        ("kwargs", "expected_reason", "expected_status"),
        [
            (
                {"countOk": False, "homographyOk": True, "conformalSetSize": 1, "topProb": 0.8},
                "count_check_failed",
                "ABSTAIN",
            ),
            (
                {"countOk": True, "homographyOk": False, "conformalSetSize": 1, "topProb": 0.8},
                "homography_failed",
                "ABSTAIN",
            ),
            (
                {
                    "countOk": True,
                    "homographyOk": True,
                    "conformalSetSize": 1,
                    "topProb": 0.8,
                    "degraded": True,
                },
                "degraded_input",
                "ABSTAIN",
            ),
            (
                {
                    "countOk": True,
                    "homographyOk": True,
                    "conformalSetSize": 1,
                    "topProb": 0.8,
                    "driftFlag": True,
                },
                "drift_detected",
                "ABSTAIN",
            ),
            (
                {"countOk": True, "homographyOk": True, "conformalSetSize": 4, "topProb": 0.5},
                "conformal_set_too_large",
                "AMBIGUOUS",
            ),
            (
                {"countOk": True, "homographyOk": True, "conformalSetSize": 2, "topProb": 0.25},
                "low_top_probability",
                "AMBIGUOUS",
            ),
        ],
    )
    def test_each_trigger_reason(
        self, kwargs: dict, expected_reason: str, expected_status: str
    ) -> None:
        res = decideAbstention(**kwargs)
        assert res["abstain"] is True
        assert res["status"] == expected_status
        assert expected_reason in res["reasons"]
