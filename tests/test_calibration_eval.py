"""Tests for the pure held-out calibration evaluation core.

Hand-built Feature sets drawn from known score distributions, run through
`evaluate_calibration` with no DB and no SIRIUS.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from feature_probabilities.calibration_eval import (
    EvalCandidate,
    EvalFeature,
    IdentityShares,
    NoUsableUnseenFeaturesError,
    TruthPoint,
    eval_features,
    evaluate_calibration,
    identity_shares,
)
from feature_probabilities.groundtruth import GroundTruthAnnotationRow


def _feature(
    rng: np.random.Generator,
    *,
    index: int,
    ionization_mode: str,
    correct_scores: list[float],
    incorrect_scores: list[float],
    seen: bool = False,
) -> EvalFeature:
    """A Feature at a random ion mass; correct candidates first, then incorrect ones.

    Ion mass is drawn independently of correctness, so only the CSI score
    carries signal.
    """
    ion_mass = float(rng.uniform(200.0, 400.0))
    candidates = [EvalCandidate(ion_mass, score, True) for score in correct_scores]
    candidates += [EvalCandidate(ion_mass, score, False) for score in incorrect_scores]
    return EvalFeature(
        true_inchikey=f"{ionization_mode[0].upper()}{index:013d}",
        ionization_mode=ionization_mode,
        seen=seen,
        candidates=tuple(candidates),
    )


def _tilted_incorrect_features(n_per_mode: int = 60) -> list[EvalFeature]:
    """Correct scores are broad around 0; incorrect ones sit in a narrow band at higher scores.

    The correct density is broad, so a correct candidate with a high score
    has a low density and loses to incorrect ones on the best-row baseline;
    the likelihood ratio sees that the incorrect density is lower still.
    """
    rng = np.random.default_rng(1)
    features = []
    for mode in ("positive", "negative"):
        for i in range(n_per_mode):
            features.append(
                _feature(
                    rng,
                    index=i,
                    ionization_mode=mode,
                    correct_scores=[float(rng.normal(0.0, 1.0))],
                    incorrect_scores=[float(s) for s in rng.normal(1.0, 0.3, size=3)],
                )
            )
    return features


def test_likelihood_ratio_beats_baseline_top_1_when_incorrect_candidates_crowd_the_correct_peak() -> (
    None
):
    report = evaluate_calibration(_tilted_incorrect_features(), seed=0)

    for mode in report.modes:
        assert mode.unseen.likelihood_ratio.top_1 > mode.unseen.baseline.top_1 + 0.2


def _features_with_unlisted_share(
    unlisted_share: float, n_per_mode: int = 60
) -> list[EvalFeature]:
    """Listed Features as in `_tilted_incorrect_features`; a share of the rest have no correct candidate."""
    rng = np.random.default_rng(2)
    n_unlisted = round(unlisted_share * n_per_mode)
    features = []
    for mode in ("positive", "negative"):
        for i in range(n_per_mode):
            unlisted = i < n_unlisted
            features.append(
                _feature(
                    rng,
                    index=i,
                    ionization_mode=mode,
                    correct_scores=[] if unlisted else [float(rng.normal(0.0, 1.0))],
                    incorrect_scores=[float(s) for s in rng.normal(1.0, 0.3, size=3)],
                )
            )
    return features


def test_rho_and_c_rise_with_the_share_of_features_without_a_correct_assignment() -> (
    None
):
    few = evaluate_calibration(_features_with_unlisted_share(0.1), seed=0)
    many = evaluate_calibration(_features_with_unlisted_share(0.5), seed=0)

    for few_mode, many_mode in zip(few.modes, many.modes, strict=True):
        assert many_mode.rho > few_mode.rho
        assert np.mean(many_mode.fold_c) > np.mean(few_mode.fold_c)
        assert np.mean(many_mode.fold_rho) > np.mean(few_mode.fold_rho)
    assert many.pooled_rho > few.pooled_rho


def _gaussian_features(
    unlisted_share: dict[str, float],
    *,
    list_sizes: list[int],
    correct_mean: float,
    n_per_mode: int,
) -> list[EvalFeature]:
    """Incorrect scores ~ N(0, 1), correct ones ~ N(`correct_mean`, 1).

    So the true likelihood ratio at score s is exp(m * s - m**2 / 2), m =
    `correct_mean`, and the true rho is u / (1 - u), u the mode's share of
    Features without a correct assignment, whatever the list sizes.
    """
    rng = np.random.default_rng(4)
    features = []
    for mode, share in unlisted_share.items():
        n_unlisted = round(share * n_per_mode)
        for i in range(n_per_mode):
            size = list_sizes[i % len(list_sizes)]
            n_correct = 0 if i < n_unlisted else 1
            features.append(
                _feature(
                    rng,
                    index=i,
                    ionization_mode=mode,
                    correct_scores=[
                        float(x) for x in rng.normal(correct_mean, 1.0, n_correct)
                    ],
                    incorrect_scores=[
                        float(x) for x in rng.normal(0.0, 1.0, size - n_correct)
                    ],
                )
            )
    return features


def test_rho_is_the_unknown_weight_per_candidate_of_each_mode() -> None:
    """Scores carry no signal, so rho is the odds of an unlisted truth: 1 and 0.25."""
    features = _gaussian_features(
        {"positive": 0.5, "negative": 0.2},
        list_sizes=[2, 5, 20],
        correct_mean=0.0,
        n_per_mode=600,
    )

    report = evaluate_calibration(features, seed=0)

    positive, negative = report.modes
    assert (positive.ionization_mode, negative.ionization_mode) == (
        "positive",
        "negative",
    )
    for mode, expected in ((positive, 1.0), (negative, 0.25)):
        assert np.isclose(mode.rho, expected, rtol=0.2)
        for fitted in mode.fold_rho:
            assert np.isclose(fitted, expected, rtol=0.3)
    assert negative.rho < report.pooled_rho < positive.rho


def test_log_loss_on_many_candidates_matches_the_true_likelihood_ratio() -> None:
    """Large enough that the densities are interpolated; the expected loss is exact."""
    share, mean = 0.25, 1.0
    features = _gaussian_features(
        {"positive": share, "negative": share},
        list_sizes=[4],
        correct_mean=mean,
        n_per_mode=2000,
    )

    report = evaluate_calibration(features, seed=0)

    for mode in report.modes:
        losses = []
        for feature in features:
            if feature.ionization_mode != mode.ionization_mode:
                continue
            ratios = [np.exp(mean * c.csi_score - 0.5) for c in feature.candidates]
            unknown = share / (1 - share) * len(ratios)
            truth = feature.candidates[0].correct
            weight = ratios[0] if truth else unknown
            losses.append(-np.log(weight / (sum(ratios) + unknown)))
        assert abs(mode.unseen.likelihood_ratio.log_loss - np.mean(losses)) < 0.01


def test_rank_1_correctness_is_predicted_and_observed_over_every_feature() -> None:
    """Without signal, half the truths listed among 4 candidates: rank 1 is right 1 in 8."""
    features = _gaussian_features(
        {"positive": 0.5, "negative": 0.5},
        list_sizes=[4],
        correct_mean=0.0,
        n_per_mode=1000,
    )

    report = evaluate_calibration(features, seed=0)

    for mode in report.modes:
        assert abs(mode.unseen.likelihood_ratio.mean_rank_1_posterior - 0.125) < 0.02
        assert abs(mode.unseen.sirius.rank_1_correct - 0.125) < 0.04


def test_report_counts_features_and_the_share_without_a_correct_assignment() -> None:
    report = evaluate_calibration(_features_with_unlisted_share(0.25), seed=0)

    for mode in report.modes:
        unseen = mode.unseen
        assert (unseen.n_features, unseen.n_listed, unseen.n_unlisted) == (60, 45, 15)
        assert unseen.unlisted_share == 0.25


def test_reliability_bin_counts_sum_to_the_number_of_held_out_candidate_rows() -> None:
    features = _features_with_unlisted_share(0.2)

    report = evaluate_calibration(features, seed=0)

    for mode in report.modes:
        n_candidates = sum(
            len(feature.candidates)
            for feature in features
            if feature.ionization_mode == mode.ionization_mode
        )
        for method in (mode.unseen.baseline, mode.unseen.likelihood_ratio):
            assert len(method.reliability) == 10
            assert sum(bin_.count for bin_ in method.reliability) == n_candidates


def test_sirius_ranking_orders_candidates_by_csi_score_alone() -> None:
    """Hand-built, per mode: in 3 of 5 Features the correct candidate has the highest
    CSI score, in 1 it is second, in 1 it is third. Top-1 is 0.6, top-5 is 1.0."""
    rng = np.random.default_rng(3)
    features = []
    for i in range(10):
        mode = "positive" if i % 2 == 0 else "negative"
        position = 0 if i < 6 else 1 if i < 8 else 2
        incorrect = [0.1, 0.2, 0.3]
        # incorrect scores 0.1, 0.2, 0.3: a correct 0.9 ranks 1st, 0.25 2nd, 0.15 3rd
        correct_score = {0: 0.9, 1: 0.25, 2: 0.15}[position]
        features.append(
            _feature(
                rng,
                index=i,
                ionization_mode=mode,
                correct_scores=[correct_score],
                incorrect_scores=incorrect,
            )
        )

    report = evaluate_calibration(features, seed=0)

    for mode in report.modes:
        assert mode.unseen.sirius.top_1 == 0.6
        assert mode.unseen.sirius.top_5 == 1.0
        assert mode.unseen.sirius.rank_1_correct == 0.6


def test_most_truth_points_off_the_identity_line_lie_above_it_when_the_likelihood_ratio_promotes_the_truth() -> (
    None
):
    report = evaluate_calibration(_tilted_incorrect_features(), seed=0)

    assert len(report.truth_points) == sum(
        mode.unseen.n_listed for mode in report.modes
    )
    for key in ("positive", "negative", "overall"):
        shares = report.identity_shares[key]
        assert shares.n + shares.n_non_finite == sum(
            key in ("overall", point.ionization_mode) for point in report.truth_points
        )
        assert shares.above > shares.below


def test_same_features_and_seed_give_an_identical_report() -> None:
    first = evaluate_calibration(_features_with_unlisted_share(0.2), seed=7)
    second = evaluate_calibration(_features_with_unlisted_share(0.2), seed=7)

    assert first == second


def test_ion_mass_does_not_change_the_held_out_evaluation() -> None:
    features = _features_with_unlisted_share(0.2)
    moved = [
        replace(
            feature,
            candidates=tuple(
                replace(c, ion_mass=c.ion_mass + 1000.0) for c in feature.candidates
            ),
        )
        for feature in features
    ]

    base = evaluate_calibration(features, seed=7)
    shifted = evaluate_calibration(moved, seed=7)

    assert base.truth_points == shifted.truth_points
    assert base.modes == shifted.modes
    assert base.pooled_rho == shifted.pooled_rho


def _with_seen(features: list[EvalFeature], every: int) -> list[EvalFeature]:
    """`features` with every `every`-th one, by position, marked as seen."""
    return [replace(f, seen=i % every == 0) for i, f in enumerate(features)]


def _with_seen_scores_moved(features: list[EvalFeature]) -> list[EvalFeature]:
    """`features` with the CSI scores of the seen ones reversed and spread far apart."""
    return [
        replace(
            feature,
            candidates=tuple(
                replace(c, csi_score=-20.0 * c.csi_score) for c in feature.candidates
            ),
        )
        if feature.seen
        else feature
        for feature in features
    ]


@pytest.mark.parametrize("n_per_mode", [60, 600])
def test_the_scores_of_seen_features_do_not_change_the_results_on_unseen_ones(
    n_per_mode: int,
) -> None:
    """Also with enough candidates that the densities are interpolated."""
    features = _with_seen(
        _gaussian_features(
            {"positive": 0.25, "negative": 0.25},
            list_sizes=[4],
            correct_mean=1.0,
            n_per_mode=n_per_mode,
        ),
        every=3,
    )

    base = evaluate_calibration(features, seed=0)
    moved = evaluate_calibration(_with_seen_scores_moved(features), seed=0)

    for before, after in zip(base.modes, moved.modes, strict=True):
        assert after.unseen == before.unseen
        assert after.fold_c == before.fold_c
        assert after.fold_rho == before.fold_rho
        assert after.rho == before.rho
        assert after.seen != before.seen
    assert moved.pooled_rho == base.pooled_rho
    assert moved.truth_points == base.truth_points
    assert moved.mass_bands == base.mass_bands


def test_seen_and_unseen_features_are_each_counted_and_scored_apart() -> None:
    """Unseen: every truth ranks first. Seen: half unlisted, half ranked last of 4."""
    rng = np.random.default_rng(5)
    features = []
    for mode in ("positive", "negative"):
        for i in range(40):
            seen = i < 10
            correct = [float(rng.normal(-5.0 if seen else 5.0, 0.1))]
            features.append(
                _feature(
                    rng,
                    index=i,
                    ionization_mode=mode,
                    correct_scores=[] if i < 5 else correct,
                    incorrect_scores=[float(x) for x in rng.normal(0.0, 1.0, 3)],
                    seen=seen,
                )
            )

    report = evaluate_calibration(features, seed=0)

    for mode in report.modes:
        assert (mode.unseen.n_features, mode.unseen.n_listed) == (30, 30)
        assert (mode.seen.n_features, mode.seen.n_listed) == (10, 5)
        assert mode.unseen.sirius.top_1 == 1.0
        assert mode.seen.sirius.top_1 == 0.0
        assert mode.seen.sirius.top_5 == 1.0
        assert mode.unseen.unlisted_share == 0.0
        assert mode.seen.unlisted_share == 0.5
        ratio = mode.seen.likelihood_ratio
        assert sum(bin_.count for bin_ in ratio.reliability) == 5 * 3 + 5 * 4
        assert ratio.log_loss > mode.unseen.likelihood_ratio.log_loss
    assert len(report.truth_points) == 2 * 30
    assert sum(band.n for band in report.mass_bands) == 2 * 30 * 3


def test_a_mode_without_seen_features_reports_zero_of_them_and_no_metrics() -> None:
    report = evaluate_calibration(_features_with_unlisted_share(0.2), seed=0)

    for mode in report.modes:
        assert mode.seen.n_features == 0
        assert mode.seen.unlisted_share is None
        assert mode.seen.sirius.top_1 is None
        assert mode.seen.likelihood_ratio.log_loss is None


@pytest.mark.parametrize("unusable", ["absent", "all seen", "all unlisted", "one left"])
def test_a_mode_without_usable_unseen_features_fails_naming_the_mode(
    unusable: str,
) -> None:
    features = []
    for i, feature in enumerate(_features_with_unlisted_share(0.0)):
        if feature.ionization_mode == "negative":
            if unusable == "absent":
                continue
            if unusable == "all unlisted":
                incorrect = tuple(c for c in feature.candidates if not c.correct)
                feature = replace(feature, candidates=incorrect)
            if unusable == "all seen" or (unusable == "one left" and i != 60):
                feature = replace(feature, seen=True)
        features.append(feature)

    with pytest.raises(NoUsableUnseenFeaturesError, match="negative") as error:
        evaluate_calibration(features, seed=0)

    assert "positive" not in str(error.value)
    assert "generate-groundtruth" in str(error.value)


def test_a_feature_is_seen_for_its_true_structure_not_for_its_candidates() -> None:
    def row(
        feature_id: int, true_inchikey: str, candidate: str
    ) -> GroundTruthAnnotationRow:
        return GroundTruthAnnotationRow(
            feature_id=feature_id,
            candidate_inchikey=candidate,
            true_inchikey=true_inchikey,
            adduct="[M + H]+",
            ionization_mode="positive",
            ion_mass=300.0,
            csi_score=-100.0,
        )

    features = eval_features(
        [
            row(1, "TRAINING", "OTHER"),
            row(2, "NOVEL", "TRAINING"),
            row(2, "NOVEL", "NOVEL"),
        ],
        frozenset({"TRAINING"}),
    )

    assert {f.true_inchikey: f.seen for f in features} == {
        "TRAINING": True,
        "NOVEL": False,
    }


def test_a_mode_without_truth_points_has_no_shares() -> None:
    points = [
        TruthPoint(-1.0, 0.0, "positive"),
        TruthPoint(0.0, 0.0, "positive"),
    ]

    shares = identity_shares(points)

    assert shares["negative"] == IdentityShares(
        n=0, n_non_finite=0, above=None, on=None, below=None
    )
    assert shares["overall"] == IdentityShares(
        n=2, n_non_finite=0, above=0.5, on=0.5, below=0.0
    )


def test_non_finite_truth_points_are_left_out_of_the_shares_and_counted() -> None:
    points = [
        TruthPoint(-2.0, -1.0, "negative"),
        TruthPoint(-1.0, -3.0, "negative"),
        TruthPoint(-0.5, -0.5 + 1e-12, "negative"),
        TruthPoint(-1.0, -1.5, "negative"),
        TruthPoint(float("nan"), 0.0, "negative"),
        TruthPoint(0.0, float("-inf"), "negative"),
    ]

    shares = identity_shares(points)["negative"]

    assert shares == IdentityShares(n=4, n_non_finite=2, above=0.25, on=0.25, below=0.5)


def _mass_independent_features(
    masses: list[float], n_per_mode_and_mass: int = 40
) -> list[EvalFeature]:
    """Features at the given ion masses whose scores do not depend on mass."""
    rng = np.random.default_rng(3)
    features = []
    for mode in ("positive", "negative"):
        for mass_index, mass in enumerate(masses):
            for i in range(n_per_mode_and_mass):
                candidates = [EvalCandidate(mass, float(rng.normal(0.5, 1.0)), True)]
                candidates += [
                    EvalCandidate(mass, float(s), False)
                    for s in rng.normal(-0.5, 1.0, size=3)
                ]
                features.append(
                    EvalFeature(
                        true_inchikey=f"{mode[0].upper()}{mass_index}{i:012d}",
                        ionization_mode=mode,
                        seen=False,
                        candidates=tuple(candidates),
                    )
                )
    return features


def test_mean_ratio_is_close_to_one_in_every_populated_band_when_scores_ignore_mass() -> (
    None
):
    features = _mass_independent_features([300.0, 700.0, 1200.0])

    report = evaluate_calibration(features, seed=0)

    stats = report.mass_bands
    assert [(s.ionization_mode, s.lower, s.upper) for s in stats] == [
        ("positive", None, 600.0),
        ("positive", 600.0, 1000.0),
        ("positive", 1000.0, None),
        ("negative", None, 600.0),
        ("negative", 600.0, 1000.0),
        ("negative", 1000.0, None),
    ]
    for s in stats:
        assert s.n == 3 * 40
        assert s.mean_ratio is not None
        assert 0.7 < s.mean_ratio < 1.4
        assert s.max_log_ratio is not None
        assert s.max_log_ratio > np.log(s.mean_ratio)


def test_a_band_without_incorrect_rows_has_a_zero_count_and_no_statistics() -> None:
    report = evaluate_calibration(_mass_independent_features([300.0, 700.0]), seed=0)

    (top,) = [
        s
        for s in report.mass_bands
        if s.ionization_mode == "positive" and s.upper is None
    ]
    assert (top.n, top.mean_ratio, top.max_log_ratio) == (0, None, None)


def test_band_lower_edges_are_inclusive() -> None:
    features = _mass_independent_features([599.99, 600.0, 999.99, 1000.0], 10)

    report = evaluate_calibration(features, seed=0)

    counts = {(s.ionization_mode, s.lower): s.n for s in report.mass_bands}
    # Each mass holds 10 Features with 3 incorrect rows each, per mode.
    assert counts[("positive", None)] == 30
    assert counts[("positive", 600.0)] == 2 * 30
    assert counts[("positive", 1000.0)] == 30
