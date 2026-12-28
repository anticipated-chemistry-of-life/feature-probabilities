"""Tests for the pure held-out calibration evaluation core.

Hand-built Feature sets drawn from known score distributions, run through
`evaluate_calibration` with no DB and no SIRIUS.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from feature_probabilities.calibration_eval import (
    IdentityShares,
    NoUsableUnseenFeaturesError,
    TruthPoint,
    evaluate_calibration,
    identity_shares,
)
from feature_probabilities.ground_truth_features import (
    GroundTruthCandidate,
    GroundTruthFeature,
    GroundTruthLogitRow,
    ground_truth_features,
)
from feature_probabilities.logit import MissingLogitInputError


def _candidates(
    ion_mass: float,
    correct_scores: list[float],
    incorrect_scores: list[float],
) -> tuple[GroundTruthCandidate, ...]:
    """Correct candidates first, then incorrect ones, ranked by CSI score as SIRIUS does."""
    scores = [*correct_scores, *incorrect_scores]
    by_score = sorted(range(len(scores)), key=lambda i: -scores[i])
    return tuple(
        GroundTruthCandidate(
            ion_mass=ion_mass,
            csi_score=score,
            correct=i < len(correct_scores),
            rank=by_score.index(i) + 1,
            formula_candidate_score=0.5,
        )
        for i, score in enumerate(scores)
    )


def _feature(
    rng: np.random.Generator,
    *,
    index: int,
    ionization_mode: str,
    correct_scores: list[float],
    incorrect_scores: list[float],
    seen: bool = False,
) -> GroundTruthFeature:
    """A Feature at a random ion mass; correct candidates first, then incorrect ones.

    Ion mass is drawn independently of correctness and everything else is
    constant, so only the CSI score carries signal.
    """
    return GroundTruthFeature(
        true_inchikey=f"{ionization_mode[0].upper()}{index:013d}",
        ionization_mode=ionization_mode,
        seen=seen,
        confidence_score_exact=0.5,
        confidence_score_approximate=0.5,
        expansive_search=False,
        candidates=_candidates(
            float(rng.uniform(200.0, 400.0)), correct_scores, incorrect_scores
        ),
    )


def _tilted_incorrect_features(n_per_mode: int = 60) -> list[GroundTruthFeature]:
    """Correct scores are broad around 0; incorrect ones sit in a narrow band at higher scores.

    The correct density is broad, so a correct candidate with a high score
    has a low density, and SIRIUS ranks it below the incorrect ones; the
    likelihood ratio sees that the incorrect density is lower still.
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


def test_likelihood_ratio_beats_sirius_top_1_when_incorrect_candidates_score_higher() -> (
    None
):
    report = evaluate_calibration(_tilted_incorrect_features(), seed=0)

    for mode in report.modes:
        assert mode.unseen.likelihood_ratio.top_1 > mode.unseen.sirius.top_1 + 0.2


def _features_with_unlisted_share(
    unlisted_share: float, n_per_mode: int = 60
) -> list[GroundTruthFeature]:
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


def test_rho_rises_with_the_share_of_features_without_a_correct_assignment() -> None:
    few = evaluate_calibration(_features_with_unlisted_share(0.1), seed=0)
    many = evaluate_calibration(_features_with_unlisted_share(0.5), seed=0)

    for few_mode, many_mode in zip(few.modes, many.modes, strict=True):
        assert many_mode.rho > few_mode.rho
        assert np.mean(many_mode.fold_rho) > np.mean(few_mode.fold_rho)


def _gaussian_features(
    unlisted_share: dict[str, float],
    *,
    list_sizes: list[int],
    correct_mean: float,
    n_per_mode: int,
) -> list[GroundTruthFeature]:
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
        for method in (mode.unseen.likelihood_ratio, mode.unseen.conditional_logit):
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


def _confidence_score_features(
    n_per_mode: int = 200, *, minus_infinity_every: int | None = None
) -> list[GroundTruthFeature]:
    """The Confidence scores tell a correct rank-1 candidate from an incorrect one; the CSI scores do not.

    A quarter of the truths are unlisted. Every `minus_infinity_every`-th
    Feature has `-Infinity` for both Confidence scores.
    """
    rng = np.random.default_rng(6)
    features = []
    for mode in ("positive", "negative"):
        for i in range(n_per_mode):
            feature = _feature(
                rng,
                index=i,
                ionization_mode=mode,
                correct_scores=[] if i % 4 == 0 else [float(rng.normal())],
                incorrect_scores=[float(x) for x in rng.normal(size=2)],
            )
            right = any(c.correct and c.rank == 1 for c in feature.candidates)
            confidence = float(rng.uniform(0.6, 1.0) if right else rng.uniform(0, 0.5))
            if minus_infinity_every and i % minus_infinity_every == 0:
                confidence = float("-inf")
            features.append(
                replace(
                    feature,
                    confidence_score_exact=confidence,
                    confidence_score_approximate=confidence,
                )
            )
    return features


def test_the_logit_has_the_lower_log_loss_when_only_confidence_scores_separate_rank_1() -> (
    None
):
    report = evaluate_calibration(_confidence_score_features(), seed=0)

    for mode in report.modes:
        logit, ratio = mode.unseen.reduced_logit, mode.unseen.likelihood_ratio
        assert logit.log_loss < ratio.log_loss - 0.2
        assert (
            abs(logit.mean_rank_1_posterior - mode.unseen.sirius.rank_1_correct) < 0.05
        )


@pytest.mark.parametrize("every", [5, 200], ids=["many", "one per mode"])
def test_a_feature_with_a_minus_infinity_confidence_score_gets_finite_probabilities(
    every: int,
) -> None:
    """With one per mode, no fold that scores it has seen the case in training."""
    features = _confidence_score_features(minus_infinity_every=every)

    report = evaluate_calibration(features, seed=0)

    assert all(point.is_finite for point in report.truth_points)
    for mode in report.modes:
        logit = mode.unseen.reduced_logit
        assert np.isfinite(logit.log_loss)
        assert 0.0 <= logit.mean_rank_1_posterior <= 1.0
        assert 0.0 <= logit.mean_unknown_posterior <= 1.0


def test_a_minus_infinity_score_is_not_a_very_low_score() -> None:
    """`-Infinity` marks correct rank-1 candidates here, and low finite scores incorrect ones."""
    features = [
        replace(
            f,
            confidence_score_exact=float("-inf")
            if any(c.correct and c.rank == 1 for c in f.candidates)
            else 0.01,
            confidence_score_approximate=0.5,
        )
        for f in _confidence_score_features()
    ]

    report = evaluate_calibration(features, seed=0)

    for mode in report.modes:
        logit, ratio = mode.unseen.reduced_logit, mode.unseen.likelihood_ratio
        assert logit.log_loss < ratio.log_loss - 0.2


def test_truth_points_off_the_identity_line_lie_above_it_when_the_logit_promotes_the_truth() -> (
    None
):
    """Only the Formula candidate's score tells the truth from the other candidates."""
    rng = np.random.default_rng(7)
    features = []
    for feature in _gaussian_features(
        {"positive": 0.2, "negative": 0.2},
        list_sizes=[4],
        correct_mean=0.0,
        n_per_mode=100,
    ):
        candidates = tuple(
            replace(
                c,
                formula_candidate_score=float(
                    rng.normal(0.8 if c.correct else 0.2, 0.1)
                ),
            )
            for c in feature.candidates
        )
        features.append(replace(feature, candidates=candidates))

    report = evaluate_calibration(features, seed=0)

    assert len(report.truth_points) == sum(
        mode.unseen.n_listed for mode in report.modes
    )
    for mode in report.modes:
        logit, ratio = mode.unseen.reduced_logit, mode.unseen.likelihood_ratio
        assert logit.top_1 > ratio.top_1 + 0.2
    for key in ("positive", "negative", "overall"):
        shares = report.identity_shares[key]
        assert shares.n + shares.n_non_finite == sum(
            key in ("overall", point.ionization_mode) for point in report.truth_points
        )
        assert shares.above > shares.below


def test_same_features_and_seed_give_an_identical_report() -> None:
    first = evaluate_calibration(_confidence_score_features(), seed=7)
    second = evaluate_calibration(_confidence_score_features(), seed=7)

    assert first == second


def test_ion_mass_does_not_change_the_likelihood_ratio_s_results() -> None:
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

    assert [p.x for p in base.truth_points] == [p.x for p in shifted.truth_points]
    for before, after in zip(base.modes, shifted.modes, strict=True):
        assert after.unseen.likelihood_ratio == before.unseen.likelihood_ratio
        assert after.fold_rho == before.fold_rho
        assert after.rho == before.rho


def _features_with_unlisted_ones_marked_by(signal: str) -> list[GroundTruthFeature]:
    """Scores carry no signal; `signal` alone tells the Features without a correct assignment."""
    rng = np.random.default_rng(8)
    features = []
    for mode in ("positive", "negative"):
        for i in range(200):
            unlisted = i % 2 == 0
            size = 12 if unlisted and signal == "list length" else 3
            feature = _feature(
                rng,
                index=i,
                ionization_mode=mode,
                correct_scores=[] if unlisted else [float(rng.normal())],
                incorrect_scores=[
                    float(x) for x in rng.normal(size=size if unlisted else size - 1)
                ],
            )
            if unlisted and signal == "ion mass":
                feature = replace(
                    feature,
                    candidates=tuple(
                        replace(c, ion_mass=c.ion_mass + 1000.0)
                        for c in feature.candidates
                    ),
                )
            if signal == "Expansive search":
                feature = replace(feature, expansive_search=unlisted)
            features.append(feature)
    return features


@pytest.mark.parametrize("signal", ["list length", "ion mass", "Expansive search"])
def test_only_the_full_logit_gains_from_the_inputs_the_reduced_one_drops(
    signal: str,
) -> None:
    report = evaluate_calibration(
        _features_with_unlisted_ones_marked_by(signal), seed=0
    )

    for mode in report.modes:
        full, reduced = mode.unseen.conditional_logit, mode.unseen.reduced_logit
        assert full.log_loss < reduced.log_loss - 0.2


def test_ion_mass_and_expansive_search_do_not_change_the_reduced_logit_s_results() -> (
    None
):
    """Ion mass and Expansive search tell unlisted truths in one set and nothing in the other."""
    informative = [
        replace(f, expansive_search=not any(c.correct for c in f.candidates))
        for f in _features_with_unlisted_ones_marked_by("ion mass")
    ]
    constant = [
        replace(
            f,
            expansive_search=False,
            candidates=tuple(replace(c, ion_mass=300.0) for c in f.candidates),
        )
        for f in informative
    ]

    with_signal = evaluate_calibration(informative, seed=0)
    without = evaluate_calibration(constant, seed=0)

    for left, right in zip(with_signal.modes, without.modes, strict=True):
        assert left.unseen.reduced_logit == right.unseen.reduced_logit
        assert left.log_loss_difference == right.log_loss_difference
        assert left.unseen.conditional_logit != right.unseen.conditional_logit
    assert with_signal.truth_points == without.truth_points


def test_a_gain_of_the_conditional_logit_alone_is_no_win() -> None:
    """Only ion mass tells the unlisted truths, which the reduced logit does not read."""
    report = evaluate_calibration(
        _features_with_unlisted_ones_marked_by("ion mass"), seed=0
    )

    for mode in report.modes:
        full, ratio = mode.unseen.conditional_logit, mode.unseen.likelihood_ratio
        assert full.log_loss < ratio.log_loss - 0.2
        assert not mode.log_loss_check_passes
    assert not report.reduced_logit_wins


def test_the_reduced_logit_still_uses_the_confidence_scores() -> None:
    report = evaluate_calibration(_confidence_score_features(), seed=0)

    for mode in report.modes:
        reduced, ratio = mode.unseen.reduced_logit, mode.unseen.likelihood_ratio
        assert reduced.log_loss < ratio.log_loss - 0.2


def _without_a_gain_for_the_logit() -> list[GroundTruthFeature]:
    """The CSI score is all there is to use, and the likelihood ratio is the true one."""
    return _gaussian_features(
        {"positive": 0.25, "negative": 0.25},
        list_sizes=[3],
        correct_mean=1.0,
        n_per_mode=200,
    )


def _of_mode(
    features: list[GroundTruthFeature], ionization_mode: str
) -> list[GroundTruthFeature]:
    return [f for f in features if f.ionization_mode == ionization_mode]


def test_the_logit_wins_when_both_checks_pass_in_both_modes() -> None:
    report = evaluate_calibration(_confidence_score_features(600), seed=0)

    for mode in report.modes:
        assert mode.log_loss_difference.upper < 0
        assert mode.log_loss_check_passes
        assert mode.rank_1_check_passes
    assert report.reduced_logit_wins


def test_the_log_loss_check_fails_when_the_logit_gains_nothing() -> None:
    report = evaluate_calibration(_without_a_gain_for_the_logit(), seed=0)

    for mode in report.modes:
        assert mode.log_loss_difference.upper > 0
        assert not mode.log_loss_check_passes
    assert not report.reduced_logit_wins


def _one_molecule_with_half_the_features() -> list[GroundTruthFeature]:
    """Rank 1 is always right for one molecule's Features and always wrong for the others'.

    No fold that scores that molecule has seen its like, and the other folds
    learn too much from it, so rank 1 is mistrusted overall.
    """
    rng = np.random.default_rng(9)
    features = []
    for mode in ("positive", "negative"):
        for i in range(200):
            low, middle, high = sorted(float(x) for x in rng.normal(size=3))
            one_molecule = i < 100
            features.append(
                _feature(
                    rng,
                    index=0 if one_molecule else i,
                    ionization_mode=mode,
                    correct_scores=[high if one_molecule else low],
                    incorrect_scores=[middle, low if one_molecule else high],
                )
            )
    return features


def test_the_rank_1_check_fails_when_the_mean_posterior_is_off_the_fraction_correct() -> (
    None
):
    report = evaluate_calibration(_one_molecule_with_half_the_features(), seed=0)

    for mode in report.modes:
        assert mode.unseen.sirius.rank_1_correct == 0.5
        assert abs(mode.unseen.reduced_logit.mean_rank_1_posterior - 0.5) > 0.02
        assert not mode.rank_1_check_passes
    assert not report.reduced_logit_wins


@pytest.mark.parametrize("failing", ["positive", "negative"])
def test_one_failing_mode_prevents_a_win(failing: str) -> None:
    passing = "negative" if failing == "positive" else "positive"
    features = _of_mode(_confidence_score_features(600), passing) + _of_mode(
        _without_a_gain_for_the_logit(), failing
    )

    report = evaluate_calibration(features, seed=0)

    passes = {mode.ionization_mode: mode.checks_pass for mode in report.modes}
    assert passes == {passing: True, failing: False}
    assert not report.reduced_logit_wins


def test_the_log_loss_difference_is_the_logit_s_less_the_likelihood_ratio_s() -> None:
    report = evaluate_calibration(
        _with_seen(_confidence_score_features(), every=3), seed=0
    )

    for mode in report.modes:
        logit, ratio = mode.unseen.reduced_logit, mode.unseen.likelihood_ratio
        difference = mode.log_loss_difference
        assert np.isclose(difference.mean, logit.log_loss - ratio.log_loss)
        assert difference.lower < difference.mean < difference.upper


def test_repeated_features_of_a_molecule_do_not_narrow_the_log_loss_interval() -> None:
    """Were Features resampled rather than molecules, 9 copies of each would give a third of the width."""
    features = _confidence_score_features()

    once = evaluate_calibration(features, seed=0)
    repeated = evaluate_calibration(features * 9, seed=0)

    for one, many in zip(once.modes, repeated.modes, strict=True):
        width = one.log_loss_difference.upper - one.log_loss_difference.lower
        repeated_width = many.log_loss_difference.upper - many.log_loss_difference.lower
        assert repeated_width > 0.7 * width


def _with_seen(
    features: list[GroundTruthFeature], every: int
) -> list[GroundTruthFeature]:
    """`features` with every `every`-th one, by position, marked as seen."""
    return [replace(f, seen=i % every == 0) for i, f in enumerate(features)]


def _with_seen_scores_moved(
    features: list[GroundTruthFeature],
) -> list[GroundTruthFeature]:
    """`features` with the CSI scores of the seen ones reversed and spread far apart.

    Their Confidence scores move too.
    """
    return [
        replace(
            feature,
            confidence_score_exact=0.99,
            confidence_score_approximate=float("-inf"),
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
        assert after.log_loss_difference == before.log_loss_difference
        assert after.fold_rho == before.fold_rho
        assert after.rho == before.rho
        assert after.seen != before.seen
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
        assert mode.seen.conditional_logit.log_loss is None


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


def _ground_truth_logit_row(
    feature_id: int, true_inchikey: str, candidate: str, **overrides: float | str | None
) -> GroundTruthLogitRow:
    values = {
        "feature_id": feature_id,
        "candidate_inchikey": candidate,
        "true_inchikey": true_inchikey,
        "adduct": "[M + H]+",
        "ionization_mode": "positive",
        "ion_mass": 300.0,
        "csi_score": -100.0,
        "rank": 1,
        "formula_candidate_score": 0.5,
        "confidence_score_exact": 0.5,
        "confidence_score_approximate": 0.5,
        "expansive_search_state": "OFF",
    }
    return GroundTruthLogitRow(**(values | overrides))


def test_a_feature_is_seen_for_its_true_structure_not_for_its_candidates() -> None:
    features = ground_truth_features(
        [
            _ground_truth_logit_row(1, "TRAINING", "OTHER"),
            _ground_truth_logit_row(2, "NOVEL", "TRAINING"),
            _ground_truth_logit_row(2, "NOVEL", "NOVEL"),
        ],
        frozenset({"TRAINING"}),
    )

    assert {f.true_inchikey: f.seen for f in features} == {
        "TRAINING": True,
        "NOVEL": False,
    }


@pytest.mark.parametrize(
    ("state", "widened"), [("OFF", False), ("EXACT", True), ("APPROXIMATE", True)]
)
def test_expansive_search_widened_the_search_unless_its_state_is_off(
    state: str, widened: bool
) -> None:
    (feature,) = ground_truth_features(
        [_ground_truth_logit_row(1, "TRUE", "TRUE", expansive_search_state=state)],
        frozenset(),
    )

    assert feature.expansive_search is widened


@pytest.mark.parametrize(
    ("field", "named"),
    [
        ("confidence_score_exact", "exact Confidence score"),
        ("confidence_score_approximate", "approximate Confidence score"),
        ("expansive_search_state", "Expansive search state"),
        ("formula_candidate_score", "normalized SIRIUS score"),
    ],
)
def test_a_missing_input_is_an_error_naming_the_feature(field: str, named: str) -> None:
    rows = [
        _ground_truth_logit_row(41, "OTHER", "OTHER"),
        _ground_truth_logit_row(42, "TRUE", "TRUE", **{field: None}),
    ]

    with pytest.raises(MissingLogitInputError, match="42") as error:
        ground_truth_features(rows, frozenset(), require_expansive_search=True)

    assert named in str(error.value)
    assert "41" not in str(error.value)


def test_a_missing_input_on_a_feature_the_deduplication_drops_is_no_error() -> None:
    rows = [
        _ground_truth_logit_row(1, "TRUE", "TRUE"),
        _ground_truth_logit_row(2, "TRUE", "TRUE", confidence_score_exact=None),
    ]

    assert len(ground_truth_features(rows, frozenset())) == 1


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
) -> list[GroundTruthFeature]:
    """Features at the given ion masses whose scores do not depend on mass."""
    rng = np.random.default_rng(3)
    features = []
    for mode in ("positive", "negative"):
        for mass_index, mass in enumerate(masses):
            for i in range(n_per_mode_and_mass):
                candidates = _candidates(
                    mass,
                    [float(rng.normal(0.5, 1.0))],
                    [float(s) for s in rng.normal(-0.5, 1.0, size=3)],
                )
                features.append(
                    GroundTruthFeature(
                        true_inchikey=f"{mode[0].upper()}{mass_index}{i:012d}",
                        ionization_mode=mode,
                        seen=False,
                        confidence_score_exact=0.5,
                        confidence_score_approximate=0.5,
                        expansive_search=False,
                        candidates=candidates,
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
