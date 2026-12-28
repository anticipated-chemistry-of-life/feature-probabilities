"""Tests for the logit as a fitted thing of its own, apart from its training Features."""

from __future__ import annotations

import numpy as np

from feature_probabilities.logit import (
    LogitCandidate,
    LogitFeature,
    fit_logit,
    logit_inputs,
)


def _feature(
    scores: list[float], confidence_score: float, *, ion_mass: float = 300.0
) -> LogitFeature:
    """A Feature whose candidates SIRIUS ranks in the order of `scores`, best first."""
    return LogitFeature(
        confidence_score_exact=confidence_score,
        confidence_score_approximate=confidence_score,
        expansive_search=False,
        candidates=tuple(
            LogitCandidate(
                ion_mass=ion_mass,
                csi_score=score,
                rank=rank,
                formula_candidate_score=0.5,
            )
            for rank, score in enumerate(scores, start=1)
        ),
    )


def test_a_fitted_logit_scores_other_features_with_the_scaling_of_its_fit() -> None:
    """Scaled by their own spread, a lone Feature's inputs would all be zero."""
    rng = np.random.default_rng(0)
    training, correct = [], []
    for i in range(200):
        listed = i % 2 == 0
        scores = sorted(rng.normal(-100.0, 10.0, size=3), reverse=True)
        training.append(_feature(scores, 0.9 if listed else 0.1))
        correct += [listed and rng.random() < 0.8, False, False]
    model = fit_logit(
        logit_inputs("positive", training),
        np.array(correct),
        training=np.ones(len(training), dtype=np.bool_),
    )
    confident = _feature([-90.0, -120.0], 0.9)
    unsure = _feature([-90.0, -120.0], 0.1)
    unrelated = _feature([500.0, -900.0, -901.0], 0.5, ion_mass=1500.0)

    alone, alone_unknown = model.score(logit_inputs("positive", [confident]))
    together, together_unknown = model.score(
        logit_inputs("positive", [unrelated, confident, unsure])
    )

    assert alone[0] > alone[1]
    np.testing.assert_allclose(together[3:5], alone)
    np.testing.assert_allclose(together_unknown[1], alone_unknown[0])
    # The unsure Feature's truth is likelier to be the Unknown molecule.
    assert together_unknown[2] - together[5] > together_unknown[1] - together[3]
