"""Pure data transform: ground-truth assignment rows -> per-Ionization-mode density pairs.

Fits the densities behind the likelihood ratio that `evaluate-calibration`
compares calibration against (ADR 0004):

- Stratified by Ionization mode and by nothing else (ADR 0002): each of
  `positive` and `negative` gets a :class:`ModeDensities`, a correct density
  (g1) and an incorrect density (g0). There is no pooled fallback.
- Each density is a 1D `scipy.stats.gaussian_kde` over CSI:FingerID score
  alone (ADR 0006), using scipy's Scott's-rule default bandwidth with no manual
  rescaling.
- g1 is fitted on every correct row. g0 is fitted on a seeded uniform
  subsample of at most :data:`INCORRECT_SUBSAMPLE_SIZE` incorrect rows per
  mode (all of them when there are fewer): evaluating a KDE costs
  proportional to its training set. The same rows and seed always pick the
  same subsample.

Deliberately does **not** touch DuckDB or SIRIUS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import gaussian_kde

from feature_probabilities.schema import IONIZATION_MODES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from feature_probabilities.groundtruth import (
        CorrectAssignmentRow,
        IncorrectAssignmentRow,
    )

#: Most incorrect rows one mode's incorrect density is fitted on (ADR 0004).
INCORRECT_SUBSAMPLE_SIZE = 20_000


@dataclass(frozen=True, slots=True)
class ModeDensities:
    """One Ionization mode's fitted densities."""

    correct: gaussian_kde
    incorrect: gaussian_kde


def _fit_one(
    rows: Sequence[CorrectAssignmentRow | IncorrectAssignmentRow],
) -> gaussian_kde:
    """Fit a 1D `gaussian_kde` over csi_score for `rows`."""
    return gaussian_kde(np.array([row.csi_score for row in rows]))


def _subsample(
    rows: Sequence[IncorrectAssignmentRow], size: int, seed: int
) -> Sequence[IncorrectAssignmentRow]:
    """`rows` itself if at most `size`, else a seeded uniform sample without replacement."""
    if len(rows) <= size:
        return rows
    chosen = np.random.default_rng(seed).choice(len(rows), size=size, replace=False)
    chosen.sort()
    return [rows[i] for i in chosen]


def fit_stratified_kdes(
    correct_rows: Sequence[CorrectAssignmentRow],
    incorrect_rows: Sequence[IncorrectAssignmentRow],
    *,
    seed: int = 0,
    subsample_size: int = INCORRECT_SUBSAMPLE_SIZE,
) -> dict[str, ModeDensities]:
    """Fit a correct and an incorrect density per Ionization mode.

    Each density is fitted only on its mode's rows, so every mode needs rows of
    both kinds. `incorrect_rows` must be in a reproducible order
    (`groundtruth.incorrect_assignment_rows` sorts them), so the same data and
    `seed` give an identical result.

    Returns a dict with exactly the keys `schema.IONIZATION_MODES`.
    """
    densities: dict[str, ModeDensities] = {}
    for ionization_mode in IONIZATION_MODES:
        correct = [r for r in correct_rows if r.ionization_mode == ionization_mode]
        incorrect = [r for r in incorrect_rows if r.ionization_mode == ionization_mode]
        densities[ionization_mode] = ModeDensities(
            correct=_fit_one(correct),
            incorrect=_fit_one(_subsample(incorrect, subsample_size, seed)),
        )
    return densities
