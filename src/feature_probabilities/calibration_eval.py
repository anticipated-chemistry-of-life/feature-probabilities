"""Pure held-out evaluation of how a Feature's candidates are weighted.

Cross-validates two weightings of a Feature's structure candidates on the
Ground truth set (issues #38, #83), without touching DuckDB or SIRIUS:

- the **baseline**: w_j = g1_j / max_k g1_k, the correct density over the
  Feature's best row, with one constant unknown weight c;
- the **likelihood ratio**: w_j = g1_j / g0_j, the correct density over the
  incorrect density (ADR 0004), with the unknown weight rho * n_f, n_f the
  number of the Feature's candidates, as the MRF weighs it.

Both are computed in log space with a uniform prior over candidates. With
unknown weight v, a candidate's posterior is w_j / (sum of w + v) and the
Unknown molecule's is v / (sum of w + v).

Each distinct true InChIKey lands in exactly one of :data:`FOLDS` folds by a
seeded shuffle, so no InChIKey spans training and test. In every fold both
densities are refitted on the training Features by
`kde.fit_stratified_kdes`, the function `fit-kde` fits with, so g0 is
subsampled from training rows only, and c and rho are fitted on the training
Features of each Ionization mode. A Feature's candidates are scored by the
densities of its own Ionization mode, interpolated from a fine grid when that
takes fewer kernel evaluations (:func:`_log_density`). Every metric is given
per Ionization mode.

For every held-out Feature with a correct assignment the evaluation also
records a :class:`TruthPoint`: where its truth sits below the Feature's best
candidate under each weighting, from the same held-out densities. A point
above the identity line y = x means the likelihood ratio puts the truth
closer to the top than the baseline does.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from feature_probabilities.groundtruth import (
    CorrectAssignmentRow,
    GroundTruthAnnotationRow,
    IncorrectAssignmentRow,
    correct_assignment_rows,
    incorrect_assignment_rows,
    is_correct_assignment,
)
from feature_probabilities.kde import (
    IONIZATION_MODES,
    fit_stratified_kdes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import NDArray
    from scipy.stats import gaussian_kde

#: Cross-validation folds.
FOLDS = 5

#: Equal-width posterior bins of the reliability table.
RELIABILITY_BINS = 10

#: Grid points per kernel bandwidth when a density is interpolated.
GRID_POINTS_PER_BANDWIDTH = 25

#: |y - x| at or under which a truth point counts as on the identity line.
IDENTITY_TOLERANCE = 1e-9

#: Ion-mass band edges in Da of the mass-band diagnostic: <600, 600-1000, >=1000.
#: A band's lower edge is inclusive.
MASS_BAND_EDGES = (600.0, 1000.0)

#: Key of :attr:`CalibrationReport.identity_shares` pooling every Ionization mode.
OVERALL = "overall"


class TooFewMoleculesError(Exception):
    """Raised when there are fewer distinct true InChIKeys than folds."""


@dataclass(frozen=True, slots=True)
class EvalCandidate:
    """One structure candidate of a Feature: its (ion mass, CSI score) point and its truth."""

    ion_mass: float
    csi_score: float
    correct: bool


@dataclass(frozen=True, slots=True)
class EvalFeature:
    """One deduplicated ground truth Feature with at least one candidate.

    A Feature has a correct assignment when any candidate is `correct`;
    otherwise its truth is the Unknown molecule.
    """

    true_inchikey: str
    ionization_mode: str
    candidates: tuple[EvalCandidate, ...]


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One equal-width posterior bin over held-out candidate rows.

    `mean_posterior` and `fraction_correct` are None for an empty bin.
    """

    lower: float
    upper: float
    count: int
    mean_posterior: float | None
    fraction_correct: float | None


@dataclass(frozen=True, slots=True)
class MethodReport:
    """One weighting's held-out results in one Ionization mode, pooled over folds.

    `top_1` and `top_5` are over Features with a correct assignment, ranking
    candidates only. `reliability` covers every held-out candidate row. The
    Unknown-molecule posteriors are over Features without a correct
    assignment, None when there are none. `fitted_unknown_scale` is each
    fold's c (baseline) or rho (likelihood ratio), in fold order. `log_loss`
    is the mean -ln posterior of the truth and `mean_rank_1_posterior` the
    mean posterior of SIRIUS's rank-1 candidate, both over all held-out
    Features; the latter should match :attr:`SiriusReport.rank_1_correct`.
    """

    top_1: float
    top_5: float
    fitted_unknown_scale: tuple[float, ...]
    reliability: tuple[ReliabilityBin, ...]
    mean_unknown_posterior: float | None
    median_unknown_posterior: float | None
    log_loss: float
    mean_rank_1_posterior: float


@dataclass(frozen=True, slots=True)
class SiriusReport:
    """SIRIUS's own ranking: candidates ordered by CSI:FingerID score alone.

    It yields no weights, so there is no unknown weight, posterior,
    reliability table or log-loss: only the accuracy over Features with a
    correct assignment, as for the other methods, and `rank_1_correct`, the
    share of all Features whose rank-1 candidate is correct.
    """

    top_1: float
    top_5: float
    rank_1_correct: float


@dataclass(frozen=True, slots=True)
class ModeReport:
    """Every method's held-out results on one Ionization mode's Features.

    `rho` is fitted on all the mode's held-out likelihood ratios at once. It
    is for reading only: the comparison uses each fold's own rho.
    """

    ionization_mode: str
    n_features: int
    n_listed: int
    rho: float
    baseline: MethodReport
    likelihood_ratio: MethodReport
    sirius: SiriusReport

    @property
    def n_unlisted(self) -> int:
        """Features without a correct assignment: truth not in their Top-k."""
        return self.n_features - self.n_listed

    @property
    def unlisted_share(self) -> float:
        """Share of the mode's Features without a correct assignment."""
        return self.n_unlisted / self.n_features


@dataclass(frozen=True, slots=True)
class TruthPoint:
    """One held-out Feature's correct assignment under both weightings.

    `x` is ln(g1 / max g1) and `y` ln(LR / max LR), LR = g1 / g0, each
    against the Feature's own candidates. Both are <= 0, and 0 means that
    weighting ranks the truth first. With several correct candidates, each
    axis takes the best-weighted one under its own weighting. Non-finite when
    a density underflowed.
    """

    x: float
    y: float
    ionization_mode: str

    @property
    def is_finite(self) -> bool:
        """Whether both coordinates are finite, i.e. no density underflowed."""
        return bool(np.isfinite(self.x) and np.isfinite(self.y))


@dataclass(frozen=True, slots=True)
class IdentityShares:
    """Shares of finite truth points above, on and below the identity line y = x.

    `n` counts the finite points the shares are over; `n_non_finite` the
    points left out because x or y is not finite. The shares are None when
    `n` is 0.
    """

    n: int
    n_non_finite: int
    above: float | None
    on: float | None
    below: float | None


@dataclass(frozen=True, slots=True)
class MassBandStats:
    """Held-out incorrect rows of one Ionization mode in one ion-mass band.

    The band is [`lower`, `upper`) in Da, `lower` None for the lowest band and
    `upper` None for the highest. `n` counts the incorrect rows, pooled over
    folds. `mean_ratio` is the mean of g1 / g0 over them, computed in log
    space, and `max_log_ratio` the maximum of ln(g1 / g0). Under the identity
    E_g0[g1 / g0] = 1 the mean is about 1. Both statistics are None when `n`
    is 0.
    """

    ionization_mode: str
    lower: float | None
    upper: float | None
    n: int
    mean_ratio: float | None
    max_log_ratio: float | None


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Both weightings' held-out results over the same Features and folds."""

    folds: int
    #: One entry per Ionization mode, in :data:`kde.IONIZATION_MODES` order.
    modes: tuple[ModeReport, ...]
    #: As :attr:`ModeReport.rho`, but one value over both Ionization modes,
    #: for the MRF, which takes a single rho. Not used in the comparison.
    pooled_rho: float
    #: Every held-out Feature with a correct assignment, by Ionization mode.
    truth_points: tuple[TruthPoint, ...]
    #: One entry per Ionization mode then mass band, lowest band first.
    mass_bands: tuple[MassBandStats, ...]

    @property
    def identity_shares(self) -> dict[str, IdentityShares]:
        """:func:`identity_shares` of :attr:`truth_points`."""
        return identity_shares(self.truth_points)


def _assign_folds(features: Sequence[EvalFeature], seed: int) -> dict[str, int]:
    """Fold of every distinct true InChIKey: a seeded shuffle of the sorted keys, dealt round-robin."""
    keys = sorted({feature.true_inchikey for feature in features})
    if len(keys) < FOLDS:
        raise TooFewMoleculesError(
            f"Need at least {FOLDS} distinct true InChIKeys to cross-validate in "
            f"{FOLDS} folds, found {len(keys)}."
        )
    order = np.random.default_rng(seed).permutation(len(keys))
    return {
        keys[key_index]: position % FOLDS for position, key_index in enumerate(order)
    }


def _assignment_rows(
    features: Sequence[EvalFeature],
) -> tuple[list[CorrectAssignmentRow], list[IncorrectAssignmentRow]]:
    """Every candidate of `features` as the rows `kde.fit_stratified_kdes` fits on."""
    correct_rows: list[CorrectAssignmentRow] = []
    incorrect_rows: list[IncorrectAssignmentRow] = []
    for feature_id, feature in enumerate(features):
        listed = any(candidate.correct for candidate in feature.candidates)
        for candidate in feature.candidates:
            if candidate.correct:
                correct_rows.append(
                    CorrectAssignmentRow(
                        feature_id=feature_id,
                        true_inchikey=feature.true_inchikey,
                        adduct="",
                        ionization_mode=feature.ionization_mode,
                        ion_mass=candidate.ion_mass,
                        csi_score=candidate.csi_score,
                    )
                )
            else:
                incorrect_rows.append(
                    IncorrectAssignmentRow(
                        feature_id=feature_id,
                        true_inchikey=feature.true_inchikey,
                        adduct="",
                        ionization_mode=feature.ionization_mode,
                        ion_mass=candidate.ion_mass,
                        csi_score=candidate.csi_score,
                        truth_listed=listed,
                    )
                )
    return correct_rows, incorrect_rows


@dataclass(frozen=True, slots=True)
class _ModeRows:
    """One Ionization mode's Features, their candidates flattened into arrays.

    `fold`, `size`, `first` and `listed` have one entry per Feature: its
    fold, number of candidates, first candidate's position and whether it has
    a correct assignment. The other arrays have one entry per candidate,
    `feature` its Feature's position.
    """

    ionization_mode: str
    fold: NDArray[np.intp]
    size: NDArray[np.intp]
    first: NDArray[np.intp]
    listed: NDArray[np.bool_]
    feature: NDArray[np.intp]
    csi_score: NDArray[np.float64]
    ion_mass: NDArray[np.float64]
    correct: NDArray[np.bool_]


def _mode_rows(
    features: Sequence[EvalFeature], fold_of: dict[str, int], ionization_mode: str
) -> _ModeRows:
    kept = [f for f in features if f.ionization_mode == ionization_mode]
    candidates = [c for f in kept for c in f.candidates]
    size = np.array([len(f.candidates) for f in kept], dtype=np.intp)
    first = np.cumsum(size) - size
    correct = np.array([c.correct for c in candidates], dtype=np.bool_)
    return _ModeRows(
        ionization_mode=ionization_mode,
        fold=np.array([fold_of[f.true_inchikey] for f in kept], dtype=np.intp),
        size=size,
        first=first,
        listed=np.logical_or.reduceat(correct, first),
        feature=np.repeat(np.arange(len(kept)), size),
        csi_score=np.array([c.csi_score for c in candidates]),
        ion_mass=np.array([c.ion_mass for c in candidates]),
        correct=correct,
    )


def _log_density(kde: gaussian_kde, scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """ln of `kde` at every score, interpolated linearly from a grid over their range.

    The grid is evaluated exactly, with :data:`GRID_POINTS_PER_BANDWIDTH`
    points per kernel bandwidth. When it would need at least as many points as
    there are scores, the scores are evaluated exactly instead. `logpdf`
    rather than `pdf`: far from the training data a density underflows to
    0.0, whose log is -inf.

    ADR 0004 rejects grid KDEs for calibration. This is not one: the density
    stays the exact `gaussian_kde`, and the grid spans every score, so neither
    density has a grid edge to differ at.
    """
    low, high = scores.min(), scores.max()
    bandwidth = float(np.sqrt(kde.covariance[0, 0]))
    n_points = int(np.ceil((high - low) / bandwidth * GRID_POINTS_PER_BANDWIDTH)) + 1
    if n_points >= len(scores):
        return kde.logpdf(scores)
    grid = np.linspace(low, high, n_points)
    return np.interp(scores, grid, kde.logpdf(grid))


def _truth_ranks(rows: _ModeRows, log_weight: NDArray[np.float64]) -> NDArray[np.intp]:
    """Truth rank (1-based) of every Feature with a correct assignment.

    Candidates rank by weight, best first; equal weights keep their input
    order, so ties break deterministically.
    """
    order = np.lexsort((-log_weight, rows.feature))
    rank = np.arange(len(order)) - rows.first[rows.feature] + 1
    truth_rank = np.where(rows.correct[order], rank, len(order) + 1)
    return np.minimum.reduceat(truth_rank, rows.first)[rows.listed]


def _best_row_log_weight(
    rows: _ModeRows, log_weight: NDArray[np.float64]
) -> NDArray[np.float64]:
    """`log_weight` less the best one of each candidate's Feature."""
    return log_weight - np.maximum.reduceat(log_weight, rows.first)[rows.feature]


def _truth_points(
    rows: _ModeRows, baseline: NDArray[np.float64], ratio: NDArray[np.float64]
) -> list[TruthPoint]:
    """The :class:`TruthPoint` of every Feature of `rows` with a correct assignment.

    `baseline` and `ratio` are the candidates' log weights under each
    weighting.
    """

    def best_correct(log_weight: NDArray[np.float64]) -> NDArray[np.float64]:
        below_best = _best_row_log_weight(rows, log_weight)
        return np.maximum.reduceat(
            np.where(rows.correct, below_best, -np.inf), rows.first
        )[rows.listed]

    return [
        TruthPoint(float(x), float(y), rows.ionization_mode)
        for x, y in zip(best_correct(baseline), best_correct(ratio), strict=True)
    ]


def _shares(points: Sequence[TruthPoint]) -> IdentityShares:
    x = np.array([point.x for point in points])
    y = np.array([point.y for point in points])
    finite = np.isfinite(x) & np.isfinite(y)
    n = int(finite.sum())
    if n == 0:
        return IdentityShares(0, len(points), None, None, None)
    gap = y[finite] - x[finite]
    on = np.abs(gap) <= IDENTITY_TOLERANCE
    return IdentityShares(
        n=n,
        n_non_finite=len(points) - n,
        above=float(np.mean((gap > 0) & ~on)),
        on=float(np.mean(on)),
        below=float(np.mean((gap < 0) & ~on)),
    )


def identity_shares(points: Sequence[TruthPoint]) -> dict[str, IdentityShares]:
    """Shares of `points` above, on and below y = x, per Ionization mode, then overall.

    Keys are :data:`kde.IONIZATION_MODES` then :data:`OVERALL`. On means
    |y - x| <= :data:`IDENTITY_TOLERANCE`; points with a non-finite x or y
    are left out and counted.
    """
    shares = {
        mode: _shares([point for point in points if point.ionization_mode == mode])
        for mode in IONIZATION_MODES
    }
    shares[OVERALL] = _shares(points)
    return shares


def _mass_band_stats(
    rows: _ModeRows, log_ratio: NDArray[np.float64]
) -> list[MassBandStats]:
    """The mode's incorrect rows' ln(g1 / g0) summarised per ion-mass band."""
    edges = (None, *MASS_BAND_EDGES, None)
    band_of = np.searchsorted(MASS_BAND_EDGES, rows.ion_mass, side="right")
    stats = []
    for band in range(len(MASS_BAND_EDGES) + 1):
        values = log_ratio[~rows.correct & (band_of == band)]
        n = len(values)
        stats.append(
            MassBandStats(
                ionization_mode=rows.ionization_mode,
                lower=edges[band],
                upper=edges[band + 1],
                n=n,
                mean_ratio=float(np.exp(logsumexp(values) - np.log(n))) if n else None,
                max_log_ratio=float(values.max()) if n else None,
            )
        )
    return stats


#: Search range of ln c and ln rho. Wide enough that the optimum is interior
#: unless the truth is (almost) never, or (almost) always, the Unknown molecule.
_LN_SCALE_BOUNDS = (-100.0, 100.0)


@dataclass(frozen=True, slots=True)
class _Weights:
    """One weighting of a mode's candidates and of each Feature's Unknown molecule.

    `log_weight` has one entry per candidate. The others have one per
    Feature: `log_unknown` is ln of the Unknown molecule's weight, `log_sum`
    ln of its candidates' summed weights and `log_correct` that of its
    correct ones, -inf without any.
    """

    rows: _ModeRows
    log_weight: NDArray[np.float64]
    log_unknown: NDArray[np.float64]
    log_sum: NDArray[np.float64]
    log_correct: NDArray[np.float64]

    def scaled(self, ln_scale: float) -> _Weights:
        """The same weighting with every unknown weight multiplied by exp(`ln_scale`)."""
        return replace(self, log_unknown=self.log_unknown + ln_scale)

    def log_total(self) -> NDArray[np.float64]:
        """Per Feature, ln of the summed weights, the Unknown molecule's included."""
        return np.logaddexp(self.log_sum, self.log_unknown)

    def truth_loss(self) -> NDArray[np.float64]:
        """Per Feature, -ln posterior of the truth."""
        log_truth = np.where(self.rows.listed, self.log_correct, self.log_unknown)
        return self.log_total() - log_truth

    def candidate_posteriors(self) -> NDArray[np.float64]:
        """Per candidate, its share of its Feature's summed weights."""
        return np.exp(self.log_weight - self.log_total()[self.rows.feature])

    def unknown_posteriors(self) -> NDArray[np.float64]:
        """Per Feature, the Unknown molecule's share of the summed weights."""
        return np.exp(self.log_unknown - self.log_total())


def _weights(
    rows: _ModeRows,
    log_weight: NDArray[np.float64],
    log_unknown: NDArray[np.float64],
) -> _Weights:
    return _Weights(
        rows=rows,
        log_weight=log_weight,
        log_unknown=log_unknown,
        log_sum=np.logaddexp.reduceat(log_weight, rows.first),
        log_correct=np.logaddexp.reduceat(
            np.where(rows.correct, log_weight, -np.inf), rows.first
        ),
    )


def _fit_ln_scale(truth_loss: Callable[[float], NDArray[np.float64]]) -> float:
    """The ln unknown-weight scale (c or rho) minimising the mean of `truth_loss`.

    A bounded 1-D search; the mean loss is convex in the ln scale.
    """
    result = minimize_scalar(
        lambda ln_scale: float(np.mean(truth_loss(ln_scale))),
        bounds=_LN_SCALE_BOUNDS,
        method="bounded",
    )
    return float(result.x)


class _HeldOut:
    """One weighting's held-out weights over a mode's Features, filled fold by fold.

    `log_unknown_base` is ln of each Feature's unknown weight before the
    fitted scale: 0 for a constant c, ln n_f for rho * n_f.
    """

    def __init__(self, rows: _ModeRows, log_unknown_base: NDArray[np.float64]) -> None:
        self.rows = rows
        self.log_unknown_base = log_unknown_base
        self.log_weight = np.empty(len(rows.feature))
        self.log_unknown = np.empty(len(rows.fold))
        self.scales: list[float] = []

    def add_fold(self, fold: int, log_weight: NDArray[np.float64]) -> None:
        """Fit the scale on the Features outside `fold`, keep the weights of those in it.

        `log_weight` covers every candidate, under densities fitted outside `fold`.
        """
        training = self.rows.fold != fold
        weights = _weights(self.rows, log_weight, self.log_unknown_base)
        ln_scale = _fit_ln_scale(lambda t: weights.scaled(t).truth_loss()[training])
        self.scales.append(float(np.exp(ln_scale)))
        held_out = ~training
        self.log_unknown[held_out] = self.log_unknown_base[held_out] + ln_scale
        held_out_rows = held_out[self.rows.feature]
        self.log_weight[held_out_rows] = log_weight[held_out_rows]

    def unscaled(self) -> _Weights:
        """The held-out weights with every Feature's unknown weight at scale 1."""
        return _weights(self.rows, self.log_weight, self.log_unknown_base)

    def report(self) -> MethodReport:
        rows = self.rows
        weights = _weights(rows, self.log_weight, self.log_unknown)
        ranks = _truth_ranks(rows, self.log_weight)
        posteriors = weights.candidate_posteriors()
        unknown = weights.unknown_posteriors()[~rows.listed]
        return MethodReport(
            top_1=float(np.mean(ranks <= 1)),
            top_5=float(np.mean(ranks <= 5)),
            fitted_unknown_scale=tuple(self.scales),
            reliability=_reliability(posteriors, rows.correct),
            mean_unknown_posterior=float(np.mean(unknown)) if unknown.size else None,
            median_unknown_posterior=float(np.median(unknown))
            if unknown.size
            else None,
            log_loss=float(np.mean(weights.truth_loss())),
            mean_rank_1_posterior=float(np.mean(posteriors[_rank_1(rows)])),
        )


def _reliability(
    posteriors: NDArray[np.float64], correct: NDArray[np.bool_]
) -> tuple[ReliabilityBin, ...]:
    bins = np.minimum(
        (posteriors * RELIABILITY_BINS).astype(np.intp), RELIABILITY_BINS - 1
    )
    counts = np.bincount(bins, minlength=RELIABILITY_BINS)
    posterior_sums = np.bincount(bins, weights=posteriors, minlength=RELIABILITY_BINS)
    correct_counts = np.bincount(bins, weights=correct, minlength=RELIABILITY_BINS)
    return tuple(
        ReliabilityBin(
            lower=b / RELIABILITY_BINS,
            upper=(b + 1) / RELIABILITY_BINS,
            count=int(counts[b]),
            mean_posterior=float(posterior_sums[b] / counts[b]) if counts[b] else None,
            fraction_correct=float(correct_counts[b] / counts[b])
            if counts[b]
            else None,
        )
        for b in range(RELIABILITY_BINS)
    )


def _rank_1(rows: _ModeRows) -> NDArray[np.intp]:
    """Position of each Feature's best candidate by CSI:FingerID score, ties by input order."""
    return np.lexsort((-rows.csi_score, rows.feature))[rows.first]


def _sirius_report(rows: _ModeRows) -> SiriusReport:
    ranks = _truth_ranks(rows, rows.csi_score)
    return SiriusReport(
        top_1=float(np.mean(ranks <= 1)),
        top_5=float(np.mean(ranks <= 5)),
        rank_1_correct=float(np.mean(rows.correct[_rank_1(rows)])),
    )


def _fit_rho(ratios: Sequence[_HeldOut]) -> float:
    """The single rho minimising the mean loss over the held-out Features of `ratios`."""
    unscaled = [ratio.unscaled() for ratio in ratios]
    return float(
        np.exp(
            _fit_ln_scale(
                lambda t: np.concatenate([w.scaled(t).truth_loss() for w in unscaled])
            )
        )
    )


def evaluate_calibration(
    features: Sequence[EvalFeature],
    *,
    seed: int,
    progress: Callable[[int], None] | None = None,
) -> CalibrationReport:
    """Cross-validate the baseline and the likelihood ratio on `features`.

    Features without candidates are excluded. The same `features` and `seed`
    give an identical report. `progress`, if given, is called with the number
    of candidate rows just scored, once per fold and Ionization mode; every
    fold scores every candidate once, so the run totals `FOLDS * candidates`
    rows.

    Raises:
        TooFewMoleculesError: fewer distinct true InChIKeys than folds.
        kde.EmptyStratumError: a fold's training Features leave an Ionization
            mode without correct or without incorrect candidates.
    """
    kept = [feature for feature in features if feature.candidates]
    fold_of = _assign_folds(kept, seed)
    correct_rows, incorrect_rows = _assignment_rows(kept)

    mode_rows = {mode: _mode_rows(kept, fold_of, mode) for mode in IONIZATION_MODES}
    baselines = {
        mode: _HeldOut(rows, np.zeros(len(rows.size)))
        for mode, rows in mode_rows.items()
    }
    ratios = {
        mode: _HeldOut(rows, np.log(rows.size)) for mode, rows in mode_rows.items()
    }
    for fold in range(FOLDS):
        densities = fit_stratified_kdes(
            [r for r in correct_rows if fold_of[r.true_inchikey] != fold],
            [r for r in incorrect_rows if fold_of[r.true_inchikey] != fold],
            seed=seed,
        )
        for mode, rows in mode_rows.items():
            log_correct = _log_density(densities[mode].correct, rows.csi_score)
            log_incorrect = _log_density(densities[mode].incorrect, rows.csi_score)
            baselines[mode].add_fold(fold, _best_row_log_weight(rows, log_correct))
            ratios[mode].add_fold(fold, log_correct - log_incorrect)
            if progress is not None:
                progress(len(rows.csi_score))

    truth_points: list[TruthPoint] = []
    mass_bands: list[MassBandStats] = []
    modes: list[ModeReport] = []
    for mode, rows in mode_rows.items():
        baseline, ratio = baselines[mode], ratios[mode]
        truth_points += _truth_points(rows, baseline.log_weight, ratio.log_weight)
        mass_bands += _mass_band_stats(rows, ratio.log_weight)
        modes.append(
            ModeReport(
                ionization_mode=mode,
                n_features=len(rows.size),
                n_listed=int(rows.listed.sum()),
                rho=_fit_rho([ratio]),
                baseline=baseline.report(),
                likelihood_ratio=ratio.report(),
                sirius=_sirius_report(rows),
            )
        )
    return CalibrationReport(
        folds=FOLDS,
        modes=tuple(modes),
        pooled_rho=_fit_rho(list(ratios.values())),
        truth_points=tuple(truth_points),
        mass_bands=tuple(mass_bands),
    )


def eval_features(rows: Iterable[GroundTruthAnnotationRow]) -> list[EvalFeature]:
    """The deduplicated Features of `rows`, each with its candidates.

    Keeps the Features `fit-kde` fits on: the ones the (true InChIKey,
    adduct) dedup of `groundtruth.correct_assignment_rows` and
    `groundtruth.incorrect_assignment_rows` keeps. A Feature without
    candidates has no row, so it never appears. Ordered by feature id, and
    each Feature's candidates by InChIKey, whatever `rows`' order.
    """
    rows = list(rows)
    kept_ids = {row.feature_id for row in correct_assignment_rows(rows)} | {
        row.feature_id for row in incorrect_assignment_rows(rows)
    }
    by_feature: dict[int, list[GroundTruthAnnotationRow]] = {}
    for row in sorted(rows, key=lambda r: (r.feature_id, r.candidate_inchikey)):
        if row.feature_id in kept_ids:
            by_feature.setdefault(row.feature_id, []).append(row)
    return [
        EvalFeature(
            true_inchikey=feature_rows[0].true_inchikey,
            ionization_mode=feature_rows[0].ionization_mode,
            candidates=tuple(
                EvalCandidate(row.ion_mass, row.csi_score, is_correct_assignment(row))
                for row in feature_rows
            ),
        )
        for feature_rows in by_feature.values()
    ]
