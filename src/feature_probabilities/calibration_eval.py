"""Pure held-out evaluation of how a Feature's candidates are weighted.

Cross-validates three weightings of a Feature's structure candidates and its
Unknown molecule on the Ground truth set (issues #38, #82), without touching
DuckDB or SIRIUS:

- the **likelihood ratio**: w_j = g1_j / g0_j, the correct density over the
  incorrect density (ADR 0004), with the unknown weight rho * n_f, n_f the
  number of the Feature's candidates, as the MRF weighs it;
- the **conditional logit**: w_j = exp(u_j), with the unknown weight
  exp(z_f). u_j and z_f are linear in the inputs :class:`_LogitInputs` lists,
  the Confidence scores among them;
- the **reduced logit**: the same without ln n_f, ion mass and Expansive search
  in z_f, the inputs most likely to reflect MSnLib's composition.

All are computed in log space with a uniform prior over candidates. With
unknown weight v, a candidate's posterior is w_j / (sum of w + v) and the
Unknown molecule's is v / (sum of w + v).

Each distinct true InChIKey lands in exactly one of :data:`FOLDS` folds by a
seeded shuffle, so no InChIKey spans training and test. Folds cover seen and
unseen Features (GLOSSARY.md) alike, but nothing is fitted on a seen one: in
every fold both densities are refitted on the unseen training Features by
`kde.fit_stratified_kdes`, the function `fit-kde` fits with, so g0 is
subsampled from their rows only, and rho and the logits' input scaling and
weights are fitted on the unseen training Features of each Ionization mode.
All held-out Features are scored, by what was fitted for their own Ionization
mode; densities are interpolated from a fine grid when that takes fewer kernel
evaluations (:func:`_log_density`). Every metric is given per Ionization mode,
for seen and for unseen Features.

For every held-out unseen Feature with a correct assignment the evaluation also
records a :class:`TruthPoint`: where its truth sits below the Feature's best
candidate under the likelihood ratio and under the conditional logit, from the
same held-out weights. A point
above the identity line y = x means the conditional logit puts the truth
closer to the top than the likelihood ratio does.

Two checks per Ionization mode, on unseen held-out Features, say whether the
conditional logit beats the likelihood ratio (:class:`ModeReport`,
:attr:`CalibrationReport.conditional_logit_wins`). They decide nothing by themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logit as log_odds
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
    from collections.abc import Set as AbstractSet

    from numpy.typing import NDArray
    from scipy.stats import gaussian_kde

#: Cross-validation folds.
FOLDS = 5

#: Equal-width posterior bins of the reliability table.
RELIABILITY_BINS = 10

#: Grid points per kernel bandwidth when a density is interpolated.
GRID_POINTS_PER_BANDWIDTH = 25

#: Confidence scores are clipped to this range before the logit takes their
#: log-odds, which are infinite at 0 and 1.
CONFIDENCE_SCORE_CLIP = (0.005, 0.9995)

#: Stands in for a `-Infinity` Confidence score, next to its own indicator.
MINUS_INFINITY_CONFIDENCE_SCORE = 0.01

#: L2 penalty on both logits' weights, intercept excepted, added to
#: the mean loss. Only there to keep weights finite when inputs separate the
#: training truths perfectly or are collinear.
LOGIT_L2_PENALTY = 1e-6

#: `features.expansive_search_state` when Expansive search widened nothing.
_EXPANSIVE_SEARCH_OFF = "OFF"

#: |y - x| at or under which a truth point counts as on the identity line.
IDENTITY_TOLERANCE = 1e-9

#: Ion-mass band edges in Da of the mass-band diagnostic: <600, 600-1000, >=1000.
#: A band's lower edge is inclusive.
MASS_BAND_EDGES = (600.0, 1000.0)

#: Resamples of the true InChIKeys behind the log-loss difference's interval.
BOOTSTRAP_RESAMPLES = 2_000

#: Percentiles of the resampled log-loss differences that bound its 95% interval.
_INTERVAL_PERCENTILES = (2.5, 97.5)

#: Largest gap between the conditional logit's mean rank-1 posterior and the
#: observed fraction correct that passes the rank-1 check.
RANK_1_TOLERANCE = 0.02

#: Key of :attr:`CalibrationReport.identity_shares` pooling every Ionization mode.
OVERALL = "overall"


class TooFewMoleculesError(Exception):
    """Raised when there are fewer distinct true InChIKeys than folds."""


class NoUsableUnseenFeaturesError(Exception):
    """Raised when an Ionization mode has too few unseen Features to fit on."""


class MissingLogitInputError(Exception):
    """Raised when a Feature with candidates lacks a value the conditional logit needs."""


@dataclass(frozen=True, slots=True)
class EvaluationRow(GroundTruthAnnotationRow):
    """A ground truth row with what the evaluation needs beyond `fit-kde`.

    `rank` is the candidate's SIRIUS rank and `formula_candidate_score` its Formula
    candidate's normalized SIRIUS score; the others are its Feature's. None is
    a NULL in the database.
    """

    rank: int
    formula_candidate_score: float | None
    confidence_score_exact: float | None
    confidence_score_approximate: float | None
    expansive_search_state: str | None


@dataclass(frozen=True, slots=True)
class EvalCandidate:
    """One structure candidate of a Feature, with its truth.

    `rank` is its SIRIUS rank, 1 the best, and `formula_candidate_score` its Formula
    candidate's normalized SIRIUS score.
    """

    ion_mass: float
    csi_score: float
    correct: bool
    rank: int
    formula_candidate_score: float


@dataclass(frozen=True, slots=True)
class EvalFeature:
    """One deduplicated ground truth Feature with at least one candidate.

    A Feature has a correct assignment when any candidate is `correct`;
    otherwise its truth is the Unknown molecule. It is `seen` when its true
    structure is a Training molecule, whatever its candidates are. A
    Confidence score can be -inf. `expansive_search` is whether Expansive
    search widened its structure search.
    """

    true_inchikey: str
    ionization_mode: str
    seen: bool
    confidence_score_exact: float
    confidence_score_approximate: float
    expansive_search: bool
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
    """One weighting's held-out results on one population, pooled over folds.

    `top_1` and `top_5` are over Features with a correct assignment, ranking
    candidates only. `reliability` covers every held-out candidate row. The
    Unknown-molecule posteriors are over Features without a correct
    assignment. `log_loss` is the mean -ln posterior of the truth and
    `mean_rank_1_posterior` the mean posterior of SIRIUS's rank-1 candidate,
    both over all the population's Features; the latter should match
    :attr:`SiriusReport.rank_1_correct`. A metric over no Features is None.
    """

    top_1: float | None
    top_5: float | None
    reliability: tuple[ReliabilityBin, ...]
    mean_unknown_posterior: float | None
    median_unknown_posterior: float | None
    log_loss: float | None
    mean_rank_1_posterior: float | None


@dataclass(frozen=True, slots=True)
class SiriusReport:
    """SIRIUS's own ranking: candidates ordered by CSI:FingerID score alone.

    It yields no weights, so there is no unknown weight, posterior,
    reliability table or log-loss: only the accuracy over Features with a
    correct assignment, as for the other methods, and `rank_1_correct`, the
    share of all Features whose rank-1 candidate, by the rank SIRIUS gives, is
    correct. Candidates with equal scores can make it differ from `top_1`. A metric over no
    Features is None.
    """

    top_1: float | None
    top_5: float | None
    rank_1_correct: float | None


@dataclass(frozen=True, slots=True)
class PopulationReport:
    """Every method's held-out results on one Ionization mode's seen or unseen Features."""

    n_features: int
    n_listed: int
    likelihood_ratio: MethodReport
    conditional_logit: MethodReport
    reduced_logit: MethodReport
    sirius: SiriusReport

    @property
    def n_unlisted(self) -> int:
        """Features without a correct assignment: truth not in their Top-k."""
        return self.n_features - self.n_listed

    @property
    def unlisted_share(self) -> float | None:
        """Share of the Features without a correct assignment, None without Features."""
        return self.n_unlisted / self.n_features if self.n_features else None


@dataclass(frozen=True, slots=True)
class LogLossDifference:
    """The conditional logit's held-out log-loss less the likelihood ratio's.

    `lower` and `upper` bound the 95% interval of the `mean` over Features,
    from a bootstrap that resamples true InChIKeys, each with all its Features.
    """

    mean: float
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class ModeReport:
    """One Ionization mode's held-out results, unseen and seen Features apart.

    `log_loss_difference` is over the unseen Features. It and the unseen
    Features' rank-1 metrics decide the two checks the conditional logit has
    to pass to be worth switching calibration to.

    `fold_rho` holds the likelihood ratio's rho the comparison uses, in fold
    order, each fitted on the fold's unseen training Features. `rho` is
    fitted on all the mode's unseen held-out likelihood ratios at once and is
    for reading only.
    """

    ionization_mode: str
    fold_rho: tuple[float, ...]
    rho: float
    unseen: PopulationReport
    seen: PopulationReport
    log_loss_difference: LogLossDifference

    @property
    def log_loss_check_passes(self) -> bool:
        """Whether the log-loss difference's interval lies entirely below zero."""
        return self.log_loss_difference.upper < 0

    @property
    def rank_1_gap(self) -> float:
        """The conditional logit's mean rank-1 posterior less the fraction correct, on unseen Features.

        Always defined: an Ionization mode without unseen Features is never
        reported on.
        """
        return (
            self.unseen.conditional_logit.mean_rank_1_posterior
            - self.unseen.sirius.rank_1_correct
        )

    @property
    def rank_1_check_passes(self) -> bool:
        """Whether the rank-1 gap is within :data:`RANK_1_TOLERANCE` either way."""
        return abs(self.rank_1_gap) <= RANK_1_TOLERANCE

    @property
    def checks_pass(self) -> bool:
        """Whether the conditional logit passes both checks in this Ionization mode."""
        return self.log_loss_check_passes and self.rank_1_check_passes


@dataclass(frozen=True, slots=True)
class TruthPoint:
    """One held-out Feature's correct assignment under the likelihood ratio and the conditional logit.

    `x` is ln(LR / max LR), LR = g1 / g0, and `y` the conditional logit's
    u - max u, each against the Feature's own candidates. Both are <= 0, and 0 means that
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
    """Unseen held-out Features' incorrect rows in one Ionization mode and mass band.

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
    """Every method's held-out results over the same Features and folds."""

    folds: int
    #: One entry per Ionization mode, in :data:`kde.IONIZATION_MODES` order.
    modes: tuple[ModeReport, ...]
    #: As :attr:`ModeReport.rho`, but one value over both Ionization modes,
    #: for the MRF, which takes a single rho. Not used in the comparison.
    pooled_rho: float
    #: Every unseen Feature with a correct assignment, by Ionization mode.
    truth_points: tuple[TruthPoint, ...]
    #: One entry per Ionization mode then mass band, lowest band first.
    mass_bands: tuple[MassBandStats, ...]

    @property
    def conditional_logit_wins(self) -> bool:
        """Whether the conditional logit passes both checks in every Ionization mode."""
        return all(mode.checks_pass for mode in self.modes)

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

    `fold`, `true_inchikey`, `seen`, `size`, `first`, `rank_1`, `listed`, the
    Confidence scores and `expansive_search` have one entry per Feature:
    `size` is its number of candidates, `first` and `rank_1` the positions of
    its first and of its best candidate by SIRIUS rank, `listed` whether it has
    a correct assignment. The other arrays have one entry per candidate, `feature` its
    Feature's position.
    """

    ionization_mode: str
    fold: NDArray[np.intp]
    true_inchikey: NDArray[np.str_]
    seen: NDArray[np.bool_]
    size: NDArray[np.intp]
    first: NDArray[np.intp]
    rank_1: NDArray[np.intp]
    listed: NDArray[np.bool_]
    confidence_score_exact: NDArray[np.float64]
    confidence_score_approximate: NDArray[np.float64]
    expansive_search: NDArray[np.bool_]
    feature: NDArray[np.intp]
    csi_score: NDArray[np.float64]
    ion_mass: NDArray[np.float64]
    formula_candidate_score: NDArray[np.float64]
    correct: NDArray[np.bool_]


def _mode_rows(
    features: Sequence[EvalFeature], fold_of: dict[str, int], ionization_mode: str
) -> _ModeRows:
    kept = [f for f in features if f.ionization_mode == ionization_mode]
    candidates = [c for f in kept for c in f.candidates]
    size = np.array([len(f.candidates) for f in kept], dtype=np.intp)
    first = np.cumsum(size) - size
    feature = np.repeat(np.arange(len(kept)), size)
    rank = np.array([c.rank for c in candidates], dtype=np.intp)
    correct = np.array([c.correct for c in candidates], dtype=np.bool_)
    return _ModeRows(
        ionization_mode=ionization_mode,
        fold=np.array([fold_of[f.true_inchikey] for f in kept], dtype=np.intp),
        true_inchikey=np.array([f.true_inchikey for f in kept], dtype=np.str_),
        seen=np.array([f.seen for f in kept], dtype=np.bool_),
        size=size,
        first=first,
        rank_1=np.lexsort((rank, feature))[first],
        listed=np.logical_or.reduceat(correct, first),
        confidence_score_exact=np.array([f.confidence_score_exact for f in kept]),
        confidence_score_approximate=np.array(
            [f.confidence_score_approximate for f in kept]
        ),
        expansive_search=np.array([f.expansive_search for f in kept], dtype=np.bool_),
        feature=feature,
        csi_score=np.array([c.csi_score for c in candidates]),
        ion_mass=np.array([c.ion_mass for c in candidates]),
        formula_candidate_score=np.array(
            [c.formula_candidate_score for c in candidates]
        ),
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


def _mode_log_density(kde: gaussian_kde, rows: _ModeRows) -> NDArray[np.float64]:
    """ln of `kde` at every candidate of `rows`.

    Seen and unseen Features' candidates each get their own grid: with a
    shared one, the seen scores would set the points the unseen ones are
    interpolated from.
    """
    of_seen = rows.seen[rows.feature]
    log_density = np.empty(len(rows.csi_score))
    for candidates in (of_seen, ~of_seen):
        if candidates.any():
            log_density[candidates] = _log_density(kde, rows.csi_score[candidates])
    return log_density


def _check_usable(rows: _ModeRows, fold: int) -> None:
    """Raise unless both densities can be fitted on the unseen Features outside `fold`."""
    training = ((rows.fold != fold) & ~rows.seen)[rows.feature]
    for kind, of_kind in (("correct", rows.correct), ("incorrect", ~rows.correct)):
        scores = rows.csi_score[training & of_kind]
        if scores.size == 0 or scores.min() == scores.max():
            raise NoUsableUnseenFeaturesError(
                f"Ionization mode {rows.ionization_mode!r} has too few usable unseen "
                f"Features: fold {fold + 1} of {FOLDS} leaves fewer than two distinct "
                f"scores of {kind} assignments to fit on. Run generate-groundtruth to "
                "completion to add ground truth Features."
            )


def _truth_ranks(rows: _ModeRows, log_weight: NDArray[np.float64]) -> NDArray[np.intp]:
    """Truth rank (1-based) of every Feature, past every candidate's without a correct one.

    Candidates rank by weight, best first; equal weights keep their input
    order, so ties break deterministically.
    """
    order = np.lexsort((-log_weight, rows.feature))
    rank = np.arange(len(order)) - rows.first[rows.feature] + 1
    truth_rank = np.where(rows.correct[order], rank, len(order) + 1)
    return np.minimum.reduceat(truth_rank, rows.first)


def _truth_points(
    rows: _ModeRows, ratio: NDArray[np.float64], logit: NDArray[np.float64]
) -> list[TruthPoint]:
    """The :class:`TruthPoint` of every unseen Feature with a correct assignment.

    `ratio` and `logit` are the candidates' log weights under each weighting.
    """

    def best_correct(log_weight: NDArray[np.float64]) -> NDArray[np.float64]:
        best = np.maximum.reduceat(log_weight, rows.first)
        correct = np.where(rows.correct, log_weight, -np.inf)
        points = rows.listed & ~rows.seen
        return np.maximum.reduceat(correct, rows.first)[points] - best[points]

    return [
        TruthPoint(float(x), float(y), rows.ionization_mode)
        for x, y in zip(best_correct(ratio), best_correct(logit), strict=True)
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
    """ln(g1 / g0) of the unseen Features' incorrect rows, summarised per ion-mass band."""
    incorrect = ~rows.correct & ~rows.seen[rows.feature]
    edges = (None, *MASS_BAND_EDGES, None)
    band_of = np.searchsorted(MASS_BAND_EDGES, rows.ion_mass, side="right")
    stats = []
    for band in range(len(MASS_BAND_EDGES) + 1):
        values = log_ratio[incorrect & (band_of == band)]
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


#: Search range of ln rho. Wide enough that the optimum is interior
#: unless the truth is (almost) never, or (almost) always, the Unknown molecule.
_LN_RHO_BOUNDS = (-100.0, 100.0)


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


def _fit_ln_rho(truth_loss: Callable[[float], NDArray[np.float64]]) -> float:
    """The ln rho minimising the mean of `truth_loss`.

    A bounded 1-D search; the mean loss is convex in ln rho.
    """
    result = minimize_scalar(
        lambda ln_rho: float(np.mean(truth_loss(ln_rho))),
        bounds=_LN_RHO_BOUNDS,
        method="bounded",
    )
    return float(result.x)


@dataclass(frozen=True, slots=True)
class _LogitInputs:
    """The conditional logit's inputs over a mode's Features, before scaling.

    A candidate's score u_j is linear in its `of_candidate` row (CSI:FingerID
    score less the Feature's best, Formula candidate's normalized SIRIUS
    score), an indicator for SIRIUS's rank 1, and that indicator times each
    `confidence_score` column. The Unknown molecule's score z_f is linear in an
    intercept, its Feature's `confidence_score` row (log-odds of the exact and of the
    approximate score, an indicator for `-Infinity`), its `best_score` row
    (best CSI:FingerID score) and its `composition` row (ln n_f, ion mass,
    Expansive search), the inputs most likely to reflect which molecules the
    Ground truth set holds.
    """

    of_candidate: NDArray[np.float64]
    confidence_score: NDArray[np.float64]
    best_score: NDArray[np.float64]
    composition: NDArray[np.float64]

    def reduced(self) -> _LogitInputs:
        """The reduced logit's inputs: these without the `composition` columns."""
        return replace(self, composition=self.composition[:, :0])


def _confidence_score_log_odds(score: NDArray[np.float64]) -> NDArray[np.float64]:
    finite = np.where(np.isneginf(score), MINUS_INFINITY_CONFIDENCE_SCORE, score)
    return log_odds(np.clip(finite, *CONFIDENCE_SCORE_CLIP))


def _logit_inputs(rows: _ModeRows) -> _LogitInputs:
    best_score = np.maximum.reduceat(rows.csi_score, rows.first)
    return _LogitInputs(
        of_candidate=np.column_stack(
            [rows.csi_score - best_score[rows.feature], rows.formula_candidate_score]
        ),
        confidence_score=np.column_stack(
            [
                _confidence_score_log_odds(rows.confidence_score_exact),
                _confidence_score_log_odds(rows.confidence_score_approximate),
                np.isneginf(rows.confidence_score_exact)
                | np.isneginf(rows.confidence_score_approximate),
            ]
        ),
        best_score=best_score[:, np.newaxis],
        composition=np.column_stack(
            [
                np.log(rows.size),
                rows.ion_mass[rows.first],
                rows.expansive_search,
            ]
        ),
    )


def _standardised(
    values: NDArray[np.float64], training: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Each column of `values` less its mean over the `training` rows, over their spread.

    A column that is constant over them is only centred.
    """
    sample = values[training]
    spread = sample.std(axis=0)
    spread[np.ptp(sample, axis=0) == 0] = 1.0
    return (values - sample.mean(axis=0)) / spread


def _fit_logit(
    rows: _ModeRows, inputs: _LogitInputs, training: NDArray[np.bool_]
) -> _Weights:
    """Every Feature weighed by the logit over `inputs` fitted on the `training` ones.

    Input scaling comes from the training Features too. The coefficients
    minimise their mean -ln posterior of the truth plus a light L2 penalty, a
    convex problem, so where the search starts does not matter.
    """
    training_rows = training[rows.feature]
    confidence_score = _standardised(inputs.confidence_score, training)
    of_unknown = np.column_stack(
        [
            np.ones(len(training)),
            confidence_score,
            _standardised(inputs.best_score, training),
            _standardised(inputs.composition, training),
        ]
    )
    of_rank_1 = np.zeros((len(training_rows), 1 + confidence_score.shape[1]))
    of_rank_1[rows.rank_1, 0] = 1.0
    of_rank_1[rows.rank_1, 1:] = confidence_score
    of_candidate = np.column_stack(
        [_standardised(inputs.of_candidate, training_rows), of_rank_1]
    )
    n_candidate_inputs = of_candidate.shape[1]
    n_training = int(training.sum())
    penalty = np.full(n_candidate_inputs + of_unknown.shape[1], LOGIT_L2_PENALTY)
    penalty[n_candidate_inputs] = 0.0  # the intercept

    def weigh(coefficients: NDArray[np.float64]) -> _Weights:
        return _weights(
            rows,
            of_candidate @ coefficients[:n_candidate_inputs],
            of_unknown @ coefficients[n_candidate_inputs:],
        )

    def loss_and_gradient(
        coefficients: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        weights = weigh(coefficients)
        loss = np.mean(weights.truth_loss()[training])
        # d loss / d score of an option: its posterior less its share of the truth.
        truth_share = np.where(
            rows.correct,
            np.exp(weights.log_weight - weights.log_correct[rows.feature]),
            0.0,
        )
        by_candidate = (weights.candidate_posteriors() - truth_share) * training_rows
        by_unknown = (weights.unknown_posteriors() - ~rows.listed) * training
        gradient = np.concatenate(
            [by_candidate @ of_candidate, by_unknown @ of_unknown]
        )
        return (
            float(loss + penalty @ coefficients**2),
            gradient / n_training + 2 * penalty * coefficients,
        )

    fitted = minimize(
        loss_and_gradient, np.zeros(len(penalty)), jac=True, method="L-BFGS-B"
    )
    return weigh(fitted.x)


class _HeldOut:
    """One weighting's held-out weights over a mode's Features, filled fold by fold."""

    def __init__(self, rows: _ModeRows) -> None:
        self.rows = rows
        self.log_weight = np.empty(len(rows.feature))
        self.log_unknown = np.empty(len(rows.fold))

    def add_fold(self, fold: int, weights: _Weights) -> None:
        """Keep the weights of the Features in `fold`, fitted outside it."""
        held_out = self.rows.fold == fold
        held_out_rows = held_out[self.rows.feature]
        self.log_unknown[held_out] = weights.log_unknown[held_out]
        self.log_weight[held_out_rows] = weights.log_weight[held_out_rows]

    def weights(self) -> _Weights:
        """Every Feature's held-out weights, once every fold is added."""
        return _weights(self.rows, self.log_weight, self.log_unknown)

    def report(self, population: NDArray[np.bool_]) -> MethodReport:
        """The held-out results on the Features `population` selects."""
        rows = self.rows
        weights = self.weights()
        ranks = _truth_ranks(rows, self.log_weight)[population & rows.listed]
        posteriors = weights.candidate_posteriors()
        unknown = weights.unknown_posteriors()[population & ~rows.listed]
        candidates = population[rows.feature]
        return MethodReport(
            top_1=_mean(ranks <= 1),
            top_5=_mean(ranks <= 5),
            reliability=_reliability(posteriors[candidates], rows.correct[candidates]),
            mean_unknown_posterior=_mean(unknown),
            median_unknown_posterior=float(np.median(unknown))
            if unknown.size
            else None,
            log_loss=_mean(weights.truth_loss()[population]),
            mean_rank_1_posterior=_mean(posteriors[rows.rank_1][population]),
        )


def _mean(values: NDArray[np.float64] | NDArray[np.bool_]) -> float | None:
    """The mean of `values`, None without any."""
    return float(np.mean(values)) if values.size else None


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


def _sirius_report(rows: _ModeRows, population: NDArray[np.bool_]) -> SiriusReport:
    ranks = _truth_ranks(rows, rows.csi_score)[population & rows.listed]
    return SiriusReport(
        top_1=_mean(ranks <= 1),
        top_5=_mean(ranks <= 5),
        rank_1_correct=_mean(rows.correct[rows.rank_1][population]),
    )


def _population_report(
    ratio: _HeldOut,
    logit: _HeldOut,
    reduced: _HeldOut,
    population: NDArray[np.bool_],
) -> PopulationReport:
    """Every method's results on the Features `population` selects."""
    rows = ratio.rows
    return PopulationReport(
        n_features=int(population.sum()),
        n_listed=int((population & rows.listed).sum()),
        likelihood_ratio=ratio.report(population),
        conditional_logit=logit.report(population),
        reduced_logit=reduced.report(population),
        sirius=_sirius_report(rows, population),
    )


def _log_loss_difference(
    ratio: _HeldOut, logit: _HeldOut, seed: int
) -> LogLossDifference:
    """The :class:`LogLossDifference` over the unseen Features, from a seeded bootstrap.

    A resample draws as many true InChIKeys as there are, with replacement,
    and takes the mean over all the Features of the drawn ones.
    """
    rows = ratio.rows
    unseen = ~rows.seen
    difference = (logit.weights().truth_loss() - ratio.weights().truth_loss())[unseen]
    _, molecule = np.unique(rows.true_inchikey[unseen], return_inverse=True)
    n_features = np.bincount(molecule)
    summed = np.bincount(molecule, weights=difference)
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_RESAMPLES)
    for i in range(BOOTSTRAP_RESAMPLES):
        drawn = rng.integers(len(summed), size=len(summed))
        means[i] = summed[drawn].sum() / n_features[drawn].sum()
    lower, upper = np.percentile(means, _INTERVAL_PERCENTILES)
    return LogLossDifference(
        mean=float(np.mean(difference)), lower=float(lower), upper=float(upper)
    )


def _ratio_weights(rows: _ModeRows, log_ratio: NDArray[np.float64]) -> _Weights:
    """The likelihood ratio's weights at rho = 1: an unknown weight of n_f."""
    return _weights(rows, log_ratio, np.log(rows.size))


def _fit_rho(ratios: Sequence[_HeldOut]) -> float:
    """The single rho minimising the mean loss over the unseen Features of `ratios`."""
    at_rho_1 = [_ratio_weights(ratio.rows, ratio.log_weight) for ratio in ratios]
    return float(
        np.exp(
            _fit_ln_rho(
                lambda t: np.concatenate(
                    [w.scaled(t).truth_loss()[~w.rows.seen] for w in at_rho_1]
                )
            )
        )
    )


def evaluate_calibration(
    features: Sequence[EvalFeature],
    *,
    seed: int,
    progress: Callable[[int], None] | None = None,
) -> CalibrationReport:
    """Cross-validate the likelihood ratio, the conditional and the reduced logit on `features`.

    Everything is fitted on unseen Features only. Features without candidates
    are excluded. The same `features` and `seed`
    give an identical report. `progress`, if given, is called with the number
    of candidate rows just scored, once per fold and Ionization mode; every
    fold scores every candidate once, so the run totals `FOLDS * candidates`
    rows.

    Raises:
        TooFewMoleculesError: fewer distinct true InChIKeys than folds.
        NoUsableUnseenFeaturesError: a fold leaves an Ionization mode too few
            unseen training Features to fit a density on.
    """
    kept = [feature for feature in features if feature.candidates]
    fold_of = _assign_folds(kept, seed)
    correct_rows, incorrect_rows = _assignment_rows([f for f in kept if not f.seen])

    mode_rows = {mode: _mode_rows(kept, fold_of, mode) for mode in IONIZATION_MODES}
    logit_inputs = {mode: _logit_inputs(rows) for mode, rows in mode_rows.items()}
    ratios = {mode: _HeldOut(rows) for mode, rows in mode_rows.items()}
    logits = {mode: _HeldOut(rows) for mode, rows in mode_rows.items()}
    reduced_logits = {mode: _HeldOut(rows) for mode, rows in mode_rows.items()}
    fold_rho: dict[str, list[float]] = {mode: [] for mode in mode_rows}
    for fold in range(FOLDS):
        for rows in mode_rows.values():
            _check_usable(rows, fold)
        densities = fit_stratified_kdes(
            [r for r in correct_rows if fold_of[r.true_inchikey] != fold],
            [r for r in incorrect_rows if fold_of[r.true_inchikey] != fold],
            seed=seed,
        )
        for mode, rows in mode_rows.items():
            log_correct = _mode_log_density(densities[mode].correct, rows)
            log_incorrect = _mode_log_density(densities[mode].incorrect, rows)
            training = (rows.fold != fold) & ~rows.seen
            at_rho_1 = _ratio_weights(rows, log_correct - log_incorrect)
            ln_rho = _fit_ln_rho(
                lambda t, w=at_rho_1, of=training: w.scaled(t).truth_loss()[of]
            )
            fold_rho[mode].append(float(np.exp(ln_rho)))
            ratios[mode].add_fold(fold, at_rho_1.scaled(ln_rho))
            inputs = logit_inputs[mode]
            logits[mode].add_fold(fold, _fit_logit(rows, inputs, training))
            reduced_logits[mode].add_fold(
                fold, _fit_logit(rows, inputs.reduced(), training)
            )
            if progress is not None:
                progress(len(rows.csi_score))

    truth_points: list[TruthPoint] = []
    mass_bands: list[MassBandStats] = []
    modes: list[ModeReport] = []
    for mode, rows in mode_rows.items():
        ratio, logit, reduced = ratios[mode], logits[mode], reduced_logits[mode]
        truth_points += _truth_points(rows, ratio.log_weight, logit.log_weight)
        mass_bands += _mass_band_stats(rows, ratio.log_weight)
        modes.append(
            ModeReport(
                ionization_mode=mode,
                fold_rho=tuple(fold_rho[mode]),
                rho=_fit_rho([ratio]),
                unseen=_population_report(ratio, logit, reduced, ~rows.seen),
                seen=_population_report(ratio, logit, reduced, rows.seen),
                log_loss_difference=_log_loss_difference(ratio, logit, seed),
            )
        )
    return CalibrationReport(
        folds=FOLDS,
        modes=tuple(modes),
        pooled_rho=_fit_rho(list(ratios.values())),
        truth_points=tuple(truth_points),
        mass_bands=tuple(mass_bands),
    )


def _present[T](value: T | None, name: str, row: EvaluationRow) -> T:
    """`value`, which the database holds as `name`, unless it is NULL.

    Raises:
        MissingLogitInputError: naming `row`'s Feature.
    """
    if value is None:
        raise MissingLogitInputError(
            f"Feature {row.feature_id} (Ionization mode {row.ionization_mode!r}) has "
            f"structure candidates but no {name}, which the conditional logit needs."
        )
    return value


def _eval_feature(rows: Sequence[EvaluationRow], *, seen: bool) -> EvalFeature:
    """The Feature whose candidates `rows` holds."""
    first = rows[0]
    state = _present(first.expansive_search_state, "Expansive search state", first)
    return EvalFeature(
        true_inchikey=first.true_inchikey,
        ionization_mode=first.ionization_mode,
        seen=seen,
        confidence_score_exact=_present(
            first.confidence_score_exact, "exact Confidence score", first
        ),
        confidence_score_approximate=_present(
            first.confidence_score_approximate, "approximate Confidence score", first
        ),
        expansive_search=state != _EXPANSIVE_SEARCH_OFF,
        candidates=tuple(
            EvalCandidate(
                ion_mass=row.ion_mass,
                csi_score=row.csi_score,
                correct=is_correct_assignment(row),
                rank=row.rank,
                formula_candidate_score=_present(
                    row.formula_candidate_score,
                    f"normalized SIRIUS score for the Formula candidate of "
                    f"{row.candidate_inchikey}",
                    row,
                ),
            )
            for row in rows
        ),
    )


def eval_features(
    rows: Iterable[EvaluationRow], training_molecules: AbstractSet[str]
) -> list[EvalFeature]:
    """The deduplicated Features of `rows`, each with its candidates.

    A Feature is seen when its true InChIKey is one of `training_molecules`.

    Keeps the Features `fit-kde` fits on: the ones the (true InChIKey,
    adduct) dedup of `groundtruth.correct_assignment_rows` and
    `groundtruth.incorrect_assignment_rows` keeps. A Feature without
    candidates has no row, so it never appears. Ordered by feature id, and
    each Feature's candidates by InChIKey, whatever `rows`' order.

    Raises:
        MissingLogitInputError: a kept Feature has a NULL among the inputs of the
            conditional logit.
    """
    rows = list(rows)
    kept_ids = {row.feature_id for row in correct_assignment_rows(rows)} | {
        row.feature_id for row in incorrect_assignment_rows(rows)
    }
    by_feature: dict[int, list[EvaluationRow]] = {}
    for row in sorted(rows, key=lambda r: (r.feature_id, r.candidate_inchikey)):
        if row.feature_id in kept_ids:
            by_feature.setdefault(row.feature_id, []).append(row)
    return [
        _eval_feature(
            feature_rows, seen=feature_rows[0].true_inchikey in training_molecules
        )
        for feature_rows in by_feature.values()
    ]
