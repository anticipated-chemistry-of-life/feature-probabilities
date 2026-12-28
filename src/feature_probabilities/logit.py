"""The logit over a Feature's structure candidates and its Unknown molecule.

A candidate's weight is exp(u_j) and the Unknown molecule's exp(z_f), so with a
uniform prior over candidates a posterior is a weight over the Feature's summed
ones. u_j and z_f are linear in the inputs :class:`LogitInputs` lists, the
Confidence scores among them. The **conditional logit** takes all of them; the
**reduced logit** (:meth:`LogitInputs.reduced`) leaves ln n_f, ion mass and
Expansive search out of z_f, the inputs most likely to reflect which molecules
the Ground truth set holds.

One logit is fitted per Ionization mode. :func:`fit_logit` returns a
:class:`FittedLogit`, the input scaling and the weights alone, which scores any
Features, whether or not they took part in the fit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit as log_odds

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: Confidence scores are clipped to this range before the logit takes their
#: log-odds, which are infinite at 0 and 1.
CONFIDENCE_SCORE_CLIP = (0.005, 0.9995)

#: Stands in for a `-Infinity` Confidence score, next to its own indicator.
MINUS_INFINITY_CONFIDENCE_SCORE = 0.01

#: L2 penalty on a logit's weights, intercept excepted, added to the mean loss.
#: Only there to keep weights finite when inputs separate the training truths
#: perfectly or are collinear.
LOGIT_L2_PENALTY = 1e-6

#: `features.expansive_search_state` when Expansive search widened nothing.
_EXPANSIVE_SEARCH_OFF = "OFF"


class MissingLogitInputError(Exception):
    """Raised when a Feature with candidates lacks a value the logit needs."""


class LogitNotConvergedError(Exception):
    """Raised when the optimiser does not converge on a logit's weights."""


@dataclass(frozen=True, slots=True)
class LogitCandidate:
    """What the logit reads of one structure candidate.

    `rank` is its SIRIUS rank, 1 the best, and `formula_candidate_score` its Formula
    candidate's normalized SIRIUS score.
    """

    ion_mass: float
    csi_score: float
    rank: int
    formula_candidate_score: float


@dataclass(frozen=True, slots=True)
class LogitFeature:
    """What the logit reads of one Feature with at least one candidate.

    A Confidence score can be -inf. `expansive_search` is whether Expansive
    search widened its structure search.
    """

    confidence_score_exact: float
    confidence_score_approximate: float
    expansive_search: bool
    candidates: tuple[LogitCandidate, ...]


class LogitRow(Protocol):
    """One structure candidate with its Feature's values, as the database holds them."""

    feature_id: int
    ionization_mode: str
    candidate_inchikey: str
    ion_mass: float
    csi_score: float
    rank: int
    formula_candidate_score: float | None
    confidence_score_exact: float | None
    confidence_score_approximate: float | None
    expansive_search_state: str | None


def _present[T](value: T | None, name: str, row: LogitRow) -> T:
    """`value`, which the database holds as `name`, unless it is NULL.

    Raises:
        MissingLogitInputError: naming `row`'s Feature.
    """
    if value is None:
        raise MissingLogitInputError(
            f"Feature {row.feature_id} (Ionization mode {row.ionization_mode!r}) has "
            f"structure candidates but no {name}, which the logit needs."
        )
    return value


def logit_feature(rows: Sequence[LogitRow]) -> LogitFeature:
    """The Feature whose candidates `rows` holds, candidates in `rows`' order.

    Raises:
        MissingLogitInputError: an input of the logit is NULL.
    """
    first = rows[0]
    state = _present(first.expansive_search_state, "Expansive search state", first)
    return LogitFeature(
        confidence_score_exact=_present(
            first.confidence_score_exact, "exact Confidence score", first
        ),
        confidence_score_approximate=_present(
            first.confidence_score_approximate, "approximate Confidence score", first
        ),
        expansive_search=state != _EXPANSIVE_SEARCH_OFF,
        candidates=tuple(
            LogitCandidate(
                ion_mass=row.ion_mass,
                csi_score=row.csi_score,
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


@dataclass(frozen=True, slots=True)
class LogitInputs:
    """A logit's inputs over one Ionization mode's Features, before scaling.

    `size`, `first` and `rank_1` have one entry per Feature: its number of
    candidates and the positions of its first and of its best candidate by
    SIRIUS rank. `feature` and `of_candidate` have one entry per candidate,
    Feature by Feature, `feature` its Feature's position.

    A candidate's score u_j is linear in its `of_candidate` row (CSI:FingerID
    score less the Feature's best, Formula candidate's normalized SIRIUS
    score), an indicator for SIRIUS's rank 1, and that indicator times each
    `confidence_score` column. The Unknown molecule's score z_f is linear in an
    intercept, its Feature's `confidence_score` row (log-odds of the exact and
    of the approximate score, an indicator for `-Infinity`), its `best_score`
    row (best CSI:FingerID score) and its `composition` row (ln n_f, ion mass,
    Expansive search), which the reduced logit does without.
    """

    ionization_mode: str
    size: NDArray[np.intp]
    first: NDArray[np.intp]
    rank_1: NDArray[np.intp]
    feature: NDArray[np.intp]
    of_candidate: NDArray[np.float64]
    confidence_score: NDArray[np.float64]
    best_score: NDArray[np.float64]
    composition: NDArray[np.float64]

    def reduced(self) -> LogitInputs:
        """The reduced logit's inputs: these without the `composition` columns."""
        return replace(self, composition=self.composition[:, :0])


def _confidence_score_log_odds(score: NDArray[np.float64]) -> NDArray[np.float64]:
    finite = np.where(np.isneginf(score), MINUS_INFINITY_CONFIDENCE_SCORE, score)
    return log_odds(np.clip(finite, *CONFIDENCE_SCORE_CLIP))


def logit_inputs(ionization_mode: str, features: Sequence[LogitFeature]) -> LogitInputs:
    """The inputs of `features`, all of `ionization_mode`, in their order."""
    candidates = [c for f in features for c in f.candidates]
    size = np.array([len(f.candidates) for f in features], dtype=np.intp)
    first = np.cumsum(size) - size
    feature = np.repeat(np.arange(len(features)), size)
    rank = np.array([c.rank for c in candidates], dtype=np.intp)
    csi_score = np.array([c.csi_score for c in candidates])
    best_score = np.maximum.reduceat(csi_score, first)
    exact = np.array([f.confidence_score_exact for f in features])
    approximate = np.array([f.confidence_score_approximate for f in features])
    return LogitInputs(
        ionization_mode=ionization_mode,
        size=size,
        first=first,
        rank_1=np.lexsort((rank, feature))[first],
        feature=feature,
        of_candidate=np.column_stack(
            [
                csi_score - best_score[feature],
                np.array([c.formula_candidate_score for c in candidates]),
            ]
        ),
        confidence_score=np.column_stack(
            [
                _confidence_score_log_odds(exact),
                _confidence_score_log_odds(approximate),
                np.isneginf(exact) | np.isneginf(approximate),
            ]
        ),
        best_score=best_score[:, np.newaxis],
        composition=np.column_stack(
            [
                np.log(size),
                np.array([c.ion_mass for c in candidates])[first],
                np.array([f.expansive_search for f in features], dtype=np.bool_),
            ]
        ),
    )


class CandidateTruth(Protocol):
    """Which candidates of a run of Features are correct.

    `first` and `listed` have one entry per Feature, the position of its first
    candidate and whether it has a correct one; `feature` and `correct` have
    one per candidate.
    """

    first: NDArray[np.intp]
    feature: NDArray[np.intp]
    listed: NDArray[np.bool_]
    correct: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class Weights:
    """One weighting of a mode's candidates and of each Feature's Unknown molecule.

    `log_weight` has one entry per candidate. The others have one per
    Feature: `log_unknown` is ln of the Unknown molecule's weight, `log_sum`
    ln of its candidates' summed weights and `log_correct` that of its
    correct ones, -inf without any.
    """

    rows: CandidateTruth
    log_weight: NDArray[np.float64]
    log_unknown: NDArray[np.float64]
    log_sum: NDArray[np.float64]
    log_correct: NDArray[np.float64]

    def scaled(self, ln_scale: float) -> Weights:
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


def weigh(
    rows: CandidateTruth,
    log_weight: NDArray[np.float64],
    log_unknown: NDArray[np.float64],
) -> Weights:
    """The :class:`Weights` of `rows` under the given candidate and unknown log weights."""
    return Weights(
        rows=rows,
        log_weight=log_weight,
        log_unknown=log_unknown,
        log_sum=np.logaddexp.reduceat(log_weight, rows.first),
        log_correct=np.logaddexp.reduceat(
            np.where(rows.correct, log_weight, -np.inf), rows.first
        ),
    )


@dataclass(frozen=True, slots=True)
class _Truth:
    first: NDArray[np.intp]
    feature: NDArray[np.intp]
    listed: NDArray[np.bool_]
    correct: NDArray[np.bool_]


def _scaling(
    values: NDArray[np.float64], training: NDArray[np.bool_]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Mean and spread of each column of `values` over the `training` rows.

    A column that is constant over them gets spread 1, so it is only centred.
    """
    sample = values[training]
    spread = sample.std(axis=0)
    spread[np.ptp(sample, axis=0) == 0] = 1.0
    return tuple(sample.mean(axis=0).tolist()), tuple(spread.tolist())


def _standardised(
    values: NDArray[np.float64], mean: Sequence[float], spread: Sequence[float]
) -> NDArray[np.float64]:
    return (values - np.asarray(mean)) / np.asarray(spread)


@dataclass(frozen=True, slots=True)
class FittedLogit:
    """A logit's input scaling and weights, free of the Features it was fitted on.

    Each `*_mean` and `*_spread` scales the :class:`LogitInputs` array of the
    same name; the `composition` ones are empty for a reduced logit. Plain
    numbers only, so `dataclasses.asdict` gives its JSON form and the
    constructor takes that back.
    """

    of_candidate_mean: Sequence[float]
    of_candidate_spread: Sequence[float]
    confidence_score_mean: Sequence[float]
    confidence_score_spread: Sequence[float]
    best_score_mean: Sequence[float]
    best_score_spread: Sequence[float]
    composition_mean: Sequence[float]
    composition_spread: Sequence[float]
    #: Weights of the candidate's inputs, in u_j.
    candidate_weights: Sequence[float]
    #: Weights of the Unknown molecule's inputs, intercept first, in z_f.
    unknown_weights: Sequence[float]

    def score(
        self, inputs: LogitInputs
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """u_j of every candidate and z_f of every Feature of `inputs`."""
        of_candidate, of_unknown = self._design(inputs)
        return (
            of_candidate @ np.asarray(self.candidate_weights),
            of_unknown @ np.asarray(self.unknown_weights),
        )

    def log_evidence_ratios(self, inputs: LogitInputs) -> NDArray[np.float64]:
        """ln r_j = u_j - z_f + ln n_f of every candidate of `inputs` (ADR 0008).

        r_j is the Evidence ratio: exp(ln r_j) over n_f plus the Feature's
        summed ones is the logit's posterior of candidate j.
        """
        u, z = self.score(inputs)
        return u - z[inputs.feature] + np.log(inputs.size)[inputs.feature]

    def _design(
        self, inputs: LogitInputs
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The matrices u_j and z_f are linear in, one row per candidate and per Feature."""
        confidence_score = _standardised(
            inputs.confidence_score,
            self.confidence_score_mean,
            self.confidence_score_spread,
        )
        of_unknown = np.column_stack(
            [
                np.ones(len(inputs.size)),
                confidence_score,
                _standardised(
                    inputs.best_score, self.best_score_mean, self.best_score_spread
                ),
                _standardised(
                    inputs.composition[:, : len(self.composition_mean)],
                    self.composition_mean,
                    self.composition_spread,
                ),
            ]
        )
        of_rank_1 = np.zeros((len(inputs.feature), 1 + confidence_score.shape[1]))
        of_rank_1[inputs.rank_1, 0] = 1.0
        of_rank_1[inputs.rank_1, 1:] = confidence_score
        of_candidate = np.column_stack(
            [
                _standardised(
                    inputs.of_candidate,
                    self.of_candidate_mean,
                    self.of_candidate_spread,
                ),
                of_rank_1,
            ]
        )
        return of_candidate, of_unknown


def fit_logit(
    inputs: LogitInputs,
    correct: NDArray[np.bool_],
    *,
    training: NDArray[np.bool_],
) -> FittedLogit:
    """The logit over `inputs` fitted on the `training` Features.

    `correct` has one entry per candidate, `training` one per Feature. Input
    scaling comes from the training Features too. The weights minimise their
    mean -ln posterior of the truth plus a light L2 penalty, a convex problem,
    so where the search starts does not matter.

    Raises:
        LogitNotConvergedError: naming the Ionization mode.
    """
    training_rows = training[inputs.feature]
    of_candidate_mean, of_candidate_spread = _scaling(
        inputs.of_candidate, training_rows
    )
    confidence_score_mean, confidence_score_spread = _scaling(
        inputs.confidence_score, training
    )
    best_score_mean, best_score_spread = _scaling(inputs.best_score, training)
    composition_mean, composition_spread = _scaling(inputs.composition, training)
    unweighted = FittedLogit(
        of_candidate_mean=of_candidate_mean,
        of_candidate_spread=of_candidate_spread,
        confidence_score_mean=confidence_score_mean,
        confidence_score_spread=confidence_score_spread,
        best_score_mean=best_score_mean,
        best_score_spread=best_score_spread,
        composition_mean=composition_mean,
        composition_spread=composition_spread,
        candidate_weights=(),
        unknown_weights=(),
    )
    of_candidate, of_unknown = unweighted._design(inputs)
    truth = _Truth(
        first=inputs.first,
        feature=inputs.feature,
        listed=np.logical_or.reduceat(correct, inputs.first),
        correct=correct,
    )
    n_candidate_inputs = of_candidate.shape[1]
    n_training = int(training.sum())
    penalty = np.full(n_candidate_inputs + of_unknown.shape[1], LOGIT_L2_PENALTY)
    penalty[n_candidate_inputs] = 0.0  # the intercept

    def loss_and_gradient(
        coefficients: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        weights = weigh(
            truth,
            of_candidate @ coefficients[:n_candidate_inputs],
            of_unknown @ coefficients[n_candidate_inputs:],
        )
        loss = np.mean(weights.truth_loss()[training])
        # d loss / d score of an option: its posterior less its share of the truth.
        truth_share = np.where(
            correct,
            np.exp(weights.log_weight - weights.log_correct[inputs.feature]),
            0.0,
        )
        by_candidate = (weights.candidate_posteriors() - truth_share) * training_rows
        by_unknown = (weights.unknown_posteriors() - ~truth.listed) * training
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
    if not fitted.success:
        kind = "conditional" if composition_mean else "reduced"
        raise LogitNotConvergedError(
            f"The {kind} logit of Ionization mode {inputs.ionization_mode!r} did not "
            f"converge: {fitted.message}"
        )
    return replace(
        unweighted,
        candidate_weights=tuple(fitted.x[:n_candidate_inputs].tolist()),
        unknown_weights=tuple(fitted.x[n_candidate_inputs:].tolist()),
    )
