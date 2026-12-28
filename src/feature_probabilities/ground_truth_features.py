"""The ground truth Features a calibration is fitted and evaluated on.

`fit-calibration` and `evaluate-calibration` read the same Features through
here: the same rows, deduplication and split into seen and unseen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING

from sqlalchemy import Select, select

from feature_probabilities.groundtruth import (
    GroundTruthAnnotationRow,
    correct_assignment_rows,
    incorrect_assignment_rows,
    is_correct_assignment,
)
from feature_probabilities.logit import LogitCandidate, LogitFeature, logit_feature
from feature_probabilities.schema import (
    SOURCE_KIND_GROUND_TRUTH_MSNLIB,
    Annotation,
    Feature,
    FormulaCandidate,
    Molecule,
    SiriusRun,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from collections.abc import Set as AbstractSet

    from sqlalchemy.orm import Session


class NoGroundTruthDataError(Exception):
    """Raised when the DB has no ground truth to fit or evaluate a calibration on."""


def ground_truth_select() -> Select[
    tuple[Feature, Annotation, Molecule, SiriusRun, str]
]:
    """Selects every ground-truth-run feature-structure-candidate pair, joined.

    Restricted to `sirius_runs.source_kind == 'ground_truth_msnlib'` rows
    whose `features.true_inchikey` was actually resolved, so a field-run
    Feature never contributes to a fit.
    """
    return (
        select(Feature, Annotation, Molecule, SiriusRun, FormulaCandidate.adduct)
        .join(SiriusRun, Feature.run_id == SiriusRun.run_id)
        .join(Annotation, Annotation.feature_id == Feature.feature_id)
        .join(Molecule, Annotation.molecule_id == Molecule.molecule_id)
        .join(
            FormulaCandidate,
            Annotation.formula_candidate_id == FormulaCandidate.formula_candidate_id,
        )
        .where(Feature.true_inchikey.is_not(None))
        .where(SiriusRun.source_kind == SOURCE_KIND_GROUND_TRUTH_MSNLIB)
    )


@dataclass(frozen=True, slots=True)
class GroundTruthLogitRow(GroundTruthAnnotationRow):
    """A ground truth row with what the logit needs beyond the deduplication.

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
class GroundTruthCandidate(LogitCandidate):
    """One structure candidate of a Feature, with its truth."""

    correct: bool


@dataclass(frozen=True, slots=True)
class GroundTruthFeature(LogitFeature):
    """One deduplicated ground truth Feature with at least one candidate.

    A Feature has a correct assignment when any candidate is `correct`;
    otherwise its truth is the Unknown molecule. It is `seen` when its true
    structure is a Training molecule, whatever its candidates are.
    """

    candidates: tuple[GroundTruthCandidate, ...]
    true_inchikey: str
    ionization_mode: str
    seen: bool


def read_ground_truth_logit_rows(session: Session) -> list[GroundTruthLogitRow]:
    """The rows of :func:`ground_truth_select`, each with the logit's inputs."""
    stmt = ground_truth_select().add_columns(FormulaCandidate.sirius_score_normalized)
    return [
        GroundTruthLogitRow(
            feature_id=feature.feature_id,
            candidate_inchikey=molecule.inchikey,
            true_inchikey=feature.true_inchikey,
            adduct=adduct,
            ionization_mode=sirius_run.ionization_mode,
            ion_mass=feature.ion_mass,
            csi_score=annotation.csi_score,
            rank=annotation.rank,
            formula_candidate_score=formula_candidate_score,
            confidence_score_exact=feature.confidence_score_exact,
            confidence_score_approximate=feature.confidence_score_approximate,
            expansive_search_state=feature.expansive_search_state,
        )
        for (
            feature,
            annotation,
            molecule,
            sirius_run,
            adduct,
            formula_candidate_score,
        ) in session.execute(stmt).all()
    ]


def _ground_truth_feature(
    rows: Sequence[GroundTruthLogitRow],
    *,
    seen: bool,
    require_expansive_search: bool,
) -> GroundTruthFeature:
    """The Feature whose candidates `rows` holds."""
    first = rows[0]
    feature = logit_feature(rows, require_expansive_search=require_expansive_search)
    of_feature = {f.name: getattr(feature, f.name) for f in fields(feature)}
    of_feature["candidates"] = tuple(
        GroundTruthCandidate(**asdict(candidate), correct=is_correct_assignment(row))
        for row, candidate in zip(rows, feature.candidates, strict=True)
    )
    return GroundTruthFeature(
        **of_feature,
        true_inchikey=first.true_inchikey,
        ionization_mode=first.ionization_mode,
        seen=seen,
    )


def ground_truth_features(
    rows: Iterable[GroundTruthLogitRow],
    training_molecules: AbstractSet[str],
    *,
    require_expansive_search: bool = False,
) -> list[GroundTruthFeature]:
    """The deduplicated Features of `rows`, each with its candidates.

    A Feature is seen when its true InChIKey is one of `training_molecules`.

    Keeps the Features the (true InChIKey, adduct) dedup of
    `groundtruth.correct_assignment_rows` and
    `groundtruth.incorrect_assignment_rows` keeps. A Feature without
    candidates has no row, so it never appears. Ordered by feature id, and
    each Feature's candidates by InChIKey, whatever `rows`' order.
    `require_expansive_search` for the conditional logit, the only one that
    reads the Expansive search state.

    Raises:
        MissingLogitInputError: a kept Feature has a NULL among the inputs of the
            logit.
    """
    rows = list(rows)
    kept_ids = {row.feature_id for row in correct_assignment_rows(rows)} | {
        row.feature_id for row in incorrect_assignment_rows(rows)
    }
    by_feature: dict[int, list[GroundTruthLogitRow]] = {}
    for row in sorted(rows, key=lambda r: (r.feature_id, r.candidate_inchikey)):
        if row.feature_id in kept_ids:
            by_feature.setdefault(row.feature_id, []).append(row)
    return [
        _ground_truth_feature(
            feature_rows,
            seen=feature_rows[0].true_inchikey in training_molecules,
            require_expansive_search=require_expansive_search,
        )
        for feature_rows in by_feature.values()
    ]
