"""Applies a calibration model to the Features of field runs (ADR 0008).

A calibration model is one reduced logit per Ionization mode, stored in the
database by `fit-calibration`. It gives each structure candidate its log
evidence ratio, stored as one `calibration_results` row per
`(annotation_id, calibration_model_id)`. A value depends on the whole Feature,
so :func:`apply_calibration` takes Features, never single annotations.

The caller states which Features to calibrate: the database also holds ground
truth Features, which are never meant to get a value. It never touches SIRIUS
and writes `calibration_results` only.

`export-scores` still selects a `kde_models` row, with
:func:`resolve_kde_model`.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby
from operator import attrgetter
from typing import TYPE_CHECKING

from sqlalchemy import select

from feature_probabilities.logit import FittedLogit, logit_feature, logit_inputs
from feature_probabilities.schema import (
    Annotation,
    CalibrationModel,
    CalibrationResult,
    Feature,
    FormulaCandidate,
    KdeModel,
    Molecule,
    SiriusRun,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from sqlalchemy.orm import Session

    from feature_probabilities.logit import LogitFeature


class NoCalibrationModelError(Exception):
    """Raised when the database holds no calibration model, or not the one asked for."""


class NoKdeModelError(Exception):
    """Raised when `--kde-model` (or its default) can't be resolved to a `kde_models` row."""


def resolve_calibration_model(
    session: Session,
    calibration_model_id: int | None,
    *,
    fit_calibration_command: str,
) -> CalibrationModel:
    """The calibration model `calibration_model_id` names, else the newest one.

    "Newest" is the highest id rather than `fitted_at`, which two fits can tie
    on.

    Raises:
        NoCalibrationModelError: naming `fit_calibration_command`.
    """
    if calibration_model_id is not None:
        model = session.get(CalibrationModel, calibration_model_id)
        if model is None:
            raise NoCalibrationModelError(
                f"No calibration model with id {calibration_model_id}. Pass an id "
                f"that {fit_calibration_command} printed, or run it to fit one."
            )
        return model
    model = session.scalars(
        select(CalibrationModel).order_by(CalibrationModel.calibration_model_id.desc())
    ).first()
    if model is None:
        raise NoCalibrationModelError(
            "The database holds no calibration model. "
            f"Run {fit_calibration_command} first."
        )
    return model


def fitted_logits(model: CalibrationModel) -> dict[str, FittedLogit]:
    """Each Ionization mode's reduced logit, as `model` stores it."""
    return {mode: FittedLogit(**stored) for mode, stored in model.fitted_logits.items()}


def resolve_kde_model(
    session: Session, kde_model_path: Path | None, *, fit_kde_command: str
) -> KdeModel:
    """The `kde_models` row `--kde-model` selects, or the most recently fitted one.

    "Most recently fitted" is the highest `kde_model_id` -- the same
    monotonic-sequence idiom `run_cache._find_matching_run` uses for "most
    recent", rather than `fitted_at`, which two rows inserted in the same
    test/batch can tie on at DuckDB's `now()` resolution.

    Raises:
        NoKdeModelError: `kde_model_path` matches no `kde_models.artifact_path`,
            or (when omitted) the table has zero rows.
    """
    if kde_model_path is not None:
        kde_model = session.scalars(
            select(KdeModel).where(KdeModel.artifact_path == str(kde_model_path))
        ).one_or_none()
        if kde_model is None:
            raise NoKdeModelError(
                f"No kde_models row found with artifact_path={str(kde_model_path)!r}. "
                "Pass the exact path a fit-kde run printed."
            )
        return kde_model

    kde_model = session.scalars(
        select(KdeModel).order_by(KdeModel.kde_model_id.desc())
    ).first()
    if kde_model is None:
        raise NoKdeModelError(
            f"No kde_models row found. Run {fit_kde_command} first, or pass "
            "--kde-model explicitly."
        )
    return kde_model


def apply_calibration(
    session: Session,
    logits: dict[str, FittedLogit],
    calibration_model_id: int,
    *,
    feature_ids: Sequence[int],
) -> int:
    """Score `feature_ids` with `logits` and store a value per annotation.

    Each Feature is scored over all of its structure candidates; one without
    any gets no value. A value already stored for `calibration_model_id` is
    overwritten, so calibrating again with the same model changes nothing.
    The caller commits.

    Returns the number of annotations scored.

    Raises:
        MissingLogitInputError: a Feature with candidates lacks an input of the
            logit. Nothing is stored.
    """
    # Candidates by InChIKey, the order the logit was fitted and evaluated in.
    rows = session.execute(
        select(
            Annotation.annotation_id,
            Feature.feature_id,
            SiriusRun.ionization_mode,
            Molecule.inchikey.label("candidate_inchikey"),
            Feature.ion_mass,
            Annotation.csi_score,
            Annotation.rank,
            FormulaCandidate.sirius_score_normalized.label("formula_candidate_score"),
            Feature.confidence_score_exact,
            Feature.confidence_score_approximate,
            Feature.expansive_search_state,
        )
        .join(Feature, Annotation.feature_id == Feature.feature_id)
        .join(SiriusRun, Feature.run_id == SiriusRun.run_id)
        .join(Molecule, Annotation.molecule_id == Molecule.molecule_id)
        .join(
            FormulaCandidate,
            Annotation.formula_candidate_id == FormulaCandidate.formula_candidate_id,
        )
        .where(Feature.feature_id.in_(feature_ids))
        .order_by(Feature.feature_id, Molecule.inchikey)
    ).all()

    features: defaultdict[str, list[LogitFeature]] = defaultdict(list)
    annotation_ids: defaultdict[str, list[int]] = defaultdict(list)
    for _, of_feature in groupby(rows, key=attrgetter("feature_id")):
        candidates = list(of_feature)
        mode = candidates[0].ionization_mode
        features[mode].append(logit_feature(candidates))
        annotation_ids[mode].extend(row.annotation_id for row in candidates)

    stored = {
        result.annotation_id: result
        for result in session.scalars(
            select(CalibrationResult).where(
                CalibrationResult.calibration_model_id == calibration_model_id,
                CalibrationResult.annotation_id.in_(
                    [row.annotation_id for row in rows]
                ),
            )
        )
    }
    for mode, of_mode in features.items():
        ratios = logits[mode].log_evidence_ratios(logit_inputs(mode, of_mode).reduced())
        for annotation_id, ratio in zip(
            annotation_ids[mode], ratios.tolist(), strict=True
        ):
            if annotation_id in stored:
                stored[annotation_id].log_evidence_ratio = ratio
            else:
                session.add(
                    CalibrationResult(
                        annotation_id=annotation_id,
                        calibration_model_id=calibration_model_id,
                        log_evidence_ratio=ratio,
                    )
                )
    return len(rows)
