"""``fit-calibration``: fits the reduced logit on the ground truth (ADR 0008).

Reads the ground truth Features `evaluate-calibration` reads, after the same
deduplication (`ground_truth_features`), and fits one reduced logit per
Ionization mode on all the unseen ones, without folds (GLOSSARY.md: seen,
unseen). The model is stored as a `calibration_models` row; there is no
artifact file. The Training molecules are fetched before the ground truth is
read.

Fails, storing no model, when an Ionization mode has no unseen Feature with a
correct assignment or none without one, or when a fit does not converge.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass
from pathlib import Path

import click
import numpy as np
from sqlalchemy.orm import Session

from feature_probabilities.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    for_smoke_test,
    load_config,
    training_structure_checksums,
)
from feature_probabilities.ground_truth_features import (
    GroundTruthFeature,
    NoGroundTruthDataError,
    ground_truth_features,
    read_ground_truth_logit_rows,
)
from feature_probabilities.kde import IONIZATION_MODES
from feature_probabilities.logit import (
    FittedLogit,
    LogitNotConvergedError,
    MissingLogitInputError,
    fit_logit,
    logit_inputs,
)
from feature_probabilities.schema import (
    CalibrationModel,
    OutdatedDatabaseError,
    UnknownStoredAdductError,
    create_database,
)
from feature_probabilities.training_molecules import (
    TRAINING_STRUCTURES_CACHE_DIR,
    TrainingStructuresError,
    fetch_training_molecules,
)


class TooFewUnseenFeaturesError(Exception):
    """Raised when an Ionization mode lacks a kind of unseen Feature to fit on."""


#: Every error this CLI's `main` treats as a clean, actionable failure
#: rather than a raw traceback.
_CLICK_EXCEPTION_ERRORS = (
    ConfigError,
    LogitNotConvergedError,
    MissingLogitInputError,
    NoGroundTruthDataError,
    OutdatedDatabaseError,
    TooFewUnseenFeaturesError,
    TrainingStructuresError,
    UnknownStoredAdductError,
)


@dataclass(frozen=True, slots=True)
class ModeFitSummary:
    """The Features of one Ionization mode: fitted on, and left out as seen."""

    with_correct_assignment: int
    without_correct_assignment: int
    seen_left_out: int


@dataclass(frozen=True, slots=True)
class FitCalibrationSummary:
    """What one `fit_calibration` call did."""

    calibration_model_id: int
    modes: dict[str, ModeFitSummary]


def _listed(feature: GroundTruthFeature) -> bool:
    return any(candidate.correct for candidate in feature.candidates)


def _mode_summary(
    ionization_mode: str,
    features: Sequence[GroundTruthFeature],
    *,
    seen_left_out: int,
    groundtruth_command: str,
) -> ModeFitSummary:
    """The counts of the unseen `features` of `ionization_mode`.

    Raises:
        TooFewUnseenFeaturesError: none has a correct assignment, or all do.
    """
    with_correct = sum(map(_listed, features))
    without_correct = len(features) - with_correct
    for count, kind in ((with_correct, "with"), (without_correct, "without")):
        if not count:
            raise TooFewUnseenFeaturesError(
                f"Ionization mode {ionization_mode!r} has no unseen Feature {kind} "
                "a correct assignment to fit the calibration on. Run "
                f"{groundtruth_command} until it has finished."
            )
    return ModeFitSummary(with_correct, without_correct, seen_left_out)


def _fit_mode(
    ionization_mode: str, features: Sequence[GroundTruthFeature]
) -> FittedLogit:
    """The reduced logit of `ionization_mode`, fitted on all of `features`."""
    return fit_logit(
        logit_inputs(ionization_mode, features).reduced(),
        np.array([c.correct for f in features for c in f.candidates], dtype=np.bool_),
        training=np.ones(len(features), dtype=np.bool_),
    )


def fit_calibration(
    session: Session,
    *,
    training_molecules: AbstractSet[str],
    checksums: Mapping[int, str],
    groundtruth_command: str = "generate-groundtruth",
) -> FitCalibrationSummary:
    """Fit a reduced logit per Ionization mode and commit them as one model.

    `checksums` are those of the lists `training_molecules` came from.
    `groundtruth_command` is the command a no-data error tells the operator
    to run.

    Raises:
        NoGroundTruthDataError: the database has no ground truth.
        TooFewUnseenFeaturesError: an Ionization mode has no unseen Feature
            with a correct assignment, or none without one.
        MissingLogitInputError: a Feature lacks an input of the logit.
        LogitNotConvergedError: a fit did not converge.
    """
    features = ground_truth_features(
        read_ground_truth_logit_rows(session), training_molecules
    )
    if not features:
        raise NoGroundTruthDataError(
            "No ground-truth rows found in the database. "
            f"Run {groundtruth_command} first to populate ground-truth data."
        )
    unseen = {
        mode: [f for f in features if f.ionization_mode == mode and not f.seen]
        for mode in IONIZATION_MODES
    }
    # Every mode is checked before the first fit.
    modes = {
        mode: _mode_summary(
            mode,
            unseen[mode],
            seen_left_out=sum(f.seen for f in features if f.ionization_mode == mode),
            groundtruth_command=groundtruth_command,
        )
        for mode in IONIZATION_MODES
    }
    model = CalibrationModel(
        fitted_logits={
            mode: asdict(_fit_mode(mode, unseen[mode])) for mode in IONIZATION_MODES
        },
        training_structure_checksums={
            str(predictor): sha256 for predictor, sha256 in checksums.items()
        },
        features_used={
            mode: {
                "with_correct_assignment": summary.with_correct_assignment,
                "without_correct_assignment": summary.without_correct_assignment,
            }
            for mode, summary in modes.items()
        },
    )
    session.add(model)
    session.commit()
    return FitCalibrationSummary(model.calibration_model_id, modes)


def _format_summary(summary: FitCalibrationSummary) -> str:
    lines = [f"Calibration model: {summary.calibration_model_id}"]
    for mode, counts in summary.modes.items():
        used = counts.with_correct_assignment + counts.without_correct_assignment
        lines.append(
            f"{mode}: fitted on {used} unseen Features "
            f"({counts.with_correct_assignment} with a correct assignment, "
            f"{counts.without_correct_assignment} without); "
            f"{counts.seen_left_out} seen Features left out"
        )
    return "\n".join(lines)


@click.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path),
    default=None,
    help=f"Path to the TOML config file (default: {DEFAULT_CONFIG_PATH}).",
)
@click.option(
    "--db",
    "db_path",
    type=str,
    default=None,
    help="Override the config's db_path.",
)
@click.option(
    "--smoke-test",
    "smoke_test",
    is_flag=True,
    default=False,
    help="Fit from the config's [smoke_test] database.",
)
def main(config_path: Path | None, db_path: str | None, smoke_test: bool) -> None:
    """Fit the reduced logit on the ground truth and store it as a calibration model."""
    if smoke_test and db_path is not None:
        raise click.UsageError("--smoke-test cannot be combined with --db.")
    try:
        config = load_config(
            config_path if config_path is not None else DEFAULT_CONFIG_PATH,
            overrides={"db_path": db_path},
        )
        groundtruth_command = "generate-groundtruth"
        if smoke_test:
            config, _ = for_smoke_test(config)
            groundtruth_command = "generate-groundtruth --smoke-test"
        checksums = training_structure_checksums(config)
        training_molecules = fetch_training_molecules(
            checksums, TRAINING_STRUCTURES_CACHE_DIR
        )
        engine = create_database(config.db_path)
        try:
            with Session(engine) as session:
                summary = fit_calibration(
                    session,
                    training_molecules=training_molecules,
                    checksums=checksums,
                    groundtruth_command=groundtruth_command,
                )
        finally:
            engine.dispose()
    except _CLICK_EXCEPTION_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(_format_summary(summary))


if __name__ == "__main__":
    main()
