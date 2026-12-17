"""End-to-end `annotate` runs against a **real** SIRIUS instance.

The `FakeSirius` tests in `test_cli_annotate.py` never exercise SIRIUS's own
mzML import, feature detection or adduct spellings. This module drives the
whole CLI (metadata row, SIRIUS run, persistence, calibration, export) against
the SIRIUS installed on the developer's machine, with the checked-in
`config.toml` and only `--db` overridden, so what it proves is what a
production batch does. It carries the `real_sirius` marker; the guards and the
module-scoped shutdown of the instance it starts live in `conftest.py`.

Only the KDE artifact is seeded: a small `gaussian_kde` pair and its
`kde_models` row, since fitting one needs the ground-truth set.

Each test passes `annotate_and_check` an mzML directory and its metadata file
and names the Ionization mode and Instrument type the run must record.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from scipy.stats import gaussian_kde
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities.adduct import ADDUCTS
from feature_probabilities.cli_annotate import main
from feature_probabilities.kde import ModeDensities
from feature_probabilities.schema import (
    Annotation,
    Feature,
    KdeModel,
    SiriusRun,
    create_database,
)

pytestmark = pytest.mark.real_sirius

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKED_IN_CONFIG = REPO_ROOT / "config.toml"
SMOKE_TEST_DIR = REPO_ROOT / "data" / "smoke_test"

#: CSI:FingerID scores spread widely enough that any real candidate's score
#: gets a finite density from both KDEs. Correct assignments score higher
#: than incorrect ones (ADR 0004).
_CORRECT_SCORES = np.linspace(-150.0, 0.0, 20)
_INCORRECT_SCORES = np.linspace(-500.0, -100.0, 20)


def _seed_kde_model(db_path: Path, artifact_path: Path) -> None:
    """Create `db_path` with a small two-density KDE artifact and its row."""
    correct = gaussian_kde(_CORRECT_SCORES)
    incorrect = gaussian_kde(_INCORRECT_SCORES)
    densities = {
        mode: ModeDensities(correct=correct, incorrect=incorrect)
        for mode in ("positive", "negative")
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("wb") as handle:
        pickle.dump(densities, handle)

    engine = create_database(str(db_path))
    try:
        with Session(engine) as session:
            session.add(
                KdeModel(
                    artifact_path=str(artifact_path),
                    subsample_seed=0,
                    incorrect_subsample_size=20_000,
                    positive_incorrect_rows_used=20,
                    negative_incorrect_rows_used=20,
                )
            )
            session.commit()
    finally:
        engine.dispose()


def annotate_and_check(
    tmp_path: Path,
    mzml_dir: Path,
    metadata_path: Path,
    *,
    ionization_mode: str,
    instrument_type: str,
) -> list[str]:
    """Annotate `mzml_dir` into a fresh database and assert what every run must show.

    Returns the Detected adducts of every stored Feature, for the caller's
    own assertions.
    """
    db_path = tmp_path / "db" / "database.duckdb"
    export_path = tmp_path / "feature_probabilities.csv"
    _seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = CliRunner().invoke(
        main,
        [
            "--config",
            str(CHECKED_IN_CONFIG),
            "--db",
            str(db_path),
            "--mzml-dir",
            str(mzml_dir),
            "--metadata-csv",
            str(metadata_path),
            "--export",
            str(export_path),
        ],
    )

    assert result.exit_code == 0, result.output
    engine = create_database(str(db_path))
    try:
        with Session(engine) as session:
            [run] = session.scalars(select(SiriusRun)).all()
            assert (run.ionization_mode, run.instrument_type) == (
                ionization_mode,
                instrument_type,
            )
            features = session.scalars(
                select(Feature).where(Feature.run_id == run.run_id)
            ).all()
            run_annotation_ids = set(
                session.scalars(
                    select(Annotation.annotation_id)
                    .join(Feature, Annotation.feature_id == Feature.feature_id)
                    .where(Feature.run_id == run.run_id)
                )
            )
    finally:
        engine.dispose()

    assert features
    detected = [adduct for feature in features for adduct in feature.detected_adducts]
    assert set(detected) <= set(ADDUCTS)

    assert export_path.exists()
    exported_annotation_ids = set(pd.read_csv(export_path)["annotation_id"])
    assert run_annotation_ids
    assert exported_annotation_ids == run_annotation_ids
    return detected


def test_the_positive_smoke_test_mzml_annotates_end_to_end(tmp_path: Path) -> None:
    annotate_and_check(
        tmp_path,
        SMOKE_TEST_DIR,
        SMOKE_TEST_DIR / "metadata.tsv",
        ionization_mode="positive",
        instrument_type="Orbitrap",
    )
