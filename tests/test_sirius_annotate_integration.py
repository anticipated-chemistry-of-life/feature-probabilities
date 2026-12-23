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
import zipfile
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
    SLOT_CLASSYFIRE_OTHER,
    Annotation,
    CompoundClass,
    Feature,
    FormulaCandidate,
    KdeModel,
    Molecule,
    MoleculeLink,
    SiriusRun,
    create_database,
)

pytestmark = pytest.mark.real_sirius

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKED_IN_CONFIG = REPO_ROOT / "config.toml"

#: Provenance of the positive-mode fixture: the smoke-test file
#: `data/smoke_test/20240307_EB_dbgi_001195_01_01.mzML` (positive, QExactive
#: Plus, Geranium sibiricum, 46.4 MB) cut to retention times 60-120 s. That is
#: 465 spectra (104 MS1 + 361 MS2) copied unchanged, with their original
#: `index` attributes and ids; only the `spectrumList` count was rewritten, and
#: the `indexedmzML` wrapper, offset index and chromatograms were dropped. It
#: is cut the same way as the negative fixture below
#: (`scripts/trim_mzml.py <source> 60 120 <out>`); the metadata row is the
#: smoke-test row with only
#: `file_size_bytes` changed to the trimmed size. The full file stays in
#: `data/smoke_test/` for `--smoke-test`.
POSITIVE_FIXTURE_ZIP = (
    REPO_ROOT / "tests" / "fixtures" / "positive_geranium_trimmed.zip"
)
POSITIVE_FIXTURE_METADATA = (
    REPO_ROOT / "tests" / "fixtures" / "positive_geranium_trimmed_metadata.tsv"
)

#: Provenance of the negative-mode fixture: the Rosaceae file
#: `202404101527_EB_dbgi_002468_01_01.mzML` (negative, LC-MS QExactive Plus,
#: Prunus domestica subsp. insititia, 46.8 MB) cut to retention times
#: 110-170 s. That is 546 spectra (91 MS1 + 455 MS2) copied unchanged, with
#: their original `index` attributes and ids; only the `spectrumList` count was
#: rewritten, and the `indexedmzML` wrapper, offset index and chromatograms were
#: dropped. SIRIUS 6.6.4 imports the result as 417 Features, exactly one of
#: which (ion mass 707.18, RT apex 119.7 s) is detected as `[2M - H]-`.
#: To regenerate, run `scripts/trim_mzml.py <source> 110 170 <out>`, zip the
#: result with the member at the archive root, and update the metadata row's
#: `file_size_bytes`. The metadata row is the source file's own row (all 59
#: columns), with only `file_size_bytes` changed to the trimmed size.
NEGATIVE_FIXTURE_ZIP = (
    REPO_ROOT / "tests" / "fixtures" / "negative_rosaceae_trimmed.zip"
)
NEGATIVE_FIXTURE_METADATA = (
    REPO_ROOT / "tests" / "fixtures" / "negative_rosaceae_trimmed_metadata.tsv"
)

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
            formula_candidates = session.scalars(
                select(FormulaCandidate)
                .join(Feature, FormulaCandidate.feature_id == Feature.feature_id)
                .where(Feature.run_id == run.run_id)
            ).all()
            annotated_formula_candidate_ids = set(
                session.scalars(select(Annotation.formula_candidate_id))
            )
            classes = session.scalars(select(CompoundClass)).all()
            molecules = session.scalars(select(Molecule)).all()
            links = session.scalars(select(MoleculeLink)).all()
    finally:
        engine.dispose()

    assert features
    for feature in features:
        assert feature.peak_quality, feature.external_feature_id
        assert feature.isotope_quality, feature.external_feature_id
        assert feature.ms2_quality, feature.external_feature_id
        assert feature.adduct_quality, feature.external_feature_id
    scored = [f for f in features if f.confidence_score_exact is not None]
    assert scored
    for feature in scored:
        assert feature.confidence_score_approximate is not None
        assert feature.expansive_search_state is not None
        assert feature.expanded_databases is not None
    detected = [adduct for feature in features for adduct in feature.detected_adducts]
    assert set(detected) <= set(ADDUCTS)
    assert any(molecule.name for molecule in molecules)
    assert any(molecule.inchi for molecule in molecules)
    assert all(
        molecule.inchi.startswith("InChI=1S/")
        for molecule in molecules
        if molecule.inchi
    )
    assert any(link.database == "PUBCHEM" and link.link_id for link in links)
    assert all(link.link_id != "null" for link in links)

    assert formula_candidates
    assert all(
        candidate.molecular_formula and candidate.adduct and candidate.rank >= 1
        for candidate in formula_candidates
    )
    assert annotated_formula_candidate_ids <= {
        candidate.formula_candidate_id for candidate in formula_candidates
    }
    for candidate in formula_candidates:
        assert None not in (
            candidate.sirius_score,
            candidate.sirius_score_normalized,
            candidate.tree_score,
            candidate.isotope_score,
            candidate.explained_peaks,
            candidate.precursor_mass_error_ppm,
        ), candidate.molecular_formula
        # A wrong theoretical ion mass is off by thousands of ppm.
        assert abs(candidate.precursor_mass_error_ppm) < 100, candidate.adduct
    # SIRIUS gives no value for a tree without a measured peak.
    assert any(c.explained_intensity for c in formula_candidates)
    assert any(c.signed_median_mass_error_ppm for c in formula_candidates)
    assert any(c.absolute_median_mass_error_ppm for c in formula_candidates)

    # CANOPUS predicts formula candidates whether or not a structure was kept.
    assert {c.formula_candidate_id for c in classes} - annotated_formula_candidate_ids
    others = [c for c in classes if c.slot == SLOT_CLASSYFIRE_OTHER]
    assert others
    assert all(c.probability >= 0.5 for c in others)
    summarised = {
        (c.formula_candidate_id, c.name)
        for c in classes
        if c.ontology == "ClassyFire" and c.slot != SLOT_CLASSYFIRE_OTHER
    }
    assert summarised
    assert summarised.isdisjoint((c.formula_candidate_id, c.name) for c in others)

    assert export_path.exists()
    exported_annotation_ids = set(pd.read_csv(export_path)["annotation_id"])
    assert run_annotation_ids
    assert exported_annotation_ids == run_annotation_ids
    return detected


def test_a_trimmed_positive_mzml_annotates_end_to_end(tmp_path: Path) -> None:
    mzml_dir = tmp_path / "mzml"
    with zipfile.ZipFile(POSITIVE_FIXTURE_ZIP) as archive:
        archive.extractall(mzml_dir)

    annotate_and_check(
        tmp_path,
        mzml_dir,
        POSITIVE_FIXTURE_METADATA,
        ionization_mode="positive",
        instrument_type="Orbitrap",
    )


def test_a_negative_mzml_with_a_dimer_annotates_end_to_end(tmp_path: Path) -> None:
    mzml_dir = tmp_path / "mzml"
    with zipfile.ZipFile(NEGATIVE_FIXTURE_ZIP) as archive:
        archive.extractall(mzml_dir)

    detected = annotate_and_check(
        tmp_path,
        mzml_dir,
        NEGATIVE_FIXTURE_METADATA,
        ionization_mode="negative",
        instrument_type="Orbitrap",
    )

    assert "[2M-H]-" in detected
