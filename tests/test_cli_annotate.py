"""Tests for the `annotate` CLI: batch processing, calibration, and export.

Exercises the CLI end-to-end via `click.testing.CliRunner`, with `Sirius`
monkeypatched to `FakeSirius` (no real SIRIUS process) -- the one seam
issue #9's Testing Decisions call for. mzML content is a tiny fixture byte
string (SIRIUS's mzML parsing itself is never exercised, only the
checksum/cache path through it), and the metadata CSV is a small fixture
shaped like a real batch's. `kde_models` rows point at real, small
`scipy.stats.gaussian_kde` pickles (no KDE mocking), per the project's
testing decisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd
import pytest
from annotate_helpers import (
    BASE_CSV,
    INCORRECT_KDE_POINTS,
    KDE_POINTS,
    OTHER_INCORRECT_KDE_POINTS,
    OTHER_KDE_POINTS,
    TWO_EXTRACT_CSV,
    aligned_feature,
    fake_sirius_for,
    fitted_density,
    forbid_sirius,
    insert_kde_model,
    invoke,
    open_db,
    patch_seams,
    seed_kde_artifact,
    seed_kde_model,
    structure_candidate,
    two_density,
    write_config,
    write_csv,
    write_mzml_dir,
)
from click.testing import CliRunner
from PySirius import DataQuality
from scipy.stats import gaussian_kde
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities.adduct import ADDUCTS
from feature_probabilities.cli_annotate import main
from feature_probabilities.kde import ModeDensities
from feature_probabilities.schema import (
    SLOT_NPC_PATHWAY,
    SOURCE_KIND_FIELD_MZML,
    SOURCE_KIND_GROUND_TRUTH_MSNLIB,
    Annotation,
    CalibrationDensities,
    CompoundClass,
    Extract,
    Feature,
    FormulaCandidate,
    Molecule,
    SiriusRun,
    Species,
)
from feature_probabilities.sirius import FeatureStructureCandidate
from feature_probabilities.sirius_fake import FakeSirius

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sqlalchemy import Engine


#: One file whose metadata row carries the given acquisition values.
ACQUISITION_CSV = """sample_id,filename,taxon_scientific_name,ionization_mode,instrument_model
EX-001,EX-001.mzML,Panthera leo,{ionization_mode},{instrument_model}
"""


def _fitted_2d(points: list[tuple[float, float]]) -> gaussian_kde:
    """An old-style density over (ion mass, score), which `annotate` refuses."""
    return gaussian_kde(np.array(points).T)


@pytest.mark.parametrize(
    ("ionization_mode", "instrument_model", "instrument_type", "profile"),
    [
        ("positive", "LC-MS QExactive Plus", "Orbitrap", "ORBITRAP"),
        ("negative", "LCMS – Synapt XS", "QTOF", "QTOF"),
    ],
    ids=["qexactive-plus", "synapt-xs-en-dash"],
)
def test_a_field_run_takes_its_acquisition_from_its_metadata_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ionization_mode: str,
    instrument_model: str,
    instrument_type: str,
    profile: str,
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(
        tmp_path,
        ACQUISITION_CSV.format(
            ionization_mode=ionization_mode, instrument_model=instrument_model
        ),
    )
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    assert [call.formula_id_params.profile.value for call in fake.run_calls] == [
        profile
    ]
    with open_db(db_path) as session:
        [run] = session.scalars(select(SiriusRun)).all()
        assert (run.ionization_mode, run.instrument_type) == (
            ionization_mode,
            instrument_type,
        )


def test_one_batch_scores_each_files_features_with_its_own_modes_kde(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML", "EX-002.mzML"])
    csv_path = write_csv(
        tmp_path,
        "sample_id,filename,taxon_scientific_name,ionization_mode,instrument_model\n"
        "EX-001,EX-001.mzML,Panthera leo,positive,LC-MS QExactive Plus\n"
        "EX-002,EX-002.mzML,Panthera tigris,negative,LC-MS QExactive Plus\n",
    )
    patch_seams(monkeypatch, fake=fake_sirius_for())

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    correct = {
        "positive": fitted_density(KDE_POINTS),
        "negative": fitted_density(OTHER_KDE_POINTS),
    }
    incorrect = {
        "positive": fitted_density(INCORRECT_KDE_POINTS),
        "negative": fitted_density(OTHER_INCORRECT_KDE_POINTS),
    }
    seed_kde_artifact(
        db_path,
        tmp_path / "kde.pkl",
        {
            mode: ModeDensities(correct=correct[mode], incorrect=incorrect[mode])
            for mode in correct
        },
    )

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    # `fake_sirius_for`'s one Feature: ion mass 151.0, CSI:FingerID score -100.
    point = -100.0
    expected_correct = {
        mode: float(density.logpdf(point)[0]) for mode, density in correct.items()
    }
    expected_incorrect = {
        mode: float(density.logpdf(point)[0]) for mode, density in incorrect.items()
    }
    assert expected_correct["positive"] != pytest.approx(expected_correct["negative"])
    assert expected_incorrect["positive"] != pytest.approx(
        expected_incorrect["negative"]
    )
    with open_db(db_path) as session:
        scored = session.execute(
            select(
                Extract.sample_id,
                SiriusRun.ionization_mode,
                CalibrationDensities.log_correct_density,
                CalibrationDensities.log_incorrect_density,
            )
            .select_from(Extract)
            .join(SiriusRun, SiriusRun.extract_id == Extract.extract_id)
            .join(Feature, Feature.run_id == SiriusRun.run_id)
            .join(Annotation, Annotation.feature_id == Feature.feature_id)
            .join(
                CalibrationDensities,
                CalibrationDensities.annotation_id == Annotation.annotation_id,
            )
            .order_by(Extract.sample_id)
        ).all()
    assert [(sample_id, mode) for sample_id, mode, *_ in scored] == [
        ("EX-001", "positive"),
        ("EX-002", "negative"),
    ]
    assert [log_correct for _, _, log_correct, _ in scored] == pytest.approx(
        [expected_correct["positive"], expected_correct["negative"]]
    )
    assert [log_incorrect for *_, log_incorrect in scored] == pytest.approx(
        [expected_incorrect["positive"], expected_incorrect["negative"]]
    )


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--ionization-mode", "positive"), ("--instrument-type", "Orbitrap")],
)
def test_per_batch_acquisition_flags_are_no_longer_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    config_path = write_config(tmp_path, tmp_path / "database.duckdb")

    result = invoke(config_path, mzml_dir, csv_path, flag, value)

    assert result.exit_code == 2
    assert flag in result.output
    assert fake.run_calls == []


@pytest.mark.parametrize(
    ("ionization_mode", "instrument_model", "named_value"),
    [
        ("", "LC-MS QExactive Plus", "'ionization_mode'"),
        ("Positive", "LC-MS QExactive Plus", "'Positive'"),
        ("pos", "LC-MS QExactive Plus", "'pos'"),
        ("positive", "", "'instrument_model'"),
        ("positive", "Orbitrap Astral", "'Orbitrap Astral'"),
    ],
    ids=[
        "blank-mode",
        "mode-not-exact",
        "mode-abbreviated",
        "blank-instrument-model",
        "unknown-instrument-model",
    ],
)
def test_an_invalid_acquisition_value_fails_naming_the_file_before_sirius(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ionization_mode: str,
    instrument_model: str,
    named_value: str,
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(
        tmp_path,
        ACQUISITION_CSV.format(
            ionization_mode=ionization_mode, instrument_model=instrument_model
        ),
    )
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert "EX-001.mzML" in result.output
    assert named_value in result.output
    assert fake.create_project_calls == []
    assert fake.run_calls == []


@pytest.mark.parametrize(
    ("csv_text", "column"),
    [
        (
            (
                "sample_id,filename,taxon_scientific_name,instrument_model\n"
                "EX-001,EX-001.mzML,Panthera leo,LC-MS QExactive Plus\n"
            ),
            "ionization_mode",
        ),
        (
            (
                "sample_id,filename,taxon_scientific_name,ionization_mode\n"
                "EX-001,EX-001.mzML,Panthera leo,positive\n"
            ),
            "instrument_model",
        ),
    ],
    ids=["no-ionization-mode-column", "no-instrument-model-column"],
)
def test_a_metadata_table_without_an_acquisition_column_fails_naming_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, csv_text: str, column: str
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path, csv_text)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 1, result.output
    assert "EX-001.mzML" in result.output
    assert f"'{column}'" in result.output
    assert fake.run_calls == []


def test_acquisition_columns_are_not_copied_into_the_extracts_extra_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(
        tmp_path,
        "sample_id,filename,taxon_scientific_name,collector,ionization_mode,instrument_model\n"
        "EX-001,EX-001.mzML,Panthera leo,field team A,negative,LCMS – Synapt XS\n",
    )
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    with open_db(db_path) as session:
        extract = session.scalars(select(Extract)).one()
        assert extract.extra_metadata == {"collector": "field team A"}


def _artifact_old_single_kde() -> dict[str, object]:
    fitted = fitted_density(KDE_POINTS)
    return {"positive": fitted, "negative": fitted}


def _artifact_2d_densities() -> dict[str, object]:
    fitted = _fitted_2d(KDE_POINTS)
    both = ModeDensities(correct=fitted, incorrect=fitted)
    return {"positive": both, "negative": both}


def _artifact_missing_incorrect_density() -> dict[str, object]:
    full = two_density(fitted_density(KDE_POINTS), fitted_density(KDE_POINTS))
    return {"positive": full["positive"], "negative": fitted_density(KDE_POINTS)}


def _artifact_missing_a_mode() -> dict[str, object]:
    return {
        "positive": two_density(fitted_density(KDE_POINTS), fitted_density(KDE_POINTS))[
            "positive"
        ]
    }


@pytest.mark.parametrize(
    "artifact",
    [
        _artifact_old_single_kde,
        _artifact_missing_incorrect_density,
        _artifact_missing_a_mode,
        _artifact_2d_densities,
        lambda: dict.fromkeys(
            ("Orbitrap", "QTOF", "__global__"), fitted_density(KDE_POINTS)
        ),
    ],
    ids=[
        "old-single-kde",
        "missing-incorrect-density",
        "missing-negative",
        "2d-ion-mass-and-score",
        "instrument-keyed",
    ],
)
def test_an_incompatible_artifact_fails_before_any_sirius_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, artifact: Callable[[], object]
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_artifact(db_path, tmp_path / "kde.pkl", artifact())

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code != 0
    assert "fit-kde" in result.output
    assert fake.create_project_calls == []
    assert fake.import_spectra_calls == []
    assert fake.run_calls == []


def test_a_2d_artifact_named_by_kde_model_is_refused_with_a_rerun_fit_kde_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    old_path = tmp_path / "old.pkl"
    seed_kde_artifact(db_path, old_path, _artifact_2d_densities())
    seed_kde_model(db_path, tmp_path / "new.pkl")

    result = invoke(config_path, mzml_dir, csv_path, "--kde-model", str(old_path))

    assert result.exit_code != 0
    assert "rerun fit-kde" in result.output
    assert fake.run_calls == []


def _seed_ground_truth_graph(engine: Engine, kde_model_id: int) -> None:
    """One ground truth Feature with every adduct column set, plus its dependent rows."""
    with Session(engine) as session:
        run = SiriusRun(
            source_kind=SOURCE_KIND_GROUND_TRUTH_MSNLIB,
            input_file_checksum="a" * 64,
            analysis_params_checksum="c" * 64,
            sirius_version="6.0.0",
            pysirius_client_version="1.0.0",
            ionization_mode="positive",
            instrument_type="Orbitrap",
            input_file_path="/groundtruth/chunk-0.mgf",
        )
        molecule = Molecule(
            inchikey="BBBBBBBBBBBBBB", smiles="CCN", molecular_formula="C2H7N"
        )
        session.add_all([run, molecule])
        session.flush()
        feature = Feature(
            run_id=run.run_id,
            external_feature_id="gt-1",
            ion_mass=46.065,
            charge=1,
            detected_adducts=["[M+H]+", "[M+NH4]+"],
            true_inchikey="BBBBBBBBBBBBBB",
            true_adduct="[M+NH4]+",
        )
        session.add(feature)
        session.flush()
        formula_candidate = FormulaCandidate(
            feature_id=feature.feature_id,
            formula_id="gt-formula-1",
            molecular_formula="C2H6O",
            adduct="[M+H-H2O]+",
            rank=1,
        )
        session.add(formula_candidate)
        session.flush()
        annotation = Annotation(
            feature_id=feature.feature_id,
            molecule_id=molecule.molecule_id,
            rank=1,
            csi_score=-50.0,
            tanimoto_similarity=0.8,
            xlogp=0.1,
            formula_candidate_id=formula_candidate.formula_candidate_id,
        )
        session.add_all(
            [
                annotation,
                CompoundClass(
                    formula_candidate_id=formula_candidate.formula_candidate_id,
                    slot=SLOT_NPC_PATHWAY,
                    name="Alkaloids",
                ),
            ]
        )
        session.flush()
        session.add(
            CalibrationDensities(
                annotation_id=annotation.annotation_id,
                kde_model_id=kde_model_id,
                log_correct_density=-3.5,
                log_incorrect_density=-7.25,
            )
        )
        session.commit()


def test_a_database_with_a_narrower_adduct_enum_is_widened_keeping_its_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    database_with_adducts: Callable[[Path, Sequence[str]], Engine],
) -> None:
    new_adduct = "[2M-H]-"
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for(adduct="[2M - H]-")
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    older = database_with_adducts(
        db_path, [adduct for adduct in ADDUCTS if adduct != new_adduct]
    )
    fitted = fitted_density(KDE_POINTS)
    kde_model_id = insert_kde_model(
        older, tmp_path / "kde.pkl", two_density(fitted, fitted)
    )
    _seed_ground_truth_graph(older, kde_model_id)

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    with open_db(db_path) as session:
        stored = session.scalars(
            select(Feature).where(Feature.true_inchikey.is_not(None))
        ).one()
        assert stored.detected_adducts == ["[M+H]+", "[M+NH4]+"]
        assert stored.true_adduct == "[M+NH4]+"
        [annotation] = session.scalars(
            select(Annotation).where(Annotation.feature_id == stored.feature_id)
        ).all()
        formula_candidate = session.get(
            FormulaCandidate, annotation.formula_candidate_id
        )
        assert formula_candidate is not None
        assert formula_candidate.adduct == "[M+H-H2O]+"
        [compound_class] = session.scalars(
            select(CompoundClass).where(
                CompoundClass.formula_candidate_id
                == formula_candidate.formula_candidate_id
            )
        ).all()
        assert compound_class.name == "Alkaloids"
        densities = session.get(
            CalibrationDensities, (annotation.annotation_id, kde_model_id)
        )
        assert densities is not None
        assert (densities.log_correct_density, densities.log_incorrect_density) == (
            -3.5,
            -7.25,
        )

        new_feature = session.scalars(
            select(Feature).where(Feature.true_inchikey.is_(None))
        ).one()
        assert new_feature.detected_adducts == [new_adduct]
        new_annotation = session.scalars(
            select(Annotation).where(Annotation.feature_id == new_feature.feature_id)
        ).one()
        new_formula_candidate = session.get(
            FormulaCandidate, new_annotation.formula_candidate_id
        )
        assert new_formula_candidate is not None
        assert new_formula_candidate.adduct == new_adduct


def test_a_database_holding_an_unknown_adduct_is_refused_before_any_sirius_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    database_with_adducts: Callable[[Path, Sequence[str]], Engine],
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    newer = database_with_adducts(db_path, [*ADDUCTS, "[M+Future]+"])
    fitted = fitted_density(KDE_POINTS)
    insert_kde_model(newer, tmp_path / "kde.pkl", two_density(fitted, fitted))

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code != 0
    assert "[M+Future]+" in result.output
    assert fake.create_project_calls == []
    assert fake.import_spectra_calls == []
    assert fake.run_calls == []


def test_full_run_populates_expected_rows_through_the_fake_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    kde_model_id = seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    assert len(fake.import_spectra_calls) == 1
    assert len(fake.run_calls) == 1

    with open_db(db_path) as session:
        species = session.scalars(select(Species)).one()
        assert species.taxon_scientific_name == "Panthera leo"

        extract = session.scalars(select(Extract)).one()
        assert extract.sample_id == "EX-001"
        assert extract.species_id == species.species_id

        runs = session.scalars(select(SiriusRun)).all()
        assert len(runs) == 1
        assert runs[0].source_kind == SOURCE_KIND_FIELD_MZML
        assert runs[0].extract_id == extract.extract_id
        assert runs[0].import_params_checksum is not None

        feature = session.scalars(select(Feature)).one()
        assert feature.true_adduct is None
        annotation = session.scalars(select(Annotation)).one()

        densities = session.get(
            CalibrationDensities, (annotation.annotation_id, kde_model_id)
        )
        assert densities is not None


def test_a_detected_dimer_adduct_in_sirius_spelling_is_stored_as_its_enum_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for(adduct="[2M - H]-")
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    with open_db(db_path) as session:
        feature = session.scalars(select(Feature)).one()
        assert feature.detected_adducts == ["[2M-H]-"]


def test_second_run_with_unchanged_inputs_makes_zero_wrapper_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    first = invoke(config_path, mzml_dir, csv_path)
    assert first.exit_code == 0, first.output
    assert len(fake.import_spectra_calls) == 1
    assert len(fake.run_calls) == 1

    second = invoke(config_path, mzml_dir, csv_path)

    assert second.exit_code == 0, second.output
    assert len(fake.import_spectra_calls) == 1
    assert len(fake.run_calls) == 1

    with open_db(db_path) as session:
        runs = session.scalars(select(SiriusRun)).all()
        assert len(runs) == 1
        assert runs[0].import_params_checksum is not None
        assert len(session.scalars(select(Feature)).all()) == 1
        assert len(session.scalars(select(Extract)).all()) == 1
        # Re-scoring an unchanged, cache-hit batch against the same
        # kde_model_id updates the existing row in place rather than
        # raising a primary-key conflict.
        assert len(session.scalars(select(CalibrationDensities)).all()) == 1


def test_only_good_and_decent_features_are_analysed_and_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    features = [
        aligned_feature(quality.value, quality)
        for quality in (
            DataQuality.GOOD,
            DataQuality.DECENT,
            DataQuality.BAD,
            DataQuality.LOWEST,
        )
    ]
    fake = FakeSirius(
        default_features=features,
        default_results=[
            FeatureStructureCandidate(
                feature=feature, candidate=structure_candidate(key)
            )
            for feature, key in zip(
                features,
                [
                    "AAAAAAAAAAAAAA",
                    "BBBBBBBBBBBBBB",
                    "CCCCCCCCCCCCCC",
                    "DDDDDDDDDDDDDD",
                ],
                strict=True,
            )
        ],
    )
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    assert len(fake.run_calls) == 1
    assert sorted(fake.run_calls[0].aligned_feature_ids) == ["DECENT", "GOOD"]

    with open_db(db_path) as session:
        persisted = session.scalars(select(Feature)).all()
        assert sorted(feature.quality for feature in persisted) == ["DECENT", "GOOD"]
        assert len(session.scalars(select(Annotation)).all()) == 2


def test_mzml_file_with_no_matching_metadata_row_fails_fast_with_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-999.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code != 0
    assert "EX-999.mzML" in result.output
    assert fake.import_spectra_calls == []
    assert fake.run_calls == []


def test_sirius_version_mismatch_fails_fast_with_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = FakeSirius(version="9.9.9")
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code != 0
    assert "9.9.9" in result.output
    assert fake.import_spectra_calls == []
    assert fake.run_calls == []


def test_missing_config_file_fails_fast_with_nonzero_exit(tmp_path: Path) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)

    result = invoke(tmp_path / "does-not-exist.toml", mzml_dir, csv_path)

    assert result.exit_code != 0
    assert "does-not-exist.toml" in result.output


def test_missing_mzml_dir_fails_fast_with_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, tmp_path / "does-not-exist-dir", csv_path)

    assert result.exit_code != 0
    assert "does-not-exist-dir" in result.output


def test_missing_metadata_csv_fails_fast_with_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, tmp_path / "does-not-exist.csv")

    assert result.exit_code != 0
    assert "does-not-exist.csv" in result.output


def test_missing_kde_model_fails_fast_with_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    # No kde_models row seeded at all.

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code != 0
    assert "kde_models" in result.output
    assert fake.import_spectra_calls == []


def test_kde_model_flag_with_no_matching_row_fails_fast_with_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    bogus_path = str(tmp_path / "does-not-exist.pkl")

    result = invoke(config_path, mzml_dir, csv_path, "--kde-model", bogus_path)

    assert result.exit_code != 0
    assert bogus_path in result.output
    assert fake.import_spectra_calls == []


def test_db_flag_overrides_the_config_files_db_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    config_only_db_path = tmp_path / "db" / "unused.duckdb"
    config_path = write_config(tmp_path, config_only_db_path)
    override_db_path = tmp_path / "db" / "overridden.duckdb"
    seed_kde_model(override_db_path, tmp_path / "kde.pkl")

    result = CliRunner().invoke(
        main,
        [
            "--config",
            str(config_path),
            "--db",
            str(override_db_path),
            "--mzml-dir",
            str(mzml_dir),
            "--metadata-csv",
            str(csv_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert override_db_path.exists()
    assert not config_only_db_path.exists()


def test_multiple_mzml_files_each_get_their_own_run_and_extract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML", "EX-002.mzML"])
    csv_path = write_csv(tmp_path, TWO_EXTRACT_CSV)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    assert len(fake.import_spectra_calls) == 2

    with open_db(db_path) as session:
        extracts = session.scalars(select(Extract)).all()
        assert {extract.sample_id for extract in extracts} == {"EX-001", "EX-002"}

        runs = session.scalars(select(SiriusRun)).all()
        assert len(runs) == 2
        assert {run.extract_id for run in runs} == {
            extract.extract_id for extract in extracts
        }


def test_omitting_kde_model_defaults_to_most_recently_fitted_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde-v1.pkl", points=OTHER_KDE_POINTS)
    kde_model_2_id = seed_kde_model(db_path, tmp_path / "kde-v2.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    with open_db(db_path) as session:
        annotation = session.scalars(select(Annotation)).one()
        scores = session.scalars(select(CalibrationDensities)).all()
        assert [row.kde_model_id for row in scores] == [kde_model_2_id]
        assert scores[0].annotation_id == annotation.annotation_id


def test_explicit_kde_model_flag_applies_that_pickle_instead_of_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    kde_model_1_path = tmp_path / "kde-v1.pkl"
    kde_model_1_id = seed_kde_model(db_path, kde_model_1_path, points=OTHER_KDE_POINTS)
    seed_kde_model(db_path, tmp_path / "kde-v2.pkl")

    result = invoke(
        config_path, mzml_dir, csv_path, "--kde-model", str(kde_model_1_path)
    )

    assert result.exit_code == 0, result.output
    with open_db(db_path) as session:
        scores = session.scalars(select(CalibrationDensities)).all()
        assert [row.kde_model_id for row in scores] == [kde_model_1_id]


def test_repointing_kde_model_on_cached_batch_adds_scores_without_new_sirius_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    kde_model_1_id = seed_kde_model(db_path, tmp_path / "kde-v1.pkl")

    first = invoke(config_path, mzml_dir, csv_path)
    assert first.exit_code == 0, first.output
    assert len(fake.run_calls) == 1

    kde_model_2_path = tmp_path / "kde-v2.pkl"
    kde_model_2_id = seed_kde_model(db_path, kde_model_2_path, points=OTHER_KDE_POINTS)

    second = invoke(
        config_path, mzml_dir, csv_path, "--kde-model", str(kde_model_2_path)
    )

    assert second.exit_code == 0, second.output
    # Purely a cache hit -- re-pointing --kde-model never touches SIRIUS.
    assert len(fake.import_spectra_calls) == 1
    assert len(fake.run_calls) == 1

    with open_db(db_path) as session:
        annotation = session.scalars(select(Annotation)).one()
        scores = {
            row.kde_model_id: row
            for row in session.scalars(select(CalibrationDensities)).all()
        }
        assert set(scores) == {kde_model_1_id, kde_model_2_id}
        assert all(
            row.annotation_id == annotation.annotation_id for row in scores.values()
        )


def test_force_flag_calls_wrapper_for_every_file_even_when_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    first = invoke(config_path, mzml_dir, csv_path)
    assert first.exit_code == 0, first.output
    assert len(fake.run_calls) == 1

    second = invoke(config_path, mzml_dir, csv_path, "--force")

    assert second.exit_code == 0, second.output
    assert len(fake.run_calls) == 2
    assert fake.run_calls[-1].recompute is True

    with open_db(db_path) as session:
        runs = session.scalars(select(SiriusRun)).all()
        assert len(runs) == 2


def test_one_file_failure_is_reported_others_succeed_and_exit_is_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML", "EX-002.mzML"])
    csv_path = write_csv(tmp_path, TWO_EXTRACT_CSV)
    fake = fake_sirius_for()
    fake.fail_on_run = {"EX-002.mzML": RuntimeError("sirius blew up")}
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 1
    assert "EX-002.mzML" in result.output
    assert "sirius blew up" in result.output

    with open_db(db_path) as session:
        runs = session.scalars(select(SiriusRun)).all()
        assert len(runs) == 1
        extract = session.scalars(
            select(Extract).where(Extract.sample_id == "EX-001")
        ).one()
        assert runs[0].extract_id == extract.extract_id
        assert len(session.scalars(select(CalibrationDensities)).all()) == 1


def test_every_file_runs_on_a_fresh_sirius_instance_even_after_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIRIUS retains heap per analysed feature that only a process exit frees.

    The first file fails, so a shutdown missing from the failure path would
    leave the second file on the first file's instance.
    """
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML", "EX-002.mzML"])
    csv_path = write_csv(tmp_path, TWO_EXTRACT_CSV)
    fake = fake_sirius_for()
    fake.fail_on_run = {"EX-001.mzML": RuntimeError("sirius blew up")}
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert "EX-001.mzML" in result.output
    assert [path.name for path, _ in fake.create_project_calls] == [
        "EX-001",
        "EX-002",
    ]
    assert fake.instances_started == 2
    assert not fake.running


def test_export_writes_one_csv_row_per_annotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for(adduct="[M + Na]+")
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    export_path = tmp_path / "feature_probabilities.csv"

    result = invoke(config_path, mzml_dir, csv_path, "--export", str(export_path))

    assert result.exit_code == 0, result.output
    assert export_path.exists()

    df = pd.read_csv(export_path)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["sample_id"] == "EX-001"
    assert row["external_feature_id"] == "fake-feature-1"
    assert row["inchikey"] == "AAAAAAAAAAAAAA"
    assert row["csi_score"] == pytest.approx(-100.0)
    assert np.isfinite(row["log_correct_density"])
    assert np.isfinite(row["log_incorrect_density"])
    assert row["adduct"] == "[M+Na]+"
    assert list(df.columns) == [
        "annotation_id",
        "feature_id",
        "external_feature_id",
        "sample_id",
        "ion_mass",
        "molecule_id",
        "inchikey",
        "smiles",
        "csi_score",
        "rank",
        "adduct",
        "log_correct_density",
        "log_incorrect_density",
    ]


def test_export_writes_parquet_when_given_a_parquet_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    export_path = tmp_path / "feature_probabilities.parquet"

    result = invoke(config_path, mzml_dir, csv_path, "--export", str(export_path))

    assert result.exit_code == 0, result.output
    df = pd.read_parquet(export_path)
    assert len(df) == 1
    assert df.iloc[0]["sample_id"] == "EX-001"
    assert list(df.columns[-2:]) == ["log_correct_density", "log_incorrect_density"]
    assert np.isfinite(df.iloc[0]["log_correct_density"])


def test_export_rejects_an_unsupported_file_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    export_path = tmp_path / "feature_probabilities.json"

    result = invoke(config_path, mzml_dir, csv_path, "--export", str(export_path))

    assert result.exit_code != 0
    assert ".json" in result.output
    assert not export_path.exists()
    assert fake.import_spectra_calls == []


def test_export_only_includes_successfully_processed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML", "EX-002.mzML"])
    csv_path = write_csv(tmp_path, TWO_EXTRACT_CSV)
    fake = fake_sirius_for()
    fake.fail_on_run = {"EX-002.mzML": RuntimeError("sirius blew up")}
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    export_path = tmp_path / "feature_probabilities.csv"

    result = invoke(config_path, mzml_dir, csv_path, "--export", str(export_path))

    assert result.exit_code != 0
    df = pd.read_csv(export_path)
    assert list(df["sample_id"]) == ["EX-001"]


SMOKE_TEST_TOML = """
[smoke_test]
db_path = "{smoke_db_path}"
kde_output_path = "unused-smoke-model.pkl"
spectra_per_ionization_mode = 2
mzml_dir = "{mzml_dir}"
metadata_csv = "{metadata_csv}"
export_path = "{export_path}"
"""


def _write_smoke_setup(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """A config whose `[smoke_test]` points at its own mzML dir, CSV, DB, and export.

    The smoke metadata table names a negative-mode Synapt XS acquisition, so
    a run recorded as (negative, QTOF) can only have taken both from it.
    Returns `(config_path, db_path, smoke_db_path, smoke_export_path)`.
    """
    smoke_dir = tmp_path / "smoke"
    smoke_dir.mkdir()
    mzml_dir = write_mzml_dir(smoke_dir, ["EX-001.mzML"])
    csv_path = write_csv(
        smoke_dir,
        ACQUISITION_CSV.format(
            ionization_mode="negative", instrument_model="LCMS – Synapt XS"
        ),
    )
    db_path = tmp_path / "database.duckdb"
    smoke_db_path = smoke_dir / "database.duckdb"
    smoke_export_path = smoke_dir / "feature_probabilities.csv"
    config_path = write_config(tmp_path, db_path)
    with config_path.open("a") as handle:
        handle.write(
            SMOKE_TEST_TOML.format(
                smoke_db_path=smoke_db_path,
                mzml_dir=mzml_dir,
                metadata_csv=csv_path,
                export_path=smoke_export_path,
            )
        )
    return config_path, db_path, smoke_db_path, smoke_export_path


def test_smoke_test_runs_the_configured_input_into_the_smoke_db_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    config_path, db_path, smoke_db_path, smoke_export_path = _write_smoke_setup(
        tmp_path
    )
    seed_kde_model(smoke_db_path, tmp_path / "smoke-kde.pkl")

    result = CliRunner().invoke(main, ["--config", str(config_path), "--smoke-test"])

    assert result.exit_code == 0, result.output
    assert not db_path.exists()
    assert list(pd.read_csv(smoke_export_path)["sample_id"]) == ["EX-001"]
    with open_db(smoke_db_path) as session:
        [run] = session.scalars(select(SiriusRun)).all()
        assert (run.ionization_mode, run.instrument_type) == ("negative", "QTOF")


def test_smoke_test_explicit_flags_override_its_configured_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    config_path, _, smoke_db_path, smoke_export_path = _write_smoke_setup(tmp_path)
    seed_kde_model(smoke_db_path, tmp_path / "smoke-kde.pkl")
    other_mzml_dir = write_mzml_dir(tmp_path, ["EX-002.mzML"])
    other_csv_path = write_csv(tmp_path, TWO_EXTRACT_CSV)
    other_export_path = tmp_path / "other.csv"

    result = invoke(
        config_path,
        other_mzml_dir,
        other_csv_path,
        "--smoke-test",
        "--export",
        str(other_export_path),
    )

    assert result.exit_code == 0, result.output
    assert not smoke_export_path.exists()
    assert list(pd.read_csv(other_export_path)["sample_id"]) == ["EX-002"]
    with open_db(smoke_db_path) as session:
        [run] = session.scalars(select(SiriusRun)).all()
        assert (run.ionization_mode, run.instrument_type) == ("positive", "Orbitrap")


def test_smoke_test_rejects_the_db_flag(tmp_path: Path) -> None:
    config_path, *_ = _write_smoke_setup(tmp_path)

    result = CliRunner().invoke(
        main,
        ["--config", str(config_path), "--smoke-test", "--db", "other.duckdb"],
    )

    assert result.exit_code == 2
    assert "--db" in result.output


def test_smoke_test_without_a_kde_model_points_at_the_smoke_fit_kde(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_seams(monkeypatch, fake=fake_sirius_for())
    config_path, *_ = _write_smoke_setup(tmp_path)

    result = CliRunner().invoke(main, ["--config", str(config_path), "--smoke-test"])

    assert result.exit_code != 0
    assert "fit-kde --smoke-test" in result.output


def test_smoke_test_with_an_incomplete_kde_artifact_points_at_the_smoke_fit_kde(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_seams(monkeypatch, fake=fake_sirius_for())
    config_path, _, smoke_db_path, _ = _write_smoke_setup(tmp_path)
    seed_kde_artifact(
        smoke_db_path,
        tmp_path / "smoke-kde.pkl",
        {"positive": fitted_density(KDE_POINTS)},
    )

    result = CliRunner().invoke(main, ["--config", str(config_path), "--smoke-test"])

    assert result.exit_code != 0
    assert "fit-kde --smoke-test" in result.output


def test_without_smoke_test_a_missing_input_flag_is_reported_before_the_config(
    tmp_path: Path,
) -> None:
    result = CliRunner().invoke(
        main, ["--config", str(tmp_path / "does-not-exist.toml")]
    )

    assert result.exit_code == 2
    assert "--mzml-dir" in result.output


def test_a_far_tail_annotation_stores_finite_log_densities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both densities underflow to 0.0 as plain pdfs here; their logs stay finite."""
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    far_correct = fitted_density(
        [(10.0, 500.0), (11.0, 501.0), (9.5, 499.0), (12.0, 502.0)]
    )
    far_incorrect = fitted_density(
        [(20.0, 900.0), (21.0, 901.0), (19.5, 899.0), (22.0, 902.0)]
    )
    assert far_correct.pdf(-100.0)[0] == 0.0
    assert far_incorrect.pdf(-100.0)[0] == 0.0
    densities = {
        mode: ModeDensities(correct=far_correct, incorrect=far_incorrect)
        for mode in ("positive", "negative")
    }
    seed_kde_artifact(db_path, tmp_path / "kde.pkl", densities)

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    with open_db(db_path) as session:
        stored = session.scalars(select(CalibrationDensities)).one()
    assert np.isfinite(stored.log_correct_density)
    assert np.isfinite(stored.log_incorrect_density)
    assert stored.log_correct_density == pytest.approx(
        float(far_correct.logpdf(-100.0)[0])
    )


def test_the_run_summary_counts_calibration_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    assert "1 calibration result(s)" in result.output


def _run_field_query(db_path: Path) -> pd.DataFrame:
    """`queries/feature_molecule_scores.sql` run read-only against `db_path`."""
    sql = (
        Path(__file__).parents[1] / "queries" / "feature_molecule_scores.sql"
    ).read_text()
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        return connection.execute(sql).df()
    finally:
        connection.close()


def test_the_field_run_query_returns_both_log_densities_of_the_latest_kde_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde-v1.pkl", points=OTHER_KDE_POINTS)
    first = invoke(config_path, mzml_dir, csv_path)
    assert first.exit_code == 0, first.output

    # Fitted but never applied: the latest model has scored nothing yet.
    seed_kde_model(db_path, tmp_path / "kde-v2.pkl")
    unscored = _run_field_query(db_path)
    assert len(unscored) == 1
    assert unscored["log_correct_density"].isna().all()
    assert unscored["log_incorrect_density"].isna().all()

    second = invoke(config_path, mzml_dir, csv_path)
    assert second.exit_code == 0, second.output

    scored = _run_field_query(db_path)
    assert len(scored) == 1
    point = -100.0
    assert scored.iloc[0]["log_correct_density"] == pytest.approx(
        float(fitted_density(KDE_POINTS).logpdf(point)[0])
    )
    assert scored.iloc[0]["log_incorrect_density"] == pytest.approx(
        float(fitted_density(INCORRECT_KDE_POINTS).logpdf(point)[0])
    )


def test_the_field_run_query_exports_only_the_latest_sirius_run_of_an_mzml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde-v1.pkl", points=OTHER_KDE_POINTS)
    first = invoke(config_path, mzml_dir, csv_path)
    assert first.exit_code == 0, first.output
    seed_kde_model(db_path, tmp_path / "kde-v2.pkl")

    second = invoke(config_path, mzml_dir, csv_path, "--force")

    assert second.exit_code == 0, second.output
    with open_db(db_path) as session:
        _older_run_id, newer_run_id = session.scalars(
            select(SiriusRun.run_id).order_by(SiriusRun.created_at, SiriusRun.run_id)
        ).all()
    [row] = _run_field_query(db_path).to_dict("records")
    assert row["run_id"] == newer_run_id
    point = -100.0
    assert row["log_correct_density"] == pytest.approx(
        float(fitted_density(KDE_POINTS).logpdf(point)[0])
    )
    assert row["log_incorrect_density"] == pytest.approx(
        float(fitted_density(INCORRECT_KDE_POINTS).logpdf(point)[0])
    )


def test_the_field_run_query_names_the_run_its_acquisition_and_extraction_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(
        tmp_path,
        "sample_id,filename,taxon_scientific_name,extraction_method,ionization_mode,instrument_model\n"
        "EX-001,EX-001.mzML,Panthera leo,ethyl acetate,positive,LC-MS QExactive Plus\n",
    )
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    result = invoke(config_path, mzml_dir, csv_path)
    assert result.exit_code == 0, result.output
    with open_db(db_path) as session:
        run_id = session.scalars(select(SiriusRun.run_id)).one()

    scores = _run_field_query(db_path)

    assert list(scores.columns) == [
        "species",
        "extract_id",
        "run_id",
        "ionization_mode",
        "instrument_type",
        "extraction_method",
        "feature_id",
        "inchikey_2d",
        "log_correct_density",
        "log_incorrect_density",
    ]
    [row] = scores.to_dict("records")
    assert (
        row["run_id"],
        row["ionization_mode"],
        row["instrument_type"],
        row["extraction_method"],
    ) == (run_id, "positive", "Orbitrap", "ethyl acetate")


def test_the_field_run_query_leaves_a_missing_extraction_method_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(
        tmp_path,
        "sample_id,filename,taxon_scientific_name,collector,ionization_mode,instrument_model\n"
        "EX-001,EX-001.mzML,Panthera leo,field team A,positive,LC-MS QExactive Plus\n",
    )
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    result = invoke(config_path, mzml_dir, csv_path)
    assert result.exit_code == 0, result.output

    scores = _run_field_query(db_path)

    [extraction_method] = scores["extraction_method"]
    assert pd.isna(extraction_method)


#: The header line of `--plan`'s output.
_PLAN_HEADER = "filename\tstatus"


def _listed_setup(tmp_path: Path, names: list[str]) -> tuple[Path, Path, Path, Path]:
    """Config, DB path, mzML directory and a `TWO_EXTRACT_CSV` table, with a KDE model."""
    db_path = tmp_path / "db.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    return (
        config_path,
        db_path,
        write_mzml_dir(tmp_path, names),
        write_csv(tmp_path, TWO_EXTRACT_CSV),
    )


def test_files_from_metadata_ignores_an_mzml_the_table_does_not_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, db_path, mzml_dir, csv_path = _listed_setup(
        tmp_path, ["EX-001.mzML", "EX-002.mzML", "unrelated.mzML"]
    )
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    result = invoke(config_path, mzml_dir, csv_path, "--files-from-metadata")

    assert result.exit_code == 0, result.output
    assert [
        Path(spectra_file).name for spectra_file, _ in fake.import_spectra_calls
    ] == [
        "EX-001.mzML",
        "EX-002.mzML",
    ]
    with open_db(db_path) as session:
        assert len(session.scalars(select(SiriusRun)).all()) == 2


def test_without_files_from_metadata_an_unnamed_mzml_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _db_path, mzml_dir, csv_path = _listed_setup(
        tmp_path, ["EX-001.mzML", "unrelated.mzML"]
    )
    patch_seams(monkeypatch, fake=fake_sirius_for())

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code != 0
    assert "No metadata row found" in result.output
    assert "unrelated.mzML" in result.output


def test_a_named_file_absent_from_the_directory_is_reported_and_the_rest_annotated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, db_path, mzml_dir, csv_path = _listed_setup(tmp_path, ["EX-001.mzML"])
    patch_seams(monkeypatch, fake=fake_sirius_for())

    result = invoke(config_path, mzml_dir, csv_path, "--files-from-metadata")

    assert result.exit_code == 3
    assert "processed 1 mzML file(s)" in result.output
    assert "1 file(s) named in the metadata table MISSING" in result.output
    assert "  - EX-002.mzML" in result.output
    assert "FAILED" not in result.output
    with open_db(db_path) as session:
        assert len(session.scalars(select(SiriusRun)).all()) == 1


def test_a_failed_file_of_a_listed_batch_has_its_own_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _db_path, mzml_dir, csv_path = _listed_setup(
        tmp_path, ["EX-001.mzML", "EX-002.mzML"]
    )
    fake = fake_sirius_for()
    fake.fail_on_run = {"EX-002.mzML": RuntimeError("sirius blew up")}
    patch_seams(monkeypatch, fake=fake)

    result = invoke(config_path, mzml_dir, csv_path, "--files-from-metadata")

    assert result.exit_code == 3
    assert "sirius blew up" in result.output


def test_a_listed_batch_that_cannot_start_keeps_exit_status_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _db_path, mzml_dir, _csv_path = _listed_setup(tmp_path, [])
    patch_seams(monkeypatch, fake=fake_sirius_for())

    result = invoke(
        config_path, mzml_dir, tmp_path / "absent.csv", "--files-from-metadata"
    )

    assert result.exit_code == 1


def test_plan_without_a_database_lists_every_file_and_does_not_create_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML", "unrelated.mzML"])
    csv_path = write_csv(tmp_path, TWO_EXTRACT_CSV)
    forbid_sirius(monkeypatch)

    result = invoke(config_path, mzml_dir, csv_path, "--files-from-metadata", "--plan")

    assert result.exit_code == 0, result.output
    assert result.stdout == (
        f"{_PLAN_HEADER}\nEX-001.mzML\tneeds_sirius\nEX-002.mzML\tmissing\n"
    )
    assert not db_path.parent.exists()


def test_plan_omits_annotated_files_from_any_directory_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, db_path, mzml_dir, csv_path = _listed_setup(tmp_path, ["EX-001.mzML"])
    patch_seams(monkeypatch, fake=fake_sirius_for())
    assert (
        invoke(config_path, mzml_dir, csv_path, "--files-from-metadata").exit_code == 3
    )
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    (other_dir / "EX-001.mzML").write_bytes((mzml_dir / "EX-001.mzML").read_bytes())
    (other_dir / "EX-002.mzML").write_bytes(b"never annotated")
    database_before = db_path.read_bytes()
    forbid_sirius(monkeypatch)

    result = invoke(config_path, other_dir, csv_path, "--files-from-metadata", "--plan")

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{_PLAN_HEADER}\nEX-002.mzML\tneeds_sirius\n"
    assert db_path.read_bytes() == database_before


@pytest.mark.parametrize(
    "change", ["file contents", "instrument type", "top_k", "sirius version"]
)
def test_plan_lists_an_annotated_file_whose_caching_key_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    db_path = tmp_path / "db.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_kde_model(db_path, tmp_path / "kde.pkl")
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    patch_seams(monkeypatch, fake=fake_sirius_for())
    assert invoke(config_path, mzml_dir, csv_path).exit_code == 0

    if change == "file contents":
        (mzml_dir / "EX-001.mzML").write_bytes(b"reacquired")
    elif change == "instrument type":
        write_csv(tmp_path, BASE_CSV.replace("LC-MS QExactive Plus", "LCMS Synapt XS"))
    elif change == "top_k":
        config_path.write_text(config_path.read_text().replace("200", "100"))
    else:
        config_path.write_text(config_path.read_text().replace("6.0.0", "6.0.1"))
    forbid_sirius(monkeypatch)

    result = invoke(config_path, mzml_dir, csv_path, "--plan")

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{_PLAN_HEADER}\nEX-001.mzML\tneeds_sirius\n"


@pytest.mark.parametrize(
    "extra_args",
    [["--force"], ["--export", "out.csv"], ["--kde-model", "kde.pkl"]],
    ids=["force", "export", "kde-model"],
)
def test_plan_refuses_options_that_only_apply_to_annotating(
    tmp_path: Path, extra_args: list[str]
) -> None:
    result = invoke(
        tmp_path / "config.toml",
        tmp_path / "mzml",
        tmp_path / "metadata.csv",
        "--plan",
        *extra_args,
    )

    assert result.exit_code == 2
    assert f"--plan cannot be combined with {extra_args[0]}" in result.output


@pytest.mark.parametrize("extra_args", [[], ["--plan"]])
def test_a_database_with_an_old_layout_is_refused_before_any_sirius_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    old_layout_database: Callable[[Path], bytes],
    extra_args: list[str],
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    forbid_sirius(monkeypatch)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    before = old_layout_database(db_path)

    result = invoke(config_path, mzml_dir, csv_path, *extra_args)

    assert result.exit_code == 1, result.output
    assert str(db_path) in result.output
    assert "Regenerate" in result.output
    assert db_path.read_bytes() == before
