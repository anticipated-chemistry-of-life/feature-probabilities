"""Tests for the `annotate` CLI: batch processing, calibration, and export.

Exercises the CLI end-to-end via `click.testing.CliRunner`, with `Sirius`
monkeypatched to `FakeSirius` (no real SIRIUS process) -- the one seam
issue #9's Testing Decisions call for. mzML content is a tiny fixture byte
string (SIRIUS's mzML parsing itself is never exercised, only the
checksum/cache path through it), and the metadata CSV is a small fixture
shaped like a real batch's. Calibration models are hand-built where the test
needs known values, and fitted by `fit-calibration` on synthetic ground truth
where it needs what a real fit does.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd
import pytest
from annotate_helpers import (
    BASE_CSV,
    TWO_EXTRACT_CSV,
    aligned_feature,
    fake_sirius_for,
    forbid_sirius,
    insert_calibration_model,
    invoke,
    open_db,
    patch_seams,
    seed_calibration_model,
    seed_kde_model,
    store_densities,
    structure_candidate,
    write_config,
    write_csv,
    write_mzml_dir,
)
from click.testing import CliRunner, Result
from db_helpers import add_formula_candidate
from ground_truth_helpers import SEEN_INCHIKEYS, seeded_db
from ground_truth_helpers import write_config as write_fit_config
from PySirius import DataQuality
from PySirius import FormulaCandidate as SiriusFormulaCandidate
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities import cli_fit_calibration
from feature_probabilities.adduct import ADDUCTS
from feature_probabilities.cli_annotate import main
from feature_probabilities.ground_truth_features import (
    ground_truth_features,
    read_ground_truth_logit_rows,
)
from feature_probabilities.logit import (
    LogitCandidate,
    LogitFeature,
    fit_logit,
    logit_inputs,
    weigh,
)
from feature_probabilities.schema import (
    SLOT_NPC_PATHWAY,
    SOURCE_KIND_FIELD_MZML,
    SOURCE_KIND_GROUND_TRUTH_MSNLIB,
    Annotation,
    CalibrationResult,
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
    seed_calibration_model(db_path)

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


def test_one_batch_scores_each_files_features_with_its_own_modes_logit(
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
    seed_calibration_model(db_path, unknown_score=1.0, negative_unknown_score=-2.0)
    export_path = tmp_path / "export.csv"

    result = invoke(config_path, mzml_dir, csv_path, "--export", str(export_path))

    assert result.exit_code == 0, result.output
    df = pd.read_csv(export_path).sort_values("sample_id")
    # One candidate per Feature: ln r = ln 1 - the Unknown molecule's score.
    assert list(df["log_evidence_ratio"]) == pytest.approx([-1.0, 2.0])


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
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    with open_db(db_path) as session:
        extract = session.scalars(select(Extract)).one()
        assert extract.extra_metadata == {"collector": "field team A"}


def _seed_ground_truth_graph(engine: Engine, calibration_model_id: int) -> None:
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
        formula_candidate = add_formula_candidate(
            session, feature.feature_id, adduct="[M+H-H2O]+", formula_id="gt-formula-1"
        )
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
            CalibrationResult(
                annotation_id=annotation.annotation_id,
                calibration_model_id=calibration_model_id,
                log_evidence_ratio=-3.5,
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
    model_id = insert_calibration_model(older)
    _seed_ground_truth_graph(older, model_id)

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
        stored_result = session.get(
            CalibrationResult, (annotation.annotation_id, model_id)
        )
        assert stored_result is not None
        assert stored_result.log_evidence_ratio == -3.5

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
    insert_calibration_model(newer)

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
    model_id = seed_calibration_model(db_path)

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

        stored = session.get(CalibrationResult, (annotation.annotation_id, model_id))
        assert stored is not None


def test_a_detected_dimer_adduct_in_sirius_spelling_is_stored_as_its_enum_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for(adduct="[2M - H]-")
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)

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
        # Calibrating a cache-hit batch again with the same model keeps one row.
        assert len(session.scalars(select(CalibrationResult)).all()) == 1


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
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)

    result = invoke(config_path, mzml_dir, tmp_path / "does-not-exist.csv")

    assert result.exit_code != 0
    assert "does-not-exist.csv" in result.output


def test_without_a_calibration_model_nothing_is_analysed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    config_path = write_config(tmp_path, tmp_path / "database.duckdb")

    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 1, result.output
    assert "Run fit-calibration first" in result.output
    assert fake.import_spectra_calls == []


def test_an_unknown_calibration_model_id_fails_before_anything_is_analysed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    unknown = seed_calibration_model(db_path) + 1

    result = invoke(
        config_path, mzml_dir, csv_path, "--calibration-model", str(unknown)
    )

    assert result.exit_code == 1, result.output
    assert f"No calibration model with id {unknown}" in result.output
    assert "fit-calibration" in result.output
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
    seed_calibration_model(override_db_path)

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
    seed_calibration_model(db_path)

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


def _results(db_path: Path) -> dict[int, float]:
    """The stored log evidence ratio per calibration model, of the one annotation."""
    with open_db(db_path) as session:
        return {
            row.calibration_model_id: row.log_evidence_ratio
            for row in session.scalars(select(CalibrationResult))
        }


def test_the_newest_calibration_model_is_applied_unless_another_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    older = seed_calibration_model(db_path, unknown_score=1.0)
    newer = seed_calibration_model(db_path, unknown_score=2.0)
    export_path = tmp_path / "export.csv"
    export = ("--export", str(export_path))

    result = invoke(config_path, mzml_dir, csv_path, *export)

    assert result.exit_code == 0, result.output
    assert list(pd.read_csv(export_path)["log_evidence_ratio"]) == [-2.0]
    assert _results(db_path) == {newer: -2.0}

    result = invoke(
        config_path, mzml_dir, csv_path, "--calibration-model", str(older), *export
    )

    assert result.exit_code == 0, result.output
    assert list(pd.read_csv(export_path)["log_evidence_ratio"]) == [-1.0]


def test_a_cached_run_is_calibrated_without_a_new_analysis_keeping_other_models_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    first = seed_calibration_model(db_path, unknown_score=1.0)
    assert invoke(config_path, mzml_dir, csv_path).exit_code == 0

    again = invoke(config_path, mzml_dir, csv_path)

    assert again.exit_code == 0, again.output
    assert _results(db_path) == {first: -1.0}

    second = seed_calibration_model(db_path, unknown_score=2.0)
    result = invoke(config_path, mzml_dir, csv_path)

    assert result.exit_code == 0, result.output
    assert len(fake.import_spectra_calls) == 1
    assert len(fake.run_calls) == 1
    assert _results(db_path) == {first: -1.0, second: -2.0}


def test_force_flag_calls_wrapper_for_every_file_even_when_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)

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
        assert len(session.scalars(select(CalibrationResult)).all()) == 1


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
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)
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
    assert row["log_evidence_ratio"] == 0.0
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
        "log_evidence_ratio",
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
    seed_calibration_model(db_path)
    export_path = tmp_path / "feature_probabilities.parquet"

    result = invoke(config_path, mzml_dir, csv_path, "--export", str(export_path))

    assert result.exit_code == 0, result.output
    df = pd.read_parquet(export_path)
    assert len(df) == 1
    assert df.iloc[0]["sample_id"] == "EX-001"
    assert df.columns[-1] == "log_evidence_ratio"
    assert df.iloc[0]["log_evidence_ratio"] == 0.0


def test_export_rejects_an_unsupported_file_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    fake = fake_sirius_for()
    patch_seams(monkeypatch, fake=fake)

    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)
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
    seed_calibration_model(db_path)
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
    seed_calibration_model(smoke_db_path)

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
    seed_calibration_model(smoke_db_path)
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


def test_smoke_test_without_a_calibration_model_points_at_the_smoke_fit_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_seams(monkeypatch, fake=fake_sirius_for())
    config_path, *_ = _write_smoke_setup(tmp_path)

    result = CliRunner().invoke(main, ["--config", str(config_path), "--smoke-test"])

    assert result.exit_code != 0
    assert "fit-calibration --smoke-test" in result.output


@pytest.mark.usefixtures("cached_training_structures")
def test_smoke_test_annotates_after_the_smoke_fit_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_seams(monkeypatch, fake=fake_sirius_for())
    _, ground_truth_db = seeded_db(tmp_path)
    smoke_setup = tmp_path / "setup"
    smoke_setup.mkdir()
    config_path, _, smoke_db_path, smoke_export_path = _write_smoke_setup(smoke_setup)
    ground_truth_db.rename(smoke_db_path)
    pins = write_fit_config(tmp_path, ground_truth_db).read_text()
    config_path.write_text(
        config_path.read_text() + pins[pins.index("[training_structures]") :]
    )

    fitted = CliRunner().invoke(
        cli_fit_calibration.main, ["--config", str(config_path), "--smoke-test"]
    )
    result = CliRunner().invoke(main, ["--config", str(config_path), "--smoke-test"])

    assert fitted.exit_code == 0, fitted.output
    assert result.exit_code == 0, result.output
    assert np.isfinite(pd.read_csv(smoke_export_path)["log_evidence_ratio"]).all()


def test_without_smoke_test_a_missing_input_flag_is_reported_before_the_config(
    tmp_path: Path,
) -> None:
    result = CliRunner().invoke(
        main, ["--config", str(tmp_path / "does-not-exist.toml")]
    )

    assert result.exit_code == 2
    assert "--mzml-dir" in result.output


def _field_fake(features: dict[str, tuple[float | None, list[tuple[float, float]]]]):
    """A `FakeSirius` over `features`: each id's Confidence score and candidates.

    A candidate is its (CSI:FingerID score, normalized SIRIUS score), best
    first, so the position gives its rank and its InChIKey.
    """
    fake = FakeSirius(default_features=[], default_results=[])
    for feature_id, (confidence_score, candidates) in features.items():
        feature = aligned_feature(feature_id, confidence_score=confidence_score)
        fake.default_features.append(feature)
        for position, (csi_score, formula_score) in enumerate(candidates, start=1):
            formula_id = f"formula-{position}"
            fake.default_results.append(
                FeatureStructureCandidate(
                    feature=feature,
                    candidate=structure_candidate(chr(64 + position) * 14).model_copy(
                        update={
                            "csi_score": csi_score,
                            "rank": position,
                            "formula_id": formula_id,
                        }
                    ),
                )
            )
            fake.default_formula_candidates[feature_id, formula_id] = (
                SiriusFormulaCandidate(
                    formula_id=formula_id,
                    molecular_formula="C2H6O",
                    adduct="[M+H]+",
                    rank=position,
                    sirius_score_normalized=formula_score,
                )
            )
    return fake


def _annotate_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_path: Path, fake: FakeSirius
) -> pd.DataFrame:
    """One positive-mode file's exported rows, by Feature and InChIKey."""
    patch_seams(monkeypatch, fake=fake)
    export_path = tmp_path / "export.csv"
    result = invoke(
        config_path,
        write_mzml_dir(tmp_path, ["EX-001.mzML"]),
        write_csv(tmp_path),
        "--export",
        str(export_path),
    )
    assert result.exit_code == 0, result.output
    return pd.read_csv(export_path).sort_values(["external_feature_id", "inchikey"])


def _fit_calibration(config_path: Path) -> None:
    result = CliRunner().invoke(
        cli_fit_calibration.main, ["--config", str(config_path)]
    )
    assert result.exit_code == 0, result.output


@pytest.mark.usefixtures("cached_training_structures")
def test_the_exported_values_give_the_posteriors_of_the_reduced_logit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, db_path = seeded_db(tmp_path)
    _fit_calibration(config_path)
    fields = {
        "a": (0.8, [(0.9, 0.7), (0.3, 0.2), (0.1, 0.1)]),
        "b": (0.2, [(0.5, 0.6), (0.4, 0.4)]),
    }

    df = _annotate_and_export(tmp_path, monkeypatch, config_path, _field_fake(fields))

    posteriors = []
    for _, of_feature in df.groupby("external_feature_id"):
        ratios = np.exp(of_feature["log_evidence_ratio"].to_numpy())
        posteriors.extend(ratios / (len(ratios) + ratios.sum()))

    # The evaluation's own weighting, fitted on the same unseen Features.
    with open_db(db_path) as session:
        ground_truth = ground_truth_features(
            read_ground_truth_logit_rows(session),
            {key for keys in SEEN_INCHIKEYS.values() for key in keys},
        )
    unseen = [f for f in ground_truth if f.ionization_mode == "positive" and not f.seen]
    model = fit_logit(
        logit_inputs("positive", unseen).reduced(),
        np.array([c.correct for f in unseen for c in f.candidates]),
        training=np.ones(len(unseen), dtype=np.bool_),
    )
    inputs = logit_inputs(
        "positive",
        [
            LogitFeature(
                confidence_score_exact=confidence_score,
                confidence_score_approximate=confidence_score,
                expansive_search=False,
                candidates=tuple(
                    LogitCandidate(151.0, csi_score, rank, formula_score)
                    for rank, (csi_score, formula_score) in enumerate(candidates, 1)
                ),
            )
            for confidence_score, candidates in fields.values()
        ],
    ).reduced()
    rows = SimpleNamespace(
        first=inputs.first,
        feature=inputs.feature,
        listed=np.zeros(len(inputs.first), dtype=np.bool_),
        correct=np.zeros(len(inputs.feature), dtype=np.bool_),
    )
    expected = weigh(rows, *model.score(inputs)).candidate_posteriors()
    assert posteriors == pytest.approx(expected.tolist())
    # The ground truth teaches that the higher CSI:FingerID score is the truth.
    assert posteriors[0] > posteriors[1] > posteriors[2]


@pytest.mark.usefixtures("cached_training_structures")
def test_a_higher_confidence_score_raises_the_rank_1_candidates_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, db_path = seeded_db(tmp_path)
    # Mostly, a Feature lists its truth exactly when SIRIUS is confident.
    with open_db(db_path) as session:
        for feature in session.scalars(select(Feature)):
            i = int(feature.external_feature_id.rsplit("-", 1)[1])
            listed = i >= 3 and i != 15
            confident = listed != (i in (2, 7, 11))
            score = 0.9 if confident else 0.1
            feature.confidence_score_exact = score
            feature.confidence_score_approximate = score
        session.commit()
    _fit_calibration(config_path)
    candidates = [(0.8, 0.7), (0.3, 0.2)]

    df = _annotate_and_export(
        tmp_path,
        monkeypatch,
        config_path,
        _field_fake({"high": (0.9, candidates), "low": (0.1, candidates)}),
    )

    rank_1 = df[df["rank"] == 1].set_index("external_feature_id")
    assert (
        rank_1.loc["high", "log_evidence_ratio"]
        > rank_1.loc["low", "log_evidence_ratio"]
    )


def test_a_minus_infinity_confidence_score_gives_finite_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)
    fake = _field_fake({"a": (-math.inf, [(-100.0, 0.7), (-120.0, 0.3)])})

    df = _annotate_and_export(tmp_path, monkeypatch, config_path, fake)

    # Two candidates and an Unknown molecule, all scored alike.
    assert list(df["log_evidence_ratio"]) == pytest.approx([math.log(2)] * 2)


@pytest.mark.parametrize(
    ("confidence_score", "formula_score", "named"),
    [
        (None, 0.5, "exact Confidence score"),
        (0.5, None, "normalized SIRIUS score"),
    ],
    ids=["no-confidence-score", "no-normalized-sirius-score"],
)
def test_a_feature_lacking_a_logit_input_fails_its_file_and_the_batch_goes_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    confidence_score: float | None,
    formula_score: float | None,
    named: str,
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML", "EX-002.mzML"])
    csv_path = write_csv(tmp_path, TWO_EXTRACT_CSV)
    fake = fake_sirius_for()
    lacking = _field_fake({"a": (confidence_score, [(-100.0, formula_score)])})
    bad_file = mzml_dir / "EX-001.mzML"
    fake.canned_features[bad_file] = lacking.default_features
    fake.canned_results[bad_file] = lacking.default_results
    fake.canned_formula_candidates[bad_file] = lacking.default_formula_candidates
    patch_seams(monkeypatch, fake=fake)
    db_path = tmp_path / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)
    export_path = tmp_path / "export.csv"

    result = invoke(config_path, mzml_dir, csv_path, "--export", str(export_path))

    assert result.exit_code == 1, result.output
    with open_db(db_path) as session:
        feature_id = session.scalars(
            select(Feature.feature_id).where(Feature.external_feature_id == "a")
        ).one()
    assert "1 file(s) FAILED" in result.output
    assert f"EX-001.mzML: Feature {feature_id} " in result.output
    assert named in result.output
    assert list(pd.read_csv(export_path)["sample_id"]) == ["EX-002"]


def test_a_feature_without_structure_candidates_needs_no_confidence_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)
    fake = _field_fake({"a": (0.8, [(-100.0, 0.7)]), "empty": (None, [])})

    df = _annotate_and_export(tmp_path, monkeypatch, config_path, fake)

    assert list(df["external_feature_id"]) == ["a"]


def test_the_run_summary_counts_calibration_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)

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
    seed_calibration_model(db_path)
    first = invoke(config_path, mzml_dir, csv_path)
    assert first.exit_code == 0, first.output
    older = seed_kde_model(db_path, tmp_path / "kde-v1.pkl")
    store_densities(db_path, older, -1.0, -2.0)

    # Fitted but never applied: the latest model has scored nothing yet.
    newer = seed_kde_model(db_path, tmp_path / "kde-v2.pkl")
    unscored = _run_field_query(db_path)
    assert len(unscored) == 1
    assert unscored["log_correct_density"].isna().all()
    assert unscored["log_incorrect_density"].isna().all()

    store_densities(db_path, newer, -3.5, -7.25)

    [row] = _run_field_query(db_path).to_dict("records")
    assert (row["log_correct_density"], row["log_incorrect_density"]) == (-3.5, -7.25)


def test_the_field_run_query_exports_only_the_latest_sirius_run_of_an_mzml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    patch_seams(monkeypatch, fake=fake_sirius_for())
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)
    first = invoke(config_path, mzml_dir, csv_path)
    assert first.exit_code == 0, first.output

    second = invoke(config_path, mzml_dir, csv_path, "--force")

    assert second.exit_code == 0, second.output
    with open_db(db_path) as session:
        _older_run_id, newer_run_id = session.scalars(
            select(SiriusRun.run_id).order_by(SiriusRun.created_at, SiriusRun.run_id)
        ).all()
    [row] = _run_field_query(db_path).to_dict("records")
    assert row["run_id"] == newer_run_id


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
    seed_calibration_model(db_path)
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
    seed_calibration_model(db_path)
    result = invoke(config_path, mzml_dir, csv_path)
    assert result.exit_code == 0, result.output

    scores = _run_field_query(db_path)

    [extraction_method] = scores["extraction_method"]
    assert pd.isna(extraction_method)


#: The header line of `--plan`'s output.
_PLAN_HEADER = "filename\tstatus"


def _listed_setup(tmp_path: Path, names: list[str]) -> tuple[Path, Path, Path, Path]:
    """Config, DB path, mzML directory and a `TWO_EXTRACT_CSV` table, with a model."""
    db_path = tmp_path / "db.duckdb"
    config_path = write_config(tmp_path, db_path)
    seed_calibration_model(db_path)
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
    seed_calibration_model(db_path)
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
    [["--force"], ["--export", "out.csv"], ["--calibration-model", "1"]],
    ids=["force", "export", "calibration-model"],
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
    old_layout_database: Callable[[Path], Callable[[Result], None]],
    extra_args: list[str],
) -> None:
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML"])
    csv_path = write_csv(tmp_path)
    forbid_sirius(monkeypatch)
    db_path = tmp_path / "db" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    assert_refused = old_layout_database(db_path)

    result = invoke(config_path, mzml_dir, csv_path, *extra_args)

    assert_refused(result)
