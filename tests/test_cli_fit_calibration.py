"""Tests for the `fit-calibration` CLI.

A real temp DuckDB seeded through the real SQLAlchemy models; the model is read
back as the `calibration_models` row the command stores.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pandas as pd
import pytest
import sqlalchemy as sa
from annotate_helpers import (
    field_fake,
    invoke,
    patch_seams,
    write_csv,
    write_mzml_dir,
)
from click.testing import CliRunner, Result
from db_helpers import CALIBRATION_TABLES, drop_calibration_tables
from ground_truth_helpers import (
    SEEN_INCHIKEYS,
    TRAINING_LISTS,
    seed_ground_truth,
    seeded_db,
    write_config,
)
from sqlalchemy.orm import Session

from feature_probabilities import cli_evaluate_calibration
from feature_probabilities.adduct import ADDUCTS
from feature_probabilities.cli_fit_calibration import main
from feature_probabilities.schema import (
    SOURCE_KIND_FIELD_MZML,
    Annotation,
    Base,
    CalibrationModel,
    Feature,
    Molecule,
    SiriusRun,
    create_database,
    open_database_read_only,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("cached_training_structures")


def _fit(config_path: Path, *options: str) -> Result:
    return CliRunner().invoke(main, ["--config", str(config_path), *options])


def _models(db_path: Path) -> list[CalibrationModel]:
    engine = open_database_read_only(db_path)
    with Session(engine) as session:
        models = list(
            session.scalars(
                sa.select(CalibrationModel).order_by(
                    CalibrationModel.calibration_model_id
                )
            )
        )
    engine.dispose()
    return models


def _edit(db_path: Path, edit: Callable[[Session], None]) -> None:
    engine = create_database(db_path)
    with Session(engine) as session:
        edit(session)
        session.commit()
    engine.dispose()


def _features(session: Session, mode: str, *, seen: bool) -> list[Feature]:
    """The `mode` Features whose true structure is, or isn't, a Training molecule."""
    listed = Feature.true_inchikey.in_(SEEN_INCHIKEYS[mode])
    return list(
        session.scalars(
            sa.select(Feature)
            .where(Feature.external_feature_id.startswith(f"feature-{mode}-"))
            .where(listed if seen else ~listed)
            .order_by(Feature.feature_id)
        )
    )


def _candidates(session: Session, feature: Feature) -> list[tuple[Annotation, str]]:
    return [
        (annotation, inchikey)
        for annotation, inchikey in session.execute(
            sa.select(Annotation, Molecule.inchikey)
            .join(Molecule, Annotation.molecule_id == Molecule.molecule_id)
            .where(Annotation.feature_id == feature.feature_id)
            .order_by(Annotation.rank)
        )
    ]


def _sirius_rows(db_path: Path) -> dict[str, list[tuple[object, ...]]]:
    engine = sa.create_engine(f"duckdb:///{db_path}")
    with engine.connect() as connection:
        rows = {
            table.name: connection.execute(
                sa.select(table).order_by(*table.primary_key.columns)
            ).all()
            for table in Base.metadata.sorted_tables
            if table not in CALIBRATION_TABLES
        }
    engine.dispose()
    return rows


def test_stores_one_model_and_summarises_the_features_of_each_ionization_mode(
    tmp_path: Path,
) -> None:
    config_path, db_path = seeded_db(tmp_path)

    result = _fit(config_path)

    assert result.exit_code == 0, result.output
    [model] = _models(db_path)
    assert f"Calibration model: {model.calibration_model_id}" in result.output
    for mode in ("positive", "negative"):
        assert (
            f"{mode}: fitted on 15 unseen Features (12 with a correct assignment, "
            "3 without); 5 seen Features left out"
        ) in result.output
        assert model.features_used[mode] == {
            "with_correct_assignment": 12,
            "without_correct_assignment": 3,
        }
    assert model.fitted_at is not None
    assert model.training_structure_checksums == {
        str(predictor): hashlib.sha256(content).hexdigest()
        for predictor, content in TRAINING_LISTS.items()
    }


def test_a_feature_repeating_a_true_structure_and_adduct_is_not_fitted_on(
    tmp_path: Path,
) -> None:
    config_path, db_path = seeded_db(tmp_path)

    def repeat(session: Session) -> None:
        unseen = _features(session, "positive", seen=False)
        unseen[-1].true_inchikey = unseen[-2].true_inchikey

    _edit(db_path, repeat)

    result = _fit(config_path)

    assert result.exit_code == 0, result.output
    # The repeat has no correct assignment left, so the other Feature is kept.
    assert "positive: fitted on 14 unseen Features (11 with" in result.output


def test_a_database_made_before_the_calibration_tables_gets_a_model_keeping_every_sirius_row(
    tmp_path: Path,
) -> None:
    config_path, db_path = seeded_db(tmp_path)
    drop_calibration_tables(db_path)
    stored = _sirius_rows(db_path)

    result = _fit(config_path)

    assert result.exit_code == 0, result.output
    assert len(_models(db_path)) == 1
    assert _sirius_rows(db_path) == stored


def test_evaluate_calibration_reads_a_database_without_the_calibration_tables(
    tmp_path: Path,
) -> None:
    config_path, db_path = seeded_db(tmp_path)
    drop_calibration_tables(db_path)
    before = db_path.read_bytes()

    result = CliRunner().invoke(
        cli_evaluate_calibration.main, ["--config", str(config_path)]
    )

    assert result.exit_code == 0, result.output
    assert db_path.read_bytes() == before


_BOTH_MODES_CSV = """sample_id,filename,taxon_scientific_name,ionization_mode,instrument_model
EX-001,EX-001.mzML,Panthera leo,positive,LC-MS QExactive Plus
EX-002,EX-002.mzML,Panthera leo,negative,LC-MS QExactive Plus
"""


def test_the_values_of_a_field_feature_depend_on_the_unseen_features_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, db_path = seeded_db(tmp_path)
    mzml_dir = write_mzml_dir(tmp_path, ["EX-001.mzML", "EX-002.mzML"])
    csv_path = write_csv(tmp_path, _BOTH_MODES_CSV)
    patch_seams(monkeypatch, fake=field_fake({"a": (0.8, [(0.9, 0.7), (0.3, 0.2)])}))
    export_path = tmp_path / "export.csv"

    def fit_and_calibrate() -> list[float]:
        """The field Features' values under a newly fitted model."""
        fitted = _fit(config_path)
        assert fitted.exit_code == 0, fitted.output
        result = invoke(config_path, mzml_dir, csv_path, "--export", str(export_path))
        assert result.exit_code == 0, result.output
        exported = pd.read_csv(export_path).sort_values(["sample_id", "inchikey"])
        return exported["log_evidence_ratio"].tolist()

    def change_seen(session: Session) -> None:
        for mode in ("positive", "negative"):
            for feature in _features(session, mode, seen=True):
                feature.confidence_score_exact = 0.99
                for annotation, _ in _candidates(session, feature):
                    annotation.csi_score = -5.0 * annotation.csi_score

    first = fit_and_calibrate()
    repeated = fit_and_calibrate()
    _edit(db_path, change_seen)
    after_change = fit_and_calibrate()

    assert len(first) == 4
    assert repeated == first
    assert after_change == first


def test_field_run_features_never_contribute_to_the_fit(tmp_path: Path) -> None:
    """Even field-run Features carrying a true InChIKey are ignored."""
    config_path, db_path = seeded_db(tmp_path)

    def add_field_run(session: Session) -> None:
        run = session.scalars(
            sa.select(SiriusRun).where(SiriusRun.ionization_mode == "positive")
        ).one()
        run.source_kind = SOURCE_KIND_FIELD_MZML

    assert _fit(config_path).exit_code == 0
    _edit(db_path, add_field_run)
    result = _fit(config_path)

    assert result.exit_code == 1, result.output
    assert "'positive' has no unseen Feature" in result.output


def test_a_database_with_an_old_layout_is_refused_and_left_unchanged(
    tmp_path: Path, old_layout_database: Callable[[Path], Callable[[Result], None]]
) -> None:
    db_path = tmp_path / "database.duckdb"
    assert_refused = old_layout_database(db_path)

    result = _fit(write_config(tmp_path, db_path))

    assert_refused(result)


def test_a_database_holding_an_unknown_adduct_is_refused_naming_it(
    tmp_path: Path,
    database_with_adducts: Callable[[Path, Sequence[str]], sa.Engine],
) -> None:
    db_path = tmp_path / "database.duckdb"
    database_with_adducts(db_path, [*ADDUCTS, "[M+Future]+"]).dispose()

    result = _fit(write_config(tmp_path, db_path))

    assert result.exit_code == 1, result.output
    assert "[M+Future]+" in result.output


def _unlist_every_unseen(session: Session) -> None:
    """No unseen negative Feature keeps a correct assignment; seen ones do."""
    for i, feature in enumerate(_features(session, "negative", seen=False)):
        feature.true_inchikey = f"Z{i:013d}"


def _list_every_unseen(session: Session) -> None:
    """Every unseen negative Feature's first candidate becomes its truth."""
    for feature in _features(session, "negative", seen=False):
        if all(
            inchikey != feature.true_inchikey
            for _, inchikey in _candidates(session, feature)
        ):
            feature.true_inchikey = _candidates(session, feature)[0][1]


@pytest.mark.parametrize(
    ("edit", "lacking"),
    [
        (_unlist_every_unseen, "with a correct assignment"),
        (_list_every_unseen, "without a correct assignment"),
    ],
)
def test_a_mode_lacking_a_kind_of_unseen_feature_fails_naming_it_and_stores_no_model(
    tmp_path: Path, edit: Callable[[Session], None], lacking: str
) -> None:
    config_path, db_path = seeded_db(tmp_path)
    _edit(db_path, edit)

    result = _fit(config_path)

    assert result.exit_code == 1, result.output
    assert f"'negative' has no unseen Feature {lacking}" in result.output
    assert "generate-groundtruth" in result.output
    assert _models(db_path) == []


def test_only_the_evaluation_needs_the_expansive_search_state(tmp_path: Path) -> None:
    config_path, db_path = seeded_db(tmp_path)
    feature_ids: list[int] = []

    def forget(session: Session) -> None:
        feature = _features(session, "positive", seen=False)[0]
        feature.expansive_search_state = None
        feature_ids.append(feature.feature_id)

    _edit(db_path, forget)

    fitted = _fit(config_path)
    evaluated = CliRunner().invoke(
        cli_evaluate_calibration.main, ["--config", str(config_path)]
    )

    assert fitted.exit_code == 0, fitted.output
    assert evaluated.exit_code == 1, evaluated.output
    assert f"Feature {feature_ids[0]} " in evaluated.output
    assert "Expansive search state" in evaluated.output


@pytest.mark.usefixtures("unconverging_logit")
def test_a_fit_that_does_not_converge_fails_naming_the_mode_and_stores_no_model(
    tmp_path: Path,
) -> None:
    config_path, db_path = seeded_db(tmp_path)

    result = _fit(config_path)

    assert result.exit_code == 1, result.output
    assert "reduced logit of Ionization mode 'positive'" in result.output
    assert "did not converge" in result.output
    assert _models(db_path) == []


def test_without_ground_truth_fails_pointing_at_generate_groundtruth(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "database.duckdb"

    result = _fit(write_config(tmp_path, db_path))

    assert result.exit_code == 1, result.output
    assert "Run generate-groundtruth first" in result.output


def _smoke_config(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A config whose database and `[smoke_test]` database are different files."""
    db_path = tmp_path / "database.duckdb"
    smoke_db_path = tmp_path / "smoke" / "database.duckdb"
    config_path = write_config(tmp_path, db_path)
    config_path.write_text(
        config_path.read_text()
        + f"""
[smoke_test]
db_path = "{smoke_db_path}"
spectra_per_ionization_mode = 5
mzml_dir = "{tmp_path}"
metadata_csv = "{tmp_path / "metadata.tsv"}"
export_path = "{tmp_path / "export.csv"}"
"""
    )
    return config_path, db_path, smoke_db_path


def test_smoke_test_fits_from_the_smoke_database(tmp_path: Path) -> None:
    config_path, db_path, smoke_db_path = _smoke_config(tmp_path)
    engine = create_database(smoke_db_path)
    with Session(engine) as session:
        seed_ground_truth(session)
    engine.dispose()

    result = _fit(config_path, "--smoke-test")

    assert result.exit_code == 0, result.output
    assert len(_models(smoke_db_path)) == 1
    assert not db_path.exists()


def test_smoke_test_with_an_empty_smoke_database_points_at_the_smoke_groundtruth(
    tmp_path: Path,
) -> None:
    config_path, _, _ = _smoke_config(tmp_path)

    result = _fit(config_path, "--smoke-test")

    assert result.exit_code == 1, result.output
    assert "generate-groundtruth --smoke-test" in result.output


def test_smoke_test_rejects_the_db_flag(tmp_path: Path) -> None:
    config_path, db_path, _ = _smoke_config(tmp_path)

    result = _fit(config_path, "--smoke-test", "--db", str(db_path))

    assert result.exit_code == 2, result.output
    assert "--smoke-test cannot be combined with --db" in result.output
