"""Tests for the `export-scores` CLI: the scores of the files a metadata table names.

Databases are built by running `annotate` with `FakeSirius`, then exported
through `click.testing.CliRunner`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from annotate_helpers import (
    BASE_CSV,
    KDE_POINTS,
    OTHER_KDE_POINTS,
    TWO_EXTRACT_CSV,
    aligned_feature,
    fake_sirius_for,
    fitted_density,
    forbid_sirius,
    invoke,
    open_db,
    patch_seams,
    seed_kde_model,
    structure_candidate,
    write_config,
    write_csv,
    write_mzml_dir,
)
from click.testing import CliRunner, Result
from sqlalchemy import select

from feature_probabilities.cli_export_scores import main
from feature_probabilities.schema import CalibrationDensities, SiriusRun
from feature_probabilities.sirius import FeatureStructureCandidate
from feature_probabilities.sirius_fake import FakeSirius

if TYPE_CHECKING:
    from collections.abc import Sequence

_COLUMNS = [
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


class _Setup:
    """A database `annotate` filled from `table`, with one KDE model."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        table: str = TWO_EXTRACT_CSV,
        names: Sequence[str] = ("EX-001.mzML", "EX-002.mzML"),
        fake: FakeSirius | None = None,
    ) -> None:
        self.tmp_path = tmp_path
        self.db_path = tmp_path / "db" / "database.duckdb"
        self.config_path = write_config(tmp_path, self.db_path)
        self.model_path = tmp_path / "kde-v1.pkl"
        self.model_id = seed_kde_model(self.db_path, self.model_path)
        self.mzml_dir = write_mzml_dir(tmp_path, list(names))
        self.table = write_csv(tmp_path, table)
        patch_seams(monkeypatch, fake=fake or fake_sirius_for())
        self.annotate()
        forbid_sirius(monkeypatch)
        self.output = tmp_path / "scores.csv"

    def annotate(self, *extra_args: str) -> None:
        result = invoke(self.config_path, self.mzml_dir, self.table, *extra_args)
        assert result.exit_code == 0, result.output

    def export(self, *extra_args: str) -> Result:
        return CliRunner().invoke(
            main,
            [
                "--config",
                str(self.config_path),
                "--mzml-dir",
                str(self.mzml_dir),
                "--metadata-csv",
                str(self.table),
                "--output",
                str(self.output),
                *extra_args,
            ],
        )

    def rows(self) -> list[dict[str, str]]:
        with self.output.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == _COLUMNS
            return list(reader)

    def run_ids(self) -> list[int]:
        with open_db(self.db_path) as session:
            return list(
                session.scalars(select(SiriusRun.run_id).order_by(SiriusRun.run_id))
            )


def _two_candidate_fake() -> FakeSirius:
    feature = aligned_feature("fake-feature-1")
    return FakeSirius(
        default_features=[feature],
        default_results=[
            FeatureStructureCandidate(
                feature=feature, candidate=structure_candidate(inchikey)
            )
            for inchikey in ("BBBBBBBBBBBBBB", "AAAAAAAAAAAAAA")
        ],
    )


def test_only_the_files_the_table_names_are_exported_with_every_structure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _Setup(tmp_path, monkeypatch, fake=_two_candidate_fake())
    setup.table = write_csv(tmp_path, BASE_CSV)

    result = setup.export()

    assert result.exit_code == 0, result.output
    rows = setup.rows()
    assert [(row["species"], row["inchikey_2d"]) for row in rows] == [
        ("Panthera leo", "AAAAAAAAAAAAAA"),
        ("Panthera leo", "BBBBBBBBBBBBBB"),
    ]
    assert {
        (row["ionization_mode"], row["instrument_type"], row["extraction_method"])
        for row in rows
    } == {("positive", "Orbitrap", "")}
    with open_db(setup.db_path) as session:
        stored = session.scalars(select(CalibrationDensities)).all()
    exported = {
        (float(row["log_correct_density"]), float(row["log_incorrect_density"]))
        for row in rows
    }
    assert exported <= {
        (densities.log_correct_density, densities.log_incorrect_density)
        for densities in stored
    }
    assert json.loads(result.stdout) == {
        "kde_model_id": setup.model_id,
        "kde_model_artifact_path": str(setup.model_path),
        "rows": 2,
        "rows_without_densities": 0,
        "files_without_run": [],
    }


def test_a_file_with_two_runs_gives_the_one_annotate_would_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _Setup(tmp_path, monkeypatch, table=BASE_CSV, names=["EX-001.mzML"])
    current_settings = setup.config_path.read_text()
    setup.config_path.write_text(current_settings.replace("200", "100"))
    patch_seams(monkeypatch, fake=fake_sirius_for())
    setup.annotate()
    setup.config_path.write_text(current_settings)
    older, newer = setup.run_ids()

    assert setup.export().exit_code == 0

    assert [row["run_id"] for row in setup.rows()] == [str(older)]

    # A forced rerun under the same settings is what `annotate` reuses next.
    patch_seams(monkeypatch, fake=fake_sirius_for())
    setup.annotate("--force")
    newest = setup.run_ids()[-1]
    assert newest != newer

    assert setup.export().exit_code == 0

    assert [row["run_id"] for row in setup.rows()] == [str(newest)]


def test_the_newest_calibration_model_is_the_default_and_another_can_be_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _Setup(tmp_path, monkeypatch, table=BASE_CSV, names=["EX-001.mzML"])
    newest_path = tmp_path / "kde-v2.pkl"
    newest_id = seed_kde_model(setup.db_path, newest_path, points=OTHER_KDE_POINTS)

    # Fitted but never applied: its rows stay, with empty densities.
    default = setup.export()

    assert default.exit_code == 0, default.output
    report = json.loads(default.stdout)
    assert (report["kde_model_id"], report["kde_model_artifact_path"]) == (
        newest_id,
        str(newest_path),
    )
    assert (report["rows"], report["rows_without_densities"]) == (1, 1)
    [row] = setup.rows()
    assert (row["log_correct_density"], row["log_incorrect_density"]) == ("", "")

    named = setup.export("--kde-model", str(setup.model_path))

    assert named.exit_code == 0, named.output
    assert json.loads(named.stdout)["kde_model_id"] == setup.model_id
    [row] = setup.rows()
    assert float(row["log_correct_density"]) == pytest.approx(
        float(fitted_density(KDE_POINTS).logpdf(-100.0)[0])
    )


def test_a_named_file_without_a_reusable_run_stops_the_export_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _Setup(tmp_path, monkeypatch, table=BASE_CSV, names=["EX-001.mzML"])
    setup.table = write_csv(
        tmp_path,
        TWO_EXTRACT_CSV
        + "EX-003,EX-003.mzML,Panthera onca,9690,Felidae,leaf,positive,LC-MS QExactive Plus\n",
    )
    (setup.mzml_dir / "EX-002.mzML").write_bytes(b"never annotated")

    stopped = setup.export()

    assert stopped.exit_code == 1
    assert "EX-002.mzML (needs_sirius)" in stopped.stderr
    assert "EX-003.mzML (missing)" in stopped.stderr
    assert "EX-001.mzML" not in stopped.stderr
    assert not setup.output.exists()

    allowed = setup.export("--allow-missing")

    assert allowed.exit_code == 0, allowed.output
    assert [row["species"] for row in setup.rows()] == ["Panthera leo"]
    assert json.loads(allowed.stdout)["files_without_run"] == [
        {"filename": "EX-002.mzML", "status": "needs_sirius"},
        {"filename": "EX-003.mzML", "status": "missing"},
    ]


def test_a_read_only_database_is_exported_without_being_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = _Setup(tmp_path, monkeypatch)
    before = setup.db_path.read_bytes()
    setup.db_path.chmod(0o444)
    setup.db_path.parent.chmod(0o555)
    setup.model_path.chmod(0o444)
    try:
        result = setup.export()
    finally:
        setup.db_path.parent.chmod(0o755)

    assert result.exit_code == 0, result.output
    assert [row["species"] for row in setup.rows()] == [
        "Panthera leo",
        "Panthera tigris",
    ]
    assert setup.db_path.read_bytes() == before


def test_a_missing_database_is_an_error_and_is_not_created(tmp_path: Path) -> None:
    db_path = tmp_path / "db" / "database.duckdb"
    result = CliRunner().invoke(
        main,
        [
            "--config",
            str(write_config(tmp_path, db_path)),
            "--mzml-dir",
            str(write_mzml_dir(tmp_path, ["EX-001.mzML"])),
            "--metadata-csv",
            str(write_csv(tmp_path)),
            "--output",
            str(tmp_path / "scores.csv"),
        ],
    )

    assert result.exit_code == 1
    assert f"Database not found: {db_path}" in result.stderr
    assert not db_path.parent.exists()
