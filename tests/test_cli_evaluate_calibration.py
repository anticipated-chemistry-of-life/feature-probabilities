"""Tests for the `evaluate-calibration` CLI.

A thin seam test against a real temp DuckDB seeded through the real
SQLAlchemy models; the evaluation maths is covered at the core seam in
`test_calibration_eval.py`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from click.testing import CliRunner, Result
from db_helpers import add_formula_candidate
from sqlalchemy.orm import Session

from feature_probabilities.calibration_eval import (
    CalibrationReport,
    MassBandStats,
    MethodReport,
    ModeReport,
    SiriusReport,
    TruthPoint,
)
from feature_probabilities.cli_evaluate_calibration import (
    format_report,
    main,
    truth_points_figure,
)
from feature_probabilities.schema import (
    SOURCE_KIND_GROUND_TRUTH_MSNLIB,
    Annotation,
    Feature,
    Molecule,
    SiriusRun,
    create_database,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_ADDUCT_BY_MODE = {"positive": "[M+H]+", "negative": "[M-H]-"}


def _write_config(tmp_path: Path, db_path: Path) -> Path:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f"""
db_path = "{db_path}"
required_sirius_version = "6.0.0"
ground_truth_revision = "abc123"
kde_output_path = "{tmp_path / "model.pkl"}"

[sirius]
top_k = 200
"""
    )
    return config_path


def _seed_ground_truth(session: Session) -> None:
    """Per mode, 15 Features of one correct and two incorrect candidates, 3 with no correct one."""
    rng = np.random.default_rng(0)
    for mode, adduct in _ADDUCT_BY_MODE.items():
        run = SiriusRun(
            extract_id=None,
            source_kind=SOURCE_KIND_GROUND_TRUTH_MSNLIB,
            input_file_checksum=f"checksum-{mode}",
            import_params_checksum=None,
            analysis_params_checksum=f"analysis-{mode}",
            sirius_version="6.0.0",
            pysirius_client_version="1.0.0",
            ionization_mode=mode,
            instrument_type="Orbitrap",
            input_file_path=f"/data/{mode}.mgf",
        )
        session.add(run)
        session.flush()
        for i in range(15):
            true_inchikey = f"{mode[0].upper()}{i:013d}"
            feature = Feature(
                run_id=run.run_id,
                external_feature_id=f"feature-{mode}-{i}",
                ion_mass=float(rng.uniform(200.0, 400.0)),
                charge=1 if mode == "positive" else -1,
                detected_adducts=["[M+H]+" if mode == "positive" else "[M-H]-"],
                true_inchikey=true_inchikey,
            )
            session.add(feature)
            session.flush()
            formula_candidate = add_formula_candidate(
                session, feature.feature_id, adduct=adduct
            )
            candidates = [(f"{mode[0].upper()}X{j}{i:011d}", 0.2) for j in range(2)]
            if i >= 3:
                candidates.append((true_inchikey, 0.8))
            for rank, (inchikey, score) in enumerate(candidates, start=1):
                molecule = Molecule(
                    inchikey=inchikey, smiles="CCO", molecular_formula="C2H6O"
                )
                session.add(molecule)
                session.flush()
                session.add(
                    Annotation(
                        feature_id=feature.feature_id,
                        molecule_id=molecule.molecule_id,
                        rank=rank,
                        csi_score=float(rng.normal(score, 0.3)),
                        tanimoto_similarity=1.0,
                        mces_dist_to_top_hit=0.0,
                        xlogp=1.0,
                        formula_candidate_id=formula_candidate.formula_candidate_id,
                    )
                )
    session.commit()


def _seeded_db(tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "database.duckdb"
    engine = create_database(db_path)
    with Session(engine) as session:
        _seed_ground_truth(session)
    engine.dispose()
    return _write_config(tmp_path, db_path), db_path


def test_prints_both_methods_per_mode_and_leaves_the_database_and_directory_untouched(
    tmp_path: Path,
) -> None:
    config_path, db_path = _seeded_db(tmp_path)
    db_bytes = db_path.read_bytes()
    files = sorted(p.name for p in tmp_path.iterdir())

    result = CliRunner().invoke(main, ["--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "baseline" in result.output
    assert "likelihood ratio" in result.output
    assert "SIRIUS ranking" in result.output
    assert "top-1 accuracy" in result.output
    for mode in ("positive", "negative"):
        assert f"Ionization mode: {mode}" in result.output
        assert f"rho, {mode} mode" in result.output
    assert (
        result.output.count("without a correct assignment (truth not in Top-k): 20.0 %")
        == 2
    )
    assert "rho, both modes" in result.output
    assert "lower bound" in result.output
    shares_rows = {
        line.split()[0]: line.split()[1:]
        for line in result.output.splitlines()
        if line.split()[:1] in (["positive"], ["negative"], ["overall"])
    }
    assert {
        mode: int(n) + int(dropped) for mode, (n, dropped, *_) in shares_rows.items()
    } == {
        "positive": 12,
        "negative": 12,
        "overall": 24,
    }
    assert db_path.read_bytes() == db_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == files


@pytest.mark.parametrize("create_empty_database", [True, False])
def test_without_ground_truth_exits_nonzero_and_points_at_generate_groundtruth(
    tmp_path: Path, create_empty_database: bool
) -> None:
    db_path = tmp_path / "database.duckdb"
    if create_empty_database:
        create_database(db_path).dispose()
    config_path = _write_config(tmp_path, db_path)
    files = sorted(p.name for p in tmp_path.iterdir())

    result = CliRunner().invoke(main, ["--config", str(config_path)])

    assert result.exit_code != 0
    assert "generate-groundtruth" in result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == files


def test_plot_writes_exactly_the_given_file(tmp_path: Path) -> None:
    config_path, _ = _seeded_db(tmp_path)
    files = sorted(p.name for p in tmp_path.iterdir())
    plot_path = tmp_path / "truth.png"

    result = CliRunner().invoke(
        main, ["--config", str(config_path), "--plot", str(plot_path)]
    )

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*files, "truth.png"])
    assert plot_path.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("name", ["truth", "truth.notaformat"])
def test_plot_without_a_known_format_extension_fails_before_writing(
    tmp_path: Path, name: str
) -> None:
    config_path, _ = _seeded_db(tmp_path)
    files = sorted(p.name for p in tmp_path.iterdir())

    result = CliRunner().invoke(
        main, ["--config", str(config_path), "--plot", str(tmp_path / name)]
    )

    assert result.exit_code != 0
    assert "--plot" in result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == files


def test_figure_has_a_no_data_panel_for_a_mode_without_points() -> None:
    figure = truth_points_figure(
        (
            TruthPoint(-3.0, -1.0, "positive"),
            TruthPoint(0.0, 0.0, "positive"),
            TruthPoint(float("-inf"), 0.0, "positive"),
        )
    )

    positive, negative = figure.axes
    assert "positive" in positive.get_title()
    assert "no data" not in positive.get_title()
    assert "no data" in negative.get_title()
    assert positive.get_xlim() == positive.get_ylim()
    low, high = positive.get_xlim()
    assert low < -3.0 and high > 0.0
    assert "probability" not in positive.get_xlabel() + positive.get_ylabel()
    assert "likelihood ratio" in positive.get_ylabel()
    assert "correct density" in positive.get_xlabel()
    figure.savefig(io.BytesIO(), format="png")


def _method_report(**overrides: float) -> MethodReport:
    values = {
        "top_1": 0.5,
        "top_5": 1.0,
        "fitted_unknown_weight": (1.0,),
        "reliability": (),
        "mean_unknown_posterior": None,
        "median_unknown_posterior": None,
        "log_loss": 1.0,
        "mean_rank_1_posterior": 0.5,
    }
    return MethodReport(**(values | overrides))


def _report(
    *,
    modes: tuple[ModeReport, ...] = (),
    truth_points: tuple[TruthPoint, ...] = (),
    mass_bands: tuple[MassBandStats, ...] = (),
) -> CalibrationReport:
    return CalibrationReport(
        folds=5,
        modes=modes,
        pooled_rho=1.5,
        truth_points=truth_points,
        mass_bands=mass_bands,
    )


def test_report_prints_predicted_and_observed_rank_1_correctness_and_rho() -> None:
    report = _report(
        modes=(
            ModeReport(
                ionization_mode="negative",
                n_features=8,
                n_listed=6,
                rho=1.25,
                baseline=_method_report(mean_rank_1_posterior=0.31),
                likelihood_ratio=_method_report(mean_rank_1_posterior=0.42),
                sirius=SiriusReport(top_1=0.5, top_5=1.0, rank_1_correct=0.375),
            ),
        )
    )

    lines = format_report(report, seed=0).splitlines()

    def cells(label: str) -> list[str]:
        (line,) = [line for line in lines if line.startswith(label)]
        return line.removeprefix(label).split()

    assert cells("rank-1 candidate, mean posterior") == ["0.3100", "0.4200", "n/a"]
    assert cells("rank-1 candidate, fraction correct") == ["0.3750"] * 3
    assert cells("rho, negative mode") == ["1.25"]
    assert cells("rho, both modes") == ["1.5"]


def test_report_prints_identity_shares_per_mode_and_n_a_for_a_mode_without_points() -> (
    None
):
    points = (
        TruthPoint(-1.0, 0.0, "positive"),
        TruthPoint(0.0, 0.0, "positive"),
        TruthPoint(float("nan"), 0.0, "positive"),
    )
    report = _report(truth_points=points)

    lines = format_report(report, seed=0).splitlines()

    def cells(label: str) -> list[str]:
        (line,) = [line for line in lines if line.split()[:1] == [label]]
        return line.split()[1:]

    assert cells("positive") == ["2", "1", "0.5000", "0.5000", "0.0000"]
    assert cells("negative") == ["0", "0", "n/a", "n/a", "n/a"]
    assert cells("overall") == ["2", "1", "0.5000", "0.5000", "0.0000"]


def test_report_prints_the_mass_band_table_per_mode_with_n_a_for_empty_bands() -> None:
    report = _report(
        mass_bands=(
            MassBandStats("positive", None, 600.0, 120, 1.0, 2.5),
            MassBandStats("positive", 600.0, 1000.0, 0, None, None),
            MassBandStats("positive", 1000.0, None, 7, 2.0, 3.0),
            MassBandStats("negative", None, 600.0, 0, None, None),
            MassBandStats("negative", 600.0, 1000.0, 0, None, None),
            MassBandStats("negative", 1000.0, None, 0, None, None),
        ),
    )

    lines = format_report(report, seed=0).splitlines()

    def rows(mode: str) -> list[list[str]]:
        start = lines.index(f"Mass bands, {mode} mode:")
        return [line.split() for line in lines[start + 2 : start + 5]]

    assert rows("positive") == [
        ["<600", "120", "1.0000", "2.5000"],
        ["600-1000", "0", "n/a", "n/a"],
        [">=1000", "7", "2.0000", "3.0000"],
    ]
    assert rows("negative") == [
        ["<600", "0", "n/a", "n/a"],
        ["600-1000", "0", "n/a", "n/a"],
        [">=1000", "0", "n/a", "n/a"],
    ]


def test_a_database_with_an_old_layout_is_refused_and_left_unchanged(
    tmp_path: Path, old_layout_database: Callable[[Path], Callable[[Result], None]]
) -> None:
    db_path = tmp_path / "database.duckdb"
    assert_refused = old_layout_database(db_path)
    config_path = _write_config(tmp_path, db_path)

    result = CliRunner().invoke(main, ["--config", str(config_path)])

    assert_refused(result)
