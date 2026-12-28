"""Tests for the `evaluate-calibration` CLI.

A thin seam test against a real temp DuckDB seeded through the real
SQLAlchemy models; the evaluation maths is covered at the core seam in
`test_calibration_eval.py`.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from click.testing import CliRunner, Result
from db_helpers import add_formula_candidate
from rdkit import Chem
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities import cli_evaluate_calibration, logit, training_molecules
from feature_probabilities.calibration_eval import (
    CalibrationReport,
    LogLossDifference,
    MassBandStats,
    MethodReport,
    ModeReport,
    PopulationReport,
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

#: Alkanes of 1 to 10 carbons: the first half is on predictor 1's list, the
#: second on predictor 2's.
_TRAINING_INCHIS = [
    Chem.MolToInchi(Chem.MolFromSmiles("C" * carbons)) for carbons in range(1, 11)
]
_TRAINING_LISTS = {
    1: "".join(f"{inchi}\n" for inchi in _TRAINING_INCHIS[:5]).encode(),
    2: "".join(f"{inchi}\n" for inchi in _TRAINING_INCHIS[5:]).encode(),
}
#: Per mode, the true structures of its seen Features: some of each list.
_SEEN_INCHIKEYS = {
    mode: [Chem.InchiToInchiKey(inchi)[:14] for inchi in _TRAINING_INCHIS[start::2]]
    for start, mode in enumerate(_ADDUCT_BY_MODE)
}


@pytest.fixture(autouse=True)
def _cached_training_structures(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both published lists already cached; a download fails the test."""
    cache_dir = tmp_path_factory.mktemp("training-structures")
    for predictor, content in _TRAINING_LISTS.items():
        (cache_dir / f"predictor-{predictor}.txt").write_bytes(content)
    monkeypatch.setattr(
        cli_evaluate_calibration, "TRAINING_STRUCTURES_CACHE_DIR", cache_dir
    )

    def no_network(url: str, timeout: float) -> None:
        raise OSError(f"no network in tests: {url}")

    monkeypatch.setattr(training_molecules.urllib.request, "urlopen", no_network)


def _write_config(
    tmp_path: Path, db_path: Path, checksums: dict[int, str] | None = None
) -> Path:
    if checksums is None:
        checksums = {
            predictor: hashlib.sha256(content).hexdigest()
            for predictor, content in _TRAINING_LISTS.items()
        }
    pins = "\n".join(
        f'predictor_{predictor}_sha256 = "{sha256}"'
        for predictor, sha256 in checksums.items()
    )
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f"""
db_path = "{db_path}"
required_sirius_version = "6.0.0"
ground_truth_revision = "abc123"
kde_output_path = "{tmp_path / "model.pkl"}"

[sirius]
top_k = 200

[training_structures]
{pins}
"""
    )
    return config_path


def _seed_ground_truth(session: Session) -> None:
    """Per mode, 15 unseen and 5 seen Features of one correct and two incorrect candidates.

    3 unseen Features and 1 seen one have no correct candidate.
    """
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
        true_inchikeys = [f"{mode[0].upper()}{i:013d}" for i in range(15)]
        true_inchikeys += _SEEN_INCHIKEYS[mode]
        for i, true_inchikey in enumerate(true_inchikeys):
            feature = Feature(
                run_id=run.run_id,
                external_feature_id=f"feature-{mode}-{i}",
                ion_mass=float(rng.uniform(200.0, 400.0)),
                charge=1 if mode == "positive" else -1,
                detected_adducts=["[M+H]+" if mode == "positive" else "[M-H]-"],
                true_inchikey=true_inchikey,
                confidence_score_exact=float(rng.uniform()),
                confidence_score_approximate=float(rng.uniform()),
                expansive_search_state="OFF" if i % 2 else "EXACT",
            )
            session.add(feature)
            session.flush()
            formula_candidate = add_formula_candidate(
                session, feature.feature_id, adduct=adduct
            )
            formula_candidate.sirius_score_normalized = float(rng.uniform())
            candidates = [(f"{mode[0].upper()}X{j}{i:011d}", 0.2) for j in range(2)]
            if i >= 3 and i != 15:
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


def test_prints_seen_and_unseen_apart_per_mode_and_leaves_the_database_and_directory_untouched(
    tmp_path: Path,
) -> None:
    config_path, db_path = _seeded_db(tmp_path)
    db_bytes = db_path.read_bytes()
    files = sorted(p.name for p in tmp_path.iterdir())

    result = CliRunner().invoke(main, ["--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "conditional logit" in result.output
    assert "reduced logit" in result.output
    assert "likelihood ratio" in result.output
    assert "SIRIUS ranking" in result.output
    assert "top-1 accuracy" in result.output
    for mode in ("positive", "negative"):
        assert f"Ionization mode: {mode}" in result.output
        assert f"rho, {mode} mode" in result.output
        assert f"check 1, {mode} mode" in result.output
        assert f"check 2, {mode} mode" in result.output
        assert (
            f"Unseen Features, {mode} mode: 15 (12 with a correct assignment, "
            "3 without)"
        ) in result.output
        assert (
            f"Seen Features, {mode} mode: 5 (4 with a correct assignment, 1 without)"
        ) in result.output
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


def test_a_logit_fit_that_does_not_converge_fails_naming_the_ionization_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, _ = _seeded_db(tmp_path)
    minimize = logit.minimize

    def one_iteration(*args: object, **kwargs: object) -> object:
        return minimize(*args, **kwargs, options={"maxiter": 1})

    monkeypatch.setattr(logit, "minimize", one_iteration)

    result = CliRunner().invoke(main, ["--config", str(config_path)])

    assert result.exit_code == 1, result.output
    assert "did not converge" in result.output
    assert "'positive'" in result.output


def test_a_null_confidence_score_fails_naming_the_feature(tmp_path: Path) -> None:
    config_path, db_path = _seeded_db(tmp_path)
    engine = create_database(db_path)
    with Session(engine) as session:
        feature = session.scalars(
            select(Feature).where(Feature.external_feature_id == "feature-negative-7")
        ).one()
        feature.confidence_score_exact = None
        feature_id = feature.feature_id
        session.commit()
    engine.dispose()

    result = CliRunner().invoke(main, ["--config", str(config_path)])

    assert result.exit_code == 1
    assert f"Feature {feature_id} " in result.output
    assert "exact Confidence score" in result.output


def test_a_training_structures_error_comes_before_the_ground_truth_is_read(
    tmp_path: Path,
) -> None:
    """The DB does not exist, so reading it first would report that instead."""
    config_path = _write_config(
        tmp_path, tmp_path / "database.duckdb", {1: "another", 2: "checksum"}
    )

    result = CliRunner().invoke(main, ["--config", str(config_path)])

    assert result.exit_code == 1
    assert "Could not download the training structures" in result.output
    assert "generate-groundtruth" not in result.output


def test_a_config_without_a_training_structure_checksum_names_the_key(
    tmp_path: Path,
) -> None:
    config_path = _write_config(tmp_path, tmp_path / "database.duckdb", {1: "aaa"})

    result = CliRunner().invoke(main, ["--config", str(config_path)])

    assert result.exit_code == 1
    assert "predictor_2_sha256" in result.output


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
    assert "likelihood ratio" in positive.get_xlabel()
    assert "conditional logit" in positive.get_ylabel()
    figure.savefig(io.BytesIO(), format="png")


def _method_report(**overrides: float) -> MethodReport:
    values = {
        "top_1": 0.5,
        "top_5": 1.0,
        "reliability": (),
        "mean_unknown_posterior": None,
        "median_unknown_posterior": None,
        "log_loss": 1.0,
        "mean_rank_1_posterior": 0.5,
    }
    return MethodReport(**(values | overrides))


def _population(**overrides: object) -> PopulationReport:
    values = {
        "n_features": 8,
        "n_listed": 6,
        "likelihood_ratio": _method_report(),
        "conditional_logit": _method_report(),
        "reduced_logit": _method_report(),
        "sirius": SiriusReport(top_1=0.5, top_5=1.0, rank_1_correct=0.375),
    }
    return PopulationReport(**(values | overrides))


def _mode_report(**overrides: object) -> ModeReport:
    """A mode that passes both checks."""
    values = {
        "ionization_mode": "negative",
        "fold_rho": (1.1, 1.3),
        "rho": 1.25,
        "unseen": _population(
            conditional_logit=_method_report(mean_rank_1_posterior=0.385)
        ),
        "seen": _population(),
        "log_loss_difference": LogLossDifference(-0.16, -0.2, -0.12),
    }
    return ModeReport(**(values | overrides))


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


def test_report_prints_each_population_s_metrics_and_the_fitted_rho() -> None:
    no_metrics = dict.fromkeys(
        ("top_1", "top_5", "log_loss", "mean_rank_1_posterior"), None
    )
    report = _report(
        modes=(
            _mode_report(
                unseen=_population(
                    likelihood_ratio=_method_report(mean_rank_1_posterior=0.31),
                    conditional_logit=_method_report(mean_rank_1_posterior=0.42),
                    reduced_logit=_method_report(mean_rank_1_posterior=0.43),
                ),
                seen=_population(
                    n_features=0,
                    n_listed=0,
                    likelihood_ratio=_method_report(**no_metrics),
                    conditional_logit=_method_report(**no_metrics),
                    reduced_logit=_method_report(**no_metrics),
                    sirius=SiriusReport(None, None, None),
                ),
            ),
        )
    )

    lines = format_report(report, seed=0).splitlines()

    def cells(label: str, lines: list[str]) -> list[str]:
        (line,) = [line for line in lines if line.startswith(label)]
        return line.removeprefix(label).split()

    seen_start = next(
        i for i, line in enumerate(lines) if line.startswith("Seen Features")
    )
    unseen, seen = lines[:seen_start], lines[seen_start:]
    assert cells("rank-1 candidate, mean posterior", unseen) == [
        "0.3100",
        "0.4200",
        "0.4300",
        "n/a",
    ]
    assert cells("rank-1 candidate, fraction correct", unseen) == ["0.3750"] * 4
    for label in ("rank-1 candidate, fraction correct", "held-out log-loss"):
        assert cells(label, seen) == ["n/a"] * 4
    assert cells("fold 2", lines) == ["rho", "1.3"]
    assert cells("rho, negative mode", lines) == ["1.25"]
    assert cells("rho, both modes", lines) == ["1.5"]


def _with_rank_1_posterior(mean: float) -> dict[str, PopulationReport]:
    """Overrides of `_mode_report`: the conditional logit's, against 0.375 correct."""
    method = _method_report(mean_rank_1_posterior=mean)
    return {"unseen": _population(conditional_logit=method)}


def _check_lines(output: str) -> dict[str, str]:
    """What the report prints for each check and mode, by its label."""
    lines = [line for line in output.splitlines() if line.startswith("check ")]
    return {line[:22].strip(): line[22:].strip() for line in lines}


def test_report_prints_each_check_with_its_numbers_and_a_win_when_all_pass() -> None:
    report = _report(modes=(_mode_report(ionization_mode="positive"), _mode_report()))

    output = format_report(report, seed=0)

    checks = _check_lines(output)
    assert list(checks) == [
        "check 1, positive mode",
        "check 2, positive mode",
        "check 1, negative mode",
        "check 2, negative mode",
    ]
    assert all(line.startswith("pass") for line in checks.values())
    for number in ("-0.16", "-0.2", "-0.12"):
        assert number in checks["check 1, negative mode"]
    for number in ("0.3850", "0.3750", "+0.01"):
        assert number in checks["check 2, negative mode"]
    assert "The conditional logit wins" in output
    assert "does not win" not in output


@pytest.mark.parametrize(
    ("check", "overrides"),
    [
        (1, {"log_loss_difference": LogLossDifference(-0.01, -0.03, 0.01)}),
        (2, _with_rank_1_posterior(0.35)),
        (2, _with_rank_1_posterior(0.4)),
    ],
    ids=["interval reaches zero", "rank 1 under-trusted", "rank 1 over-trusted"],
)
@pytest.mark.parametrize("mode", ["positive", "negative"])
def test_report_prints_no_win_when_one_check_fails_in_one_mode(
    check: int, overrides: dict[str, object], mode: str
) -> None:
    report = _report(
        modes=tuple(
            _mode_report(ionization_mode=m, **(overrides if m == mode else {}))
            for m in ("positive", "negative")
        )
    )

    output = format_report(report, seed=0)

    failed = [
        label for label, line in _check_lines(output).items() if line.startswith("FAIL")
    ]
    assert failed == [f"check {check}, {mode} mode"]
    assert "The conditional logit does not win" in output
    assert "The conditional logit wins" not in output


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
