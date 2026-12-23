"""Tests for the shared TOML config loader."""

from pathlib import Path

import pytest

from feature_probabilities.adduct import resolve_adduct
from feature_probabilities.config import (
    Config,
    ConfigError,
    load_config,
    training_structure_checksums,
)

SAMPLE_TOML = """
db_path = "db/database.duckdb"
required_sirius_version = "6.0.0"
ground_truth_revision = "abc123def456"

[sirius]
top_k = 200

[sirius.analysis_params]
profile = "orbitrap"
ppm_max = 10.0

[sirius.import_params]
allow_ms1_only = false
"""


def write_config(tmp_path: Path, text: str = SAMPLE_TOML) -> Path:
    config_path = tmp_path / "config.toml"
    config_path.write_text(text)
    return config_path


def test_loading_sample_config_exposes_top_level_and_nested_sirius_sections(
    tmp_path: Path,
) -> None:
    config_path = write_config(tmp_path)

    config = load_config(config_path)

    assert isinstance(config, Config)
    assert config.db_path == "db/database.duckdb"
    assert config.required_sirius_version == "6.0.0"
    assert config.ground_truth_revision == "abc123def456"
    assert config.sirius.analysis_params == {"profile": "orbitrap", "ppm_max": 10.0}
    assert config.sirius.import_params == {"allow_ms1_only": False}
    assert config.sirius.top_k == 200


def test_override_wins_over_file_value_but_unset_override_leaves_file_value(
    tmp_path: Path,
) -> None:
    config_path = write_config(tmp_path)

    config = load_config(
        config_path,
        overrides={
            "db_path": "/override/path.duckdb",
            "required_sirius_version": None,
        },
    )

    assert config.db_path == "/override/path.duckdb"
    assert config.required_sirius_version == "6.0.0"
    assert config.ground_truth_revision == "abc123def456"


def test_override_can_replace_a_nested_sirius_param_key(tmp_path: Path) -> None:
    config_path = write_config(tmp_path)

    config = load_config(
        config_path,
        overrides={"sirius": {"analysis_params": {"profile": "qtof"}}},
    )

    assert config.sirius.analysis_params == {"profile": "qtof", "ppm_max": 10.0}
    assert config.sirius.import_params == {"allow_ms1_only": False}


def test_missing_config_file_raises_config_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does-not-exist.toml"

    with pytest.raises(ConfigError, match="not found"):
        load_config(missing_path)


def test_malformed_toml_raises_config_error(tmp_path: Path) -> None:
    config_path = write_config(tmp_path, text="db_path = [unterminated")

    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(config_path)


def test_missing_required_key_raises_config_error(tmp_path: Path) -> None:
    config_path = write_config(tmp_path, text='db_path = "db/database.duckdb"\n')

    with pytest.raises(ConfigError, match="required_sirius_version"):
        load_config(config_path)


def test_missing_ground_truth_revision_raises_config_error_naming_it(
    tmp_path: Path,
) -> None:
    """The Ground truth set's revision is pinned in the config: no silent default."""
    config_path = write_config(
        tmp_path,
        text=SAMPLE_TOML.replace('ground_truth_revision = "abc123def456"\n', ""),
    )

    with pytest.raises(ConfigError, match="ground_truth_revision"):
        load_config(config_path)


def test_missing_top_k_raises_config_error_naming_it(tmp_path: Path) -> None:
    """Top-k is part of every SIRIUS run's identity: no silent default."""
    config_path = write_config(tmp_path, text=SAMPLE_TOML.replace("top_k = 200\n", ""))

    with pytest.raises(ConfigError, match="top_k"):
        load_config(config_path)


@pytest.mark.parametrize("value", ["0", "-5", '"200"', "2.5", "true"])
def test_top_k_that_is_not_a_positive_integer_raises_config_error(
    tmp_path: Path, value: str
) -> None:
    config_path = write_config(
        tmp_path, text=SAMPLE_TOML.replace("top_k = 200", f"top_k = {value}")
    )

    with pytest.raises(ConfigError, match="top_k"):
        load_config(config_path)


SMOKE_TEST_TOML = """
[smoke_test]
db_path = "db/smoke_test/database.duckdb"
kde_output_path = "models/smoke_test/kde_model.pkl"
spectra_per_ionization_mode = {value}
mzml_dir = "data/smoke_test"
metadata_csv = "data/smoke_test/metadata.tsv"
export_path = "db/smoke_test/feature_probabilities.csv"
"""


@pytest.mark.parametrize("value", ["0", "-5", '"500"', "2.5", "true"])
def test_spectra_per_ionization_mode_that_is_not_a_positive_integer_raises(
    tmp_path: Path, value: str
) -> None:
    config_path = write_config(
        tmp_path, text=SAMPLE_TOML + SMOKE_TEST_TOML.format(value=value)
    )

    with pytest.raises(ConfigError, match="spectra_per_ionization_mode"):
        load_config(config_path)


def test_training_structure_checksums_are_read_per_predictor(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        text=SAMPLE_TOML
        + """
[training_structures]
predictor_1_sha256 = "aaa"
predictor_2_sha256 = "bbb"
""",
    )

    checksums = training_structure_checksums(load_config(config_path))

    assert checksums == {1: "aaa", 2: "bbb"}


@pytest.mark.parametrize(
    ("section", "missing"),
    [
        ("", ["predictor_1_sha256", "predictor_2_sha256"]),
        (
            '[training_structures]\npredictor_1_sha256 = "aaa"\n',
            ["predictor_2_sha256"],
        ),
    ],
)
def test_a_missing_training_structure_checksum_is_named_only_when_asked_for(
    tmp_path: Path, section: str, missing: list[str]
) -> None:
    """Commands that need no Training molecules load the same config without error."""
    config = load_config(write_config(tmp_path, text=SAMPLE_TOML + section))

    with pytest.raises(ConfigError, match="training_structures") as error:
        training_structure_checksums(config)

    named = [f"predictor_{n}_sha256" for n in (1, 2)]
    assert [key for key in named if key in str(error.value)] == missing


def test_checked_in_repo_config_loads_successfully() -> None:
    repo_config_path = Path(__file__).parent.parent / "config.toml"

    config = load_config(repo_config_path)

    assert isinstance(config, Config)
    assert config.db_path
    assert set(training_structure_checksums(config)) == {1, 2}


def test_every_checked_in_config_adduct_has_an_adduct_enum_value() -> None:
    """Otherwise a run would fail only once SIRIUS assigns that adduct (ADR 0005)."""
    config = load_config(Path(__file__).parent.parent / "config.toml")
    params = config.sirius.analysis_params
    spellings = [*params["detectable_adducts"], *params["fallback_adducts"]]

    assert spellings
    for spelling in spellings:
        resolve_adduct(spelling)
