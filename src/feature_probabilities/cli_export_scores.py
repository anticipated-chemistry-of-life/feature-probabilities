"""``export-scores``: the scores of the files a metadata table names, as CSV.

Takes the metadata table and mzML directory `annotate --files-from-metadata`
takes, and writes to ``--output`` every proposed structure of the one SIRIUS
run `annotate` would reuse for each named file, whatever else the database
holds. It never starts SIRIUS, computes no densities, and opens the database
read-only; the calibration model is only looked up, never loaded.

The CSV has the columns of ``queries/feature_molecule_scores.sql`` and is
written by DuckDB itself, so the rows never become Python objects: densities
at full precision, and an empty cell where the model never scored the
annotation. Stdout is one JSON object naming the calibration model used (see
`ExportReport`).
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import click
from sqlalchemy.orm import Session

from feature_probabilities.calibrate import NoKdeModelError, resolve_kde_model
from feature_probabilities.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from feature_probabilities.field_run import (
    MISSING,
    NEEDS_SIRIUS,
    MzmlDirectoryError,
    listed_mzml_files,
    reusable_field_runs,
)
from feature_probabilities.metadata import MetadataError, load_metadata_csv
from feature_probabilities.schema import open_database_read_only

if TYPE_CHECKING:
    from collections.abc import Sequence

    from feature_probabilities.config import Config

#: One row per annotation of the runs `{run_ids}`, in a total order.
_SCORES_QUERY = """
SELECT
    s.taxon_scientific_name AS species,
    e.extract_id,
    r.run_id,
    r.ionization_mode,
    r.instrument_type,
    e.extra_metadata ->> 'extraction_method' AS extraction_method,
    f.feature_id,
    m.inchikey AS inchikey_2d,
    cd.log_correct_density,
    cd.log_incorrect_density
FROM sirius_runs AS r
JOIN extracts AS e ON e.extract_id = r.extract_id
JOIN species AS s ON s.species_id = e.species_id
JOIN features AS f ON f.run_id = r.run_id
JOIN annotations AS a ON a.feature_id = f.feature_id
JOIN molecules AS m ON m.molecule_id = a.molecule_id
LEFT JOIN calibration_densities AS cd
    ON cd.annotation_id = a.annotation_id AND cd.kde_model_id = {kde_model_id}
WHERE r.run_id IN ({run_ids})
ORDER BY species, e.extract_id, r.run_id, f.feature_id, a.rank, m.inchikey
"""

#: The number of those annotations the model `{kde_model_id}` never scored.
_UNSCORED_QUERY = """
SELECT count(*)
FROM features AS f
JOIN annotations AS a ON a.feature_id = f.feature_id
LEFT JOIN calibration_densities AS cd
    ON cd.annotation_id = a.annotation_id AND cd.kde_model_id = {kde_model_id}
WHERE f.run_id IN ({run_ids}) AND cd.annotation_id IS NULL
"""


class ExportError(Exception):
    """Raised when the database is absent, or a named file has no reusable run."""


@dataclass(frozen=True, slots=True)
class FileWithoutRun:
    """A file the metadata table names that the export holds nothing of.

    `status` is `field_run.NEEDS_SIRIUS` or `field_run.MISSING`, as in
    `annotate --plan`.
    """

    filename: str
    status: str


@dataclass(frozen=True, slots=True)
class ExportReport:
    """What one export did; printed to stdout as JSON under these keys."""

    kde_model_id: int
    kde_model_artifact_path: str
    rows: int
    rows_without_densities: int
    files_without_run: tuple[FileWithoutRun, ...]


def _sql_string(value: str) -> str:
    """`value` as a SQL string literal."""
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


def export_scores(
    config: Config,
    *,
    mzml_dir: Path,
    metadata_csv: Path,
    output: Path,
    kde_model_path: Path | None = None,
    allow_missing: bool = False,
) -> ExportReport:
    """Write the scores of the files `metadata_csv` names to the CSV `output`.

    Nothing is written when this raises for a file without a reusable run.

    Raises:
        ExportError: `config.db_path` doesn't exist, or, without
            `allow_missing`, a named file is absent from `mzml_dir` or has no
            reusable SIRIUS run.
        MzmlDirectoryError: `mzml_dir` doesn't exist or isn't a directory.
        MetadataError: the table is malformed, or a named file's row is.
        NoKdeModelError: `kde_model_path` (or, omitted, the database) gives
            no `kde_models` row.
    """
    metadata_df = load_metadata_csv(metadata_csv)
    mzml_paths, missing = listed_mzml_files(mzml_dir, metadata_df)
    if not Path(config.db_path).is_file():
        raise ExportError(f"Database not found: {config.db_path}")
    engine = open_database_read_only(config.db_path)
    try:
        with Session(engine) as session:
            kde_model = resolve_kde_model(
                session, kde_model_path, fit_kde_command="fit-kde"
            )
            run_ids: set[int] = set()
            without_run: list[FileWithoutRun] = []
            for filename, run in reusable_field_runs(
                session, config, mzml_paths, metadata_df
            ):
                if run is None:
                    without_run.append(FileWithoutRun(filename, NEEDS_SIRIUS))
                else:
                    run_ids.add(run.run_id)
            without_run.extend(FileWithoutRun(name, MISSING) for name in missing)
            if without_run and not allow_missing:
                raise ExportError(_files_without_run_message(without_run))
            rows, unscored = _write_scores(
                session, sorted(run_ids), kde_model.kde_model_id, output
            )
            return ExportReport(
                kde_model_id=kde_model.kde_model_id,
                kde_model_artifact_path=kde_model.artifact_path,
                rows=rows,
                rows_without_densities=unscored,
                files_without_run=tuple(without_run),
            )
    finally:
        engine.dispose()


def _files_without_run_message(files: Sequence[FileWithoutRun]) -> str:
    lines = [
        (
            f"{len(files)} file(s) named in the metadata table have no reusable "
            "SIRIUS run. Annotate them, or pass --allow-missing to leave them out:"
        )
    ]
    lines.extend(f"  - {file.filename} ({file.status})" for file in files)
    return "\n".join(lines)


def _write_scores(
    session: Session, run_ids: Sequence[int], kde_model_id: int, output: Path
) -> tuple[int, int]:
    """Write `run_ids`' rows to `output`; the row count and how many are unscored."""
    selection = {
        # `NULL` keeps the `IN` list valid, and empty, without any run.
        "run_ids": ", ".join(str(run_id) for run_id in run_ids) or "NULL",
        "kde_model_id": kde_model_id,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    connection = session.connection()
    # A large sort spills to disk, by default next to the database, which may
    # be read-only.
    with tempfile.TemporaryDirectory(prefix=".export-", dir=output.parent) as spill:
        connection.exec_driver_sql(f"SET temp_directory = {_sql_string(spill)}")
        rows = connection.exec_driver_sql(
            f"COPY ({_SCORES_QUERY.format(**selection)}) "
            f"TO {_sql_string(str(output))} (FORMAT csv, HEADER, USE_TMP_FILE true)"
        ).scalar_one()
    unscored = connection.exec_driver_sql(
        _UNSCORED_QUERY.format(**selection)
    ).scalar_one()
    return rows, unscored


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
    help="Override the config's db_path. Opened read-only.",
)
@click.option(
    "--mzml-dir",
    "mzml_dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Directory holding the mzML files the metadata table names.",
)
@click.option(
    "--metadata-csv",
    "metadata_csv",
    type=click.Path(path_type=Path),
    required=True,
    help="The metadata table `annotate` takes; its `filename` column is the file list.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path, dir_okay=False),
    required=True,
    help="CSV file the scores are written to (overwritten).",
)
@click.option(
    "--kde-model",
    "kde_model_path",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Path of the fitted kde_models pickle whose densities to export "
        "(default: the most recently fitted row)."
    ),
)
@click.option(
    "--allow-missing",
    is_flag=True,
    default=False,
    help=(
        "Leave out, and report, the named files that are absent from "
        "--mzml-dir or have no reusable SIRIUS run, instead of failing."
    ),
)
def main(
    config_path: Path | None,
    db_path: str | None,
    mzml_dir: Path,
    metadata_csv: Path,
    output: Path,
    kde_model_path: Path | None,
    allow_missing: bool,
) -> None:
    """Export the scores of the files a metadata table names, without SIRIUS."""
    try:
        config = load_config(
            config_path if config_path is not None else DEFAULT_CONFIG_PATH,
            overrides={"db_path": db_path},
        )
        report = export_scores(
            config,
            mzml_dir=mzml_dir,
            metadata_csv=metadata_csv,
            output=output,
            kde_model_path=kde_model_path,
            allow_missing=allow_missing,
        )
    except (
        ConfigError,
        ExportError,
        MetadataError,
        MzmlDirectoryError,
        NoKdeModelError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(json.dumps(asdict(report)))


if __name__ == "__main__":
    main()
