"""``export-scores``: the scores of the files a metadata table names, as CSV.

Takes the metadata table and mzML directory `annotate --files-from-metadata`
takes, and writes to ``--output`` every structure candidate of the one SIRIUS
run `annotate` would reuse for each named file, whatever else the database
holds. It never starts SIRIUS, calibrates nothing, and opens the database
read-only; of the calibration model it reads only the stored values.

The CSV has the columns of ``queries/feature_molecule_scores.sql`` and is
written by DuckDB itself, so the rows never become Python objects: log evidence
ratios at full precision, and an empty cell where the model never scored the
annotation. Stdout is one JSON object naming the calibration model used (see
`ExportReport`).
"""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import click
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities.calibrate import (
    NoCalibrationModelError,
    resolve_calibration_model,
)
from feature_probabilities.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from feature_probabilities.field_run import (
    MISSING,
    NEEDS_SIRIUS,
    MzmlDirectoryError,
    listed_mzml_files,
    reusable_field_runs,
)
from feature_probabilities.metadata import (
    MetadataError,
    load_metadata_csv,
    row_sample_id,
    stored_metadata,
)
from feature_probabilities.schema import (
    Extract,
    OutdatedDatabaseError,
    SiriusRun,
    Species,
    open_database_read_only,
)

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
    cr.log_evidence_ratio
FROM sirius_runs AS r
JOIN extracts AS e ON e.extract_id = r.extract_id
JOIN species AS s ON s.species_id = e.species_id
JOIN features AS f ON f.run_id = r.run_id
JOIN annotations AS a ON a.feature_id = f.feature_id
JOIN molecules AS m ON m.molecule_id = a.molecule_id
LEFT JOIN calibration_results AS cr
    ON cr.annotation_id = a.annotation_id
    AND cr.calibration_model_id = {calibration_model_id}
WHERE r.run_id IN ({run_ids})
ORDER BY species, e.extract_id, r.run_id, f.feature_id, a.rank, m.inchikey
"""

#: The number of those annotations the model `{calibration_model_id}` never scored.
_UNSCORED_QUERY = """
SELECT count(*)
FROM features AS f
JOIN annotations AS a ON a.feature_id = f.feature_id
LEFT JOIN calibration_results AS cr
    ON cr.annotation_id = a.annotation_id
    AND cr.calibration_model_id = {calibration_model_id}
WHERE f.run_id IN ({run_ids}) AND cr.annotation_id IS NULL
"""


class ExportError(Exception):
    """Raised when the database is absent, a named file has no reusable run, or
    the database holds other metadata for it than the table gives.
    """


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

    calibration_model_id: int
    rows: int
    rows_without_evidence_ratio: int
    files_without_run: tuple[FileWithoutRun, ...]


class _ReusedRun(NamedTuple):
    """A named file with a reusable run, and what its row would store."""

    filename: str
    sample_id: str | None
    run_id: int
    values: dict[str, str | None]


#: What an Extract holds. The rest of a file's metadata is on its SIRIUS run.
_EXTRACT_VALUES = frozenset({"species", "extraction_method"})

_REPAIRS_NOTE = (
    "A rerun without --force reuses the SIRIUS run. It refreshes only the "
    "extraction method, on the Extract of the row's sample_id. The database cannot "
    "change the species of an Extract. --force runs SIRIUS on every file of the "
    "table it gets, so give it a table with only these rows."
)


def _stored_runs(
    session: Session, run_ids: Sequence[int]
) -> dict[int, tuple[str, dict[str, str | None]]]:
    """Each run's `sample_id`, and what the database holds of its file."""
    stmt = (
        select(
            SiriusRun.run_id,
            SiriusRun.ionization_mode,
            SiriusRun.instrument_type,
            Extract.sample_id,
            Extract.extra_metadata,
            Species.taxon_scientific_name,
        )
        .join(Extract, SiriusRun.extract_id == Extract.extract_id)
        .join(Species, Extract.species_id == Species.species_id)
        .where(SiriusRun.run_id.in_(run_ids))
    )
    return {
        row.run_id: (
            row.sample_id,
            {
                "species": row.taxon_scientific_name,
                "ionization_mode": row.ionization_mode,
                "instrument_type": row.instrument_type,
                "extraction_method": (row.extra_metadata or {}).get(
                    "extraction_method"
                ),
            },
        )
        for row in session.execute(stmt)
    }


def _extract_species(
    session: Session, sample_ids: Sequence[str | None]
) -> dict[str, str]:
    """The species of each stored Extract among `sample_ids`."""
    stmt = (
        select(Extract.sample_id, Species.taxon_scientific_name)
        .join(Species, Extract.species_id == Species.species_id)
        .where(Extract.sample_id.in_(sample_ids))
    )
    return {row.sample_id: row.taxon_scientific_name for row in session.execute(stmt)}


def _require_stored_metadata(session: Session, files: Sequence[_ReusedRun]) -> None:
    """Refuse to export a run whose stored metadata differs from its file's row.

    Raises:
        ExportError: naming every such file, both values and the repair.
    """
    stored = _stored_runs(session, sorted({file.run_id for file in files}))
    by_run: dict[int, list[_ReusedRun]] = defaultdict(list)
    by_sample: dict[str | None, list[_ReusedRun]] = defaultdict(list)
    for file in files:
        by_run[file.run_id].append(file)
        by_sample[file.sample_id].append(file)
    species_of = _extract_species(session, [s for s in by_sample if s is not None])

    lines = []
    for file in files:
        run_sample_id, values = stored[file.run_id]
        differing = [
            name for name, value in file.values.items() if value != values[name]
        ]
        if not differing:
            continue
        sharers = by_run[file.run_id]
        other = next((s for s in sharers if s.values != file.values), None)
        if other is not None:
            repair = (
                f"has the same bytes as {other.filename}, so they share one SIRIUS "
                "run: give their rows the same values, or remove one of them"
            )
        elif any(
            sibling.values[name] != file.values[name]
            for sibling in by_sample[file.sample_id]
            for name in _EXTRACT_VALUES.intersection(differing)
        ):
            repair = (
                f"the rows with sample_id {file.sample_id!r} must give the same "
                "values, the database holds one of each per Extract"
            )
        elif (
            "species" in differing
            and species_of.get(file.sample_id, file.values["species"])
            != file.values["species"]
        ):
            repair = "give the row a new sample_id and rerun `annotate --force`"
        elif differing == ["extraction_method"] and run_sample_id in {
            s.sample_id for s in sharers
        }:
            repair = "rerun `annotate`"
        else:
            repair = "rerun `annotate --force`"
        differences = ", ".join(
            f"{name}: table {file.values[name]!r}, database {values[name]!r}"
            for name in differing
        )
        lines.append(f"  - {file.filename}: {differences}; {repair}")
    if lines:
        header = (
            f"The database holds other metadata than the table for {len(lines)} "
            "file(s). Nothing was written."
        )
        raise ExportError("\n".join([header, *lines, _REPAIRS_NOTE]))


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
    calibration_model_id: int | None = None,
    allow_missing: bool = False,
) -> ExportReport:
    """Write the scores of the files `metadata_csv` names to the CSV `output`.

    Nothing is written when this raises for a named file.

    Raises:
        ExportError: `config.db_path` doesn't exist, or, without
            `allow_missing`, a named file is absent from `mzml_dir` or has no
            reusable SIRIUS run; or the database holds another species,
            Ionization mode, Instrument type or extraction method for a reused
            run than the file's row gives.
        MzmlDirectoryError: `mzml_dir` doesn't exist or isn't a directory.
        MetadataError: the table is malformed, or a named file's row is.
        NoCalibrationModelError: the database holds no calibration model, or
            none with `calibration_model_id`.
    """
    metadata_df = load_metadata_csv(metadata_csv)
    mzml_paths, missing = listed_mzml_files(mzml_dir, metadata_df)
    if not Path(config.db_path).is_file():
        raise ExportError(f"Database not found: {config.db_path}")
    engine = open_database_read_only(config.db_path)
    try:
        with Session(engine) as session:
            model_id = resolve_calibration_model(
                session,
                calibration_model_id,
                fit_calibration_command="fit-calibration",
            ).calibration_model_id
            reused: list[_ReusedRun] = []
            without_run: list[FileWithoutRun] = []
            for file in reusable_field_runs(session, config, mzml_paths, metadata_df):
                if file.run is None:
                    without_run.append(FileWithoutRun(file.filename, NEEDS_SIRIUS))
                else:
                    reused.append(
                        _ReusedRun(
                            file.filename,
                            row_sample_id(file.row),
                            file.run.run_id,
                            stored_metadata(file.row, file.acquisition),
                        )
                    )
            without_run.extend(FileWithoutRun(name, MISSING) for name in missing)
            if without_run and not allow_missing:
                raise ExportError(_files_without_run_message(without_run))
            _require_stored_metadata(session, reused)
            rows, unscored = _write_scores(
                session,
                sorted({file.run_id for file in reused}),
                model_id,
                output,
            )
            return ExportReport(
                calibration_model_id=model_id,
                rows=rows,
                rows_without_evidence_ratio=unscored,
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
    session: Session, run_ids: Sequence[int], calibration_model_id: int, output: Path
) -> tuple[int, int]:
    """Write `run_ids`' rows to `output`; the row count and how many are unscored."""
    selection = {
        # `NULL` keeps the `IN` list valid, and empty, without any run.
        "run_ids": ", ".join(str(run_id) for run_id in run_ids) or "NULL",
        "calibration_model_id": calibration_model_id,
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
    "--calibration-model",
    "calibration_model_id",
    type=int,
    default=None,
    help=(
        "Id of the calibration model whose values to export "
        "(default: the most recently fitted)."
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
    calibration_model_id: int | None,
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
            calibration_model_id=calibration_model_id,
            allow_missing=allow_missing,
        )
    except (
        ConfigError,
        ExportError,
        MetadataError,
        MzmlDirectoryError,
        NoCalibrationModelError,
        OutdatedDatabaseError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(json.dumps(asdict(report)))


if __name__ == "__main__":
    main()
