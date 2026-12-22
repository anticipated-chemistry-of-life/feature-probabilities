"""``annotate``: the field-mzML batch CLI producing the feature-probability table.

Issue #23's happy-path slice (given the shared TOML config (#11), a
directory of new mzML files (``--mzml-dir``), and a metadata CSV or TSV
(``--metadata-csv``; ``.tsv`` files are tab-separated), upserts the batch's
``species``/``extracts`` rows (#17) and runs every mzML file through the
cache-aware SIRIUS pipeline (#19) with ``source_kind='field_mzml'``, the
mzML's peak-picking
(``LcmsSubmissionParameters``) parameters from ``config.sirius.import_params``,
and the just-upserted file's ``extract_id``) plus issue #25's remaining CLI
surface:

- ``--kde-model <path>`` selects the ``kde_models`` row whose
  ``artifact_path`` equals ``<path>``; omitted, it defaults to the most
  recently fitted row (highest ``kde_model_id``). Its artifact is loaded
  once, before any mzML reaches SIRIUS, and must hold a KDE for both
  Ionization modes (an older artifact fails, telling the operator to rerun
  ``fit-kde``). Every processed file's annotations (both freshly run and
  cache-hit) are calibrated via ``calibrate.apply_calibration`` (#24): the
  correct and incorrect density for the file's SIRIUS run's Ionization mode
  are evaluated per annotation and stored as natural-log densities --
  re-pointing ``--kde-model`` at a different, already-fitted pickle for an
  already-processed batch adds a second, coexisting set of
  ``calibration_densities`` rows without any new SIRIUS calls (a pure cache
  hit); re-running with the *same* model overwrites those rows in place
  (`apply_calibration`'s upsert semantics), keeping an unchanged rerun
  idempotent.
- ``--force`` sets the SIRIUS ``JobSubmission.recompute`` field and passes
  ``force=True`` through to `run_cache.get_or_create_run`, bypassing the
  cache lookup for every file.
- A single mzML's SIRIUS-and-calibration failure (any exception raised
  while running, persisting, or scoring it) is caught, recorded into the
  batch's summary, and rolled back in isolation -- `annotate_batch` now
  `commit`s after every file (success or failure) rather than once at the
  end, so an earlier file's successful, already-committed work survives a
  later file's failure. A malformed batch-level input (a missing metadata
  row, a SIRIUS version mismatch) still aborts the whole run immediately,
  before any file is processed. `main` exits non-zero and prints every
  failed file's name and error in the final summary whenever
  `AnnotateSummary.failures` is non-empty.
- ``--export <path>`` writes the batch's feature-probability table -- one
  row per feature-structure-candidate pair from every successfully
  processed file, with its log correct density and log incorrect density, to
  CSV or Parquet
  (selected by ``<path>``'s suffix): the literal deliverable GLOSSARY.md's
  Feature-probability table entry names.
- SIRIUS is shut down after every mzML file (success or failure) and the
  next file that needs it starts a fresh instance (`Sirius.shutdown`).
  SIRIUS 6.5.4 retains heap per analysed feature that only a process exit
  frees, so one long-lived instance grows without bound over a batch.
- Only aligned features of quality ``GOOD`` or ``DECENT``
  (`ANNOTATED_QUALITIES`) are submitted to the SIRIUS analysis job and
  persisted, per SIRIUS's default and the STAR protocol
  (``sirius_protocol/STAR_Protocol_PySirius.md``, step 10).
- Each analysed feature keeps only its ``config.sirius.top_k`` best-ranked
  structure candidates (GLOSSARY.md's Top-k), the same k
  ``generate-groundtruth`` applies, so the densities are only
  evaluated on the candidate population they were fitted on.
- ``--smoke-test`` annotates into the config's ``[smoke_test]`` database,
  taking ``--mzml-dir``, ``--metadata-csv`` and ``--export`` from
  ``[smoke_test]`` unless passed explicitly (the two inputs are otherwise
  required). It rejects ``--db``.
- ``--files-from-metadata`` makes the metadata table the file list: only the
  ``--mzml-dir`` files it names are processed, others are ignored, and every
  named file the directory lacks is reported by name and makes ``main`` exit
  non-zero once the rest is done.
- ``--plan`` writes to stdout, as tab-separated ``filename``/``status`` lines,
  the files without a reusable SIRIUS run (``needs_sirius``) and, with
  ``--files-from-metadata``, the named files the directory lacks
  (``missing``). It never starts SIRIUS, and opens the database read-only,
  or not at all when it doesn't exist yet.

Each mzML's Ionization mode and Instrument type come from its own metadata
row (`metadata.read_acquisition`), so one batch can mix polarities and
instruments: the required ``ionization_mode`` column (exactly ``positive``
or ``negative``), and the required ``instrument_model`` column, resolved to
an Instrument type through the shared `instrument` resolver. Both are
recorded on the file's SIRIUS run, never on its Extract (GLOSSARY.md's
Extract entry). The Instrument type selects the SIRIUS profile the file is
analysed under (`instrument.analysis_params_for_instrument_type`); the
Ionization mode selects the correct and incorrect density that calibrate its Features. A missing or
invalid value raises a `MetadataError` naming the file before that file
reaches SIRIUS, aborting the run just as a missing metadata row does.
"""

from __future__ import annotations

import csv
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import click
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities.calibrate import (
    IncompatibleKdeArtifactError,
    apply_calibration,
    load_kdes,
)
from feature_probabilities.config import (
    DEFAULT_CONFIG_PATH,
    Config,
    ConfigError,
    for_smoke_test,
    load_config,
)
from feature_probabilities.field_run import (
    MzmlDirectoryError,
    field_run_request,
    find_reusable_field_run,
    listed_mzml_files,
    mzml_files,
)
from feature_probabilities.metadata import (
    FILENAME_COLUMN,
    MetadataError,
    find_metadata_row_for_mzml,
    load_metadata_csv,
    read_acquisition,
    upsert_metadata_row,
)
from feature_probabilities.run_cache import RunCacheError, get_or_create_run
from feature_probabilities.schema import (
    Annotation,
    CalibrationDensities,
    Extract,
    Feature,
    KdeModel,
    Molecule,
    SiriusRun,
    UnknownStoredAdductError,
    create_database,
    open_database_read_only,
)
from feature_probabilities.sirius import (
    Sirius,
    SiriusCredentialsError,
    SiriusShutdownError,
    SiriusStartupError,
    SiriusVersionMismatchError,
    SiriusVersionUnavailableError,
    require_matching_sirius_version,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from feature_probabilities.sirius import SiriusInterface

#: `--export` output columns, one row per feature-structure-candidate pair.
_EXPORT_COLUMNS = (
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
)

#: `--export` suffixes this CLI knows how to write, mapped to the
#: `pandas.DataFrame` writer method name that produces them.
_EXPORT_WRITERS = {".csv": "to_csv", ".parquet": "to_parquet"}

#: The header of `--plan`'s tab-separated output.
PLAN_COLUMNS = ("filename", "status")

#: `--plan` status of a file without a reusable SIRIUS run.
PLAN_NEEDS_SIRIUS = "needs_sirius"

#: `--plan` status of a file the metadata table names that `--mzml-dir` lacks.
PLAN_MISSING = "missing"


class AnnotateError(Exception):
    """Raised for an unsupported `--export` file extension."""


class NoKdeModelError(Exception):
    """Raised when `--kde-model` (or its default) can't be resolved to a usable model.

    Either `--kde-model` names a path with no matching `kde_models` row, it
    was omitted and the table has no rows at all -- `fit-kde` hasn't run
    yet -- or the resolved row's artifact lacks a KDE for an Ionization mode,
    e.g. it was fitted before calibration split by Ionization mode.
    """


#: Every error this CLI's `main` treats as a clean, actionable failure
#: rather than a raw traceback.
_CLICK_EXCEPTION_ERRORS = (
    AnnotateError,
    ConfigError,
    MetadataError,
    MzmlDirectoryError,
    NoKdeModelError,
    RunCacheError,
    SiriusCredentialsError,
    SiriusShutdownError,
    SiriusStartupError,
    SiriusVersionMismatchError,
    SiriusVersionUnavailableError,
    UnknownStoredAdductError,
)


@dataclass(frozen=True, slots=True)
class FileFailure:
    """One mzML file whose SIRIUS run or calibration raised, per issue #25.

    `error` is `str(exc)` rather than the exception object itself, so
    `AnnotateSummary` (and anything printing it) stays a plain,
    repr-friendly data value.
    """

    mzml_path: Path
    error: str


@dataclass(frozen=True, slots=True)
class AnnotateSummary:
    """A basic success/failure summary of what one `annotate_batch` call did."""

    files_processed: int
    cache_hits: int
    features_seen: int
    annotations_seen: int
    kde_model_id: int
    calibration_results_seen: int
    failures: tuple[FileFailure, ...] = ()
    missing_files: tuple[str, ...] = ()


def _batch_files(
    mzml_dir: Path, metadata_df: pd.DataFrame, *, files_from_metadata: bool
) -> tuple[list[Path], list[str]]:
    """The mzML files to process, and the named files `mzml_dir` lacks."""
    if files_from_metadata:
        return listed_mzml_files(mzml_dir, metadata_df)
    return mzml_files(mzml_dir), []


def plan_batch(
    config: Config,
    *,
    mzml_dir: Path,
    metadata_csv: Path,
    files_from_metadata: bool = False,
) -> list[tuple[str, str]]:
    """The `(filename, status)` rows `--plan` prints, without changing anything.

    One `PLAN_NEEDS_SIRIUS` row per file `annotate_batch` would run SIRIUS
    on, then one `PLAN_MISSING` row per file the metadata table names that
    `mzml_dir` lacks. `filename` is the file's `filename` value in the table.

    Raises:
        MzmlDirectoryError: `mzml_dir` doesn't exist or isn't a directory.
        MetadataError: as `annotate_batch`.
    """
    metadata_df = load_metadata_csv(metadata_csv)
    mzml_paths, missing = _batch_files(
        mzml_dir, metadata_df, files_from_metadata=files_from_metadata
    )
    engine = (
        open_database_read_only(config.db_path)
        if Path(config.db_path).is_file()
        else None
    )
    rows: list[tuple[str, str]] = []
    try:
        with Session(engine) as session:
            for mzml_path in mzml_paths:
                row = find_metadata_row_for_mzml(metadata_df, mzml_path)
                acquisition = read_acquisition(row, mzml_path)
                if (
                    engine is None
                    or find_reusable_field_run(session, config, mzml_path, acquisition)
                    is None
                ):
                    rows.append((row[FILENAME_COLUMN].strip(), PLAN_NEEDS_SIRIUS))
    finally:
        if engine is not None:
            engine.dispose()
    rows.extend((name, PLAN_MISSING) for name in missing)
    return rows


def _resolve_kde_model(
    session: Session, kde_model_path: Path | None, *, fit_kde_command: str
) -> KdeModel:
    """The `kde_models` row `--kde-model` selects, or the most recently fitted one.

    "Most recently fitted" is the highest `kde_model_id` -- the same
    monotonic-sequence idiom `run_cache._find_matching_run` uses for "most
    recent", rather than `fitted_at`, which two rows inserted in the same
    test/batch can tie on at DuckDB's `now()` resolution.

    Raises:
        NoKdeModelError: `kde_model_path` matches no `kde_models.artifact_path`,
            or (when omitted) the table has zero rows.
    """
    if kde_model_path is not None:
        kde_model = session.scalars(
            select(KdeModel).where(KdeModel.artifact_path == str(kde_model_path))
        ).one_or_none()
        if kde_model is None:
            raise NoKdeModelError(
                f"No kde_models row found with artifact_path={str(kde_model_path)!r}. "
                "Pass the exact path a fit-kde run printed."
            )
        return kde_model

    kde_model = session.scalars(
        select(KdeModel).order_by(KdeModel.kde_model_id.desc())
    ).first()
    if kde_model is None:
        raise NoKdeModelError(
            f"No kde_models row found. Run {fit_kde_command} first, or pass "
            "--kde-model explicitly."
        )
    return kde_model


def _export_rows(
    session: Session, run_ids: Sequence[int], kde_model_id: int
) -> pd.DataFrame:
    """Every processed `run_ids` annotation, joined into one export row each.

    Inner-joins `calibration_densities` on `kde_model_id`: every annotation
    `annotate_batch` processes this run was just calibrated against exactly
    that model (`apply_calibration` covers the whole `result.annotations`
    set, cache hit or not), so no annotation is dropped by the join.
    """
    if not run_ids:
        return pd.DataFrame(columns=_EXPORT_COLUMNS)

    stmt = (
        select(
            Annotation.annotation_id,
            Feature.feature_id,
            Feature.external_feature_id,
            Extract.sample_id,
            Feature.ion_mass,
            Molecule.molecule_id,
            Molecule.inchikey,
            Molecule.smiles,
            Annotation.csi_score,
            Annotation.rank,
            Annotation.adduct,
            CalibrationDensities.log_correct_density,
            CalibrationDensities.log_incorrect_density,
        )
        .join(Feature, Annotation.feature_id == Feature.feature_id)
        .join(SiriusRun, Feature.run_id == SiriusRun.run_id)
        .join(Extract, SiriusRun.extract_id == Extract.extract_id)
        .join(Molecule, Annotation.molecule_id == Molecule.molecule_id)
        .join(
            CalibrationDensities,
            (CalibrationDensities.annotation_id == Annotation.annotation_id)
            & (CalibrationDensities.kde_model_id == kde_model_id),
        )
        .where(Feature.run_id.in_(run_ids))
        .order_by(Feature.feature_id, Annotation.annotation_id)
    )
    rows = session.execute(stmt).all()
    return pd.DataFrame(rows, columns=_EXPORT_COLUMNS)


def _export_writer_name(export_path: Path) -> str:
    """The `pandas.DataFrame` writer method name for `export_path`'s suffix.

    Raises:
        AnnotateError: `export_path`'s suffix isn't `.csv` or `.parquet`.
    """
    writer_name = _EXPORT_WRITERS.get(export_path.suffix.lower())
    if writer_name is None:
        raise AnnotateError(
            f"Unsupported --export file extension: {export_path.suffix!r} "
            f"(expected one of {sorted(_EXPORT_WRITERS)})"
        )
    return writer_name


def _write_export(df: pd.DataFrame, export_path: Path, writer_name: str) -> None:
    """Write `df` to `export_path` via its already-resolved `writer_name`."""
    export_path.parent.mkdir(parents=True, exist_ok=True)
    getattr(df, writer_name)(export_path, index=False)


def annotate_batch(
    session: Session,
    sirius: SiriusInterface,
    config: Config,
    *,
    mzml_dir: Path,
    metadata_csv: Path,
    work_dir: Path,
    kde_model_path: Path | None = None,
    force: bool = False,
    export_path: Path | None = None,
    fit_kde_command: str = "fit-kde",
    files_from_metadata: bool = False,
) -> AnnotateSummary:
    """Upsert `metadata_csv` and run every `mzml_dir` file through cache-aware SIRIUS.

    With `files_from_metadata`, only the files `metadata_csv` names are run,
    and those `mzml_dir` lacks are returned as `missing_files`.

    Resolves the `kde_models` row to apply (`_resolve_kde_model`) and loads
    its per-Ionization-mode KDEs once, up front. For each mzML file
    (processed in sorted-by-name order): looks up its metadata row by the
    table's `filename` column (`find_metadata_row_for_mzml`), reads its
    Ionization mode and Instrument type from that row (`read_acquisition`),
    upserts the corresponding `species`/`extracts` rows
    (`upsert_metadata_row`), runs it through `run_cache.get_or_create_run`
    with `source_kind='field_mzml'`, `force=force`, the just-upserted row's
    `extract_id`, both acquisition values, `config.sirius.import_params`, and
    `config.sirius.analysis_params` under the Instrument type's SIRIUS
    profile (with `JobSubmission.recompute` also set from `force`), then
    calibrates every one of its annotations (`apply_calibration`) with the
    resolved model's correct and incorrect density for that Ionization mode.

    `commit`s `session` after every file -- on success, so an earlier
    file's work survives a later file's failure; on failure, `rollback`s
    first, then records a `FileFailure` and moves on to the next file
    rather than aborting the whole batch. Either way `sirius` is shut down
    after the file, freeing the heap SIRIUS never releases on its own. Only
    errors raised *before* any file is processed (SIRIUS version mismatch,
    an unresolvable `--kde-model` or incompatible KDE artifact), a file's
    missing metadata row or invalid acquisition value, or a shutdown
    propagate out of this function.
    If `export_path` is given, writes the feature-probability table for
    every successfully processed file once the batch finishes.
    `fit_kde_command` is the command a missing-KDE error tells the operator
    to run.

    Raises:
        SiriusVersionMismatchError: the installed SIRIUS version doesn't
            match `config.required_sirius_version`.
        NoKdeModelError: `kde_model_path` doesn't resolve to a `kde_models`
            row, or its artifact is incompatible (a mode lacks a KDE, or a
            density is not over CSI:FingerID score alone).
        MzmlDirectoryError: `mzml_dir` doesn't exist or isn't a directory.
        AnnotateError: `export_path`'s extension is unsupported.
        MetadataError: `metadata_csv` is malformed, or an mzML file has no
            matching metadata row, or its row lacks a valid
            `ionization_mode` or a known `instrument_model`.
        SiriusShutdownError: SIRIUS didn't exit after a file.
    """
    require_matching_sirius_version(sirius, config.required_sirius_version)
    kde_model = _resolve_kde_model(
        session, kde_model_path, fit_kde_command=fit_kde_command
    )
    try:
        densities = load_kdes(kde_model.artifact_path)
    except IncompatibleKdeArtifactError as exc:
        raise NoKdeModelError(
            f"{exc} Rerun {fit_kde_command} to fit a correct and an "
            "incorrect density per Ionization mode over CSI:FingerID score."
        ) from exc
    export_writer_name = (
        _export_writer_name(export_path) if export_path is not None else None
    )

    metadata_df = load_metadata_csv(metadata_csv)
    mzml_paths, missing_files = _batch_files(
        mzml_dir, metadata_df, files_from_metadata=files_from_metadata
    )

    files_processed = 0
    cache_hits = 0
    features_seen = 0
    annotations_seen = 0
    calibration_results_seen = 0
    processed_run_ids: list[int] = []
    failures: list[FileFailure] = []
    for mzml_path in mzml_paths:
        row = find_metadata_row_for_mzml(metadata_df, mzml_path)
        acquisition = read_acquisition(row, mzml_path)
        extract = upsert_metadata_row(session, row, csv_path=metadata_csv)

        request = field_run_request(
            config,
            mzml_path,
            acquisition,
            work_dir=work_dir,
            extract_id=extract.extract_id,
            recompute=force,
        )
        try:
            result = get_or_create_run(session, sirius, request, force=force)
            calibration_summary = apply_calibration(
                session,
                densities,
                kde_model.kde_model_id,
                annotation_ids=[
                    annotation.annotation_id for annotation in result.annotations
                ],
            )
            session.commit()
        except Exception as exc:  # noqa: BLE001 -- one bad file must not abort the batch
            session.rollback()
            failures.append(FileFailure(mzml_path=mzml_path, error=str(exc)))
            continue
        finally:
            sirius.shutdown()

        files_processed += 1
        cache_hits += 1 if result.from_cache else 0
        features_seen += len(result.features)
        annotations_seen += len(result.annotations)
        calibration_results_seen += calibration_summary.annotations_calibrated
        processed_run_ids.append(result.run.run_id)

    if (
        export_path is not None and export_writer_name is not None
    ):  # narrows for type-checkers
        _write_export(
            _export_rows(session, processed_run_ids, kde_model.kde_model_id),
            export_path,
            export_writer_name,
        )

    return AnnotateSummary(
        files_processed=files_processed,
        cache_hits=cache_hits,
        features_seen=features_seen,
        annotations_seen=annotations_seen,
        kde_model_id=kde_model.kde_model_id,
        calibration_results_seen=calibration_results_seen,
        failures=tuple(failures),
        missing_files=tuple(missing_files),
    )


def _format_summary(summary: AnnotateSummary) -> str:
    newly_run = summary.files_processed - summary.cache_hits
    lines = [
        (
            f"annotate: processed {summary.files_processed} mzML file(s) "
            f"({summary.cache_hits} cache hit(s), {newly_run} newly run), covering "
            f"{summary.features_seen} feature(s), {summary.annotations_seen} "
            f"annotation(s), and {summary.calibration_results_seen} calibration "
            f"result(s) from kde_models row {summary.kde_model_id}."
        )
    ]
    if summary.failures:
        lines.append(f"{len(summary.failures)} file(s) FAILED:")
        lines.extend(
            f"  - {failure.mzml_path.name}: {failure.error}"
            for failure in summary.failures
        )
    if summary.missing_files:
        lines.append(
            f"{len(summary.missing_files)} file(s) named in the metadata table "
            "MISSING from --mzml-dir:"
        )
        lines.extend(f"  - {name}" for name in summary.missing_files)
    return "\n".join(lines)


def _write_plan(rows: Sequence[tuple[str, str]]) -> None:
    """Write `--plan`'s header and rows to stdout, tab-separated."""
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(PLAN_COLUMNS)
    writer.writerows(rows)


def _required_inputs(
    mzml_dir: Path | None, metadata_csv: Path | None
) -> tuple[Path, Path]:
    """The batch's two input options, or a usage error naming every missing one.

    Raises:
        click.UsageError: either is `None`.
    """
    if mzml_dir is None or metadata_csv is None:
        missing = [
            option
            for option, value in (
                ("--mzml-dir", mzml_dir),
                ("--metadata-csv", metadata_csv),
            )
            if value is None
        ]
        raise click.UsageError(f"Missing option(s): {', '.join(missing)}.")
    return mzml_dir, metadata_csv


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
    help="Override the config's db_path.",
)
@click.option(
    "--mzml-dir",
    "mzml_dir",
    type=click.Path(path_type=Path),
    required=False,
    help="Directory of new mzML files to process (--smoke-test default: config).",
)
@click.option(
    "--metadata-csv",
    "metadata_csv",
    type=click.Path(path_type=Path),
    required=False,
    help=(
        "CSV (or tab-separated .tsv) with one row per mzML: species/extract "
        "metadata to upsert, keyed by sample_id, plus the file's "
        "ionization_mode and instrument_model (--smoke-test default: config)."
    ),
)
@click.option(
    "--kde-model",
    "kde_model_path",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Path of the fitted kde_models pickle to apply (default: the most "
        "recently fitted row)."
    ),
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help=(
        "Bypass the sirius_runs cache and set JobSubmission.recompute so "
        "every file is recomputed by SIRIUS."
    ),
)
@click.option(
    "--export",
    "export_path",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Write the batch's feature-probability table (.csv or .parquet) "
        "for every successfully processed file (--smoke-test default: config)."
    ),
)
@click.option(
    "--smoke-test",
    "smoke_test",
    is_flag=True,
    default=False,
    help=(
        "Annotate into the config's [smoke_test] database, defaulting every "
        "input and the export to its [smoke_test] values."
    ),
)
@click.option(
    "--files-from-metadata",
    "files_from_metadata",
    is_flag=True,
    default=False,
    help=(
        "Process only the --mzml-dir files the metadata table names, and "
        "report every named file the directory lacks."
    ),
)
@click.option(
    "--plan",
    is_flag=True,
    default=False,
    help=(
        "Only list, tab-separated on stdout, the files without a reusable "
        "SIRIUS run (and, with --files-from-metadata, those missing from "
        "--mzml-dir). Starts no SIRIUS and changes nothing."
    ),
)
def main(
    config_path: Path | None,
    db_path: str | None,
    mzml_dir: Path | None,
    metadata_csv: Path | None,
    kde_model_path: Path | None,
    force: bool,
    export_path: Path | None,
    smoke_test: bool,
    files_from_metadata: bool,
    plan: bool,
) -> None:
    """Upsert batch metadata, run new mzML files through cache-aware SIRIUS, and calibrate."""
    if smoke_test and db_path is not None:
        raise click.UsageError("--smoke-test cannot be combined with --db.")
    if plan:
        for option, given in (
            ("--force", force),
            ("--export", export_path is not None),
            ("--kde-model", kde_model_path is not None),
        ):
            if given:
                raise click.UsageError(f"--plan cannot be combined with {option}.")
    if not smoke_test:
        # Fail on a missing input before touching the config; --smoke-test
        # can only fill its defaults in once the config is loaded.
        _required_inputs(mzml_dir, metadata_csv)
    try:
        config = load_config(
            config_path if config_path is not None else DEFAULT_CONFIG_PATH,
            overrides={"db_path": db_path},
        )
        fit_kde_command = "fit-kde"
        if smoke_test:
            config, smoke_test_config = for_smoke_test(config)
            mzml_dir = mzml_dir or Path(smoke_test_config.mzml_dir)
            metadata_csv = metadata_csv or Path(smoke_test_config.metadata_csv)
            export_path = export_path or Path(smoke_test_config.export_path)
            fit_kde_command = "fit-kde --smoke-test"
        mzml_dir, metadata_csv = _required_inputs(mzml_dir, metadata_csv)
        if plan:
            _write_plan(
                plan_batch(
                    config,
                    mzml_dir=mzml_dir,
                    metadata_csv=metadata_csv,
                    files_from_metadata=files_from_metadata,
                )
            )
            return
        engine = create_database(config.db_path)
        try:
            sirius = Sirius(headless=True)
            try:
                with (
                    tempfile.TemporaryDirectory(prefix="annotate-") as tmp,
                    Session(engine) as session,
                ):
                    summary = annotate_batch(
                        session,
                        sirius,
                        config,
                        mzml_dir=mzml_dir,
                        metadata_csv=metadata_csv,
                        work_dir=Path(tmp),
                        kde_model_path=kde_model_path,
                        force=force,
                        export_path=export_path,
                        fit_kde_command=fit_kde_command,
                        files_from_metadata=files_from_metadata,
                    )
            finally:
                # Covers runs that end before or without a per-file
                # shutdown (no files, a metadata/version error, Ctrl-C);
                # a no-op when the last file already shut SIRIUS down.
                sirius.shutdown()
        finally:
            engine.dispose()
    except _CLICK_EXCEPTION_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(_format_summary(summary))
    if summary.failures or summary.missing_files:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
