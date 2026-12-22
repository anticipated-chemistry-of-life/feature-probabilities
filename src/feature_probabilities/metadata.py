"""Species/extract metadata upsert, and per-file acquisition, from a user-supplied CSV or TSV.

`annotate` always requires and upserts a metadata CSV on every invocation
(issue #9's user story 17) rather than needing a separate one-time ingestion
step -- there is no dedicated ingestion executable (issue #9's Out of Scope).
This module never talks to SIRIUS: it only touches the `species`/`extracts`
tables (`schema.py`) via a real SQLAlchemy `Session`, and resolves each
mzML's acquisition through the pure `instrument` resolver.

The table is comma-separated, or tab-separated when its filename ends in
`.tsv` (case-insensitive). Its columns map onto the two tables as follows:

- `sample_id` (required) -- the upsert key, `extracts.sample_id`. An
  arbitrary identifier, unrelated to any mzML filename.
- `filename` (required by `annotate`) -- the mzML file this row describes,
  matched against each input mzML by stem (see `find_metadata_row_for_mzml`).
  Not stored: it identifies a file, not an extract.
- `ionization_mode`, `instrument_model` (required by `annotate`) -- the
  mzML's Ionization mode and the instrument model its Instrument type is
  resolved from (see `read_acquisition`). Not stored on the Extract: they
  describe one acquisition, which lives on its SIRIUS run (GLOSSARY.md's
  Extract), so one Extract can be acquired in both modes or on several
  instruments.
- `taxon_scientific_name` (required) -- `species.taxon_scientific_name`, the species upsert key.
- `ncbi_taxid`, `family` (optional) -- the rest of `species`.
- `organ` (optional) -- `extracts.organ`.
- every other column -- captured verbatim into `extracts.extra_metadata`
  rather than requiring a fixed schema, per issue #17's "any additional
  columns" requirement.

Two entry points cover the two ways later tickets consume this module:
`upsert_metadata_csv` upserts every row in one pass (this ticket's own
acceptance criteria), and `find_metadata_row_for_mzml` + `read_acquisition`
+ `upsert_metadata_row` together let `annotate` (#23) look up, validate,
and upsert just the one row a given mzML file needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from sqlalchemy import select

from feature_probabilities.instrument import (
    UnknownInstrumentError,
    resolve_instrument_type,
)
from feature_probabilities.kde import IONIZATION_MODES
from feature_probabilities.schema import Extract, Species

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from feature_probabilities.instrument import InstrumentType

#: The upsert key column, `extracts.sample_id`.
SAMPLE_ID_COLUMN = "sample_id"

#: The column naming the mzML file a row describes; `annotate`'s lookup key.
FILENAME_COLUMN = "filename"

#: The column naming an mzML's Ionization mode: exactly `positive` or
#: `negative`.
IONIZATION_MODE_COLUMN = "ionization_mode"

#: The column naming an mzML's instrument model, e.g. `LC-MS QExactive Plus`,
#: resolved to its Instrument type through the shared instrument resolver.
INSTRUMENT_MODEL_COLUMN = "instrument_model"

#: Columns describing one mzML's acquisition, which `annotate` requires and
#: records on the SIRIUS run rather than the Extract.
ACQUISITION_COLUMNS = (IONIZATION_MODE_COLUMN, INSTRUMENT_MODEL_COLUMN)

#: Columns that map directly onto `species` columns (besides the species
#: upsert key, `taxon_scientific_name`, which is also required -- see `REQUIRED_COLUMNS`).
SPECIES_COLUMNS = ("taxon_scientific_name", "ncbi_taxid", "family")

#: Columns that map directly onto `extracts` columns, besides
#: `SAMPLE_ID_COLUMN` itself.
EXTRACT_COLUMNS = ("organ",)

#: Every column with a fixed destination. Anything else in the CSV lands in
#: `extracts.extra_metadata` instead of requiring a fixed schema.
PINNED_COLUMNS = (
    SAMPLE_ID_COLUMN,
    FILENAME_COLUMN,
    *ACQUISITION_COLUMNS,
    *SPECIES_COLUMNS,
    *EXTRACT_COLUMNS,
)

#: Columns a row must carry a non-blank value for; anything else is optional.
REQUIRED_COLUMNS = (SAMPLE_ID_COLUMN, "taxon_scientific_name")

#: Filename suffixes (lowercased) read as tab-separated; anything else is CSV.
TSV_SUFFIXES = frozenset({".tsv"})


class MetadataError(Exception):
    """Raised when a metadata CSV is malformed, or a row can't be upserted or found."""


def _clean(value: object) -> str | None:
    """Normalize a raw CSV cell: blank/NaN becomes `None`, else a stripped string."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _parse_optional_int(
    value: str | None, *, column: str, sample_id: str, csv_path: Path
) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise MetadataError(
            f"Metadata CSV {csv_path}: sample_id={sample_id!r} has a "
            f"non-integer '{column}' value: {value!r}"
        ) from exc


def _extra_metadata(row: pd.Series) -> dict[str, str] | None:
    """Every non-pinned column's non-blank value, keyed by column name."""
    extra = {
        column: value
        for column in row.index
        if column not in PINNED_COLUMNS
        if (value := _clean(row[column])) is not None
    }
    return extra or None


def load_metadata_csv(csv_path: Path | str) -> pd.DataFrame:
    """Parse a metadata CSV/TSV, validating that every required column is present.

    The delimiter is chosen by suffix: tab for `TSV_SUFFIXES`, comma otherwise.
    Every cell is read as a string (rather than pandas' inferred numeric/bool
    dtypes) so extra columns land in `extra_metadata` exactly as written and
    `ncbi_taxid` parsing stays this module's own, explicit responsibility.

    Raises:
        MetadataError: `csv_path` doesn't exist, or the table is missing one of
            `REQUIRED_COLUMNS`.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise MetadataError(f"Metadata CSV not found: {path}")

    sep = "\t" if path.suffix.lower() in TSV_SUFFIXES else ","
    df = pd.read_csv(path, dtype=str, sep=sep)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise MetadataError(
            f"Metadata CSV {path} is missing required column(s): {', '.join(missing)}"
        )
    return df


def _row_stem(filename: object) -> str | None:
    """The stem a `filename` cell names its mzML file by; `None` when blank."""
    name = _clean(filename)
    return None if name is None else Path(name).stem


def listed_mzml_filenames(df: pd.DataFrame) -> dict[str, str]:
    """Every mzML file the table names: its stem to its `filename` value.

    Rows with a blank `filename` name no file.

    Raises:
        MetadataError: the table has no `filename` column.
    """
    if FILENAME_COLUMN not in df.columns:
        raise MetadataError(
            f"Metadata table has no '{FILENAME_COLUMN}' column, needed to list "
            "its mzML files"
        )
    return {
        stem: name
        for value in df[FILENAME_COLUMN]
        if (name := _clean(value)) is not None
        if (stem := _row_stem(name)) is not None
    }


def find_metadata_row_for_mzml(
    df: pd.DataFrame, mzml_filename: str | Path
) -> pd.Series:
    """Find the metadata row describing `mzml_filename`, matched by `filename`.

    Compares stems -- names without directory or extension -- so a row's
    `filename` of `"run_001.mzML"`, `"run_001.raw"` or `"data/run_001.mzML"`
    all match the input file `"some/dir/run_001.mzML"`. `sample_id` plays no
    part in matching.

    Raises:
        MetadataError: the table has no `filename` column, no row's
            `filename` matches, or more than one does (an ambiguous table,
            which would otherwise silently pick one).
    """
    if FILENAME_COLUMN not in df.columns:
        raise MetadataError(
            f"Metadata table has no '{FILENAME_COLUMN}' column, needed to match "
            f"mzML file {str(mzml_filename)!r} to its row"
        )
    stem = Path(mzml_filename).stem
    row_stems = df[FILENAME_COLUMN].map(_row_stem)
    matches = df.index[row_stems == stem]
    if len(matches) == 0:
        raise MetadataError(
            f"No metadata row found for mzML file {str(mzml_filename)!r} "
            f"(expected a row whose {FILENAME_COLUMN} has stem {stem!r})"
        )
    if len(matches) > 1:
        raise MetadataError(
            f"Metadata table has {len(matches)} rows whose {FILENAME_COLUMN} has "
            f"stem {stem!r}; expected exactly one for mzML file "
            f"{str(mzml_filename)!r}"
        )
    return df.loc[matches[0]]


@dataclass(frozen=True, slots=True)
class Acquisition:
    """How one mzML was acquired, as its SIRIUS run records it."""

    ionization_mode: str
    instrument_type: InstrumentType


def _required_acquisition_value(
    row: pd.Series, column: str, *, mzml_name: str, expected: str
) -> str:
    if column not in row.index:
        raise MetadataError(
            f"Metadata table has no '{column}' column, needed for mzML file "
            f"{mzml_name!r}"
        )
    value = _clean(row[column])
    if value is None:
        raise MetadataError(
            f"Metadata row for mzML file {mzml_name!r} has no '{column}' value "
            f"(expected {expected})"
        )
    return value


def read_acquisition(row: pd.Series, mzml_filename: str | Path) -> Acquisition:
    """The Ionization mode and Instrument type `row` gives the mzML `mzml_filename`.

    `row` is the mzML's metadata row (`find_metadata_row_for_mzml`). Values
    are stripped like every other cell; `ionization_mode` must then be
    exactly `positive` or `negative`, and `instrument_model` must resolve
    through `instrument.resolve_instrument_type`.

    Raises:
        MetadataError: the table lacks either column, or `row`'s
            `ionization_mode` is blank or not exactly `positive`/`negative`,
            or its `instrument_model` is blank or names no known Instrument
            type. The message names `mzml_filename`, and the raw value when
            there is one.
    """
    mzml_name = Path(mzml_filename).name
    expected_modes = " or ".join(repr(mode) for mode in IONIZATION_MODES)
    ionization_mode = _required_acquisition_value(
        row, IONIZATION_MODE_COLUMN, mzml_name=mzml_name, expected=expected_modes
    )
    if ionization_mode not in IONIZATION_MODES:
        raise MetadataError(
            f"Metadata row for mzML file {mzml_name!r} has "
            f"{IONIZATION_MODE_COLUMN} {ionization_mode!r} (expected exactly "
            f"{expected_modes})"
        )
    instrument_model = _required_acquisition_value(
        row,
        INSTRUMENT_MODEL_COLUMN,
        mzml_name=mzml_name,
        expected="an instrument model, e.g. 'LC-MS QExactive Plus'",
    )
    try:
        instrument_type = resolve_instrument_type(instrument_model)
    except UnknownInstrumentError as exc:
        raise MetadataError(
            f"Metadata row for mzML file {mzml_name!r} has "
            f"{INSTRUMENT_MODEL_COLUMN} {instrument_model!r}: {exc}"
        ) from exc
    return Acquisition(ionization_mode=ionization_mode, instrument_type=instrument_type)


def stored_metadata(row: pd.Series, acquisition: Acquisition) -> dict[str, str | None]:
    """What the database holds of a file after `annotate` ran SIRIUS on `row`.

    The keys are those of the `export-scores` columns. `upsert_metadata_row`
    stores the species and the extraction method; the SIRIUS run stores the
    acquisition.
    """
    return {
        "species": _clean(row.get("taxon_scientific_name")),
        "ionization_mode": acquisition.ionization_mode,
        "instrument_type": acquisition.instrument_type,
        "extraction_method": (_extra_metadata(row) or {}).get("extraction_method"),
    }


def row_sample_id(row: pd.Series) -> str | None:
    """The `sample_id` `upsert_metadata_row` files `row`'s Extract under."""
    return _clean(row.get(SAMPLE_ID_COLUMN))


def _get_or_create[T: (Species, Extract)](
    session: Session, model: type[T], **filters: str
) -> T:
    """Fetch the row matching `filters`, or insert-and-return a fresh one.

    Generic over `Species`/`Extract`: both are upserted by looking up on
    their unique key (`taxon_scientific_name`/`sample_id` respectively) and creating
    a new row only on a miss -- the shared shape both `_upsert_species` and
    `_upsert_extract` build on.
    """
    existing = session.scalars(select(model).filter_by(**filters)).one_or_none()
    if existing is not None:
        return existing
    created = model(**filters)
    session.add(created)
    return created


def _upsert_species(
    session: Session,
    taxon_scientific_name: str,
    row: pd.Series,
    *,
    sample_id: str,
    csv_path: Path,
) -> Species:
    species = _get_or_create(
        session, Species, taxon_scientific_name=taxon_scientific_name
    )
    species.ncbi_taxid = _parse_optional_int(
        _clean(row.get("ncbi_taxid")),
        column="ncbi_taxid",
        sample_id=sample_id,
        csv_path=csv_path,
    )
    species.family = _clean(row.get("family"))
    session.flush()
    return species


def _upsert_extract(
    session: Session, sample_id: str, species: Species, row: pd.Series
) -> Extract:
    extract = _get_or_create(session, Extract, sample_id=sample_id)
    extract.species_id = species.species_id
    extract.organ = _clean(row.get("organ"))
    extract.extra_metadata = _extra_metadata(row)
    session.flush()
    return extract


def upsert_metadata_row(
    session: Session, row: pd.Series, *, csv_path: Path | str = "<metadata row>"
) -> Extract:
    """Upsert one metadata row's `species`/`extracts` rows, keyed by `sample_id`.

    Inserts if no row with this `sample_id` (resp. `taxon_scientific_name`) exists
    yet; otherwise updates the existing row in place -- re-running with
    unchanged row content is a no-op, and a changed value overwrites the
    existing row rather than inserting a second one.

    `csv_path` is used only to make error messages actionable; pass it when
    calling this directly (e.g. `annotate` looking up one row via
    `find_metadata_row_for_mzml`) so a bad row still names its source file.

    Raises:
        MetadataError: the row has no `sample_id`, no `taxon_scientific_name` (so it
            can't be resolved to a `species` row), or an unparseable
            `ncbi_taxid`.
    """
    path = Path(csv_path)
    sample_id = row_sample_id(row)
    if sample_id is None:
        raise MetadataError(
            f"Metadata CSV {path}: row {int(row.name) + 2} is missing a "
            f"'{SAMPLE_ID_COLUMN}'"
        )

    taxon_scientific_name = _clean(row.get("taxon_scientific_name"))
    if taxon_scientific_name is None:
        raise MetadataError(
            f"Metadata CSV {path}: sample_id={sample_id!r} has no 'taxon_scientific_name', "
            f"so it can't be resolved to a species row"
        )

    species = _upsert_species(
        session, taxon_scientific_name, row, sample_id=sample_id, csv_path=path
    )
    return _upsert_extract(session, sample_id, species, row)


def upsert_metadata_csv(session: Session, csv_path: Path | str) -> list[Extract]:
    """Load `csv_path` and upsert every row's `species`/`extracts` rows.

    Raises:
        MetadataError: propagated from `load_metadata_csv` or
            `upsert_metadata_row` -- the first invalid row aborts the whole
            upsert (rows before it remain flushed on `session`, but nothing
            is committed here; callers control the transaction).
    """
    path = Path(csv_path)
    df = load_metadata_csv(path)
    return [
        upsert_metadata_row(session, row, csv_path=path) for _, row in df.iterrows()
    ]
