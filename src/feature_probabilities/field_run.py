"""Which mzML files a command works on, and which SIRIUS run each of them reuses.

Shared by every command that reads a directory of field mzML files with their
metadata table, so that all of them agree on the file list and on the SIRIUS
caching key of a field run. Nothing here starts SIRIUS or writes to the
database.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import PySirius
from PySirius import DataQuality, LcmsSubmissionParameters

from feature_probabilities.instrument import analysis_params_for_instrument_type
from feature_probabilities.metadata import (
    FILENAME_COLUMN,
    find_metadata_row_for_mzml,
    listed_mzml_filenames,
    read_acquisition,
)
from feature_probabilities.run_cache import SiriusRunRequest, find_reusable_run
from feature_probabilities.schema import SOURCE_KIND_FIELD_MZML

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import pandas as pd
    from sqlalchemy.orm import Session

    from feature_probabilities.config import Config
    from feature_probabilities.metadata import Acquisition
    from feature_probabilities.schema import SiriusRun

#: Case-insensitive file extension identifying an mzML file in `--mzml-dir`.
_MZML_SUFFIX = ".mzml"

#: Aligned-feature qualities a field mzML run annotates. SIRIUS's own default
#: (its GUI offers no other choice), followed by the STAR protocol: `BAD` and
#: `LOWEST` features are mostly noise and rarely annotatable, and
#: `NOT_APPLICABLE` never occurs for a peak-picked mzML import.
ANNOTATED_QUALITIES = frozenset({DataQuality.GOOD, DataQuality.DECENT})


#: Status of a file without a reusable SIRIUS run.
NEEDS_SIRIUS = "needs_sirius"

#: Status of a file the metadata table names that the mzML directory lacks.
MISSING = "missing"


class MzmlDirectoryError(Exception):
    """Raised when the mzML directory doesn't exist or isn't a directory."""


def mzml_files(mzml_dir: Path) -> list[Path]:
    """Every mzML file of `mzml_dir`, sorted by name for a deterministic order.

    Raises:
        MzmlDirectoryError: `mzml_dir` doesn't exist or isn't a directory.
    """
    if not mzml_dir.is_dir():
        raise MzmlDirectoryError(f"mzML directory not found: {mzml_dir}")
    return sorted(
        (
            path
            for path in mzml_dir.iterdir()
            if path.is_file() and path.suffix.lower() == _MZML_SUFFIX
        ),
        key=lambda path: path.name,
    )


def listed_mzml_files(
    mzml_dir: Path, metadata_df: pd.DataFrame
) -> tuple[list[Path], list[str]]:
    """The mzML files of `mzml_dir` the metadata table names, and the names it lacks.

    Files are matched by stem, as `metadata.find_metadata_row_for_mzml` does.
    The first list is sorted like `mzml_files`; the second holds, sorted, the
    table's `filename` value of every named file `mzml_dir` doesn't hold.

    Raises:
        MzmlDirectoryError: `mzml_dir` doesn't exist or isn't a directory.
        MetadataError: the table has no `filename` column.
    """
    listed = listed_mzml_filenames(metadata_df)
    present = [path for path in mzml_files(mzml_dir) if path.stem in listed]
    found = {path.stem for path in present}
    return present, sorted(name for stem, name in listed.items() if stem not in found)


def field_run_request(
    config: Config,
    mzml_path: Path,
    acquisition: Acquisition,
    *,
    work_dir: Path = Path(),
    extract_id: int | None = None,
    recompute: bool = False,
) -> SiriusRunRequest:
    """The SIRIUS run of one field mzML under the current settings.

    `work_dir`, `extract_id` and `recompute` only matter when SIRIUS runs;
    none of them is part of the caching key.
    """
    return SiriusRunRequest(
        input_file=mzml_path,
        project_path=work_dir / "projects" / mzml_path.stem,
        source_kind=SOURCE_KIND_FIELD_MZML,
        extract_id=extract_id,
        import_params=LcmsSubmissionParameters(**config.sirius.import_params),
        analysis_params=analysis_params_for_instrument_type(
            config.sirius.analysis_params,
            acquisition.instrument_type,
            recompute=recompute,
        ),
        sirius_version=config.required_sirius_version,
        pysirius_client_version=PySirius.__version__,
        ionization_mode=acquisition.ionization_mode,
        instrument_type=acquisition.instrument_type,
        annotated_qualities=ANNOTATED_QUALITIES,
        top_k=config.sirius.top_k,
    )


def find_reusable_field_run(
    session: Session, config: Config, mzml_path: Path, acquisition: Acquisition
) -> SiriusRun | None:
    """The stored SIRIUS run `annotate` would reuse for `mzml_path`, if any.

    The caching key depends on the file's bytes and the settings, not on
    the directory the file is in.
    """
    return find_reusable_run(session, field_run_request(config, mzml_path, acquisition))


class FieldFile(NamedTuple):
    """One mzML of a batch: its metadata row and the run it would reuse."""

    filename: str
    row: pd.Series
    acquisition: Acquisition
    run: SiriusRun | None


def reusable_field_runs(
    session: Session | None,
    config: Config,
    mzml_paths: Sequence[Path],
    metadata_df: pd.DataFrame,
) -> Iterator[FieldFile]:
    """Each file of `mzml_paths`, with its row and the run it would reuse.

    `filename` is the file's `filename` value in the table.

    Every file's metadata row is read and validated, in `mzml_paths` order,
    also without a `session` (no database yet), where no file has a run.

    Raises:
        MetadataError: a file has no single metadata row, or its row lacks a
            valid `ionization_mode` or a known `instrument_model`.
    """
    for mzml_path in mzml_paths:
        row = find_metadata_row_for_mzml(metadata_df, mzml_path)
        acquisition = read_acquisition(row, mzml_path)
        run = (
            None
            if session is None
            else find_reusable_field_run(session, config, mzml_path, acquisition)
        )
        yield FieldFile(row[FILENAME_COLUMN].strip(), row, acquisition, run)
