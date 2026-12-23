"""SIRIUS run cache lookup and persistence: the core idempotency guarantee.

Ties the `Sirius` wrapper (`sirius.py`), the checksum functions
(`checksums.py`), and the DuckDB schema (`schema.py`) together into the
actual rerun-avoidance behavior both `generate-groundtruth` and
`annotate` are built on:

- Before any SIRIUS call, compute `input_file_checksum`,
  `import_params_checksum` (nullable), and `analysis_params_checksum`, then
  query `sirius_runs` for a matching row (`input_file_checksum` = ?,
  `import_params_checksum` IS NOT DISTINCT FROM ?, `analysis_params_checksum`
  = ?, `sirius_version` = ?).
- On a hit, return the existing run's `features`/`annotations` without
  calling into the `Sirius` wrapper's `import_spectra`/`run` at all.
- On a miss, call the wrapper to import, restrict the analysis job to the
  imported features passing the request's `annotated_qualities` filter (if
  any), and run it, then persist a new `sirius_runs` row plus those
  `features`, every one of their `formula_candidates`, the annotations of each
  one's `top_k` best-ranked structure candidates (GLOSSARY.md's Top-k),
  (deduplicated globally by `inchikey`) `molecules` rows with each new one's
  `molecule_links`, and the
  `compound_classes` of every formula candidate CANOPUS made a prediction for:
  the best-matching ones, and every further likely ClassyFire class. The quality filter,
  `top_k` and `SAVED_DATA_VERSION` are all part of
  `analysis_params_checksum`, so runs differing in any of them never share
  a cache identity.
- `force=True` skips the cache lookup entirely and always calls the wrapper,
  regardless of an existing matching row -- this table is never updated in
  place, so this always inserts a new, coexisting `sirius_runs` row rather
  than overwriting the old one, matching every other cache-miss path.

Each `molecules` row's `inchikey` is stored exactly as
`StructureCandidateFormula.inchi_key` returns it (already first-block/14-
character -- no truncation step), and `smiles` is RDKit-canonicalized with
stereochemistry stripped before insert -- or stored verbatim when RDKit
can't parse it (SIRIUS's candidate databases contain valence-violating
structures, e.g. a divalent `[Cl-]`), so one bad candidate never fails a run.
Its `inchi` is computed from SIRIUS's SMILES before that stripping, and is NULL
when RDKit can't produce one. A Molecule keeps the name, InChI and links of the
first run that stored it, as it does its SMILES.

Callers control the transaction: this module `flush`es (so newly-inserted
rows get their autoincrement ids) but never `commit`s, matching
`metadata.py`'s convention.

A run's `formula_candidates`, `molecules`, `molecule_links`, `annotations` and
`compound_classes` are written in bulk (issue #27): one set-based lookup of the
run's already-stored molecules, then Arrow-backed `INSERT`s with ids drawn from
the tables' own sequences, all on the session's DuckDB connection and so inside
the caller's transaction. A
per-candidate lookup cannot be used: DuckDB's unique index on `inchikey`
only covers committed rows, so each lookup also scans every molecule
inserted earlier in the same transaction, which made persisting one chunk
take time quadratic in its structure candidates.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import isnan
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast

import pyarrow as pa
from PySirius import CompoundClass as SiriusCompoundClass
from PySirius import CompoundClassType, FeatureAnnotations
from rdkit import Chem, rdBase
from sqlalchemy import func, select

from feature_probabilities.adduct import resolve_adduct
from feature_probabilities.checksums import (
    analysis_params_checksum,
    import_params_checksum,
    input_file_checksum,
)
from feature_probabilities.schema import (
    ANNOTATION_ID_SEQUENCE,
    COMPOUND_CLASS_ID_SEQUENCE,
    FORMULA_CANDIDATE_ID_SEQUENCE,
    MOLECULE_ID_SEQUENCE,
    MOLECULE_LINK_ID_SEQUENCE,
    SLOT_CLASSYFIRE_ALTERNATIVE,
    SLOT_CLASSYFIRE_LINEAGE,
    SLOT_CLASSYFIRE_OTHER,
    SLOT_NPC_CLASS,
    SLOT_NPC_PATHWAY,
    SLOT_NPC_SUPERCLASS,
    Annotation,
    CompoundClass,
    Feature,
    FormulaCandidate,
    Molecule,
    MoleculeLink,
    SiriusRun,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

    from PySirius import (
        DataQuality,
        JobSubmission,
        LcmsSubmissionParameters,
        StructureCandidateFormula,
    )
    from PySirius import FormulaCandidate as SiriusFormulaCandidate
    from sqlalchemy import Sequence as IdSequence
    from sqlalchemy.orm import Session

    from feature_probabilities.sirius import (
        CanopusClasses,
        FeatureStructureCandidate,
        FormulaCandidateKey,
        SiriusInterface,
    )


class _DuckDBResult(Protocol):
    def fetchall(self) -> list[tuple[object, ...]]: ...


class _DuckDBConnection(Protocol):
    """The slice of DuckDB's Python connection the bulk writes use.

    The session's DBAPI connection is `duckdb_engine`'s wrapper, which
    forwards these to the underlying `duckdb.DuckDBPyConnection` -- the
    same connection, and so the same transaction, the ORM writes through.
    """

    def register(self, view_name: str, python_object: object) -> object: ...

    def unregister(self, view_name: str) -> object: ...

    def execute(self, query: str) -> _DuckDBResult: ...


#: Version number for what a run saves. Part of the caching key, never sent
#: to SIRIUS: a run saved under another version is a cache miss, so a run
#: lacking data the current code saves is never silently reused. Raise it
#: whenever what a run saves changes. Existing databases are not migrated;
#: regenerate them (README).
SAVED_DATA_VERSION = 5


#: The probability from which a ClassyFire class is stored whatever its slot,
#: the cut SIRIUS's own list of a Formula candidate's ClassyFire classes makes.
_LIKELY_CLASS_PROBABILITY = 0.5

#: The keys of `AlignedFeature.qualities`, SIRIUS's quality categories.
_PEAK_CATEGORY = "PEAK_QUALITY"
_ISOTOPE_CATEGORY = "ISOTOPE_QUALITY"
_MS2_CATEGORY = "MS2_QUALITY"
_ADDUCT_CATEGORY = "ADDUCT_QUALITY"


class RunCacheError(Exception):
    """Raised when a SIRIUS run request can't be built for its input."""


@dataclass(frozen=True, slots=True)
class SiriusRunRequest:
    """Everything needed to identify, and on a cache miss execute, one SIRIUS run.

    `sirius_version` is supplied by the caller (already validated against
    the config's required version by the CLI's fail-fast version check, per
    issue #9's CLI contract) rather than fetched here -- this module never
    calls `sirius.get_version()`.

    `annotated_qualities` restricts the analysis job, and the persisted
    `features`, to imported features whose `AlignedFeature.quality` is one
    of them; `None` analyses every imported feature. Only meaningful for
    peak-picked (mzML) imports: a pre-picked import carries no quality, so
    every one of its features is `NOT_APPLICABLE`.

    `top_k` is the Top-k (CONTEXT.md): only each feature's `top_k`
    best-ranked structure candidates become `annotations`.
    """

    input_file: Path
    project_path: Path
    source_kind: str
    extract_id: int | None
    import_params: LcmsSubmissionParameters | None
    analysis_params: JobSubmission
    sirius_version: str
    pysirius_client_version: str
    ionization_mode: str
    instrument_type: str
    top_k: int
    project_name: str | None = None
    annotated_qualities: frozenset[DataQuality] | None = None


@dataclass(frozen=True, slots=True)
class SiriusRunResult:
    """The outcome of `get_or_create_run`: one run plus its features/annotations."""

    run: SiriusRun
    features: list[Feature]
    annotations: list[Annotation]
    from_cache: bool


class _Structure(NamedTuple):
    """What RDKit derives from a structure candidate's SMILES."""

    smiles: str
    inchi: str | None


def _structure(smiles: str) -> _Structure:
    """The stored SMILES and InChI of `smiles`.

    The SMILES is RDKit-canonicalized with stereochemistry stripped; the InChI
    is computed before that, so it keeps the stereochemistry. When RDKit can't
    parse `smiles` it is returned unchanged, without an InChI: SIRIUS's
    candidate databases contain chemically invalid structures (e.g.
    `C[Cl-]N`, `C=BrC`), and rejecting them would discard every other
    candidate in the run along with them.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _Structure(smiles, None)
    # Thousands of candidates would each log e.g. "Omitted undefined stereo".
    with rdBase.BlockLogs():
        inchi = Chem.MolToInchi(mol) or None
    Chem.RemoveStereochemistry(mol)
    return _Structure(Chem.MolToSmiles(mol, canonical=True), inchi)


class _Checksums(NamedTuple):
    """The computed part of a run's caching key; the rest is `sirius_version`."""

    input_file: str
    import_params: str | None
    analysis_params: str


def _checksums(request: SiriusRunRequest) -> _Checksums:
    return _Checksums(
        input_file=input_file_checksum(request.input_file.read_bytes()),
        import_params=import_params_checksum(request.import_params),
        analysis_params=analysis_params_checksum(
            request.analysis_params,
            None
            if request.annotated_qualities is None
            else [quality.value for quality in request.annotated_qualities],
            top_k=request.top_k,
            saved_data_version=SAVED_DATA_VERSION,
        ),
    )


def _quality(qualities: Mapping[str, DataQuality | None], category: str) -> str | None:
    """The value of `category` in a Feature's qualities, if SIRIUS gave one."""
    quality = qualities.get(category)
    return quality.value if quality else None


def _find_matching_run(
    session: Session, checksums: _Checksums, sirius_version: str
) -> SiriusRun | None:
    stmt = (
        select(SiriusRun)
        .where(
            SiriusRun.input_file_checksum == checksums.input_file,
            SiriusRun.import_params_checksum.is_not_distinct_from(
                checksums.import_params
            ),
            SiriusRun.analysis_params_checksum == checksums.analysis_params,
            SiriusRun.sirius_version == sirius_version,
        )
        .order_by(SiriusRun.run_id.desc())
    )
    return session.scalars(stmt).first()


def find_reusable_run(session: Session, request: SiriusRunRequest) -> SiriusRun | None:
    """The run `get_or_create_run` would reuse for `request`, if any. Writes nothing."""
    return _find_matching_run(session, _checksums(request), request.sirius_version)


def _existing_run_data(
    session: Session, run: SiriusRun
) -> tuple[list[Feature], list[Annotation]]:
    features = list(
        session.scalars(
            select(Feature)
            .where(Feature.run_id == run.run_id)
            .order_by(Feature.feature_id)
        )
    )
    return features, _annotations_of(session, features)


def _annotations_of(session: Session, features: list[Feature]) -> list[Annotation]:
    if not features:
        return []
    feature_ids = [feature.feature_id for feature in features]
    return list(
        session.scalars(
            select(Annotation)
            .where(Annotation.feature_id.in_(feature_ids))
            .order_by(Annotation.annotation_id)
        )
    )


def _nan_to_none(number: float | None) -> float | None:
    """`number`, or None when SIRIUS gave no value, which it spells NaN."""
    return None if number is None or isnan(number) else number


class _MassErrorsAndLipidClass(NamedTuple):
    """The stored values of a formula candidate that SIRIUS nests or omits."""

    signed_median_mass_error_ppm: float | None
    absolute_median_mass_error_ppm: float | None
    precursor_mass_error_ppm: float | None
    lipid_class: str | None


def _theoretical_ion_mass(candidate: SiriusFormulaCandidate) -> float | None:
    """The monoisotopic ion mass of `candidate`, when SIRIUS gives one.

    From its annotated spectrum, which only a Feature with MS2 has, else from
    the first peak of its simulated isotope pattern.
    """
    spectrum = candidate.annotated_spectrum
    if spectrum and spectrum.spectrum_annotation:
        return _nan_to_none(spectrum.spectrum_annotation.exact_mass)
    annotation = candidate.isotope_pattern_annotation
    pattern = annotation.simulated_pattern if annotation else None
    return _nan_to_none(pattern.peaks[0].mz) if pattern and pattern.peaks else None


def _formula_evidence(
    candidate: SiriusFormulaCandidate, ion_mass: float | None
) -> _MassErrorsAndLipidClass:
    """`candidate`'s mass errors (ADR 0007) and lipid class.

    `ion_mass` is its Feature's.
    """
    tree = candidate.fragmentation_tree
    fragments = (tree.fragments if tree else None) or []
    # A fragment without intensity was not measured, and its deviation is a
    # placeholder 0.0.
    absolute_errors = [
        abs(fragment.mass_deviation_ppm)
        for fragment in fragments
        if fragment.intensity and _nan_to_none(fragment.mass_deviation_ppm) is not None
    ]
    # The tree's root, its first fragment, is the precursor.
    if fragments and fragments[0].intensity:
        precursor_error = _nan_to_none(fragments[0].mass_deviation_ppm)
    else:
        exact_mass = _theoretical_ion_mass(candidate)
        precursor_error = (
            (ion_mass - exact_mass) / exact_mass * 1e6
            if ion_mass is not None and exact_mass
            else None
        )
    deviation = candidate.median_mass_deviation
    lipid = candidate.lipid_annotation
    return _MassErrorsAndLipidClass(
        signed_median_mass_error_ppm=_nan_to_none(deviation.ppm) if deviation else None,
        absolute_median_mass_error_ppm=median(absolute_errors)
        if absolute_errors
        else None,
        precursor_mass_error_ppm=precursor_error,
        lipid_class=lipid.lipid_species if lipid else None,
    )


def _persist_formula_candidates(
    session: Session,
    formula_candidates: dict[FormulaCandidateKey, SiriusFormulaCandidate],
    adducts: list[str],
    feature_by_aligned_id: dict[str | None, Feature],
) -> dict[FormulaCandidateKey, int]:
    """Bulk-insert `formula_candidates`, returning each one's `formula_candidate_id`.

    `adducts` holds each one's `adduct` enum value, in the same order.
    """
    ids = _next_ids(session, FORMULA_CANDIDATE_ID_SEQUENCE, len(formula_candidates))
    candidates = formula_candidates.values()
    features = [
        feature_by_aligned_id[aligned_feature_id]
        for aligned_feature_id, _ in formula_candidates
    ]
    evidence = [
        _formula_evidence(candidate, feature.ion_mass)
        for candidate, feature in zip(candidates, features, strict=True)
    ]
    _insert_arrow(
        _duckdb_connection(session),
        FormulaCandidate,
        pa.table(
            {
                "formula_candidate_id": pa.array(ids, pa.int32()),
                "feature_id": pa.array(
                    [feature.feature_id for feature in features], pa.int32()
                ),
                "formula_id": pa.array(
                    [formula_id for _, formula_id in formula_candidates], pa.string()
                ),
                "molecular_formula": pa.array(
                    [c.molecular_formula for c in candidates], pa.string()
                ),
                "adduct": pa.array(adducts, pa.string()),
                "rank": pa.array([c.rank for c in candidates], pa.int32()),
                "sirius_score": pa.array(
                    [_nan_to_none(c.sirius_score) for c in candidates], pa.float64()
                ),
                "sirius_score_normalized": pa.array(
                    [_nan_to_none(c.sirius_score_normalized) for c in candidates],
                    pa.float64(),
                ),
                "tree_score": pa.array(
                    [_nan_to_none(c.tree_score) for c in candidates], pa.float64()
                ),
                "isotope_score": pa.array(
                    [_nan_to_none(c.isotope_score) for c in candidates], pa.float64()
                ),
                "explained_peaks": pa.array(
                    [c.num_of_explained_peaks for c in candidates], pa.int32()
                ),
                "explained_intensity": pa.array(
                    [_nan_to_none(c.total_explained_intensity) for c in candidates],
                    pa.float64(),
                ),
                "signed_median_mass_error_ppm": pa.array(
                    [e.signed_median_mass_error_ppm for e in evidence], pa.float64()
                ),
                "absolute_median_mass_error_ppm": pa.array(
                    [e.absolute_median_mass_error_ppm for e in evidence], pa.float64()
                ),
                "precursor_mass_error_ppm": pa.array(
                    [e.precursor_mass_error_ppm for e in evidence], pa.float64()
                ),
                "lipid_class": pa.array([e.lipid_class for e in evidence], pa.string()),
            }
        ),
    )
    return dict(zip(formula_candidates, ids, strict=True))


def _persist_candidates(
    session: Session,
    candidate_rows: list[FeatureStructureCandidate],
    feature_by_aligned_id: dict[str | None, Feature],
    formula_candidate_ids: dict[FormulaCandidateKey, int],
) -> None:
    """Bulk-insert `candidate_rows` as `annotations`, adding any `molecules` not yet stored.

    Each added molecule gets its `molecule_links` too.

    Ids are allocated in candidate order -- a molecule's at its first
    occurrence -- exactly as the ORM's row-by-row inserts assigned them.
    """
    if not candidate_rows:
        return
    first_candidate_by_inchikey: dict[str | None, StructureCandidateFormula] = {}
    for row in candidate_rows:
        first_candidate_by_inchikey.setdefault(row.candidate.inchi_key, row.candidate)

    connection = _duckdb_connection(session)
    molecule_id_by_inchikey = _stored_molecule_ids(
        connection, list(first_candidate_by_inchikey)
    )
    new_molecule_candidates = [
        candidate
        for inchikey, candidate in first_candidate_by_inchikey.items()
        if inchikey not in molecule_id_by_inchikey
    ]
    new_molecule_ids = _next_ids(
        session, MOLECULE_ID_SEQUENCE, len(new_molecule_candidates)
    )
    _insert_arrow(
        connection,
        Molecule,
        _molecule_rows(new_molecule_ids, new_molecule_candidates),
    )
    links = [
        (molecule_id, database, link_id)
        for molecule_id, candidate in zip(
            new_molecule_ids, new_molecule_candidates, strict=True
        )
        for database, link_id in _links(candidate)
    ]
    _insert_arrow(
        connection,
        MoleculeLink,
        _molecule_link_rows(
            _next_ids(session, MOLECULE_LINK_ID_SEQUENCE, len(links)), links
        ),
    )
    molecule_id_by_inchikey.update(
        zip(
            (candidate.inchi_key for candidate in new_molecule_candidates),
            new_molecule_ids,
            strict=True,
        )
    )
    _insert_arrow(
        connection,
        Annotation,
        _annotation_rows(
            _next_ids(session, ANNOTATION_ID_SEQUENCE, len(candidate_rows)),
            candidate_rows,
            feature_id_by_aligned_id={
                aligned_id: feature.feature_id
                for aligned_id, feature in feature_by_aligned_id.items()
            },
            molecule_id_by_inchikey=molecule_id_by_inchikey,
            formula_candidate_ids=formula_candidate_ids,
        ),
    )


def _molecule_rows(
    molecule_ids: list[int], first_candidates: list[StructureCandidateFormula]
) -> pa.Table:
    """`molecules` rows for new molecules, each built from its first structure candidate."""
    structures = [_structure(c.smiles) for c in first_candidates]
    return pa.table(
        {
            "molecule_id": pa.array(molecule_ids, pa.int32()),
            "inchikey": pa.array([c.inchi_key for c in first_candidates], pa.string()),
            "smiles": pa.array([s.smiles for s in structures], pa.string()),
            "molecular_formula": pa.array(
                [c.molecular_formula for c in first_candidates], pa.string()
            ),
            "name": pa.array([c.structure_name for c in first_candidates], pa.string()),
            "inchi": pa.array([s.inchi for s in structures], pa.string()),
        }
    )


def _links(candidate: StructureCandidateFormula) -> list[tuple[str, str | None]]:
    """Each distinct (database, id) `candidate` links to, in SIRIUS's order."""
    return list(
        dict.fromkeys(
            # SIRIUS returns the text `null` as the id of some links.
            (link.name, None if link.id == "null" else link.id)
            for link in candidate.db_links or []
            if link is not None
        )
    )


def _molecule_link_rows(
    link_ids: list[int], links: list[tuple[int, str, str | None]]
) -> pa.Table:
    """`molecule_links` rows, one per (molecule_id, database, id) of `links`."""
    return pa.table(
        {
            "molecule_link_id": pa.array(link_ids, pa.int32()),
            "molecule_id": pa.array([link[0] for link in links], pa.int32()),
            "database": pa.array([link[1] for link in links], pa.string()),
            "link_id": pa.array([link[2] for link in links], pa.string()),
        }
    )


def _annotation_rows(
    annotation_ids: list[int],
    candidate_rows: list[FeatureStructureCandidate],
    *,
    feature_id_by_aligned_id: dict[str | None, int],
    molecule_id_by_inchikey: dict[str | None, int],
    formula_candidate_ids: dict[FormulaCandidateKey, int],
) -> pa.Table:
    """One `annotations` row per feature-structure-candidate pair, in candidate order."""
    candidates = [row.candidate for row in candidate_rows]
    return pa.table(
        {
            "annotation_id": pa.array(annotation_ids, pa.int32()),
            "feature_id": pa.array(
                [
                    feature_id_by_aligned_id[row.feature.aligned_feature_id]
                    for row in candidate_rows
                ],
                pa.int32(),
            ),
            "molecule_id": pa.array(
                [molecule_id_by_inchikey[c.inchi_key] for c in candidates], pa.int32()
            ),
            "rank": pa.array([c.rank for c in candidates], pa.int32()),
            "csi_score": pa.array([c.csi_score for c in candidates], pa.float64()),
            "tanimoto_similarity": pa.array(
                [c.tanimoto_similarity for c in candidates], pa.float64()
            ),
            "mces_dist_to_top_hit": pa.array(
                [c.mces_dist_to_top_hit for c in candidates], pa.float64()
            ),
            "xlogp": pa.array([c.xlog_p for c in candidates], pa.float64()),
            "formula_candidate_id": pa.array(
                [
                    formula_candidate_ids[_formula_candidate_key(row)]
                    for row in candidate_rows
                ],
                pa.int32(),
            ),
        }
    )


def _formula_candidate_key(row: FeatureStructureCandidate) -> FormulaCandidateKey:
    """The formula candidate `row`'s structure candidate belongs to."""
    aligned_feature_id = row.feature.aligned_feature_id
    formula_id = row.candidate.formula_id
    if aligned_feature_id is None or formula_id is None:
        raise RunCacheError(
            f"SIRIUS returned structure candidate {row.candidate.inchi_key!r} "
            "without its feature id or formula id."
        )
    return aligned_feature_id, formula_id


class _SlottedClass(NamedTuple):
    """A class CANOPUS predicted and the slot it is stored in."""

    slot: str
    lineage_position: int | None
    sirius_class: SiriusCompoundClass


def _slotted_classes(prediction: CanopusClasses) -> list[_SlottedClass]:
    """Every class to store of `prediction`, each with its slot.

    The best-matching classes in slot order, then every other ClassyFire class
    of at least `_LIKELY_CLASS_PROBABILITY`.
    """
    classes = prediction.best_matching
    slotted: list[tuple[str, int | None, SiriusCompoundClass | None]] = [
        (SLOT_NPC_PATHWAY, None, classes.npc_pathway),
        (SLOT_NPC_SUPERCLASS, None, classes.npc_superclass),
        (SLOT_NPC_CLASS, None, classes.npc_class),
        *(
            (SLOT_CLASSYFIRE_LINEAGE, position, compound_class)
            for position, compound_class in enumerate(classes.classy_fire_lineage or [])
        ),
        *(
            (SLOT_CLASSYFIRE_ALTERNATIVE, None, compound_class)
            for compound_class in classes.classy_fire_alternatives or []
        ),
    ]
    kept = [
        _SlottedClass(slot, position, compound_class)
        for slot, position, compound_class in slotted
        if compound_class is not None
    ]
    # NPC and ClassyFire names are separate; only the latter can repeat here.
    named = {
        row.sirius_class.name
        for row in kept
        if row.sirius_class.type == CompoundClassType.CLASSYFIRE
    }
    kept.extend(
        _SlottedClass(SLOT_CLASSYFIRE_OTHER, None, SiriusCompoundClass.from_dict(entry))
        for entry in prediction.classy_fire
        if entry["probability"] >= _LIKELY_CLASS_PROBABILITY
        and entry["name"] not in named
    )
    return kept


def _persist_compound_classes(
    session: Session,
    classes_by_formula_candidate: dict[FormulaCandidateKey, list[_SlottedClass]],
    formula_candidate_ids: dict[FormulaCandidateKey, int],
) -> None:
    """Bulk-insert one `compound_classes` row per formula candidate and class."""
    stored = [
        (formula_candidate_ids[key], slotted)
        for key, classes in classes_by_formula_candidate.items()
        for slotted in classes
    ]
    _insert_arrow(
        _duckdb_connection(session),
        CompoundClass,
        _compound_class_rows(
            _next_ids(session, COMPOUND_CLASS_ID_SEQUENCE, len(stored)), stored
        ),
    )


def _compound_class_rows(
    compound_class_ids: list[int], stored: list[tuple[int, _SlottedClass]]
) -> pa.Table:
    """`compound_classes` rows, one per (formula_candidate_id, class) of `stored`."""
    classes = [slotted.sirius_class for _, slotted in stored]
    return pa.table(
        {
            "compound_class_id": pa.array(compound_class_ids, pa.int32()),
            "formula_candidate_id": pa.array(
                [formula_candidate_id for formula_candidate_id, _ in stored], pa.int32()
            ),
            "ontology": pa.array(
                [None if c.type is None else c.type.value for c in classes],
                pa.string(),
            ),
            "slot": pa.array([slotted.slot for _, slotted in stored], pa.string()),
            "lineage_position": pa.array(
                [slotted.lineage_position for _, slotted in stored], pa.int32()
            ),
            "name": pa.array([c.name for c in classes], pa.string()),
            "level": pa.array([c.level for c in classes], pa.string()),
            "level_index": pa.array([c.level_index for c in classes], pa.int32()),
            "class_id": pa.array([c.id for c in classes], pa.int32()),
            "probability": pa.array([c.probability for c in classes], pa.float64()),
        }
    )


def _duckdb_connection(session: Session) -> _DuckDBConnection:
    """The raw DuckDB connection behind `session`, inside its current transaction."""
    driver_connection = session.connection().connection.driver_connection
    if driver_connection is None:
        raise RuntimeError("The session's database connection is closed.")
    return driver_connection


@contextmanager
def _registered_view(
    connection: _DuckDBConnection, name: str, rows: pa.Table
) -> Generator[str]:
    """`rows` queryable as view `name` for the duration of the block."""
    connection.register(name, rows)
    try:
        yield name
    finally:
        connection.unregister(name)


def _stored_molecule_ids(
    connection: _DuckDBConnection, inchikeys: list[str | None]
) -> dict[str | None, int]:
    """`molecule_id` of each of `inchikeys` already in `molecules`, in one set-based query."""
    keys = pa.table({"inchikey": pa.array(inchikeys, pa.string())})
    with _registered_view(connection, "_run_cache_inchikeys", keys) as view:
        rows = connection.execute(
            f"SELECT m.inchikey, m.molecule_id FROM {Molecule.__tablename__} m "
            f"JOIN {view} k ON m.inchikey = k.inchikey"
        ).fetchall()
    # The SELECT above fixes each row's shape: (VARCHAR inchikey, INTEGER id).
    return dict(cast("list[tuple[str, int]]", rows))


def _next_ids(session: Session, sequence: IdSequence, count: int) -> list[int]:
    """`count` fresh values of `sequence`, ascending."""
    if count == 0:
        return []
    return sorted(
        session.scalars(select(sequence.next_value()).select_from(func.range(count)))
    )


def _insert_arrow(
    connection: _DuckDBConnection,
    model: type[
        FormulaCandidate | Molecule | MoleculeLink | Annotation | CompoundClass
    ],
    rows: pa.Table,
) -> None:
    """Append `rows` to `model`'s table, matching columns by name."""
    if rows.num_rows == 0:
        return
    table = model.__tablename__
    with _registered_view(connection, f"_run_cache_{table}", rows) as view:
        connection.execute(f"INSERT INTO {table} BY NAME SELECT * FROM {view}")


def _run_and_persist(
    session: Session,
    sirius: SiriusInterface,
    request: SiriusRunRequest,
    *,
    checksums: _Checksums,
) -> SiriusRunResult:
    try:
        sirius.create_project(request.project_path, request.project_name)
        sirius.import_spectra(request.input_file, params=request.import_params)

        aligned_features = sirius.get_features()
        job_submission = request.analysis_params
        if request.annotated_qualities is not None:
            aligned_features = [
                aligned_feature
                for aligned_feature in aligned_features
                if aligned_feature.quality in request.annotated_qualities
            ]
            # Without explicit ids SIRIUS analyses every feature in the
            # project, the excluded ones included.
            job_submission = job_submission.model_copy(
                update={
                    "aligned_feature_ids": [
                        aligned_feature.aligned_feature_id
                        for aligned_feature in aligned_features
                    ]
                }
            )
        # An empty id list is no restriction to SIRIUS: with nothing passing
        # the filter, there is nothing to run.
        if aligned_features:
            sirius.run(job_submission)
            # A Feature has its `top_annotations` only now. Everything else is
            # kept as read before the job.
            top_annotations = {
                aligned_feature.aligned_feature_id: aligned_feature.top_annotations
                for aligned_feature in sirius.get_features()
            }
            aligned_features = [
                aligned_feature.model_copy(
                    update={
                        "top_annotations": top_annotations[
                            aligned_feature.aligned_feature_id
                        ]
                    }
                )
                for aligned_feature in aligned_features
            ]
        formula_candidates = sirius.get_formula_candidates(aligned_features)
        candidate_rows = sirius.get_structure_candidates(
            aligned_features, top_k=request.top_k
        )
        # Cut down to the stored classes prediction by prediction: a full one
        # holds thousands.
        classes_by_formula_candidate = {
            key: _slotted_classes(prediction)
            for key, prediction in sirius.get_compound_classes(formula_candidates)
        }
    finally:
        # A project left open stays registered in the SIRIUS instance for its
        # whole lifetime, holding its database open even once the temporary
        # directory is gone -- one leak per chunk otherwise. Closed here, on
        # the failure path too, since a failed chunk's project is just as
        # stale.
        sirius.close_project()

    # Before anything is written, so an unknown spelling stores nothing.
    formula_adducts = [
        resolve_adduct(candidate.adduct) for candidate in formula_candidates.values()
    ]
    detected_adducts = [
        [resolve_adduct(spelling) for spelling in aligned_feature.detected_adducts]
        for aligned_feature in aligned_features
    ]

    run = SiriusRun(
        extract_id=request.extract_id,
        source_kind=request.source_kind,
        input_file_checksum=checksums.input_file,
        import_params_checksum=checksums.import_params,
        analysis_params_checksum=checksums.analysis_params,
        sirius_version=request.sirius_version,
        pysirius_client_version=request.pysirius_client_version,
        ionization_mode=request.ionization_mode,
        instrument_type=request.instrument_type,
        input_file_path=str(request.input_file),
    )
    session.add(run)
    session.flush()

    feature_by_aligned_id: dict[str | None, Feature] = {}
    for aligned_feature, adducts in zip(
        aligned_features, detected_adducts, strict=True
    ):
        summary = aligned_feature.top_annotations or FeatureAnnotations()
        qualities = aligned_feature.qualities or {}
        feature = Feature(
            run_id=run.run_id,
            external_feature_id=aligned_feature.external_feature_id,
            ion_mass=aligned_feature.ion_mass,
            charge=aligned_feature.charge,
            rt_start_seconds=aligned_feature.rt_start_seconds,
            rt_end_seconds=aligned_feature.rt_end_seconds,
            rt_apex_seconds=aligned_feature.rt_apex_seconds,
            quality=aligned_feature.quality.value if aligned_feature.quality else None,
            detected_adducts=adducts,
            confidence_score_exact=summary.confidence_exact_match,
            confidence_score_approximate=summary.confidence_approx_match,
            peak_quality=_quality(qualities, _PEAK_CATEGORY),
            isotope_quality=_quality(qualities, _ISOTOPE_CATEGORY),
            ms2_quality=_quality(qualities, _MS2_CATEGORY),
            adduct_quality=_quality(qualities, _ADDUCT_CATEGORY),
            expansive_search_state=summary.expansive_search_state.value
            if summary.expansive_search_state
            else None,
            expanded_databases=summary.expanded_databases,
        )
        session.add(feature)
        feature_by_aligned_id[aligned_feature.aligned_feature_id] = feature
    session.flush()

    formula_candidate_ids = _persist_formula_candidates(
        session, formula_candidates, formula_adducts, feature_by_aligned_id
    )
    _persist_candidates(
        session, candidate_rows, feature_by_aligned_id, formula_candidate_ids
    )
    _persist_compound_classes(
        session, classes_by_formula_candidate, formula_candidate_ids
    )
    features = list(feature_by_aligned_id.values())

    return SiriusRunResult(
        run=run,
        features=features,
        annotations=_annotations_of(session, features),
        from_cache=False,
    )


def get_or_create_run(
    session: Session,
    sirius: SiriusInterface,
    request: SiriusRunRequest,
    *,
    force: bool = False,
) -> SiriusRunResult:
    """Reuse a matching `sirius_runs` row, or run SIRIUS and persist a fresh one.

    On a cache hit (an existing row matches on `input_file_checksum`,
    `import_params_checksum`, `analysis_params_checksum`, and
    `sirius_version`) and `force` is not set, returns that run's existing
    `features`/`annotations` without calling `sirius.import_spectra`/`run`
    at all. Otherwise runs SIRIUS via `sirius` and persists a new,
    coexisting `sirius_runs` row plus its `features` (only those passing
    `request.annotated_qualities`, if set), `formula_candidates`, `annotations`,
    (deduplicated globally by `inchikey`) `molecules` rows with each new one's
    `molecule_links`, and the `compound_classes` of every formula candidate
    CANOPUS made a prediction for.
    """
    checksums = _checksums(request)

    if not force:
        existing = _find_matching_run(session, checksums, request.sirius_version)
        if existing is not None:
            features, annotations = _existing_run_data(session, existing)
            return SiriusRunResult(
                run=existing,
                features=features,
                annotations=annotations,
                from_cache=True,
            )

    return _run_and_persist(session, sirius, request, checksums=checksums)
