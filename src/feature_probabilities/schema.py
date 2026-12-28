"""The single-source-of-truth DuckDB schema: SQLAlchemy models for every table.

Every table the pipeline writes to is defined exactly once, here, as a
SQLAlchemy ORM model. There is no hand-maintained SQL DDL file to drift out of
sync — :func:`create_database` derives a fresh (or already-initialized)
DuckDB file's tables directly from these models via the ``duckdb-engine``
dialect.

Table shape and FK-respecting insert order (species must exist before
extracts, extracts before sirius_runs, sirius_runs before features, features
before formula_candidates, molecules before molecule_links,
molecules/formula_candidates before annotations, formula_candidates before
compound_classes, annotations before calibration_densities and
calibration_results):

``species`` -> ``extracts`` -> ``sirius_runs`` -> ``features``/``molecules``
-> ``formula_candidates``/``molecule_links`` ->
``annotations``/``compound_classes`` -> ``kde_models``/``calibration_models``
-> ``calibration_densities``/``calibration_results``

See the DuckDB schema decision (issue #4) and its checksum-column follow-up
(issue #5) for the full column-level derivation, and ``GLOSSARY.md`` for the
domain vocabulary (Feature, Formula candidate, Structure candidate, Molecule,
Annotation, Compound class, Extract, SIRIUS run, Correct density, Incorrect
density) these tables encode.

Primary keys use an explicit :class:`sqlalchemy.Sequence` rather than
``autoincrement=True``/``Identity()``: duckdb-engine's Postgres-flavored DDL
compiler emits ``SERIAL`` (a type DuckDB doesn't have) for the former and a
``GENERATED ... AS IDENTITY`` clause DuckDB rejects when combined with a
``PRIMARY KEY`` constraint for the latter; an explicit sequence is the
combination that actually works against DuckDB.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from feature_probabilities.adduct import ADDUCTS

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Closed set of `sirius_runs.source_kind` values, per the DuckDB schema
#: decision: a ground-truth run (no `extract_id`) or a field run (has one).
SOURCE_KIND_FIELD_MZML = "field_mzml"
SOURCE_KIND_GROUND_TRUTH_MSNLIB = "ground_truth_msnlib"

#: First-block (14-character, skeleton-level) InChIKey length, as returned
#: by SIRIUS's `StructureCandidateFormula.inchiKey`. MSnLib's full
#: `inchikey` is cut to this first block before it is stored -- see
#: GLOSSARY.md's Molecule entry.
INCHIKEY_FIRST_BLOCK_LENGTH = 14

#: The closed DuckDB `ENUM` type every stored adduct uses (ADR 0005); its
#: values come from `adduct.ADDUCTS`.
ADDUCT_TYPE = sa.Enum(*ADDUCTS, name="adduct")


class UnknownStoredAdductError(Exception):
    """Raised when a database's `adduct` enum holds a value this code doesn't know.

    The database was written by newer code: opening it with this code would
    mean storing and reading adducts this code can't map (ADR 0005).
    """

    def __init__(self, values: Sequence[str]) -> None:
        self.values = tuple(values)
        names = ", ".join(repr(value) for value in self.values)
        super().__init__(
            f"The database's `adduct` enum holds {names}, which this version "
            "of feature_probabilities does not know: the database was written "
            "by a newer version. Update the code, don't open the database "
            "with this version (ADR 0005)."
        )


class OutdatedDatabaseError(Exception):
    """Raised when a database's tables don't match the current models.

    Another version of the code wrote it. It is not migrated (ADR 0007).
    """

    def __init__(self, db_path: str | Path, differences: Sequence[str]) -> None:
        self.db_path = db_path
        self.differences = tuple(differences)
        super().__init__(
            f"The database {db_path} does not have the current layout (it "
            f"differs in {', '.join(self.differences)}), so this version of "
            "feature_probabilities can't use it. It was left unchanged. "
            "Regenerate it into a new database: run `generate-groundtruth`, "
            "then `fit-calibration`, then `annotate` (ADR 0007)."
        )


class Base(DeclarativeBase):
    """Declarative base shared by every feature-probabilities table."""


class Species(Base):
    """A taxon a field-sample Extract was collected from."""

    __tablename__ = "species"

    species_id: Mapped[int] = mapped_column(
        sa.Integer, sa.Sequence("species_id_seq"), primary_key=True
    )
    taxon_scientific_name: Mapped[str] = mapped_column(sa.String, unique=True)
    ncbi_taxid: Mapped[int | None] = mapped_column(sa.Integer)
    family: Mapped[str | None] = mapped_column(sa.String)


class Extract(Base):
    """The physical sample (species plus e.g. organ) a SIRIUS run is acquired from."""

    __tablename__ = "extracts"

    extract_id: Mapped[int] = mapped_column(
        sa.Integer, sa.Sequence("extract_id_seq"), primary_key=True
    )
    sample_id: Mapped[str] = mapped_column(sa.String, unique=True)
    species_id: Mapped[int] = mapped_column(sa.ForeignKey("species.species_id"))
    organ: Mapped[str | None] = mapped_column(sa.String)
    #: Whatever additional columns a real metadata CSV turns out to carry,
    #: upserted alongside the pinned columns above rather than requiring a
    #: schema migration per new metadata field.
    extra_metadata: Mapped[dict[str, object] | None] = mapped_column(sa.JSON)


class SiriusRun(Base):
    """One SIRIUS execution over one input file with one fixed parameter set.

    A field run has ``extract_id`` set and ``source_kind ==
    SOURCE_KIND_FIELD_MZML``; a ground-truth run has ``extract_id`` NULL and
    ``source_kind == SOURCE_KIND_GROUND_TRUTH_MSNLIB``. Reprocessing the
    same input under different parameters inserts a new, coexisting row --
    this table is never updated in place.
    """

    __tablename__ = "sirius_runs"
    __table_args__ = (
        sa.CheckConstraint(
            f"source_kind IN ('{SOURCE_KIND_FIELD_MZML}', "
            f"'{SOURCE_KIND_GROUND_TRUTH_MSNLIB}')",
            name="ck_sirius_runs_source_kind",
        ),
    )

    run_id: Mapped[int] = mapped_column(
        sa.Integer, sa.Sequence("sirius_runs_run_id_seq"), primary_key=True
    )
    extract_id: Mapped[int | None] = mapped_column(sa.ForeignKey("extracts.extract_id"))
    source_kind: Mapped[str] = mapped_column(sa.String)
    input_file_checksum: Mapped[str] = mapped_column(sa.String)
    import_params_checksum: Mapped[str | None] = mapped_column(sa.String)
    analysis_params_checksum: Mapped[str] = mapped_column(sa.String)
    sirius_version: Mapped[str] = mapped_column(sa.String)
    pysirius_client_version: Mapped[str] = mapped_column(sa.String)
    ionization_mode: Mapped[str] = mapped_column(sa.String)
    instrument_type: Mapped[str] = mapped_column(sa.String)
    input_file_path: Mapped[str] = mapped_column(sa.String)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime, server_default=sa.func.now()
    )


class Feature(Base):
    """One MS2 spectrum treated as an analytical unit by SIRIUS.

    ``detected_adducts`` holds the Feature's Detected adducts (GLOSSARY.md)
    as ``adduct`` enum values, for every Feature: SIRIUS never reports them
    empty, falling back to the unknown adduct of the Feature's charge.

    ``true_inchikey`` and ``true_adduct`` are populated only for
    ground-truth-run features (from MSnLib's known structure and adduct
    label, the latter as an ``adduct`` enum value: the Feature's True
    adduct, GLOSSARY.md); both are NULL for field-run features, where the
    true identity is unknown.

    The Confidence scores, qualities and Expansive search columns hold what
    SIRIUS reports for the Feature, as given. A Confidence score can be
    ``-Infinity``; NULL means SIRIUS returned none. They are different
    cases, and an aggregate over a Confidence score must filter with
    ``isfinite(...)``.
    """

    __tablename__ = "features"

    feature_id: Mapped[int] = mapped_column(
        sa.Integer, sa.Sequence("features_feature_id_seq"), primary_key=True
    )
    run_id: Mapped[int] = mapped_column(sa.ForeignKey("sirius_runs.run_id"))
    external_feature_id: Mapped[str] = mapped_column(sa.String)
    ion_mass: Mapped[float] = mapped_column(sa.Double)
    charge: Mapped[int] = mapped_column(sa.Integer)
    rt_start_seconds: Mapped[float | None] = mapped_column(sa.Double)
    rt_end_seconds: Mapped[float | None] = mapped_column(sa.Double)
    rt_apex_seconds: Mapped[float | None] = mapped_column(sa.Double)
    quality: Mapped[str | None] = mapped_column(sa.String)
    detected_adducts: Mapped[list[str]] = mapped_column(sa.ARRAY(ADDUCT_TYPE))
    true_inchikey: Mapped[str | None] = mapped_column(
        sa.String(INCHIKEY_FIRST_BLOCK_LENGTH)
    )
    true_adduct: Mapped[str | None] = mapped_column(ADDUCT_TYPE)
    #: SIRIUS's `confidenceExactMatch`. `-Infinity` is stored as given, NULL
    #: means no score was returned: aggregate with `isfinite(...)`.
    confidence_score_exact: Mapped[float | None] = mapped_column(sa.Double)
    #: SIRIUS's `confidenceApproxMatch`, with the same `-Infinity` and NULL
    #: meanings: aggregate with `isfinite(...)`.
    confidence_score_approximate: Mapped[float | None] = mapped_column(sa.Double)
    #: SIRIUS's quality per category, which `quality` sums up.
    peak_quality: Mapped[str | None] = mapped_column(sa.String)
    isotope_quality: Mapped[str | None] = mapped_column(sa.String)
    ms2_quality: Mapped[str | None] = mapped_column(sa.String)
    adduct_quality: Mapped[str | None] = mapped_column(sa.String)
    #: SIRIUS's `expansiveSearchState`: the Confidence score mode under which
    #: Expansive search widened the Feature's search, or `OFF`.
    expansive_search_state: Mapped[str | None] = mapped_column(sa.String)
    #: SIRIUS's `expandedDatabases`: the databases the search was widened to.
    expanded_databases: Mapped[list[str] | None] = mapped_column(sa.ARRAY(sa.String))


#: Id sequences of `molecules`, `molecule_links`, `formula_candidates`,
#: `annotations` and `compound_classes`, exposed so ids can also be allocated
#: in bulk (`nextval` over many rows) rather than one row at a time.
MOLECULE_ID_SEQUENCE = sa.Sequence("molecules_molecule_id_seq")
MOLECULE_LINK_ID_SEQUENCE = sa.Sequence("molecule_links_molecule_link_id_seq")
FORMULA_CANDIDATE_ID_SEQUENCE = sa.Sequence(
    "formula_candidates_formula_candidate_id_seq"
)
ANNOTATION_ID_SEQUENCE = sa.Sequence("annotations_annotation_id_seq")
COMPOUND_CLASS_ID_SEQUENCE = sa.Sequence("compound_classes_compound_class_id_seq")

#: The two ontologies CANOPUS predicts compound classes in, spelled as
#: PySirius's `CompoundClassType` values, as a closed DuckDB `ENUM`.
COMPOUND_CLASS_ONTOLOGY_TYPE = sa.Enum(
    "NPC", "ClassyFire", name="compound_class_ontology"
)

#: Which slot of SIRIUS's best-matching `CompoundClasses` summary a stored
#: compound class fills, or `classyfire_other` for a class outside it.
SLOT_NPC_PATHWAY = "npc_pathway"
SLOT_NPC_SUPERCLASS = "npc_superclass"
SLOT_NPC_CLASS = "npc_class"
SLOT_CLASSYFIRE_LINEAGE = "classyfire_lineage"
SLOT_CLASSYFIRE_ALTERNATIVE = "classyfire_alternative"
#: A likely ClassyFire class that is neither lineage nor alternative.
SLOT_CLASSYFIRE_OTHER = "classyfire_other"
COMPOUND_CLASS_SLOT_TYPE = sa.Enum(
    SLOT_NPC_PATHWAY,
    SLOT_NPC_SUPERCLASS,
    SLOT_NPC_CLASS,
    SLOT_CLASSYFIRE_LINEAGE,
    SLOT_CLASSYFIRE_ALTERNATIVE,
    SLOT_CLASSYFIRE_OTHER,
    name="compound_class_slot",
)


class Molecule(Base):
    """The globally deduplicated, skeleton-level chemical identity of a structure candidate.

    ``inchikey`` is the first-block (14-character) key exactly as SIRIUS's
    ``StructureCandidateFormula.inchiKey`` returns it -- no truncation step,
    since SIRIUS never returns a longer key. ``smiles`` is RDKit-canonicalized
    with stereochemistry stripped before insert, or stored verbatim when
    RDKit can't parse it. ``inchi`` is RDKit's InChI of SIRIUS's SMILES,
    stereochemistry included, and NULL when RDKit can't produce one. ``name``
    is SIRIUS's structure name. Every column holds what the first run that
    stored the Molecule reported.
    """

    __tablename__ = "molecules"

    molecule_id: Mapped[int] = mapped_column(
        sa.Integer, MOLECULE_ID_SEQUENCE, primary_key=True
    )
    inchikey: Mapped[str] = mapped_column(
        sa.String(INCHIKEY_FIRST_BLOCK_LENGTH), unique=True
    )
    smiles: Mapped[str] = mapped_column(sa.String)
    molecular_formula: Mapped[str] = mapped_column(sa.String)
    name: Mapped[str | None] = mapped_column(sa.String)
    inchi: Mapped[str | None] = mapped_column(sa.String)


class MoleculeLink(Base):
    """One entry of a Molecule in a structure database, PubChem included.

    ``database`` and ``link_id`` are SIRIUS's `DBLink.name` and `DBLink.id`;
    ``link_id`` is NULL where SIRIUS returns none, which it spells as the text
    ``null``.
    """

    __tablename__ = "molecule_links"
    __table_args__ = (
        sa.UniqueConstraint(
            "molecule_id", "database", "link_id", name="uq_molecule_links"
        ),
    )

    molecule_link_id: Mapped[int] = mapped_column(
        sa.Integer, MOLECULE_LINK_ID_SEQUENCE, primary_key=True
    )
    molecule_id: Mapped[int] = mapped_column(sa.ForeignKey("molecules.molecule_id"))
    database: Mapped[str] = mapped_column(sa.String)
    link_id: Mapped[str | None] = mapped_column(sa.String)


class FormulaCandidate(Base):
    """One Formula candidate SIRIUS returns for a Feature (GLOSSARY.md).

    Stored for every analysed Feature, with or without a structure candidate.
    ``formula_id`` is SIRIUS's own id, unique within the Feature;
    ``molecular_formula``, ``rank``, the scores, ``explained_peaks`` and
    ``explained_intensity`` (a fraction, 0 to 1) are as SIRIUS gives them.
    ``lipid_class`` is SIRIUS's lipid species (LIPID MAPS notation, the API's
    ``lipid_annotation.lipid_species``), its TSV's ``lipidClass``.

    The mass errors are in ppm (ADR 0007). The signed median is SIRIUS's own;
    the absolute median is taken over the fragmentation tree's measured
    fragments, the precursor included when measured; the precursor's is the
    tree root's when measured, else the Feature's ion mass against the
    candidate's theoretical ion mass.

    A column is NULL where SIRIUS gives no value.
    """

    __tablename__ = "formula_candidates"
    __table_args__ = (
        sa.UniqueConstraint(
            "feature_id", "formula_id", name="uq_formula_candidates_feature_formula"
        ),
        # What `annotations`' composite foreign key references.
        sa.UniqueConstraint(
            "formula_candidate_id",
            "feature_id",
            name="uq_formula_candidates_id_feature",
        ),
    )

    formula_candidate_id: Mapped[int] = mapped_column(
        sa.Integer, FORMULA_CANDIDATE_ID_SEQUENCE, primary_key=True
    )
    feature_id: Mapped[int] = mapped_column(sa.ForeignKey("features.feature_id"))
    formula_id: Mapped[str] = mapped_column(sa.String)
    molecular_formula: Mapped[str] = mapped_column(sa.String)
    #: An `adduct` enum value: the Adduct as SIRIUS spells it, mapped through
    #: `adduct.resolve_adduct`. Stored here only (ADR 0007).
    adduct: Mapped[str] = mapped_column(ADDUCT_TYPE)
    rank: Mapped[int] = mapped_column(sa.Integer)
    sirius_score: Mapped[float | None] = mapped_column(sa.Double)
    sirius_score_normalized: Mapped[float | None] = mapped_column(sa.Double)
    tree_score: Mapped[float | None] = mapped_column(sa.Double)
    isotope_score: Mapped[float | None] = mapped_column(sa.Double)
    explained_peaks: Mapped[int | None] = mapped_column(sa.Integer)
    explained_intensity: Mapped[float | None] = mapped_column(sa.Double)
    signed_median_mass_error_ppm: Mapped[float | None] = mapped_column(sa.Double)
    absolute_median_mass_error_ppm: Mapped[float | None] = mapped_column(sa.Double)
    precursor_mass_error_ppm: Mapped[float | None] = mapped_column(sa.Double)
    lipid_class: Mapped[str | None] = mapped_column(sa.String)


class Annotation(Base):
    """One feature-structure-candidate pair: a candidate's score joined to its feature.

    Its Formula candidate, which holds the Adduct, belongs to the same
    Feature. ``feature_id`` is what allows one row per Feature and Molecule.
    """

    __tablename__ = "annotations"
    __table_args__ = (
        sa.UniqueConstraint(
            "feature_id", "molecule_id", name="uq_annotations_feature_molecule"
        ),
        sa.ForeignKeyConstraint(
            ["formula_candidate_id", "feature_id"],
            [
                "formula_candidates.formula_candidate_id",
                "formula_candidates.feature_id",
            ],
            name="fk_annotations_formula_candidate",
        ),
    )

    annotation_id: Mapped[int] = mapped_column(
        sa.Integer, ANNOTATION_ID_SEQUENCE, primary_key=True
    )
    feature_id: Mapped[int] = mapped_column(sa.ForeignKey("features.feature_id"))
    molecule_id: Mapped[int] = mapped_column(sa.ForeignKey("molecules.molecule_id"))
    rank: Mapped[int] = mapped_column(sa.Integer)
    csi_score: Mapped[float] = mapped_column(sa.Double)
    tanimoto_similarity: Mapped[float] = mapped_column(sa.Double)
    #: Only populated when SIRIUS actually computed an MCES distance for the
    #: candidate: a plain CSI:FingerID structure database search leaves it
    #: unset (`tests/test_sirius_qtof_integration.py` observes `None` here
    #: against a real SIRIUS 6.3.3 run), and no endpoint opt-field requests
    #: it -- `StructureCandidateOptField` has no MCES member.
    mces_dist_to_top_hit: Mapped[float | None] = mapped_column(sa.Double)
    xlogp: Mapped[float] = mapped_column(sa.Double)
    formula_candidate_id: Mapped[int] = mapped_column(sa.Integer)


class CompoundClass(Base):
    """One Compound class of one Formula candidate.

    Every Annotation of that Formula candidate shares these classes
    (GLOSSARY.md).
    `slot` names the `CompoundClasses` summary field the class fills, or is
    `classyfire_other` for a likely ClassyFire class outside that summary;
    `lineage_position` is its 0-based position in the ClassyFire lineage,
    least specific first, and is NULL for every other slot. `ontology`,
    `level`, `level_index`, `class_id` and `probability` are SIRIUS's
    `type`, `level`, `levelIndex`, `id` and `probability`, as given.
    """

    __tablename__ = "compound_classes"

    compound_class_id: Mapped[int] = mapped_column(
        sa.Integer, COMPOUND_CLASS_ID_SEQUENCE, primary_key=True
    )
    formula_candidate_id: Mapped[int] = mapped_column(
        sa.ForeignKey("formula_candidates.formula_candidate_id")
    )
    ontology: Mapped[str | None] = mapped_column(COMPOUND_CLASS_ONTOLOGY_TYPE)
    slot: Mapped[str] = mapped_column(COMPOUND_CLASS_SLOT_TYPE)
    lineage_position: Mapped[int | None] = mapped_column(sa.Integer)
    name: Mapped[str | None] = mapped_column(sa.String)
    level: Mapped[str | None] = mapped_column(sa.String)
    level_index: Mapped[int | None] = mapped_column(sa.Integer)
    #: Undefined for some ontologies, per SIRIUS.
    class_id: Mapped[int | None] = mapped_column(sa.Integer)
    probability: Mapped[float | None] = mapped_column(sa.Double)


class KdeModel(Base):
    """One `fit-kde` run's pickled calibration model.

    The artifact is a dict keyed by Ionization mode, each holding a correct
    and an incorrect density. `subsample_seed` and `incorrect_subsample_size`
    record how the incorrect density's training rows were subsampled: the seed
    and the per-mode cap. `*_incorrect_rows_used` is the number of rows each
    mode's incorrect density was actually fitted on (the cap, or all of the
    mode's incorrect rows when there were fewer).
    """

    __tablename__ = "kde_models"

    kde_model_id: Mapped[int] = mapped_column(
        sa.Integer, sa.Sequence("kde_models_kde_model_id_seq"), primary_key=True
    )
    fitted_at: Mapped[datetime] = mapped_column(
        sa.DateTime, server_default=sa.func.now()
    )
    artifact_path: Mapped[str] = mapped_column(sa.String)
    subsample_seed: Mapped[int] = mapped_column(sa.BigInteger)
    incorrect_subsample_size: Mapped[int] = mapped_column(sa.Integer)
    positive_incorrect_rows_used: Mapped[int] = mapped_column(sa.Integer)
    negative_incorrect_rows_used: Mapped[int] = mapped_column(sa.Integer)


class CalibrationDensities(Base):
    """One KDE model version's correct and incorrect log densities for one annotation.

    Many rows per annotation -- one per KDE model version ever applied to it
    -- so refitting the calibration never erases the ability to compare old
    and new results. Both values are natural-log densities (`logpdf`) at the
    annotation's (ion mass, CSI:FingerID score) in its run's Ionization mode.
    """

    __tablename__ = "calibration_densities"

    annotation_id: Mapped[int] = mapped_column(
        sa.ForeignKey("annotations.annotation_id"), primary_key=True
    )
    kde_model_id: Mapped[int] = mapped_column(
        sa.ForeignKey("kde_models.kde_model_id"), primary_key=True
    )
    log_correct_density: Mapped[float] = mapped_column(sa.Double)
    log_incorrect_density: Mapped[float] = mapped_column(sa.Double)


class CalibrationModel(Base):
    """One `fit-calibration` run's reduced logits, one per Ionization mode (ADR 0008).

    Each column of JSON is keyed by Ionization mode, or by CSI:FingerID
    predictor for the checksums. `fitted_logits` holds each mode's
    `logit.FittedLogit` as `dataclasses.asdict` gives it.
    `training_structure_checksums` are the SHA-256 of the published lists that
    said which Features are seen. `features_used` holds the unseen Features
    each mode was fitted on, as `with_correct_assignment` and
    `without_correct_assignment`.
    """

    __tablename__ = "calibration_models"

    calibration_model_id: Mapped[int] = mapped_column(
        sa.Integer,
        sa.Sequence("calibration_models_calibration_model_id_seq"),
        primary_key=True,
    )
    fitted_at: Mapped[datetime] = mapped_column(
        sa.DateTime, server_default=sa.func.now()
    )
    fitted_logits: Mapped[dict[str, object]] = mapped_column(sa.JSON)
    training_structure_checksums: Mapped[dict[str, str]] = mapped_column(sa.JSON)
    features_used: Mapped[dict[str, dict[str, int]]] = mapped_column(sa.JSON)


class CalibrationResult(Base):
    """One calibration model's log evidence ratio for one annotation.

    Many rows per annotation, one per calibration model ever applied to it, so
    that the values of several models coexist. The Evidence ratio
    (GLOSSARY.md) is stored as its natural logarithm.
    """

    __tablename__ = "calibration_results"

    annotation_id: Mapped[int] = mapped_column(
        sa.ForeignKey("annotations.annotation_id"), primary_key=True
    )
    calibration_model_id: Mapped[int] = mapped_column(
        sa.ForeignKey("calibration_models.calibration_model_id"), primary_key=True
    )
    log_evidence_ratio: Mapped[float] = mapped_column(sa.Double)


#: The tables holding only values derived from the SIRIUS results. A database
#: may lack any of them, unlike every other table (ADR 0007): opening it for
#: writing creates them, and a read-only one is used without them.
_CALIBRATION_TABLES = frozenset(
    model.__tablename__
    for model in (KdeModel, CalibrationDensities, CalibrationModel, CalibrationResult)
)


def create_database(db_path: str | Path) -> Engine:
    """Open (creating if needed) the DuckDB file at ``db_path`` with every table.

    Safe to call on every CLI startup to guarantee the schema exists before
    writing. A new or empty database gets the tables; one that already has
    them is left untouched, except that the calibration tables it lacks are
    created. The other exception is an existing database whose
    ``adduct`` enum holds a strict subset of ``adduct.ADDUCTS``: it is widened
    in place, keeping every stored row (ADR 0005). Pass the literal string
    ``":memory:"`` for an in-memory database (used in tests).

    Returns the :class:`~sqlalchemy.Engine` bound to the database, ready for
    callers to open sessions/connections against.

    Raises:
        UnknownStoredAdductError: the database's ``adduct`` enum holds a value
            not in ``adduct.ADDUCTS``; the database is left as it was.
        OutdatedDatabaseError: the database's layout is not the current one;
            the database is left as it was.
    """
    if str(db_path) == ":memory:":
        engine = sa.create_engine("duckdb:///:memory:")
    else:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        engine = sa.create_engine(f"duckdb:///{path}")
    try:
        _refuse_unknown_adducts(engine)
        _refuse_other_layout(engine, db_path)
        _widen_adduct_enum(engine)
    except BaseException:
        engine.dispose()
        raise
    Base.metadata.create_all(engine)
    return engine


def open_database_read_only(db_path: str | Path) -> Engine:
    """Open the existing DuckDB file at ``db_path`` without being able to change it.

    Unlike :func:`create_database`, creates no file or table and widens no
    enum. The file must exist.

    Raises:
        OutdatedDatabaseError: the database's layout is not the current one.
    """
    engine = sa.create_engine(
        f"duckdb:///{Path(db_path)}", connect_args={"read_only": True}
    )
    try:
        _refuse_other_layout(engine, db_path)
    except BaseException:
        engine.dispose()
        raise
    return engine


def _stored_adducts(connection: sa.Connection) -> list[str] | None:
    """The values of the database's `adduct` enum type, or None when it has none."""
    return connection.exec_driver_sql(
        "SELECT labels FROM duckdb_types() "
        "WHERE type_name = 'adduct' AND database_name = current_database() "
        "AND schema_name = current_schema()"
    ).scalar()


def _holds_adduct(column_type: sa.types.TypeEngine[object]) -> bool:
    """Whether a column of this type stores `adduct` enum values, singly or as a list."""
    value_type = (
        column_type.item_type if isinstance(column_type, sa.ARRAY) else column_type
    )
    return isinstance(value_type, sa.Enum) and value_type.name == ADDUCT_TYPE.name


def _list_suffix(column: sa.Column[object]) -> str:
    """`[]` for a list column, else nothing: the suffix of its SQL type name."""
    return "[]" if isinstance(column.type, sa.ARRAY) else ""


def _column_types(connection: sa.Connection) -> dict[tuple[str, str], str]:
    """DuckDB's type of every column of the model tables the database has.

    Keyed by (table, column). An enum's type lists its values. A column of
    `adduct` values is given without them, because a narrower `adduct` enum is
    not another layout: it is widened in place (ADR 0005).
    """
    rows = connection.exec_driver_sql(
        "SELECT table_name, column_name, data_type FROM duckdb_columns() "
        "WHERE database_name = current_database() "
        "AND schema_name = current_schema()"
    )
    types: dict[tuple[str, str], str] = {}
    for table_name, column_name, data_type in rows:
        table = Base.metadata.tables.get(table_name)
        if table is None:
            continue
        column = table.columns.get(column_name)
        if (
            column is not None
            and _holds_adduct(column.type)
            and data_type.startswith("ENUM(")
        ):
            data_type = f"ENUM{_list_suffix(column)}"
        types[table_name, column_name] = data_type
    return types


def _refuse_other_layout(engine: Engine, db_path: str | Path) -> None:
    """Raise unless the database has the models' columns, or none of their tables.

    A calibration table may be missing altogether.

    The current layout is read back from an in-memory database created from the
    models, so both sides are spelled by DuckDB.

    Raises:
        OutdatedDatabaseError: naming every column that differs.
    """
    with engine.connect() as connection:
        stored = _column_types(connection)
    if not stored:
        return
    reference = sa.create_engine("duckdb:///:memory:")
    try:
        with reference.begin() as connection:
            Base.metadata.create_all(connection)
            current = _column_types(connection)
    finally:
        reference.dispose()
    missing = _CALIBRATION_TABLES - {table for table, _ in stored}
    differences = sorted(
        f"{table}.{column}"
        for table, column in stored.keys() | current.keys()
        if table not in missing
        and stored.get((table, column)) != current.get((table, column))
    )
    if differences:
        raise OutdatedDatabaseError(db_path, differences)


def _tables_to_rebuild(connection: sa.Connection) -> list[sa.Table]:
    """Every existing table with an adduct column, and every one that references one of those.

    DuckDB can't change a column of a table another table's foreign key
    references, so those tables are rebuilt with it. Parents come first.
    A file that has the type but no tables has nothing to rebuild.
    """
    inspector = sa.inspect(connection)
    tables = [
        table
        for table in Base.metadata.sorted_tables
        if inspector.has_table(table.name)
    ]
    rebuilt = {
        table
        for table in tables
        if any(_holds_adduct(column.type) for column in table.columns)
    }
    # `sorted_tables` lists parents first, so one pass reaches every descendant.
    for table in tables:
        if any(
            foreign_key.column.table in rebuilt for foreign_key in table.foreign_keys
        ):
            rebuilt.add(table)
    return [table for table in tables if table in rebuilt]


def _rebuild_with_current_adducts(connection: sa.Connection) -> None:
    """Re-create every adduct-dependent table under a widened `adduct` type, keeping its rows.

    DuckDB has no `ALTER TYPE ... ADD VALUE`, and `ALTER TABLE ... SET DATA
    TYPE` refuses a table other tables reference. So the rows of the affected
    tables are parked in temporary tables as text, the tables and the type are
    dropped, `create_all` re-creates both from the current models, and the
    rows go back in. Sequences are separate objects and keep their position.
    """
    quote = connection.dialect.identifier_preparer.quote
    tables = _tables_to_rebuild(connection)

    def parked(table: sa.Table) -> str:
        return quote(f"{table.name}__widening")

    for table in tables:
        columns = ", ".join(
            f"CAST({quote(column.name)} AS VARCHAR{_list_suffix(column)}) "
            f"AS {quote(column.name)}"
            if _holds_adduct(column.type)
            else quote(column.name)
            for column in table.columns
        )
        connection.exec_driver_sql(
            f"CREATE TEMP TABLE {parked(table)} AS "
            f"SELECT {columns} FROM {quote(table.name)}"
        )
    for table in reversed(tables):
        connection.execute(sa.schema.DropTable(table))
    connection.exec_driver_sql(f"DROP TYPE {quote(ADDUCT_TYPE.name)}")
    Base.metadata.create_all(connection, tables=tables)
    for table in tables:
        restored = ", ".join(
            f"CAST({quote(column.name)} AS "
            f"{quote(ADDUCT_TYPE.name)}{_list_suffix(column)})"
            if _holds_adduct(column.type)
            else quote(column.name)
            for column in table.columns
        )
        names = ", ".join(quote(column.name) for column in table.columns)
        connection.exec_driver_sql(
            f"INSERT INTO {quote(table.name)} ({names}) "
            f"SELECT {restored} FROM {parked(table)}"
        )
        connection.exec_driver_sql(f"DROP TABLE {parked(table)}")


def _refuse_unknown_adducts(engine: Engine) -> None:
    """Refuse a database a newer version wrote, before judging its layout.

    Raises:
        UnknownStoredAdductError: the stored enum holds a value not in `ADDUCTS`.
    """
    with engine.connect() as connection:
        stored = _stored_adducts(connection) or []
    unknown = [value for value in stored if value not in ADDUCTS]
    if unknown:
        raise UnknownStoredAdductError(unknown)


def _widen_adduct_enum(engine: Engine) -> None:
    """Bring an existing database's `adduct` enum up to `ADDUCTS`, keeping its rows.

    Does nothing when the database has no `adduct` type yet or holds exactly
    `ADDUCTS`; the whole conversion is one transaction. The stored values must
    all be in `ADDUCTS`.
    """
    with engine.begin() as connection:
        stored = _stored_adducts(connection)
        if stored is not None and set(stored) != set(ADDUCTS):
            _rebuild_with_current_adducts(connection)
