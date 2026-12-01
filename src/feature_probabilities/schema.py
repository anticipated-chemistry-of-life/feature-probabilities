"""The single-source-of-truth DuckDB schema: SQLAlchemy models for all nine tables.

Every table the pipeline writes to is defined exactly once, here, as a
SQLAlchemy ORM model. There is no hand-maintained SQL DDL file to drift out of
sync — :func:`create_database` derives a fresh (or already-initialized)
DuckDB file's tables directly from these models via the ``duckdb-engine``
dialect.

Table shape and FK-respecting insert order (species must exist before
extracts, extracts before sirius_runs, sirius_runs before features, molecules
before annotations, features/annotations before calibration_densities,
features before compound_classes):

``species`` -> ``extracts`` -> ``sirius_runs`` -> ``features``/``molecules``
-> ``annotations``/``compound_classes`` -> ``kde_models`` ->
``calibration_densities``

See the DuckDB schema decision (issue #4) and its checksum-column follow-up
(issue #5) for the full column-level derivation, and ``GLOSSARY.md`` for the
domain vocabulary (Feature, Structure candidate, Molecule, Annotation,
Compound class, Extract, SIRIUS run, Correct density, Incorrect density)
these tables encode.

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

import sqlalchemy as sa
from sqlalchemy import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from feature_probabilities.adduct import ADDUCTS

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


#: Id sequences of `molecules`, `annotations` and `compound_classes`, exposed
#: so ids can also be allocated in bulk (`nextval` over many rows) rather
#: than one row at a time.
MOLECULE_ID_SEQUENCE = sa.Sequence("molecules_molecule_id_seq")
ANNOTATION_ID_SEQUENCE = sa.Sequence("annotations_annotation_id_seq")
COMPOUND_CLASS_ID_SEQUENCE = sa.Sequence("compound_classes_compound_class_id_seq")

#: The two ontologies CANOPUS predicts compound classes in, spelled as
#: PySirius's `CompoundClassType` values, as a closed DuckDB `ENUM`.
COMPOUND_CLASS_ONTOLOGY_TYPE = sa.Enum(
    "NPC", "ClassyFire", name="compound_class_ontology"
)

#: Which slot of SIRIUS's best-matching `CompoundClasses` summary a stored
#: compound class fills.
SLOT_NPC_PATHWAY = "npc_pathway"
SLOT_NPC_SUPERCLASS = "npc_superclass"
SLOT_NPC_CLASS = "npc_class"
SLOT_CLASSYFIRE_LINEAGE = "classyfire_lineage"
SLOT_CLASSYFIRE_ALTERNATIVE = "classyfire_alternative"
COMPOUND_CLASS_SLOT_TYPE = sa.Enum(
    SLOT_NPC_PATHWAY,
    SLOT_NPC_SUPERCLASS,
    SLOT_NPC_CLASS,
    SLOT_CLASSYFIRE_LINEAGE,
    SLOT_CLASSYFIRE_ALTERNATIVE,
    name="compound_class_slot",
)


class Molecule(Base):
    """The globally deduplicated, skeleton-level chemical identity of a structure candidate.

    ``inchikey`` is the first-block (14-character) key exactly as SIRIUS's
    ``StructureCandidateFormula.inchiKey`` returns it -- no truncation step,
    since SIRIUS never returns a longer key. ``smiles`` is RDKit-canonicalized
    with stereochemistry stripped before insert, or stored verbatim when
    RDKit can't parse it.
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


class Annotation(Base):
    """One feature-structure-candidate pair: a candidate's score joined to its feature."""

    __tablename__ = "annotations"
    __table_args__ = (
        sa.UniqueConstraint(
            "feature_id", "molecule_id", name="uq_annotations_feature_molecule"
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
    #: An `adduct` enum value: the structure candidate's adduct as SIRIUS
    #: spells it, mapped through `adduct.resolve_adduct`.
    adduct: Mapped[str] = mapped_column(ADDUCT_TYPE)
    formula_id: Mapped[str] = mapped_column(sa.String)


class CompoundClass(Base):
    """One best-matching Compound class of one formula candidate of a Feature.

    Every structure candidate whose `annotations.formula_id` equals
    `formula_id` on the same Feature shares these classes (GLOSSARY.md).
    `slot` names the `CompoundClasses` summary field the class fills;
    `lineage_position` is its 0-based position in the ClassyFire lineage,
    least specific first, and is NULL for every other slot. `ontology`,
    `level`, `level_index`, `class_id` and `probability` are SIRIUS's
    `type`, `level`, `levelIndex`, `id` and `probability`, as given.
    """

    __tablename__ = "compound_classes"

    compound_class_id: Mapped[int] = mapped_column(
        sa.Integer, COMPOUND_CLASS_ID_SEQUENCE, primary_key=True
    )
    feature_id: Mapped[int] = mapped_column(sa.ForeignKey("features.feature_id"))
    formula_id: Mapped[str] = mapped_column(sa.String)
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


def create_database(db_path: str | Path) -> Engine:
    """Open (creating if needed) the DuckDB file at ``db_path`` with all nine tables.

    Idempotent and non-destructive: safe to call on every CLI startup to
    guarantee the schema exists before writing. Existing tables and their
    data are left untouched; only missing tables are created. Pass the
    literal string ``":memory:"`` for an in-memory database (used in tests).

    Returns the :class:`~sqlalchemy.Engine` bound to the database, ready for
    callers to open sessions/connections against.
    """
    if str(db_path) == ":memory:":
        engine = sa.create_engine("duckdb:///:memory:")
    else:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        engine = sa.create_engine(f"duckdb:///{path}")
    Base.metadata.create_all(engine)
    return engine
