"""Tests for the single-source-of-truth DuckDB schema.

Exercises the real SQLAlchemy models against a real DuckDB engine (in-memory
or a temp file), per the project's testing decisions: DuckDB is embedded and
fast enough that mocking it would only hide bugs in the actual schema.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import sqlalchemy as sa
from db_helpers import add_formula_candidate
from sqlalchemy.orm import Session

from feature_probabilities.adduct import ADDUCTS
from feature_probabilities.schema import (
    COMPOUND_CLASS_SLOT_TYPE,
    SLOT_NPC_PATHWAY,
    SOURCE_KIND_FIELD_MZML,
    SOURCE_KIND_GROUND_TRUTH_MSNLIB,
    Annotation,
    Base,
    CalibrationDensities,
    CalibrationModel,
    CalibrationResult,
    CompoundClass,
    Extract,
    Feature,
    FormulaCandidate,
    KdeModel,
    Molecule,
    MoleculeLink,
    OutdatedDatabaseError,
    SiriusRun,
    Species,
    UnknownStoredAdductError,
    create_database,
    open_database_read_only,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

EXPECTED_TABLE_NAMES = {
    "species",
    "extracts",
    "sirius_runs",
    "features",
    "molecules",
    "formula_candidates",
    "molecule_links",
    "annotations",
    "compound_classes",
    "kde_models",
    "calibration_densities",
    "calibration_models",
    "calibration_results",
}


def _insert_full_graph(session: Session) -> dict[str, int]:
    """Insert one valid row per table, in FK-respecting order, and flush.

    Returns the assigned primary keys so callers can build on top of a known-
    good baseline (e.g. to test a *second* conflicting insert).
    """
    species = Species(
        taxon_scientific_name="Panthera leo", ncbi_taxid=9689, family="Felidae"
    )
    session.add(species)
    session.flush()

    extract = Extract(
        sample_id="EX-001",
        species_id=species.species_id,
        organ="leaf",
        extra_metadata={"collector": "field team A"},
    )
    session.add(extract)
    session.flush()

    run = SiriusRun(
        extract_id=extract.extract_id,
        source_kind=SOURCE_KIND_FIELD_MZML,
        input_file_checksum="a" * 64,
        import_params_checksum="b" * 64,
        analysis_params_checksum="c" * 64,
        sirius_version="6.0.0",
        pysirius_client_version="1.0.0",
        ionization_mode="positive",
        instrument_type="Orbitrap",
        input_file_path="/data/sample.mzML",
    )
    session.add(run)
    session.flush()

    feature = Feature(
        run_id=run.run_id,
        external_feature_id="feature-1",
        ion_mass=301.1234,
        charge=1,
        detected_adducts=["[M+H]+"],
        rt_start_seconds=10.0,
        rt_end_seconds=12.0,
        rt_apex_seconds=11.0,
        quality="GOOD",
        true_inchikey=None,
    )
    molecule = Molecule(
        inchikey="AXFAVZQXPFQIEI",
        smiles="CCO",
        molecular_formula="C2H6O",
        name="ethanol",
        inchi="InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
    )
    session.add_all([feature, molecule])
    session.flush()

    session.add(
        MoleculeLink(
            molecule_id=molecule.molecule_id, database="PUBCHEM", link_id="702"
        )
    )
    formula_candidate = add_formula_candidate(session, feature.feature_id)

    annotation = Annotation(
        feature_id=feature.feature_id,
        molecule_id=molecule.molecule_id,
        rank=1,
        csi_score=0.9,
        tanimoto_similarity=0.8,
        mces_dist_to_top_hit=0.0,
        xlogp=1.2,
        formula_candidate_id=formula_candidate.formula_candidate_id,
    )
    session.add(annotation)
    session.flush()

    kde_model = KdeModel(
        artifact_path="/artifacts/kde-v1.pkl",
        subsample_seed=0,
        incorrect_subsample_size=20_000,
        positive_incorrect_rows_used=1,
        negative_incorrect_rows_used=1,
    )
    session.add(kde_model)
    session.flush()

    calibration_densities = CalibrationDensities(
        annotation_id=annotation.annotation_id,
        kde_model_id=kde_model.kde_model_id,
        log_correct_density=-3.5,
        log_incorrect_density=-7.25,
    )
    session.add(calibration_densities)
    calibration_model = CalibrationModel(
        fitted_logits={"positive": {}},
        training_structure_checksums={"1": "d" * 64},
        features_used={"positive": {}},
    )
    session.add(calibration_model)
    session.flush()

    session.add(
        CalibrationResult(
            annotation_id=annotation.annotation_id,
            calibration_model_id=calibration_model.calibration_model_id,
            log_evidence_ratio=1.5,
        )
    )
    session.flush()

    return {
        "species_id": species.species_id,
        "extract_id": extract.extract_id,
        "run_id": run.run_id,
        "feature_id": feature.feature_id,
        "molecule_id": molecule.molecule_id,
        "formula_candidate_id": formula_candidate.formula_candidate_id,
        "annotation_id": annotation.annotation_id,
        "kde_model_id": kde_model.kde_model_id,
        "calibration_model_id": calibration_model.calibration_model_id,
    }


def test_create_database_creates_a_file_containing_every_table(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "fresh" / "database.duckdb"

    engine = create_database(db_path)

    assert db_path.exists()
    assert set(sa.inspect(engine).get_table_names()) == EXPECTED_TABLE_NAMES
    engine.dispose()


def test_create_database_is_idempotent_and_preserves_existing_data(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "database.duckdb"
    engine = create_database(db_path)
    with Session(engine) as session:
        session.add(Species(taxon_scientific_name="Panthera leo"))
        session.commit()
    engine.dispose()

    reopened = create_database(db_path)

    with Session(reopened) as session:
        assert session.scalar(sa.select(sa.func.count()).select_from(Species)) == 1
    reopened.dispose()


def test_create_database_stores_every_adduct_column_as_the_adduct_enum(
    tmp_path: Path,
) -> None:
    """One closed `adduct` type, so adducts compare by equality (ADR 0005)."""
    db_path = tmp_path / "database.duckdb"
    engine = create_database(db_path)
    with engine.connect() as connection:
        column_types = dict(
            connection.exec_driver_sql(
                "SELECT table_name || '.' || column_name, data_type "
                "FROM information_schema.columns "
                "WHERE (table_name, column_name) IN "
                "(('formula_candidates', 'adduct'), ('features', 'detected_adducts'), "
                "('features', 'true_adduct'))"
            ).all()
        )
        labels = (
            connection.exec_driver_sql("SELECT unnest(enum_range(NULL::adduct))")
            .scalars()
            .all()
        )
    engine.dispose()

    assert column_types["formula_candidates.adduct"].startswith("ENUM(")
    assert column_types["features.detected_adducts"].startswith("ENUM(")
    assert column_types["features.detected_adducts"].endswith(")[]")
    assert column_types["features.true_adduct"].startswith("ENUM(")
    assert column_types["features.true_adduct"].endswith(")")
    assert {"[M+H]+", "[M+FA]-", "[M+NH4]+", "[M+?]+", "[M+O+H]+"} <= set(labels)
    assert "[M + CH2O2 - H]-" not in labels


def _all_rows(engine: sa.Engine) -> dict[str, list[sa.Row[tuple[object, ...]]]]:
    """Every row of every table, by table name, in primary-key order."""
    with engine.connect() as connection:
        return {
            table.name: connection.execute(
                sa.select(table).order_by(*table.primary_key.columns)
            ).all()
            for table in Base.metadata.sorted_tables
        }


@pytest.mark.parametrize("opener", [create_database, open_database_read_only])
@pytest.mark.parametrize(
    "outdated",
    [
        "ALTER TABLE compound_classes DROP COLUMN class_id",
        "ALTER TABLE compound_classes ADD COLUMN formula_name VARCHAR",
        "ALTER TABLE compound_classes ALTER COLUMN class_id TYPE VARCHAR",
        "DROP TABLE compound_classes",
        "ALTER TABLE calibration_results ADD COLUMN extra INTEGER",
    ],
)
def test_a_database_with_another_layout_is_refused_and_left_unchanged(
    tmp_path: Path, opener: Callable[[Path], sa.Engine], outdated: str
) -> None:
    db_path = tmp_path / "database.duckdb"
    engine = create_database(db_path)
    with Session(engine) as session:
        _insert_full_graph(session)
        session.commit()
    with engine.begin() as connection:
        connection.exec_driver_sql(outdated)
    engine.dispose()
    before = db_path.read_bytes()

    with pytest.raises(OutdatedDatabaseError, match="[Rr]egenerate") as refusal:
        opener(db_path)

    assert str(db_path) in str(refusal.value)
    assert db_path.read_bytes() == before
    older = sa.create_engine(f"duckdb:///{db_path}")
    with older.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM features").scalar()
    older.dispose()


@pytest.mark.parametrize("opener", [create_database, open_database_read_only])
def test_a_database_made_before_the_calibration_tables_opens_keeping_every_row(
    tmp_path: Path, opener: Callable[[Path], sa.Engine]
) -> None:
    db_path = tmp_path / "database.duckdb"
    engine = create_database(db_path)
    with Session(engine) as session:
        _insert_full_graph(session)
        session.commit()
    derived = [CalibrationResult.__table__, CalibrationModel.__table__]
    Base.metadata.drop_all(engine, tables=derived)
    kept = [table for table in Base.metadata.sorted_tables if table not in derived]
    with engine.connect() as connection:
        stored = [connection.execute(sa.select(table)).all() for table in kept]
    engine.dispose()

    reopened = opener(db_path)

    with reopened.connect() as connection:
        assert [connection.execute(sa.select(table)).all() for table in kept] == stored
    created = {table.name for table in derived} & set(
        sa.inspect(reopened).get_table_names()
    )
    assert len(created) == (2 if opener is create_database else 0)
    reopened.dispose()


def test_a_database_lacking_a_value_of_a_closed_enum_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "database.duckdb"
    with monkeypatch.context() as patch:
        patch.setattr(
            COMPOUND_CLASS_SLOT_TYPE, "enums", [*COMPOUND_CLASS_SLOT_TYPE.enums][:-1]
        )
        create_database(db_path).dispose()

    with pytest.raises(OutdatedDatabaseError):
        create_database(db_path)


def test_another_layout_is_refused_before_the_adduct_enum_is_widened(
    tmp_path: Path,
    database_with_adducts: Callable[[Path, Sequence[str]], sa.Engine],
) -> None:
    db_path = tmp_path / "database.duckdb"
    older = database_with_adducts(db_path, ADDUCTS[:-1])
    with older.begin() as connection:
        connection.exec_driver_sql("ALTER TABLE compound_classes DROP COLUMN class_id")
    older.dispose()
    before = db_path.read_bytes()

    with pytest.raises(OutdatedDatabaseError):
        create_database(db_path)

    assert db_path.read_bytes() == before


def test_an_empty_database_file_gets_the_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "database.duckdb"
    empty = sa.create_engine(f"duckdb:///{db_path}")
    with empty.connect():
        pass
    empty.dispose()

    engine = create_database(db_path)

    with Session(engine) as session:
        _insert_full_graph(session)
    engine.dispose()


def test_opening_a_database_with_a_narrower_adduct_enum_widens_it_keeping_every_row(
    tmp_path: Path,
    database_with_adducts: Callable[[Path, Sequence[str]], sa.Engine],
) -> None:
    new_adduct = "[M+Na]+"
    db_path = tmp_path / "database.duckdb"
    older = database_with_adducts(
        db_path, [adduct for adduct in ADDUCTS if adduct != new_adduct]
    )
    with Session(older) as session:
        ids = _insert_full_graph(session)
        session.add(
            CompoundClass(
                formula_candidate_id=ids["formula_candidate_id"],
                slot=SLOT_NPC_PATHWAY,
                name="Alkaloids",
            )
        )
        session.commit()
    stored = _all_rows(older)
    older.dispose()

    engine = create_database(db_path)

    assert _all_rows(engine) == stored
    with Session(engine) as session:
        feature = Feature(
            run_id=ids["run_id"],
            external_feature_id="feature-2",
            ion_mass=323.1,
            charge=1,
            detected_adducts=[new_adduct],
            true_adduct=new_adduct,
        )
        session.add(feature)
        session.flush()
        formula_candidate = add_formula_candidate(
            session, feature.feature_id, adduct=new_adduct
        )
        session.add(
            Annotation(
                feature_id=feature.feature_id,
                molecule_id=ids["molecule_id"],
                rank=1,
                csi_score=0.7,
                tanimoto_similarity=0.6,
                xlogp=1.2,
                formula_candidate_id=formula_candidate.formula_candidate_id,
            )
        )
        session.commit()
    engine.dispose()


def test_opening_a_database_holding_unknown_adducts_is_refused_naming_each(
    tmp_path: Path,
    database_with_adducts: Callable[[Path, Sequence[str]], sa.Engine],
) -> None:
    db_path = tmp_path / "database.duckdb"
    database_with_adducts(db_path, [*ADDUCTS, "[M+Future]+", "[2M+Future]+"])

    with pytest.raises(UnknownStoredAdductError) as refused:
        create_database(db_path)

    assert "[M+Future]+" in str(refused.value)
    assert "[2M+Future]+" in str(refused.value)


def test_inserting_one_valid_row_per_table_succeeds() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        ids = _insert_full_graph(session)
        session.commit()

        assert session.get(Species, ids["species_id"]) is not None
        assert session.get(Extract, ids["extract_id"]) is not None
        assert session.get(SiriusRun, ids["run_id"]) is not None
        assert session.get(Feature, ids["feature_id"]) is not None
        assert session.get(Molecule, ids["molecule_id"]) is not None
        assert session.get(FormulaCandidate, ids["formula_candidate_id"]) is not None
        assert session.get(Annotation, ids["annotation_id"]) is not None
        assert session.get(KdeModel, ids["kde_model_id"]) is not None
        densities = session.get(
            CalibrationDensities, (ids["annotation_id"], ids["kde_model_id"])
        )
        assert densities is not None
        assert densities.log_correct_density == pytest.approx(-3.5)
        assert densities.log_incorrect_density == pytest.approx(-7.25)


def test_duplicate_taxon_scientific_name_is_rejected() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        session.add(Species(taxon_scientific_name="Panthera leo"))
        session.commit()

        session.add(Species(taxon_scientific_name="Panthera leo"))
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_duplicate_sample_id_is_rejected() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        species = Species(taxon_scientific_name="Panthera leo")
        session.add(species)
        session.flush()
        session.add(Extract(sample_id="EX-001", species_id=species.species_id))
        session.commit()

        session.add(Extract(sample_id="EX-001", species_id=species.species_id))
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_duplicate_inchikey_is_rejected() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        session.add(
            Molecule(inchikey="AXFAVZQXPFQIEI", smiles="CCO", molecular_formula="C2H6O")
        )
        session.commit()

        session.add(
            Molecule(inchikey="AXFAVZQXPFQIEI", smiles="CCN", molecular_formula="C2H7N")
        )
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_duplicate_feature_molecule_annotation_pair_is_rejected() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        ids = _insert_full_graph(session)
        session.commit()

        session.add(
            Annotation(
                feature_id=ids["feature_id"],
                molecule_id=ids["molecule_id"],
                rank=2,
                csi_score=0.5,
                tanimoto_similarity=0.5,
                mces_dist_to_top_hit=1.0,
                xlogp=0.5,
                formula_candidate_id=ids["formula_candidate_id"],
            )
        )
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_duplicate_formula_id_within_a_feature_is_rejected() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        ids = _insert_full_graph(session)
        session.commit()

        with pytest.raises(sa.exc.IntegrityError):
            add_formula_candidate(session, ids["feature_id"])


def test_an_annotation_cannot_use_another_features_formula_candidate() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        ids = _insert_full_graph(session)
        other = Feature(
            run_id=ids["run_id"],
            external_feature_id="feature-2",
            ion_mass=323.1,
            charge=1,
            detected_adducts=["[M+H]+"],
        )
        session.add(other)
        session.commit()

        session.add(
            Annotation(
                feature_id=other.feature_id,
                molecule_id=ids["molecule_id"],
                rank=1,
                csi_score=0.5,
                tanimoto_similarity=0.5,
                xlogp=0.5,
                formula_candidate_id=ids["formula_candidate_id"],
            )
        )
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_sirius_run_extract_id_accepts_null_for_ground_truth_runs() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        run = SiriusRun(
            extract_id=None,
            source_kind=SOURCE_KIND_GROUND_TRUTH_MSNLIB,
            input_file_checksum="a" * 64,
            import_params_checksum=None,
            analysis_params_checksum="c" * 64,
            sirius_version="6.0.0",
            pysirius_client_version="1.0.0",
            ionization_mode="positive",
            instrument_type="Orbitrap",
            input_file_path="/data/chunk-0001.mgf",
        )
        session.add(run)
        session.commit()

        stored = session.get(SiriusRun, run.run_id)
        assert stored is not None
        assert stored.extract_id is None
        assert stored.import_params_checksum is None


def test_sirius_run_extract_id_accepts_a_valid_fk_for_field_runs() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        species = Species(taxon_scientific_name="Panthera leo")
        session.add(species)
        session.flush()
        extract = Extract(sample_id="EX-001", species_id=species.species_id)
        session.add(extract)
        session.flush()

        run = SiriusRun(
            extract_id=extract.extract_id,
            source_kind=SOURCE_KIND_FIELD_MZML,
            input_file_checksum="a" * 64,
            import_params_checksum="b" * 64,
            analysis_params_checksum="c" * 64,
            sirius_version="6.0.0",
            pysirius_client_version="1.0.0",
            ionization_mode="positive",
            instrument_type="Orbitrap",
            input_file_path="/data/sample.mzML",
        )
        session.add(run)
        session.commit()

        stored = session.get(SiriusRun, run.run_id)
        assert stored is not None
        assert stored.extract_id == extract.extract_id


def test_sirius_run_rejects_an_unknown_extract_id() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        run = SiriusRun(
            extract_id=999_999,
            source_kind=SOURCE_KIND_FIELD_MZML,
            input_file_checksum="a" * 64,
            import_params_checksum="b" * 64,
            analysis_params_checksum="c" * 64,
            sirius_version="6.0.0",
            pysirius_client_version="1.0.0",
            ionization_mode="positive",
            instrument_type="Orbitrap",
            input_file_path="/data/sample.mzML",
        )
        session.add(run)
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_sirius_run_rejects_an_unrecognized_source_kind() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        run = SiriusRun(
            extract_id=None,
            source_kind="not_a_real_source_kind",
            input_file_checksum="a" * 64,
            import_params_checksum=None,
            analysis_params_checksum="c" * 64,
            sirius_version="6.0.0",
            pysirius_client_version="1.0.0",
            ionization_mode="positive",
            instrument_type="Orbitrap",
            input_file_path="/data/chunk-0001.mgf",
        )
        session.add(run)
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_duplicate_calibration_densities_for_same_annotation_and_kde_model_is_rejected() -> (
    None
):
    engine = create_database(":memory:")
    with Session(engine) as session:
        ids = _insert_full_graph(session)
        session.commit()

        session.add(
            CalibrationDensities(
                annotation_id=ids["annotation_id"],
                kde_model_id=ids["kde_model_id"],
                log_correct_density=-1.0,
                log_incorrect_density=-2.0,
            )
        )
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_a_duplicate_molecule_link_is_rejected() -> None:
    engine = create_database(":memory:")
    with Session(engine) as session:
        ids = _insert_full_graph(session)
        session.add(
            MoleculeLink(
                molecule_id=ids["molecule_id"], database="PUBCHEM", link_id="702"
            )
        )
        with pytest.raises(sa.exc.IntegrityError):
            session.commit()


def test_schema_metadata_lists_exactly_the_expected_tables() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLE_NAMES
