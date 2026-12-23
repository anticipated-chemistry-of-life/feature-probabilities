"""Tests for the SIRIUS run cache lookup and persistence.

Exercises `FakeSirius` (the one seam, per issue #9's Testing Decisions) plus
a real (in-memory) DuckDB engine -- no further mocking, per the project's
testing decisions.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from PySirius import (
    AlignedFeature,
    CompoundClass,
    CompoundClasses,
    CompoundClassType,
    ConfidenceMode,
    DataQuality,
    DBLink,
    FeatureAnnotations,
    JobSubmission,
    LcmsSubmissionParameters,
    StructureCandidateFormula,
)
from PySirius import (
    FormulaCandidate as SiriusFormulaCandidate,
)
from PySirius.models.annotated_spectrum import AnnotatedSpectrum
from PySirius.models.basic_spectrum import BasicSpectrum
from PySirius.models.deviation import Deviation
from PySirius.models.fragment_node import FragmentNode
from PySirius.models.fragmentation_tree import FragmentationTree
from PySirius.models.isotope_pattern_annotation import IsotopePatternAnnotation
from PySirius.models.lipid_annotation import LipidAnnotation
from PySirius.models.simple_peak import SimplePeak
from PySirius.models.spectrum_annotation import SpectrumAnnotation
from rdkit import Chem
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities import run_cache
from feature_probabilities.adduct import UnknownAdductError
from feature_probabilities.run_cache import (
    SiriusRunRequest,
    get_or_create_run,
)
from feature_probabilities.schema import (
    SOURCE_KIND_FIELD_MZML,
    SOURCE_KIND_GROUND_TRUTH_MSNLIB,
    Annotation,
    Feature,
    FormulaCandidate,
    Molecule,
    MoleculeLink,
    SiriusRun,
    create_database,
)
from feature_probabilities.schema import CompoundClass as StoredCompoundClass
from feature_probabilities.sirius import FeatureStructureCandidate
from feature_probabilities.sirius_fake import FakeSirius


def _write_input_file(
    tmp_path: Path, name: str = "input.mzml", content: bytes = b"spectra bytes"
) -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def _request(
    tmp_path: Path,
    input_file: Path,
    *,
    analysis_params: JobSubmission | None = None,
    import_params: LcmsSubmissionParameters | None = None,
    sirius_version: str = "6.0.0",
    annotated_qualities: frozenset[DataQuality] | None = None,
    top_k: int = 200,
    source_kind: str = SOURCE_KIND_FIELD_MZML,
) -> SiriusRunRequest:
    return SiriusRunRequest(
        input_file=input_file,
        project_path=tmp_path / "project.sirius",
        source_kind=source_kind,
        extract_id=None,
        import_params=import_params,
        analysis_params=analysis_params
        if analysis_params is not None
        else JobSubmission(recompute=False),
        sirius_version=sirius_version,
        pysirius_client_version="1.0.0",
        ionization_mode="positive",
        instrument_type="Orbitrap",
        annotated_qualities=annotated_qualities,
        top_k=top_k,
    )


def _feature(feature_id: str, ion_mass: float) -> AlignedFeature:
    return AlignedFeature(
        aligned_feature_id=feature_id,
        external_feature_id=feature_id,
        ion_mass=ion_mass,
        charge=1,
        detected_adducts=["[M+H]+"],
    )


def _candidate(
    inchi_key: str, smiles: str = "CCO", **overrides: object
) -> StructureCandidateFormula:
    fields = {
        "inchi_key": inchi_key,
        "smiles": smiles,
        "rank": 1,
        "csi_score": -100.0,
        "tanimoto_similarity": 0.9,
        "mces_dist_to_top_hit": 0.0,
        "molecular_formula": "C2H6O",
        "adduct": "[M+H]+",
        "formula_id": "formula-1",
        "xlog_p": 0.5,
    }
    fields.update(overrides)
    return StructureCandidateFormula(**fields)


def _fake_for(input_file: Path) -> FakeSirius:
    """A `FakeSirius` whose canned candidate carries every NOT NULL annotation field."""
    feature = _feature("feat-1", ion_mass=301.1234)
    return FakeSirius(
        canned_features={input_file: [feature]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(
                    feature=feature, candidate=_candidate("AXFAVZQXPFQIEI")
                )
            ]
        },
    )


def test_first_time_processing_calls_the_wrapper_and_persists_expected_rows(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        result = get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        assert result.from_cache is False
        assert len(fake.import_spectra_calls) == 1
        assert len(fake.run_calls) == 1
        assert len(result.features) == 1
        assert len(result.annotations) == 1

        assert session.scalars(select(SiriusRun)).all() != []
        molecule = session.scalars(select(Molecule)).one()
        assert molecule.inchikey == "AXFAVZQXPFQIEI"


def test_second_identical_call_makes_zero_wrapper_calls_and_returns_same_run(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        request = _request(tmp_path, input_file)
        first = get_or_create_run(session, fake, request)
        session.commit()

        second = get_or_create_run(session, fake, request)
        session.commit()

        assert len(fake.import_spectra_calls) == 1
        assert len(fake.run_calls) == 1
        assert second.from_cache is True
        assert second.run.run_id == first.run.run_id
        assert [f.feature_id for f in second.features] == [
            f.feature_id for f in first.features
        ]


def test_changing_input_file_bytes_forces_a_new_coexisting_run(tmp_path: Path) -> None:
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        request = _request(tmp_path, input_file)
        first = get_or_create_run(session, fake, request)
        session.commit()

        input_file.write_bytes(b"different bytes entirely")
        second = get_or_create_run(session, fake, request)
        session.commit()

        assert len(fake.import_spectra_calls) == 2
        assert second.from_cache is False
        assert second.run.run_id != first.run.run_id
        assert len(session.scalars(select(SiriusRun)).all()) == 2


def test_changing_import_params_checksum_forces_a_new_coexisting_run(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        request_a = _request(
            tmp_path, input_file, import_params=LcmsSubmissionParameters(min_snr=3)
        )
        first = get_or_create_run(session, fake, request_a)
        session.commit()

        request_b = _request(
            tmp_path, input_file, import_params=LcmsSubmissionParameters(min_snr=10)
        )
        second = get_or_create_run(session, fake, request_b)
        session.commit()

        assert len(fake.import_spectra_calls) == 2
        assert second.from_cache is False
        assert second.run.run_id != first.run.run_id


def test_changing_analysis_params_checksum_forces_a_new_coexisting_run(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        request_a = _request(
            tmp_path,
            input_file,
            analysis_params=JobSubmission(
                formula_id_params={"enabled": True, "number_of_candidates": 10}
            ),
        )
        first = get_or_create_run(session, fake, request_a)
        session.commit()

        request_b = _request(
            tmp_path,
            input_file,
            analysis_params=JobSubmission(
                formula_id_params={"enabled": True, "number_of_candidates": 25}
            ),
        )
        second = get_or_create_run(session, fake, request_b)
        session.commit()

        assert len(fake.run_calls) == 2
        assert second.from_cache is False
        assert second.run.run_id != first.run.run_id


def test_a_forced_reruns_row_is_still_found_by_a_later_unforced_run(
    tmp_path: Path,
) -> None:
    """`recompute` must not fork the cache.

    It is set from `--force` and controls whether SIRIUS redoes work, not
    what it computes, so a forced run's row has to stay reachable -- else
    one `--force` makes every later invocation recompute from scratch and
    append a duplicate set of feature/annotation rows.
    """
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        forced = _request(
            tmp_path, input_file, analysis_params=JobSubmission(recompute=True)
        )
        first = get_or_create_run(session, fake, forced, force=True)
        session.commit()

        unforced = _request(
            tmp_path, input_file, analysis_params=JobSubmission(recompute=False)
        )
        second = get_or_create_run(session, fake, unforced)
        session.commit()

        assert second.from_cache is True
        assert second.run.run_id == first.run.run_id
        assert len(fake.run_calls) == 1
        assert len(session.scalars(select(Feature)).all()) == len(first.features)


def test_changing_sirius_version_forces_a_new_coexisting_run(tmp_path: Path) -> None:
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        request_a = _request(tmp_path, input_file, sirius_version="6.0.0")
        first = get_or_create_run(session, fake, request_a)
        session.commit()

        request_b = _request(tmp_path, input_file, sirius_version="6.1.0")
        second = get_or_create_run(session, fake, request_b)
        session.commit()

        assert len(fake.import_spectra_calls) == 2
        assert second.from_cache is False
        assert second.run.run_id != first.run.run_id


def test_force_true_calls_the_wrapper_even_with_a_matching_row(tmp_path: Path) -> None:
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        request = _request(tmp_path, input_file)
        first = get_or_create_run(session, fake, request)
        session.commit()

        second = get_or_create_run(session, fake, request, force=True)
        session.commit()

        assert len(fake.import_spectra_calls) == 2
        assert len(fake.run_calls) == 2
        assert second.from_cache is False
        assert second.run.run_id != first.run.run_id


def test_changing_the_quality_filter_forces_a_new_coexisting_run(
    tmp_path: Path,
) -> None:
    """A filtered run annotates a different feature set than an unfiltered one."""
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        first = get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        filtered = _request(
            tmp_path,
            input_file,
            annotated_qualities=frozenset({DataQuality.GOOD, DataQuality.DECENT}),
        )
        second = get_or_create_run(session, fake, filtered)
        session.commit()

        assert second.from_cache is False
        assert second.run.run_id != first.run.run_id
        assert len(fake.import_spectra_calls) == 2


def test_no_feature_passing_the_quality_filter_skips_the_analysis_job(
    tmp_path: Path,
) -> None:
    """An empty `aligned_feature_ids` would not restrict SIRIUS to nothing."""
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        request = _request(
            tmp_path,
            input_file,
            annotated_qualities=frozenset({DataQuality.GOOD}),
        )
        first = get_or_create_run(session, fake, request)
        session.commit()

        assert fake.run_calls == []
        assert first.features == []
        assert first.annotations == []

        second = get_or_create_run(session, fake, request)
        assert second.from_cache is True
        assert len(fake.import_spectra_calls) == 1


def test_changing_top_k_forces_a_new_coexisting_run(tmp_path: Path) -> None:
    """A run kept under one Top-k must never be reused under another (ADR 0001)."""
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    with Session(engine) as session:
        first = get_or_create_run(
            session, fake, _request(tmp_path, input_file, top_k=2)
        )
        session.commit()

        same_k = get_or_create_run(
            session, fake, _request(tmp_path, input_file, top_k=2)
        )
        other_k = get_or_create_run(
            session, fake, _request(tmp_path, input_file, top_k=3)
        )
        session.commit()

        assert same_k.from_cache is True
        assert same_k.run.run_id == first.run.run_id
        assert other_k.from_cache is False
        assert other_k.run.run_id != first.run.run_id
        assert len(fake.import_spectra_calls) == 2


def test_a_run_saved_under_the_previous_saved_data_version_is_a_cache_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run lacking newly saved data must never silently satisfy a request."""
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    engine = create_database(":memory:")
    request = _request(tmp_path, input_file)
    with Session(engine) as session:
        with monkeypatch.context() as patch:
            patch.setattr(
                run_cache, "SAVED_DATA_VERSION", run_cache.SAVED_DATA_VERSION - 1
            )
            old = get_or_create_run(session, fake, request)
            session.commit()

        current = get_or_create_run(session, fake, request)
        session.commit()
        again = get_or_create_run(session, fake, request)
        session.commit()

        assert current.from_cache is False
        assert current.run.run_id != old.run.run_id
        assert again.from_cache is True
        assert again.run.run_id == current.run.run_id
        assert len(fake.import_spectra_calls) == 2
        assert len(fake.run_calls) == 2
        # The version is part of the cache key only, never sent to SIRIUS.
        assert fake.run_calls[0] == fake.run_calls[1] == request.analysis_params
        assert fake.import_spectra_calls[0] == fake.import_spectra_calls[1]


def _fake_with_candidate_adducts(input_file: Path, *adducts: str) -> FakeSirius:
    feature = _feature("feat-1", ion_mass=301.1234)
    return FakeSirius(
        canned_features={input_file: [feature]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(
                    feature=feature,
                    candidate=_candidate(
                        f"ADDUCTKEY{index:05d}",
                        adduct=adduct,
                        formula_id=f"formula-{index}",
                    ),
                )
                for index, adduct in enumerate(adducts)
            ]
        },
    )


def test_sirius_candidate_adduct_spellings_are_stored_as_adduct_enum_values(
    tmp_path: Path,
) -> None:
    """SIRIUS's `[M + CH2O2 - H]-` is MSnLib's `[M+FA]-` (ADR 0005)."""
    input_file = _write_input_file(tmp_path)
    fake = _fake_with_candidate_adducts(
        input_file, "[M + CH2O2 - H]-", "[M + H]+", "[M + H3N + H]+", "[M + K]+"
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        adducts = session.scalars(
            select(FormulaCandidate.adduct)
            .join(
                Annotation,
                Annotation.formula_candidate_id
                == FormulaCandidate.formula_candidate_id,
            )
            .order_by(Annotation.annotation_id)
        ).all()
        assert adducts == [
            "[M+FA]-",
            "[M+H]+",
            "[M+NH4]+",
            "[M+K]+",
        ]


def test_an_unknown_candidate_adduct_fails_the_run_and_stores_nothing(
    tmp_path: Path,
) -> None:
    """An unforeseen adduct is never stored as something else (ADR 0005)."""
    input_file = _write_input_file(tmp_path)
    fake = _fake_with_candidate_adducts(input_file, "[M + H]+", "[M + Li]+")
    engine = create_database(":memory:")
    with Session(engine) as session:
        with pytest.raises(UnknownAdductError, match=re.escape("'[M + Li]+'")):
            get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        assert session.scalars(select(SiriusRun)).all() == []
        assert session.scalars(select(Feature)).all() == []
        assert session.scalars(select(Molecule)).all() == []


def _stored_detected_adducts(session: Session) -> dict[str, list[str]]:
    """Each stored Feature's `detected_adducts`, read back from the database."""
    rows = session.execute(
        select(Feature.external_feature_id, Feature.detected_adducts)
    ).all()
    return dict(rows)


@pytest.mark.parametrize(
    "source_kind", [SOURCE_KIND_FIELD_MZML, SOURCE_KIND_GROUND_TRUTH_MSNLIB]
)
def test_detected_adducts_are_stored_as_adduct_enum_values_in_both_run_kinds(
    tmp_path: Path, source_kind: str
) -> None:
    """SIRIUS's spellings become enum values, as candidate adducts do (ADR 0005)."""
    input_file = _write_input_file(tmp_path)
    feature = _feature("feat-1", ion_mass=301.1234).model_copy(
        update={"detected_adducts": ["[M + H]+", "[M + H3N + H]+"]}
    )
    fake = FakeSirius(
        canned_features={input_file: [feature]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(
                    feature=feature, candidate=_candidate("AXFAVZQXPFQIEI")
                )
            ]
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(
            session, fake, _request(tmp_path, input_file, source_kind=source_kind)
        )
        session.commit()

        assert _stored_detected_adducts(session) == {"feat-1": ["[M+H]+", "[M+NH4]+"]}


def test_a_feature_without_structure_candidates_stores_its_unknown_detected_adduct(
    tmp_path: Path,
) -> None:
    """SIRIUS's `[M + ?]+`, reported when it recognises no adduct, is `[M+?]+`."""
    input_file = _write_input_file(tmp_path)
    unrecognised = _feature("feat-1", ion_mass=301.1234).model_copy(
        update={"detected_adducts": ["[M + ?]+"]}
    )
    fake = FakeSirius(
        canned_features={input_file: [unrecognised]},
        canned_results={input_file: []},
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        result = get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        assert result.annotations == []
        assert _stored_detected_adducts(session) == {"feat-1": ["[M+?]+"]}


def test_an_unforeseen_detected_adduct_spelling_fails_the_run_and_stores_nothing(
    tmp_path: Path,
) -> None:
    """Even on a Feature without structure candidates (ADR 0005)."""
    input_file = _write_input_file(tmp_path)
    unforeseen = _feature("feat-1", ion_mass=301.1234).model_copy(
        update={"detected_adducts": ["[M + H]+", "[M + Li]+"]}
    )
    fake = FakeSirius(
        canned_features={input_file: [unforeseen]},
        canned_results={input_file: []},
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        with pytest.raises(UnknownAdductError, match=re.escape("'[M + Li]+'")):
            get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        assert session.scalars(select(SiriusRun)).all() == []
        assert session.scalars(select(Feature)).all() == []


def test_only_each_features_top_k_structure_candidates_become_annotations(
    tmp_path: Path,
) -> None:
    """Top-k keeps a Feature's k best CSI:FingerID scores, ranks 1..k (ADR 0001)."""
    input_file = _write_input_file(tmp_path)
    deep = _feature("feat-deep", ion_mass=100.0)
    shallow = _feature("feat-shallow", ion_mass=200.0)
    fake = FakeSirius(
        canned_features={input_file: [deep, shallow]},
        canned_results={
            input_file: [
                # SIRIUS's full list for `deep`, deliberately not in rank order.
                FeatureStructureCandidate(
                    feature=deep,
                    candidate=_candidate("RANKTHREE00001", rank=3, csi_score=-30.0),
                ),
                FeatureStructureCandidate(
                    feature=deep,
                    candidate=_candidate("RANKONE0000001", rank=1, csi_score=-10.0),
                ),
                FeatureStructureCandidate(
                    feature=deep,
                    candidate=_candidate("RANKTWO0000001", rank=2, csi_score=-20.0),
                ),
                FeatureStructureCandidate(
                    feature=shallow,
                    candidate=_candidate("ONLYONE0000001", rank=1, csi_score=-5.0),
                ),
            ]
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        result = get_or_create_run(
            session, fake, _request(tmp_path, input_file, top_k=2)
        )
        session.commit()

        feature_id = {
            feature.external_feature_id: feature.feature_id
            for feature in result.features
        }
        kept = sorted(
            (annotation.feature_id, annotation.rank, annotation.csi_score)
            for annotation in result.annotations
        )
        assert kept == [
            (feature_id["feat-deep"], 1, -10.0),
            (feature_id["feat-deep"], 2, -20.0),
            (feature_id["feat-shallow"], 1, -5.0),
        ]
        inchikeys = set(session.scalars(select(Molecule.inchikey)))
        assert "RANKTHREE00001" not in inchikeys


def test_molecules_are_deduplicated_globally_by_inchikey(tmp_path: Path) -> None:
    input_file = _write_input_file(tmp_path)
    feature_a = _feature("feat-a", ion_mass=100.0)
    feature_b = _feature("feat-b", ion_mass=200.0)
    fake = FakeSirius(
        canned_features={input_file: [feature_a, feature_b]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(
                    feature=feature_a, candidate=_candidate("SAMEINCHIKEY01")
                ),
                FeatureStructureCandidate(
                    feature=feature_b, candidate=_candidate("SAMEINCHIKEY01")
                ),
            ]
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        result = get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        assert len(result.annotations) == 2
        molecules = session.scalars(select(Molecule)).all()
        assert len(molecules) == 1
        assert molecules[0].inchikey == "SAMEINCHIKEY01"


def test_molecules_are_deduplicated_globally_across_separate_runs(
    tmp_path: Path,
) -> None:
    input_file_a = _write_input_file(tmp_path, name="a.mzml", content=b"aaa")
    input_file_b = _write_input_file(tmp_path, name="b.mzml", content=b"bbb")
    feature_a = _feature("feat-a", ion_mass=100.0)
    feature_b = _feature("feat-b", ion_mass=200.0)
    fake = FakeSirius(
        canned_features={input_file_a: [feature_a], input_file_b: [feature_b]},
        canned_results={
            input_file_a: [
                FeatureStructureCandidate(
                    feature=feature_a, candidate=_candidate("SAMEINCHIKEY01")
                )
            ],
            input_file_b: [
                FeatureStructureCandidate(
                    feature=feature_b, candidate=_candidate("SAMEINCHIKEY01")
                )
            ],
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file_a))
        session.commit()
        get_or_create_run(session, fake, _request(tmp_path, input_file_b))
        session.commit()

        molecules = session.scalars(select(Molecule)).all()
        assert len(molecules) == 1


def test_each_annotation_ties_its_own_feature_to_the_right_molecule(
    tmp_path: Path,
) -> None:
    """A run mixing new Molecules shared by several Features with an already-stored one."""
    input_file_a = _write_input_file(tmp_path, name="a.mzml", content=b"aaa")
    input_file_b = _write_input_file(tmp_path, name="b.mzml", content=b"bbb")
    earlier = _feature("feat-earlier", ion_mass=50.0)
    f1 = _feature("feat-1", ion_mass=100.0)
    f2 = _feature("feat-2", ion_mass=200.0)
    f3 = _feature("feat-3", ion_mass=300.0)

    def row(
        feature: AlignedFeature, inchikey: str, rank: int, score: float
    ) -> FeatureStructureCandidate:
        return FeatureStructureCandidate(
            feature=feature, candidate=_candidate(inchikey, rank=rank, csi_score=score)
        )

    fake = FakeSirius(
        canned_features={input_file_a: [earlier], input_file_b: [f1, f2, f3]},
        canned_results={
            input_file_a: [row(earlier, "EXISTING000001", 1, -1.0)],
            input_file_b: [
                row(f1, "NEWSHARED00001", 1, -10.0),
                row(f1, "EXISTING000001", 2, -20.0),
                row(f2, "NEWSHARED00001", 1, -11.0),
                row(f3, "EXISTING000001", 1, -12.0),
                row(f3, "NEWONLY0000001", 2, -13.0),
            ],
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file_a))
        session.commit()
        existing_id = session.scalars(
            select(Molecule.molecule_id).where(Molecule.inchikey == "EXISTING000001")
        ).one()

        result = get_or_create_run(session, fake, _request(tmp_path, input_file_b))
        session.commit()

        molecule_ids = dict(
            session.execute(select(Molecule.inchikey, Molecule.molecule_id))
            .tuples()
            .all()
        )
        assert sorted(molecule_ids) == [
            "EXISTING000001",
            "NEWONLY0000001",
            "NEWSHARED00001",
        ]
        assert molecule_ids["EXISTING000001"] == existing_id
        inchikey_by_id = {value: key for key, value in molecule_ids.items()}
        feature_by_id = {
            feature.feature_id: feature.external_feature_id
            for feature in result.features
        }
        persisted = {
            (
                feature_by_id[annotation.feature_id],
                inchikey_by_id[annotation.molecule_id],
                annotation.rank,
                annotation.csi_score,
            )
            for annotation in result.annotations
        }
        assert persisted == {
            ("feat-1", "NEWSHARED00001", 1, -10.0),
            ("feat-1", "EXISTING000001", 2, -20.0),
            ("feat-2", "NEWSHARED00001", 1, -11.0),
            ("feat-3", "EXISTING000001", 1, -12.0),
            ("feat-3", "NEWONLY0000001", 2, -13.0),
        }


def test_newly_inserted_molecule_smiles_is_rdkit_canonicalized_and_stereo_stripped(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    feature = _feature("feat-1", ion_mass=100.0)
    raw_stereo_smiles = "C[C@H](N)C(=O)O"
    fake = FakeSirius(
        canned_features={input_file: [feature]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(
                    feature=feature,
                    candidate=_candidate("ALANINEKEY0001", smiles=raw_stereo_smiles),
                )
            ]
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        molecule = session.scalars(select(Molecule)).one()
        assert molecule.smiles != raw_stereo_smiles
        assert "@" not in molecule.smiles

        expected = Chem.MolFromSmiles(raw_stereo_smiles)
        Chem.RemoveStereochemistry(expected)
        assert molecule.smiles == Chem.MolToSmiles(expected, canonical=True)


def test_unparseable_smiles_is_stored_verbatim_without_failing_the_run(
    tmp_path: Path,
) -> None:
    """SIRIUS returns valence-violating candidates (e.g. a divalent `[Cl-]`).

    One such candidate must not discard the run's other features and
    candidates, so it is stored as SIRIUS reported it.
    """
    input_file = _write_input_file(tmp_path)
    feature = _feature("feat-1", ion_mass=100.0)
    bad_smiles = "C1CC(CCC1C[Cl-]N)C2CC(=O)NC2=O"
    fake = FakeSirius(
        canned_features={input_file: [feature]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(
                    feature=feature,
                    candidate=_candidate("BADSMILESKEY01", smiles=bad_smiles),
                ),
                FeatureStructureCandidate(
                    feature=feature,
                    candidate=_candidate("ALANINEKEY0001", smiles="C[C@H](N)C(=O)O"),
                ),
            ]
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        result = get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        assert len(result.annotations) == 2
        molecules = {
            molecule.inchikey: molecule
            for molecule in session.scalars(select(Molecule))
        }
        assert molecules["BADSMILESKEY01"].smiles == bad_smiles
        assert molecules["BADSMILESKEY01"].inchi is None
        assert molecules["ALANINEKEY0001"].smiles == "CC(N)C(=O)O"
        # Computed before stereochemistry is stripped.
        assert molecules["ALANINEKEY0001"].inchi == (
            "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1"
        )


def _stored_links(session: Session) -> list[tuple[str, str, str | None]]:
    """(InChIKey, database, id) of every stored link, one per row."""
    rows = session.execute(
        select(Molecule.inchikey, MoleculeLink.database, MoleculeLink.link_id).join(
            MoleculeLink, MoleculeLink.molecule_id == Molecule.molecule_id
        )
    )
    return sorted(rows.tuples().all(), key=repr)


def test_a_molecules_name_and_links_are_stored_once_however_many_features_share_it(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    feature_a = _feature("feat-a", ion_mass=100.0)
    feature_b = _feature("feat-b", ion_mass=200.0)
    candidate = _candidate(
        "SAMEINCHIKEY01",
        structure_name="ethanol",
        db_links=[
            DBLink(name="PUBCHEM", id="702"),
            DBLink(name="PUBCHEM", id="10129899"),
            DBLink(name="PUBCHEM", id="702"),
            DBLink(name="KEGG", id="null"),
        ],
    )
    fake = FakeSirius(
        canned_features={input_file: [feature_a, feature_b]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(feature=feature_a, candidate=candidate),
                FeatureStructureCandidate(feature=feature_b, candidate=candidate),
            ]
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        molecule = session.scalars(select(Molecule)).one()
        assert molecule.name == "ethanol"
        assert molecule.inchi == "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"
        assert _stored_links(session) == [
            ("SAMEINCHIKEY01", "KEGG", None),
            ("SAMEINCHIKEY01", "PUBCHEM", "10129899"),
            ("SAMEINCHIKEY01", "PUBCHEM", "702"),
        ]


def test_a_molecule_keeps_the_name_and_links_of_the_first_run_that_stored_it(
    tmp_path: Path,
) -> None:
    input_file_a = _write_input_file(tmp_path, name="a.mzml", content=b"aaa")
    input_file_b = _write_input_file(tmp_path, name="b.mzml", content=b"bbb")
    feature = _feature("feat-1", ion_mass=100.0)

    def results(name: str, pubchem_id: str) -> list[FeatureStructureCandidate]:
        candidate = _candidate(
            "SAMEINCHIKEY01",
            structure_name=name,
            db_links=[DBLink(name="PUBCHEM", id=pubchem_id)],
        )
        return [FeatureStructureCandidate(feature=feature, candidate=candidate)]

    fake = FakeSirius(
        canned_features={input_file_a: [feature], input_file_b: [feature]},
        canned_results={
            input_file_a: results("ethanol", "702"),
            input_file_b: results("ethyl alcohol", "999"),
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file_a))
        session.commit()
        get_or_create_run(session, fake, _request(tmp_path, input_file_b))
        session.commit()

        assert session.scalars(select(Molecule.name)).all() == ["ethanol"]
        assert _stored_links(session) == [("SAMEINCHIKEY01", "PUBCHEM", "702")]


def test_molecules_and_links_are_dropped_with_the_callers_transaction(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, FakeSirius(), _request(tmp_path, input_file))
        assert _stored_links(session)
        session.rollback()

        assert session.scalars(select(Molecule)).all() == []
        assert session.scalars(select(MoleculeLink)).all() == []


def _sirius_formula_candidate(
    formula_id: str, molecular_formula: str, *, adduct: str = "[M + H]+", rank: int
) -> SiriusFormulaCandidate:
    return SiriusFormulaCandidate(
        formula_id=formula_id,
        molecular_formula=molecular_formula,
        adduct=adduct,
        rank=rank,
    )


def test_every_formula_candidate_is_stored_once_and_each_annotation_points_to_its_own(
    tmp_path: Path,
) -> None:
    """With or without a structure candidate, shared or not, on the right Feature.

    Both Features use the same SIRIUS formula id, which is unique only within
    a Feature.
    """
    input_file = _write_input_file(tmp_path)
    first = _feature("feat-1", ion_mass=301.1)
    second = _feature("feat-2", ion_mass=302.2)
    fake = FakeSirius(
        canned_features={input_file: [first, second]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(
                    feature=first,
                    candidate=_candidate("FIRSTKEY000001", formula_id="formula-a"),
                ),
                FeatureStructureCandidate(
                    feature=first,
                    candidate=_candidate(
                        "FIRSTKEY000002",
                        rank=2,
                        csi_score=-200.0,
                        formula_id="formula-a",
                    ),
                ),
                FeatureStructureCandidate(
                    feature=second,
                    candidate=_candidate("SECONDKEY00001", formula_id="formula-a"),
                ),
            ]
        },
        canned_formula_candidates={
            input_file: {
                ("feat-1", "formula-a"): _sirius_formula_candidate(
                    "formula-a", "C2H6O", rank=1
                ),
                ("feat-1", "formula-b"): _sirius_formula_candidate(
                    "formula-b", "C3H8", adduct="[M + Na]+", rank=2
                ),
                ("feat-2", "formula-a"): _sirius_formula_candidate(
                    "formula-a", "C4H10", adduct="[M + K]+", rank=1
                ),
            }
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        stored = session.execute(
            select(
                Feature.external_feature_id,
                FormulaCandidate.formula_id,
                FormulaCandidate.molecular_formula,
                FormulaCandidate.adduct,
                FormulaCandidate.rank,
            ).join(Feature, Feature.feature_id == FormulaCandidate.feature_id)
        ).all()
        assert sorted(tuple(row) for row in stored) == [
            ("feat-1", "formula-a", "C2H6O", "[M+H]+", 1),
            ("feat-1", "formula-b", "C3H8", "[M+Na]+", 2),
            ("feat-2", "formula-a", "C4H10", "[M+K]+", 1),
        ]
        linked = session.execute(
            select(
                Molecule.inchikey,
                Feature.external_feature_id,
                FormulaCandidate.molecular_formula,
            )
            .select_from(Annotation)
            .join(Molecule, Molecule.molecule_id == Annotation.molecule_id)
            .join(
                FormulaCandidate,
                FormulaCandidate.formula_candidate_id
                == Annotation.formula_candidate_id,
            )
            .join(Feature, Feature.feature_id == FormulaCandidate.feature_id)
        ).all()
        assert sorted(tuple(row) for row in linked) == [
            ("FIRSTKEY000001", "feat-1", "C2H6O"),
            ("FIRSTKEY000002", "feat-1", "C2H6O"),
            ("SECONDKEY00001", "feat-2", "C4H10"),
        ]


def _scored_candidate(
    formula_id: str,
    *,
    fragments: list[tuple[float, float]],
    exact_mass: float = 300.0,
    **fields: object,
) -> SiriusFormulaCandidate:
    """A formula candidate whose tree has `(intensity, ppm)` fragments, root first."""
    return SiriusFormulaCandidate(
        formula_id=formula_id,
        molecular_formula="C2H6O",
        adduct="[M + H]+",
        rank=1,
        fragmentation_tree=FragmentationTree(
            fragments=[
                FragmentNode(intensity=intensity, mass_deviation_ppm=ppm)
                for intensity, ppm in fragments
            ]
        ),
        annotated_spectrum=AnnotatedSpectrum(
            cosine_query=False,
            peaks=[],
            spectrum_annotation=SpectrumAnnotation(exact_mass=exact_mass),
        ),
        **fields,
    )


def _stored_formula_candidates(
    tmp_path: Path, *candidates: SiriusFormulaCandidate
) -> dict[str, FormulaCandidate]:
    """The rows stored for `candidates` of one Feature of ion mass 300.003, by formula id."""
    input_file = _write_input_file(tmp_path)
    fake = FakeSirius(
        canned_features={input_file: [_feature("feat-1", ion_mass=300.003)]},
        canned_results={input_file: []},
        canned_formula_candidates={
            input_file: {
                ("feat-1", candidate.formula_id): candidate for candidate in candidates
            }
        },
    )
    engine = create_database(":memory:")
    with Session(engine, expire_on_commit=False) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()
        return {
            row.formula_id: row for row in session.scalars(select(FormulaCandidate))
        }


def test_formula_candidate_scores_and_lipid_class_are_stored(tmp_path: Path) -> None:
    stored = _stored_formula_candidates(
        tmp_path,
        _scored_candidate(
            "lipid",
            fragments=[(1.0, 1.0)],
            sirius_score=61.5,
            sirius_score_normalized=0.98,
            tree_score=60.25,
            isotope_score=1.25,
            num_of_explained_peaks=10,
            total_explained_intensity=0.85,
            median_mass_deviation=Deviation(ppm=-3.5, absolute=-0.001),
            lipid_annotation=LipidAnnotation(
                lipid_species="MG(16:0)",
                lipid_maps_id="LMGL01010000",
                lipid_class_name="Monoradylglycerol",
            ),
        ),
    )["lipid"]

    assert stored.sirius_score == 61.5
    assert stored.sirius_score_normalized == 0.98
    assert stored.tree_score == 60.25
    assert stored.isotope_score == 1.25
    assert stored.explained_peaks == 10
    assert stored.explained_intensity == 0.85
    assert stored.signed_median_mass_error_ppm == -3.5
    assert stored.lipid_class == "MG(16:0)"


def test_values_sirius_does_not_give_are_stored_as_null(tmp_path: Path) -> None:
    """SIRIUS reports NaN where it has no value, and no species for a non-lipid."""
    stored = _stored_formula_candidates(
        tmp_path,
        _scored_candidate(
            "no-values",
            fragments=[(0.0, 0.0)],
            total_explained_intensity=float("nan"),
            median_mass_deviation=Deviation(ppm=float("nan")),
            lipid_annotation=LipidAnnotation(),
        ),
        SiriusFormulaCandidate(
            formula_id="bare", molecular_formula="C3H8", adduct="[M + H]+", rank=2
        ),
    )

    for row in stored.values():
        assert [
            row.sirius_score,
            row.sirius_score_normalized,
            row.tree_score,
            row.isotope_score,
            row.explained_peaks,
            row.explained_intensity,
            row.signed_median_mass_error_ppm,
            row.absolute_median_mass_error_ppm,
            row.lipid_class,
        ] == [None] * 9
    assert stored["bare"].precursor_mass_error_ppm is None


def test_mass_errors_with_a_measured_precursor_use_the_tree(tmp_path: Path) -> None:
    """The precursor is the tree root; unmeasured fragments do not count."""
    stored = _stored_formula_candidates(
        tmp_path,
        _scored_candidate(
            "measured",
            fragments=[(0.5, -2.0), (1.0, 6.0), (0.2, -3.0), (0.0, 90.0)],
        ),
    )["measured"]

    assert stored.precursor_mass_error_ppm == -2.0
    assert stored.absolute_median_mass_error_ppm == 3.0


def test_an_unmeasured_precursors_mass_error_comes_from_the_ion_mass(
    tmp_path: Path,
) -> None:
    stored = _stored_formula_candidates(
        tmp_path,
        _scored_candidate("unmeasured", fragments=[(0.0, 0.0), (1.0, -4.0)]),
    )["unmeasured"]

    # (300.003 - 300.0) / 300.0
    assert stored.precursor_mass_error_ppm == pytest.approx(10.0)
    assert stored.absolute_median_mass_error_ppm == 4.0


def test_without_an_annotated_spectrum_the_ion_mass_comes_from_the_isotope_pattern(
    tmp_path: Path,
) -> None:
    """SIRIUS has no annotated spectrum for a Feature without MS2."""
    stored = _stored_formula_candidates(
        tmp_path,
        SiriusFormulaCandidate(
            formula_id="ms1-only",
            molecular_formula="C2H6O",
            adduct="[M + H]+",
            rank=1,
            fragmentation_tree=FragmentationTree(
                fragments=[FragmentNode(intensity=0.0, mass_deviation_ppm=0.0)]
            ),
            isotope_pattern_annotation=IsotopePatternAnnotation(
                simulated_pattern=BasicSpectrum(
                    cosine_query=False,
                    peaks=[
                        SimplePeak(mz=300.0, intensity=1.0),
                        SimplePeak(mz=301.0, intensity=0.1),
                    ],
                )
            ),
        ),
        SiriusFormulaCandidate(
            formula_id="no-theoretical-mass",
            molecular_formula="C3H8",
            adduct="[M + H]+",
            rank=2,
            isotope_pattern_annotation=IsotopePatternAnnotation(
                simulated_pattern=BasicSpectrum(cosine_query=False, peaks=[])
            ),
        ),
    )

    assert stored["ms1-only"].precursor_mass_error_ppm == pytest.approx(10.0)
    assert stored["no-theoretical-mass"].precursor_mass_error_ppm is None


def test_a_tree_without_measured_fragments_has_no_absolute_median_mass_error(
    tmp_path: Path,
) -> None:
    stored = _stored_formula_candidates(
        tmp_path,
        _scored_candidate("unexplained", fragments=[(0.0, 0.0)]),
    )["unexplained"]

    assert stored.absolute_median_mass_error_ppm is None
    assert stored.precursor_mass_error_ppm == pytest.approx(10.0)


def test_an_unknown_adduct_on_a_formula_candidate_without_a_structure_stores_nothing(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    fake.canned_formula_candidates = {
        input_file: {
            ("feat-1", "formula-lonely"): _sirius_formula_candidate(
                "formula-lonely", "C3H8", adduct="[M + Li]+", rank=2
            )
        }
    }
    engine = create_database(":memory:")
    with Session(engine) as session:
        with pytest.raises(UnknownAdductError, match=re.escape("'[M + Li]+'")):
            get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        for model in (SiriusRun, Feature, FormulaCandidate, Annotation, Molecule):
            assert session.scalars(select(model)).all() == []


def _class(
    ontology: CompoundClassType,
    name: str,
    *,
    level: str,
    level_index: int,
    class_id: int | None,
    probability: float,
) -> CompoundClass:
    """A SIRIUS best-matching compound class with every stored field set."""
    return CompoundClass(
        type=ontology,
        name=name,
        level=level,
        level_index=level_index,
        id=class_id,
        probability=probability,
    )


def _stored_classes(session: Session) -> set[tuple[object, ...]]:
    """Every stored compound class, keyed by its Feature's external id."""
    rows = session.execute(
        select(
            Feature.external_feature_id,
            FormulaCandidate.formula_id,
            StoredCompoundClass.ontology,
            StoredCompoundClass.slot,
            StoredCompoundClass.lineage_position,
            StoredCompoundClass.name,
            StoredCompoundClass.level,
            StoredCompoundClass.level_index,
            StoredCompoundClass.class_id,
            StoredCompoundClass.probability,
        )
        .join(
            FormulaCandidate,
            FormulaCandidate.formula_candidate_id
            == StoredCompoundClass.formula_candidate_id,
        )
        .join(Feature, Feature.feature_id == FormulaCandidate.feature_id)
    )
    return {tuple(row) for row in rows}


def test_compound_classes_are_stored_for_every_predicted_formula_candidate(
    tmp_path: Path,
) -> None:
    """With or without a structure candidate; a shared one stores its classes once."""
    input_file = _write_input_file(tmp_path)
    feature = _feature("feat-1", ion_mass=301.1234)
    npc, classyfire = CompoundClassType.NPC, CompoundClassType.CLASSYFIRE
    fake = FakeSirius(
        canned_features={input_file: [feature]},
        canned_results={
            input_file: [
                FeatureStructureCandidate(
                    feature=feature,
                    candidate=_candidate("SHAREDFORMULA1", formula_id="formula-a"),
                ),
                FeatureStructureCandidate(
                    feature=feature,
                    candidate=_candidate(
                        "SHAREDFORMULA2",
                        rank=2,
                        csi_score=-200.0,
                        formula_id="formula-a",
                    ),
                ),
            ]
        },
        canned_formula_candidates={
            input_file: {
                ("feat-1", "formula-lonely"): _sirius_formula_candidate(
                    "formula-lonely", "C3H8", rank=2
                ),
            }
        },
        canned_compound_classes={
            input_file: {
                ("feat-1", "formula-a"): CompoundClasses(
                    npc_pathway=_class(
                        npc,
                        "Alkaloids",
                        level="Pathway",
                        level_index=0,
                        class_id=7,
                        probability=0.9,
                    ),
                    npc_superclass=_class(
                        npc,
                        "Tryptophan alkaloids",
                        level="Superclass",
                        level_index=1,
                        class_id=70,
                        probability=0.8,
                    ),
                    npc_class=_class(
                        npc,
                        "Carboline alkaloids",
                        level="Class",
                        level_index=2,
                        class_id=700,
                        probability=0.7,
                    ),
                    classy_fire_lineage=[
                        _class(
                            classyfire,
                            "Organic compounds",
                            level="Kingdom",
                            level_index=0,
                            class_id=1,
                            probability=1.0,
                        ),
                        _class(
                            classyfire,
                            "Alkaloids and derivatives",
                            level="Superclass",
                            level_index=1,
                            class_id=2,
                            probability=0.6,
                        ),
                    ],
                    classy_fire_alternatives=[
                        _class(
                            classyfire,
                            "Indoles",
                            level="Class",
                            level_index=3,
                            class_id=None,
                            probability=0.5,
                        ),
                    ],
                ),
                # No structure candidate belongs to this formula candidate.
                ("feat-1", "formula-lonely"): CompoundClasses(
                    npc_pathway=_class(
                        npc,
                        "Terpenoids",
                        level="Pathway",
                        level_index=0,
                        class_id=8,
                        probability=0.4,
                    ),
                ),
            }
        },
    )
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        assert _stored_classes(session) == {
            (
                "feat-1",
                "formula-a",
                "NPC",
                "npc_pathway",
                None,
                "Alkaloids",
                "Pathway",
                0,
                7,
                0.9,
            ),
            (
                "feat-1",
                "formula-a",
                "NPC",
                "npc_superclass",
                None,
                "Tryptophan alkaloids",
                "Superclass",
                1,
                70,
                0.8,
            ),
            (
                "feat-1",
                "formula-a",
                "NPC",
                "npc_class",
                None,
                "Carboline alkaloids",
                "Class",
                2,
                700,
                0.7,
            ),
            (
                "feat-1",
                "formula-a",
                "ClassyFire",
                "classyfire_lineage",
                0,
                "Organic compounds",
                "Kingdom",
                0,
                1,
                1.0,
            ),
            (
                "feat-1",
                "formula-a",
                "ClassyFire",
                "classyfire_lineage",
                1,
                "Alkaloids and derivatives",
                "Superclass",
                1,
                2,
                0.6,
            ),
            (
                "feat-1",
                "formula-a",
                "ClassyFire",
                "classyfire_alternative",
                None,
                "Indoles",
                "Class",
                3,
                None,
                0.5,
            ),
            (
                "feat-1",
                "formula-lonely",
                "NPC",
                "npc_pathway",
                None,
                "Terpenoids",
                "Pathway",
                0,
                8,
                0.4,
            ),
        }


def test_every_likely_classyfire_class_is_stored_once(tmp_path: Path) -> None:
    """Probability 0.5 or more; lineage and alternatives are not stored again.

    A lineage class and an alternative above the threshold would be stored a
    second time if they were not left out.
    """
    input_file = _write_input_file(tmp_path)

    def classy_fire(name: str, class_id: int, probability: float) -> CompoundClass:
        return _class(
            CompoundClassType.CLASSYFIRE,
            name,
            level="Class",
            level_index=2,
            class_id=class_id,
            probability=probability,
        )

    kingdom = classy_fire("Organic compounds", 1, 0.3)
    superclass = classy_fire("Organoheterocyclic compounds", 6, 0.9)
    alternative = classy_fire("Indoles", 2, 0.8)
    fake = _fake_for(input_file)
    fake.canned_compound_classes = {
        input_file: {
            ("feat-1", "formula-1"): CompoundClasses(
                classy_fire_lineage=[kingdom, superclass],
                classy_fire_alternatives=[alternative],
            )
        }
    }
    fake.canned_classy_fire_predictions = {
        input_file: {
            ("feat-1", "formula-1"): [
                kingdom,
                superclass,
                alternative,
                classy_fire("Just below", 3, 0.4999),
                classy_fire("At the threshold", 4, 0.5),
                classy_fire("Above", 5, 0.7),
            ]
        }
    }
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        stored = session.execute(
            select(
                StoredCompoundClass.slot,
                StoredCompoundClass.name,
                StoredCompoundClass.class_id,
                StoredCompoundClass.probability,
                StoredCompoundClass.lineage_position,
            )
        ).all()
        assert sorted(tuple(row) for row in stored) == [
            ("classyfire_alternative", "Indoles", 2, 0.8, None),
            ("classyfire_lineage", "Organic compounds", 1, 0.3, 0),
            ("classyfire_lineage", "Organoheterocyclic compounds", 6, 0.9, 1),
            ("classyfire_other", "Above", 5, 0.7, None),
            ("classyfire_other", "At the threshold", 4, 0.5, None),
        ]


def test_a_formula_candidate_without_a_prediction_stores_no_classes(
    tmp_path: Path,
) -> None:
    """CANOPUS can leave a formula candidate unpredicted; the run still succeeds."""
    input_file = _write_input_file(tmp_path)
    fake = _fake_for(input_file)
    fake.canned_compound_classes = {input_file: {}}
    engine = create_database(":memory:")
    with Session(engine) as session:
        result = get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        assert len(result.annotations) == 1
        assert _stored_classes(session) == set()


def _annotated_feature(
    feature_id: str,
    *,
    top_annotations: FeatureAnnotations | None,
    qualities: dict[str, DataQuality | None] | None = None,
) -> AlignedFeature:
    feature = _feature(feature_id, ion_mass=301.1234)
    feature.top_annotations = top_annotations
    feature.qualities = qualities
    return feature


def _stored_features(
    tmp_path: Path,
    *features: AlignedFeature,
    source_kind: str = SOURCE_KIND_FIELD_MZML,
) -> dict[str, Feature]:
    """The `features` rows a run over canned `features` stores, by external id."""
    input_file = _write_input_file(tmp_path)
    fake = FakeSirius(canned_features={input_file: list(features)})
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(
            session, fake, _request(tmp_path, input_file, source_kind=source_kind)
        )
        session.commit()
    with Session(engine) as session:
        return {
            feature.external_feature_id: feature
            for feature in session.scalars(select(Feature))
        }


def test_confidence_scores_qualities_and_expansive_search_are_stored_on_features(
    tmp_path: Path,
) -> None:
    feature = _annotated_feature(
        "feat-1",
        top_annotations=FeatureAnnotations(
            confidence_exact_match=0.25,
            confidence_approx_match=0.75,
            expansive_search_state=ConfidenceMode.APPROXIMATE,
            expanded_databases=["PUBCHEM"],
        ),
        qualities={
            "PEAK_QUALITY": DataQuality.GOOD,
            "ISOTOPE_QUALITY": DataQuality.BAD,
            "MS2_QUALITY": DataQuality.DECENT,
            "ADDUCT_QUALITY": DataQuality.LOWEST,
        },
    )

    stored = _stored_features(tmp_path, feature)["feat-1"]

    assert stored.confidence_score_exact == 0.25
    assert stored.confidence_score_approximate == 0.75
    assert stored.peak_quality == "GOOD"
    assert stored.isotope_quality == "BAD"
    assert stored.ms2_quality == "DECENT"
    assert stored.adduct_quality == "LOWEST"
    assert stored.expansive_search_state == "APPROXIMATE"
    assert stored.expanded_databases == ["PUBCHEM"]


class _ReadsDifferAfterTheJob(FakeSirius):
    """Every Feature column a read gives differs once the job has run."""

    def get_features(self) -> list[AlignedFeature]:
        features = super().get_features()
        if not self.run_calls:
            return features
        return [
            feature.model_copy(
                update={
                    "ion_mass": 999.0,
                    "detected_adducts": ["[M+Na]+"],
                    "quality": DataQuality.BAD,
                    "qualities": {"PEAK_QUALITY": DataQuality.BAD},
                }
            )
            for feature in features
        ]


def test_only_top_annotations_are_taken_from_the_read_after_the_job(
    tmp_path: Path,
) -> None:
    input_file = _write_input_file(tmp_path)
    feature = _annotated_feature(
        "feat-1",
        top_annotations=FeatureAnnotations(confidence_exact_match=0.25),
        qualities={"PEAK_QUALITY": DataQuality.GOOD},
    )
    feature.quality = DataQuality.DECENT
    fake = _ReadsDifferAfterTheJob(canned_features={input_file: [feature]})
    engine = create_database(":memory:")
    with Session(engine) as session:
        get_or_create_run(session, fake, _request(tmp_path, input_file))
        session.commit()

        stored = session.scalars(select(Feature)).one()
        assert stored.confidence_score_exact == 0.25
        assert stored.ion_mass == 301.1234
        assert stored.detected_adducts == ["[M+H]+"]
        assert stored.quality == "DECENT"
        assert stored.peak_quality == "GOOD"


def test_an_infinitely_low_and_a_missing_confidence_score_stay_distinct(
    tmp_path: Path,
) -> None:
    stored = _stored_features(
        tmp_path,
        _annotated_feature(
            "infinite",
            top_annotations=FeatureAnnotations(
                confidence_exact_match=float("-inf"),
                confidence_approx_match=float("-inf"),
            ),
        ),
        _annotated_feature("unscored", top_annotations=FeatureAnnotations()),
        _annotated_feature("unannotated", top_annotations=None),
    )

    assert stored["infinite"].confidence_score_exact == float("-inf")
    assert stored["infinite"].confidence_score_approximate == float("-inf")
    for external_id in ("unscored", "unannotated"):
        assert stored[external_id].confidence_score_exact is None
        assert stored[external_id].confidence_score_approximate is None


def test_a_ground_truth_feature_without_qualities_is_stored(tmp_path: Path) -> None:
    feature = _annotated_feature("spectrum-1", top_annotations=None)

    stored = _stored_features(
        tmp_path, feature, source_kind=SOURCE_KIND_GROUND_TRUTH_MSNLIB
    )["spectrum-1"]

    assert stored.peak_quality is None
    assert stored.isotope_quality is None
    assert stored.ms2_quality is None
    assert stored.adduct_quality is None
    assert stored.expanded_databases is None
