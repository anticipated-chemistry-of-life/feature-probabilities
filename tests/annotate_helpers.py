"""What the `annotate` and `export-scores` command-line tests share.

`FakeSirius` stands in for SIRIUS. Calibration models are hand-built logits
with identity scaling, so a test knows the values they give.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner, Result
from PySirius import (
    AlignedFeature,
    ConfidenceMode,
    DataQuality,
    FeatureAnnotations,
    StructureCandidateFormula,
)
from PySirius import FormulaCandidate as SiriusFormulaCandidate
from sqlalchemy.orm import Session

from feature_probabilities.cli_annotate import main
from feature_probabilities.logit import FittedLogit, Scaling
from feature_probabilities.schema import (
    CalibrationModel,
    create_database,
)
from feature_probabilities.sirius import FeatureStructureCandidate
from feature_probabilities.sirius_fake import FakeSirius

if TYPE_CHECKING:
    from collections.abc import Iterator

    from sqlalchemy import Engine


CONFIG_TOML = """
db_path = "{db_path}"
required_sirius_version = "6.0.0"
ground_truth_revision = "abc123"

[sirius]
top_k = 200
"""


BASE_CSV = """sample_id,filename,taxon_scientific_name,ncbi_taxid,family,organ,ionization_mode,instrument_model
EX-001,EX-001.mzML,Panthera leo,9689,Felidae,leaf,positive,LC-MS QExactive Plus
"""


TWO_EXTRACT_CSV = """sample_id,filename,taxon_scientific_name,ncbi_taxid,family,organ,ionization_mode,instrument_model
EX-001,EX-001.mzML,Panthera leo,9689,Felidae,leaf,positive,LC-MS QExactive Plus
EX-002,EX-002.mzML,Panthera tigris,9694,Felidae,root,positive,LC-MS QExactive Plus
"""


def write_config(tmp_path: Path, db_path: Path) -> Path:
    config_path = tmp_path / "config.toml"
    config_path.write_text(CONFIG_TOML.format(db_path=db_path))
    return config_path


def write_csv(tmp_path: Path, text: str = BASE_CSV) -> Path:
    csv_path = tmp_path / "metadata.csv"
    csv_path.write_text(text, encoding="utf-8")
    return csv_path


def write_mzml_dir(tmp_path: Path, names: list[str]) -> Path:
    mzml_dir = tmp_path / "mzml"
    mzml_dir.mkdir()
    for name in names:
        (mzml_dir / name).write_bytes(f"fake mzml bytes for {name}".encode())
    return mzml_dir


def aligned_feature(
    feature_id: str,
    quality: DataQuality = DataQuality.GOOD,
    *,
    adduct: str = "[M+H]+",
    confidence_score: float | None = 0.8,
    expansive_search_state: ConfidenceMode | None = ConfidenceMode.OFF,
) -> AlignedFeature:
    """A Feature with both Confidence scores at `confidence_score`, None for none."""
    return AlignedFeature(
        aligned_feature_id=feature_id,
        external_feature_id=feature_id,
        ion_mass=151.0,
        charge=1,
        detected_adducts=[adduct],
        quality=quality,
        top_annotations=FeatureAnnotations(
            confidence_exact_match=confidence_score,
            confidence_approx_match=confidence_score,
            expansive_search_state=expansive_search_state,
            expanded_databases=[],
        ),
    )


def structure_candidate(
    inchikey: str, *, adduct: str = "[M+H]+"
) -> StructureCandidateFormula:
    return StructureCandidateFormula(
        inchi_key=inchikey,
        smiles="CCO",
        rank=1,
        csi_score=-100.0,
        tanimoto_similarity=0.9,
        mces_dist_to_top_hit=0.0,
        molecular_formula="C2H6O",
        adduct=adduct,
        formula_id="fake-formula-1",
        xlog_p=0.5,
    )


def fake_sirius_for(
    inchikey: str = "AAAAAAAAAAAAAA", *, adduct: str = "[M+H]+"
) -> FakeSirius:
    """A `FakeSirius` whose one Feature and candidate both carry `adduct`, as SIRIUS spells it."""
    feature = aligned_feature("fake-feature-1", adduct=adduct)
    candidate = structure_candidate(inchikey, adduct=adduct)
    return FakeSirius(
        default_features=[feature],
        default_results=[
            FeatureStructureCandidate(feature=feature, candidate=candidate)
        ],
    )


def field_fake(
    features: dict[str, tuple[float | None, list[tuple[float, float | None]]]],
    *,
    expansive_search_state: ConfidenceMode | None = ConfidenceMode.OFF,
) -> FakeSirius:
    """A `FakeSirius` over `features`: each id's Confidence score and candidates.

    A candidate is its (CSI:FingerID score, normalized SIRIUS score), best
    first, so the position gives its rank and its InChIKey.
    """
    fake = FakeSirius(default_features=[], default_results=[])
    for feature_id, (confidence_score, candidates) in features.items():
        feature = aligned_feature(
            feature_id,
            confidence_score=confidence_score,
            expansive_search_state=expansive_search_state,
        )
        fake.default_features.append(feature)
        for position, (csi_score, formula_score) in enumerate(candidates, start=1):
            formula_id = f"formula-{position}"
            fake.default_results.append(
                FeatureStructureCandidate(
                    feature=feature,
                    candidate=structure_candidate(chr(64 + position) * 14).model_copy(
                        update={
                            "csi_score": csi_score,
                            "rank": position,
                            "formula_id": formula_id,
                        }
                    ),
                )
            )
            fake.default_formula_candidates[feature_id, formula_id] = (
                SiriusFormulaCandidate(
                    formula_id=formula_id,
                    molecular_formula="C2H6O",
                    adduct="[M+H]+",
                    rank=position,
                    sirius_score_normalized=formula_score,
                )
            )
    return fake


def patch_seams(monkeypatch: pytest.MonkeyPatch, *, fake: FakeSirius) -> None:
    monkeypatch.setattr(
        "feature_probabilities.cli_annotate.Sirius", lambda **kwargs: fake
    )


@contextmanager
def open_db(db_path: Path) -> Iterator[Session]:
    """A real DuckDB `Session` against `db_path`, disposing its engine on exit."""
    engine = create_database(str(db_path))
    try:
        with Session(engine) as session:
            yield session
    finally:
        engine.dispose()


def _flat_logit(unknown_score: float) -> dict[str, object]:
    """A stored logit scoring every candidate 0 and the Unknown molecule `unknown_score`."""
    fitted = FittedLogit(
        of_candidate=Scaling([0.0] * 2, [1.0] * 2),
        confidence_score=Scaling([0.0] * 3, [1.0] * 3),
        best_score=Scaling([0.0], [1.0]),
        composition=Scaling([], []),
        candidate_weights=[0.0] * 6,
        unknown_weights=[unknown_score, 0.0, 0.0, 0.0, 0.0],
    )
    return asdict(fitted)


def insert_calibration_model(
    engine: Engine,
    *,
    unknown_score: float = 0.0,
    negative_unknown_score: float | None = None,
) -> int:
    """Insert a model giving a Feature's n_f candidates ln n_f - `unknown_score`.

    `negative_unknown_score` differs the negative mode's. Returns the new
    model's id.
    """
    negative = (
        unknown_score if negative_unknown_score is None else negative_unknown_score
    )
    with Session(engine) as session:
        model = CalibrationModel(
            fitted_logits={
                "positive": _flat_logit(unknown_score),
                "negative": _flat_logit(negative),
            },
            training_structure_checksums={},
            features_used={},
        )
        session.add(model)
        session.commit()
        return model.calibration_model_id


def seed_calibration_model(
    db_path: Path,
    *,
    unknown_score: float = 0.0,
    negative_unknown_score: float | None = None,
) -> int:
    """`insert_calibration_model` into `db_path`, created if it doesn't exist yet."""
    engine = create_database(str(db_path))
    try:
        return insert_calibration_model(
            engine,
            unknown_score=unknown_score,
            negative_unknown_score=negative_unknown_score,
        )
    finally:
        engine.dispose()


def invoke(
    config_path: Path, mzml_dir: Path, csv_path: Path, *extra_args: str
) -> Result:
    return CliRunner().invoke(
        main,
        [
            "--config",
            str(config_path),
            "--mzml-dir",
            str(mzml_dir),
            "--metadata-csv",
            str(csv_path),
            *extra_args,
        ],
    )


def forbid_sirius(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(**_kwargs: object) -> FakeSirius:
        raise AssertionError("SIRIUS was started")

    monkeypatch.setattr("feature_probabilities.cli_annotate.Sirius", refuse)
