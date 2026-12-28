"""What the `annotate` and `export-scores` command-line tests share.

`FakeSirius` stands in for SIRIUS. Calibration models are hand-built logits
with identity scaling, so a test knows the values they give. `kde_models` rows
and their densities, which `export-scores` reads, are written directly.
"""

from __future__ import annotations

import pickle
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from click.testing import CliRunner, Result
from PySirius import (
    AlignedFeature,
    ConfidenceMode,
    DataQuality,
    FeatureAnnotations,
    StructureCandidateFormula,
)
from scipy.stats import gaussian_kde
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities.cli_annotate import main
from feature_probabilities.kde import ModeDensities
from feature_probabilities.logit import FittedLogit
from feature_probabilities.schema import (
    Annotation,
    CalibrationDensities,
    CalibrationModel,
    KdeModel,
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


#: (ion_mass, csi_score) points bracketing `fake_sirius_for`'s default
#: candidate (151.0, -100.0), so every Ionization mode's KDE can score it.
KDE_POINTS = [(150.0, -100.0), (151.0, -99.0), (149.5, -101.0), (152.0, -98.5)]


#: A distinctly different point cloud, so a KDE fit on it disagrees with
#: `KDE_POINTS`'s -- lets tests tell "which model actually got applied"
#: apart by the resulting `calibration_densities.log_correct_density` alone.
OTHER_KDE_POINTS = [(151.0, -100.0), (151.2, -99.8), (150.8, -100.2), (151.1, -99.9)]


#: Far below `KDE_POINTS` in CSI:FingerID score: incorrect assignments score
#: lower than correct ones (ADR 0004). A second cloud gives the two Ionization
#: modes distinct incorrect densities.
INCORRECT_KDE_POINTS = [
    (150.0, -300.0),
    (151.0, -310.0),
    (149.5, -290.0),
    (152.0, -305.0),
]


OTHER_INCORRECT_KDE_POINTS = [
    (150.0, -250.0),
    (151.0, -260.0),
    (149.5, -240.0),
    (152.0, -255.0),
]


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
            expansive_search_state=ConfidenceMode.OFF,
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


def fitted_density(points: list[tuple[float, float]]) -> gaussian_kde:
    """A 1D density over the points' CSI:FingerID scores."""
    return gaussian_kde(np.array([score for _mass, score in points]))


def two_density(
    positive: gaussian_kde, negative: gaussian_kde
) -> dict[str, ModeDensities]:
    """A two-density artifact whose correct densities are `positive`/`negative`."""
    incorrect = fitted_density(INCORRECT_KDE_POINTS)
    return {
        "positive": ModeDensities(correct=positive, incorrect=incorrect),
        "negative": ModeDensities(correct=negative, incorrect=incorrect),
    }


def insert_kde_model(engine: Engine, artifact_path: Path, kdes: object) -> int:
    """Pickle `kdes` to `artifact_path` and insert its `kde_models` row.

    Returns the new row's `kde_model_id`.
    """
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("wb") as handle:
        pickle.dump(kdes, handle)

    with Session(engine) as session:
        kde_model = KdeModel(
            artifact_path=str(artifact_path),
            subsample_seed=0,
            incorrect_subsample_size=20_000,
            positive_incorrect_rows_used=4,
            negative_incorrect_rows_used=4,
        )
        session.add(kde_model)
        session.commit()
        return kde_model.kde_model_id


def seed_kde_artifact(db_path: Path, artifact_path: Path, kdes: object) -> int:
    """`insert_kde_model` into `db_path`, which is created if it doesn't exist yet.

    Mirrors `main`'s own idempotent `create_database` call.
    """
    engine = create_database(str(db_path))
    try:
        return insert_kde_model(engine, artifact_path, kdes)
    finally:
        engine.dispose()


def seed_kde_model(
    db_path: Path,
    artifact_path: Path,
    *,
    points: list[tuple[float, float]] | None = None,
) -> int:
    """`seed_kde_artifact` with both modes' correct densities fitted on `points`."""
    fitted = fitted_density(points if points is not None else KDE_POINTS)
    return seed_kde_artifact(db_path, artifact_path, two_density(fitted, fitted))


def _flat_logit(unknown_score: float) -> dict[str, object]:
    """A stored logit scoring every candidate 0 and the Unknown molecule `unknown_score`."""
    fitted = FittedLogit(
        of_candidate_mean=[0.0] * 2,
        of_candidate_spread=[1.0] * 2,
        confidence_score_mean=[0.0] * 3,
        confidence_score_spread=[1.0] * 3,
        best_score_mean=[0.0],
        best_score_spread=[1.0],
        composition_mean=[],
        composition_spread=[],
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


def store_densities(
    db_path: Path, kde_model_id: int, log_correct: float, log_incorrect: float
) -> None:
    """Give every annotation not yet scored by `kde_model_id` these log densities."""
    with open_db(db_path) as session:
        scored = select(CalibrationDensities.annotation_id).where(
            CalibrationDensities.kde_model_id == kde_model_id
        )
        session.add_all(
            CalibrationDensities(
                annotation_id=annotation_id,
                kde_model_id=kde_model_id,
                log_correct_density=log_correct,
                log_incorrect_density=log_incorrect,
            )
            for annotation_id in session.scalars(
                select(Annotation.annotation_id).where(
                    Annotation.annotation_id.not_in(scored)
                )
            )
        )
        session.commit()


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
