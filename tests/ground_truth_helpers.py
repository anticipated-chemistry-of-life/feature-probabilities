"""Ground truth seeding shared by the tests of the commands that read it.

The published training structures are stood in for by :data:`TRAINING_LISTS`,
which the `cached_training_structures` fixture puts in the commands' cache.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np
from db_helpers import add_formula_candidate
from rdkit import Chem
from sqlalchemy.orm import Session

from feature_probabilities.schema import (
    SOURCE_KIND_GROUND_TRUTH_MSNLIB,
    Annotation,
    Feature,
    Molecule,
    SiriusRun,
    create_database,
)

if TYPE_CHECKING:
    from pathlib import Path

ADDUCT_BY_MODE = {"positive": "[M+H]+", "negative": "[M-H]-"}

#: Alkanes of 1 to 10 carbons: the first half is on predictor 1's list, the
#: second on predictor 2's.
TRAINING_INCHIS = [
    Chem.MolToInchi(Chem.MolFromSmiles("C" * carbons)) for carbons in range(1, 11)
]
TRAINING_LISTS = {
    1: "".join(f"{inchi}\n" for inchi in TRAINING_INCHIS[:5]).encode(),
    2: "".join(f"{inchi}\n" for inchi in TRAINING_INCHIS[5:]).encode(),
}
#: Per mode, the true structures of its seen Features: some of each list.
SEEN_INCHIKEYS = {
    mode: [Chem.InchiToInchiKey(inchi)[:14] for inchi in TRAINING_INCHIS[start::2]]
    for start, mode in enumerate(ADDUCT_BY_MODE)
}


def write_config(
    tmp_path: Path, db_path: Path, checksums: dict[int, str] | None = None
) -> Path:
    if checksums is None:
        checksums = {
            predictor: hashlib.sha256(content).hexdigest()
            for predictor, content in TRAINING_LISTS.items()
        }
    pins = "\n".join(
        f'predictor_{predictor}_sha256 = "{sha256}"'
        for predictor, sha256 in checksums.items()
    )
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f"""
db_path = "{db_path}"
required_sirius_version = "6.0.0"
ground_truth_revision = "abc123"
kde_output_path = "{tmp_path / "model.pkl"}"

[sirius]
top_k = 200

[training_structures]
{pins}
"""
    )
    return config_path


def seed_ground_truth(session: Session) -> None:
    """Per mode, 15 unseen and 5 seen Features of one correct and two incorrect candidates.

    3 unseen Features and 1 seen one have no correct candidate.
    """
    rng = np.random.default_rng(0)
    for mode, adduct in ADDUCT_BY_MODE.items():
        run = SiriusRun(
            extract_id=None,
            source_kind=SOURCE_KIND_GROUND_TRUTH_MSNLIB,
            input_file_checksum=f"checksum-{mode}",
            import_params_checksum=None,
            analysis_params_checksum=f"analysis-{mode}",
            sirius_version="6.0.0",
            pysirius_client_version="1.0.0",
            ionization_mode=mode,
            instrument_type="Orbitrap",
            input_file_path=f"/data/{mode}.mgf",
        )
        session.add(run)
        session.flush()
        true_inchikeys = [f"{mode[0].upper()}{i:013d}" for i in range(15)]
        true_inchikeys += SEEN_INCHIKEYS[mode]
        for i, true_inchikey in enumerate(true_inchikeys):
            feature = Feature(
                run_id=run.run_id,
                external_feature_id=f"feature-{mode}-{i}",
                ion_mass=float(rng.uniform(200.0, 400.0)),
                charge=1 if mode == "positive" else -1,
                detected_adducts=["[M+H]+" if mode == "positive" else "[M-H]-"],
                true_inchikey=true_inchikey,
                confidence_score_exact=float(rng.uniform()),
                confidence_score_approximate=float(rng.uniform()),
                expansive_search_state="OFF" if i % 2 else "EXACT",
            )
            session.add(feature)
            session.flush()
            formula_candidate = add_formula_candidate(
                session, feature.feature_id, adduct=adduct
            )
            formula_candidate.sirius_score_normalized = float(rng.uniform())
            candidates = [(f"{mode[0].upper()}X{j}{i:011d}", 0.2) for j in range(2)]
            if i >= 3 and i != 15:
                candidates.append((true_inchikey, 0.8))
            for rank, (inchikey, score) in enumerate(candidates, start=1):
                molecule = Molecule(
                    inchikey=inchikey, smiles="CCO", molecular_formula="C2H6O"
                )
                session.add(molecule)
                session.flush()
                session.add(
                    Annotation(
                        feature_id=feature.feature_id,
                        molecule_id=molecule.molecule_id,
                        rank=rank,
                        csi_score=float(rng.normal(score, 0.3)),
                        tanimoto_similarity=1.0,
                        mces_dist_to_top_hit=0.0,
                        xlogp=1.0,
                        formula_candidate_id=formula_candidate.formula_candidate_id,
                    )
                )
    session.commit()


def seeded_db(tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "database.duckdb"
    engine = create_database(db_path)
    with Session(engine) as session:
        seed_ground_truth(session)
    engine.dispose()
    return write_config(tmp_path, db_path), db_path
