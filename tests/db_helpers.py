"""Row seeding shared by the tests that write a database directly."""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa

from feature_probabilities.schema import (
    Base,
    CalibrationModel,
    CalibrationResult,
    FormulaCandidate,
)

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.orm import Session

#: The tables holding only values derived from the SIRIUS results.
CALIBRATION_TABLES = (CalibrationResult.__table__, CalibrationModel.__table__)


def drop_calibration_tables(db_path: Path) -> None:
    """Make the database one written before these tables existed."""
    engine = sa.create_engine(f"duckdb:///{db_path}")
    Base.metadata.drop_all(engine, tables=list(CALIBRATION_TABLES))
    engine.dispose()


def add_formula_candidate(
    session: Session,
    feature_id: int,
    *,
    adduct: str = "[M+H]+",
    formula_id: str = "formula-1",
) -> FormulaCandidate:
    """Insert and flush a rank-1 C2H6O formula candidate of `feature_id`."""
    formula_candidate = FormulaCandidate(
        feature_id=feature_id,
        formula_id=formula_id,
        molecular_formula="C2H6O",
        adduct=adduct,
        rank=1,
    )
    session.add(formula_candidate)
    session.flush()
    return formula_candidate
