"""Row seeding shared by the tests that write a database directly."""

from __future__ import annotations

from typing import TYPE_CHECKING

from feature_probabilities.schema import FormulaCandidate

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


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
