"""Adduct spelling -> the one `adduct` enum value it names (ADR 0005).

SIRIUS and MSnLib spell the same Adduct (GLOSSARY.md) differently, sometimes
by more than whitespace: MSnLib's `[M+FA]-` is SIRIUS's `[M + CH2O2 - H]-`.
Every spelling is mapped here, when it is read, to one value of the closed
DuckDB `ENUM` type `adduct`, so stored adducts compare by equality. A value
is labelled with MSnLib's name where MSnLib has one, otherwise with SIRIUS's
spelling with spaces removed. `ADDUCTS`, the enum's value list, is derived
from the mapping, so the two can't diverge.
"""

from __future__ import annotations

#: Spelling with whitespace removed (`_normalize`) -> enum value, matched
#: exactly. Covers `[sirius.analysis_params]` `detectable_adducts` ∪
#: `fallback_adducts`, the MSnLib adducts the Ground truth set keeps, the
#: unknown adducts and the adducts SIRIUS detects although neither config list
#: has them (`[M+O+H]+`, `[2M-H]-`). MSnLib's `[M]+`, `[M-H2O]+` and `[M]-` are absent:
#: their spectra are dropped before SIRIUS (ADR 0002). A value added here
#: widens an existing database's enum in place the next time it is opened
#: (`schema.create_database`).
_ADDUCT_BY_NORMALIZED_SPELLING: dict[str, str] = {
    # Equal to MSnLib's label up to whitespace.
    "[M+H]+": "[M+H]+",
    "[M-H]-": "[M-H]-",
    "[M+Na]+": "[M+Na]+",
    "[M+Cl]-": "[M+Cl]-",
    # MSnLib labels SIRIUS spells as a different formula.
    "[M+FA]-": "[M+FA]-",
    "[M+CH2O2-H]-": "[M+FA]-",
    "[M+NH4]+": "[M+NH4]+",
    "[M+H3N+H]+": "[M+NH4]+",
    "[M+H-H2O]+": "[M+H-H2O]+",
    "[M-H2O+H]+": "[M+H-H2O]+",
    "[M+H-2H2O]+": "[M+H-2H2O]+",
    "[M-H4O2+H]+": "[M+H-2H2O]+",
    # SIRIUS only: its spelling with spaces removed.
    "[M+K]+": "[M+K]+",
    "[M+CH2O2+H]+": "[M+CH2O2+H]+",
    "[M+C2H3N+H]+": "[M+C2H3N+H]+",
    "[2M+H]+": "[2M+H]+",
    "[2M+Na]+": "[2M+Na]+",
    "[2M+K]+": "[2M+K]+",
    "[M+O+H]+": "[M+O+H]+",
    "[M-CH2O3-H]-": "[M-CH2O3-H]-",
    "[M-CH3-H]-": "[M-CH3-H]-",
    "[M-CO2-H]-": "[M-CO2-H]-",
    "[2M+Cl]-": "[2M+Cl]-",
    "[M+H2O-H]-": "[M+H2O-H]-",
    "[M-H+Na-H]-": "[M-H+Na-H]-",
    "[M+C2H4O2-H]-": "[M+C2H4O2-H]-",
    "[2M+H]-": "[2M+H]-",
    "[2M-H]-": "[2M-H]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H3N-H]-": "[M-H3N-H]-",
    "[M+Br]-": "[M+Br]-",
    "[2M+Br]-": "[2M+Br]-",
    # The unknown adduct of each charge.
    "[M+?]+": "[M+?]+",
    "[M+?]-": "[M+?]-",
}

#: The `adduct` enum's values, in first-mapped order.
ADDUCTS: tuple[str, ...] = tuple(dict.fromkeys(_ADDUCT_BY_NORMALIZED_SPELLING.values()))


class UnknownAdductError(Exception):
    """Raised when an adduct spelling maps to no `adduct` enum value."""

    def __init__(self, spelling: str | None) -> None:
        if spelling is None:
            message = "Missing adduct: no spelling to map to an `adduct` enum value."
        else:
            message = (
                f"Unknown adduct {spelling!r}: no value of the `adduct` enum is "
                f"known for its whitespace-free spelling {_normalize(spelling)!r}. "
                "Add that spelling to "
                "feature_probabilities.adduct._ADDUCT_BY_NORMALIZED_SPELLING; "
                "reopening the database then widens its `adduct` enum in place "
                "(ADR 0005)."
            )
        super().__init__(message)
        self.spelling = spelling


def _normalize(spelling: str) -> str:
    """`spelling` without whitespace, which never distinguishes two adducts."""
    return "".join(spelling.split())


def resolve_adduct(spelling: str | None) -> str:
    """The `adduct` enum value `spelling` (SIRIUS's or MSnLib's) names.

    Raises:
        UnknownAdductError: `spelling` names no enum value, or is missing
            (SIRIUS's models leave the adduct optional).
    """
    adduct = (
        None
        if spelling is None
        else _ADDUCT_BY_NORMALIZED_SPELLING.get(_normalize(spelling))
    )
    if adduct is None:
        raise UnknownAdductError(spelling)
    return adduct
