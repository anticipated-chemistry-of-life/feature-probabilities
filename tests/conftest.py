"""Fixtures shared by several test modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import sqlalchemy as sa

from feature_probabilities.schema import ADDUCT_TYPE, Base

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from sqlalchemy import Engine


@pytest.fixture
def database_with_adducts(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[Path, Sequence[str]], Engine]]:
    """Create a database whose `adduct` enum holds exactly the given adducts.

    Stands in for a database written by an older or a newer version of the
    code. It is created without `create_database`, which would widen or
    refuse it, so a test can seed rows before opening it through a CLI.
    Engines are disposed at teardown.
    """
    engines: list[Engine] = []

    def create(db_path: Path, adducts: Sequence[str]) -> Engine:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        engine = sa.create_engine(f"duckdb:///{db_path}")
        engines.append(engine)
        with monkeypatch.context() as patch:
            patch.setattr(ADDUCT_TYPE, "enums", list(adducts))
            Base.metadata.create_all(engine)
        return engine

    yield create
    for engine in engines:
        engine.dispose()
