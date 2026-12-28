"""Fixtures shared by several test modules, and guards for the tests that drive a **real** SIRIUS instance.

A test module opts in with `pytestmark = pytest.mark.real_sirius`. The default
`pytest` run deselects that marker (`addopts` in `pyproject.toml`). Selecting
it (`pytest -m real_sirius`) makes each such test:

- fail, naming what is missing, when SIRIUS cannot be started: no executable
  (`SIRIUS_EXE`, or `sirius` on `PATH`) or no `SIRIUS_USER`/`SIRIUS_PW`. An
  opted-in run must never report green without having run SIRIUS;
- skip when a SIRIUS instance is already running: SIRIUS allows one REST
  service per user, so the test would attach to that instance -- typically a
  long `generate-groundtruth` or `annotate` run -- and shut it down.

Whatever instance the tests start themselves is killed after each module, even
when a test fails. Under pytest-xdist (`-n auto --dist loadgroup` in
`addopts`) every `real_sirius` test runs on one worker, one after another, so
two modules never start SIRIUS at once.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import sqlalchemy as sa
from dotenv import load_dotenv
from ground_truth_helpers import TRAINING_LISTS
from PySirius import SiriusSDK

from feature_probabilities import (
    cli_evaluate_calibration,
    cli_fit_calibration,
    logit,
    training_molecules,
)
from feature_probabilities.schema import ADDUCT_TYPE, Base

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from click.testing import Result
    from sqlalchemy import Engine


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Pin every `real_sirius` test to a single xdist worker."""
    for item in items:
        if item.get_closest_marker("real_sirius") is not None:
            item.add_marker(pytest.mark.xdist_group("real_sirius"))


def _missing_sirius_requirements() -> list[str]:
    """What a real SIRIUS run needs but the environment lacks.

    Mirrors how `sirius.Sirius` finds SIRIUS: `load_dotenv`, then
    `SIRIUS_USER`/`SIRIUS_PW` for the account login, plus an executable it can
    start (`SIRIUS_EXE`, or `sirius` on `PATH`).
    """
    load_dotenv()
    missing = []
    for variable in ("SIRIUS_USER", "SIRIUS_PW"):
        if not os.getenv(variable):
            missing.append(f"{variable} is not set")
    executable = os.getenv("SIRIUS_EXE")
    if executable:
        if not Path(executable).is_file():
            missing.append(f"SIRIUS_EXE={executable} is not a file")
    elif shutil.which("sirius") is None:
        missing.append(
            "no SIRIUS executable: SIRIUS_EXE is not set and `sirius` is not on PATH"
        )
    return missing


def _running_sirius_port() -> int | None:
    """Port of a live SIRIUS REST service, from its `~/.sirius/sirius-*.port` file.

    A port file whose service does not answer healthy is stale (left by a
    killed instance) and does not count: PySirius deletes it and starts anew.
    """
    for port_file in Path.home().glob(".sirius/sirius-*.port"):
        port = int(port_file.read_text().strip())
        try:
            with urllib.request.urlopen(
                f"http://localhost:{port}/actuator/health", timeout=2
            ) as response:
                if b'"UP"' in response.read():
                    return port
        except OSError:
            continue
    return None


@pytest.fixture(autouse=True, scope="module")
def _real_sirius_guards(request: pytest.FixtureRequest) -> None:
    """Fail or skip a `real_sirius` module whose SIRIUS cannot be used.

    Checked once, before the module's first test: later tests would otherwise
    see the instance an earlier test of the module started and skip.
    """
    if request.node.get_closest_marker("real_sirius") is None:
        return
    missing = _missing_sirius_requirements()
    if missing:
        pytest.fail(
            "real_sirius tests need a licensed local SIRIUS: " + "; ".join(missing),
            pytrace=False,
        )
    if _running_sirius_port() is not None:
        pytest.skip(
            "a SIRIUS instance is already running; SIRIUS allows only one per "
            "user, and these tests would attach to it and shut it down"
        )


@pytest.fixture(autouse=True, scope="module")
def _shut_down_started_sirius(request: pytest.FixtureRequest) -> Iterator[None]:
    """Kill the SIRIUS instance a `real_sirius` module started, if still alive.

    The CLIs shut their instance down themselves; this covers tests that build
    a `Sirius` directly and tests that fail before their shutdown.
    """
    yield
    if request.node.get_closest_marker("real_sirius") is None:
        return
    process = SiriusSDK.process
    if process is not None and process.poll() is None:
        process.kill()
        process.wait(timeout=30)
    SiriusSDK().reset_sdk_class()


@pytest.fixture
def cached_training_structures(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both published lists already cached; a download fails the test."""
    cache_dir = tmp_path_factory.mktemp("training-structures")
    for predictor, content in TRAINING_LISTS.items():
        (cache_dir / f"predictor-{predictor}.txt").write_bytes(content)
    for cli in (cli_evaluate_calibration, cli_fit_calibration):
        monkeypatch.setattr(cli, "TRAINING_STRUCTURES_CACHE_DIR", cache_dir)

    def no_network(url: str, timeout: float) -> None:
        raise OSError(f"no network in tests: {url}")

    monkeypatch.setattr(training_molecules.urllib.request, "urlopen", no_network)


@pytest.fixture
def unconverging_logit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop every logit's optimiser after one iteration, before it converges."""
    minimize = logit.minimize

    def one_iteration(*args: object, **kwargs: object) -> object:
        return minimize(*args, **kwargs, options={"maxiter": 1})

    monkeypatch.setattr(logit, "minimize", one_iteration)


@pytest.fixture
def old_layout_database() -> Callable[[Path], Callable[[Result], None]]:
    """Create a database an older version of the code wrote.

    It has the current tables except that `compound_classes` lacks a column.
    Returns the assertion that a command refused it: it failed naming the
    database and telling to regenerate it, and left its bytes unchanged.
    """

    def create(db_path: Path) -> Callable[[Result], None]:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        engine = sa.create_engine(f"duckdb:///{db_path}")
        Base.metadata.create_all(engine)
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "ALTER TABLE compound_classes DROP COLUMN class_id"
            )
        engine.dispose()
        before = db_path.read_bytes()

        def assert_refused(result: Result) -> None:
            assert result.exit_code == 1, result.output
            assert str(db_path) in result.output
            assert "Regenerate" in result.output
            assert db_path.read_bytes() == before

        return assert_refused

    return create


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
