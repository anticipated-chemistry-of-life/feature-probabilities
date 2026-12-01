"""End-to-end `generate-groundtruth` run against a **real** SIRIUS instance.

Every other test in this suite talks to `sirius_fake.FakeSirius`, because
SIRIUS is a licensed desktop application that cannot run in CI. This module
is the one exception: it drives the production code path
(`cli_generate_groundtruth.main` -> `generate_groundtruth` ->
`run_cache.get_or_create_run` -> `sirius.Sirius`) against the SIRIUS that is
actually installed on the developer's machine, using a single real
negative-mode MSnLib spectrum. It is skipped entirely when SIRIUS or its
account credentials aren't available (`_sirius_available`), and when a
SIRIUS instance is already running (`_running_sirius_port`): SIRIUS allows
one REST service per user, so the tests would attach to that instance --
typically a long `generate-groundtruth` or `annotate` run -- and shut it
down. Whatever instance the tests start themselves is shut down after the
module (`_shut_down_started_sirius`), even when a test fails.

It covers exactly what a fake cannot: that SIRIUS imports the MGF chunk
`msnlib.write_sirius_chunks` writes as a negative ion (`CHARGE=1-`) and
detects a negative adduct for it, creates a project-space at the path
`generate_groundtruth` hands it, accepts the `JobSubmission` built from
`[sirius.analysis_params]`, and returns features whose
`external_feature_id` still carries the MSnLib identifier the ground-truth
`true_inchikey` mapping is keyed on.

Two SIRIUS-6.3.3 facts this test pins down, both of which produced opaque
failures before it existed:

- A project path's parent directory must already exist, or SIRIUS answers
  `423 Locked` (`NitriteIOException: Directory ... does not exists`).
- The tool chain SIRIUS builds from a `JobSubmission` must be
  `formulas -> fingerprints -> classes -> structures`; omitting CANOPUS
  (`classes`) makes SIRIUS' own CLI parser reject `structures` with
  `400 Cannot create Job Command!`, and an empty submission enables no tool
  at all and fails the same way.
"""

from __future__ import annotations

import os
import re
import shutil
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner
from dotenv import load_dotenv
from PySirius import SiriusSDK
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_probabilities import cli_generate_groundtruth
from feature_probabilities.cli_generate_groundtruth import main
from feature_probabilities.schema import (
    Annotation,
    Feature,
    SiriusRun,
    create_database,
)
from feature_probabilities.sirius import Sirius

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent

#: One row copied verbatim (every column) out of MSnLib at the revision
#: pinned in `config.toml`'s `ground_truth_revision`: the `ALL_ENERGIES`
#: Orbitrap spectrum of caffeic acid's `[M-H]-` precursor, 26 peaks. Checked
#: in so the test needs neither the dataset download nor network access to
#: HuggingFace.
NEGATIVE_FIXTURE = Path(__file__).parent / "fixtures" / "msnlib_negative_single.parquet"
NEGATIVE_IDENTIFIER = "MSnLibID0154203"
NEGATIVE_INCHIKEY_FIRST_BLOCK = "QAIPRVGONGVQAS"
NEGATIVE_PRECURSOR_MZ = 179.03498

#: The fixture spectrum's raw file trimmed to its MS2 scans 195-197 and the
#: MS1 scan 194 preceding them, peaks unchanged, in a zip under the member
#: path it has in its Zenodo archive (`msnlib_ms1.MSNLIB_MZML_ARCHIVES`).
NEGATIVE_MZML_FIXTURE = (
    Path(__file__).parent / "fixtures" / "msnlib_negative_single_mzml.zip"
)


def _patch_msnlib(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve MSnLib's parquet and mzML archives from the checked-in fixtures."""
    monkeypatch.setattr(
        cli_generate_groundtruth,
        "fetch_msnlib_parquet",
        lambda _revision: NEGATIVE_FIXTURE,
    )
    monkeypatch.setattr(
        cli_generate_groundtruth,
        "fetch_msnlib_mzml_archives",
        lambda: [NEGATIVE_MZML_FIXTURE],
    )


#: The checked-in config is what this test drives -- via `--config` with only
#: `--db` overridden -- so it verifies the parameters an operator actually
#: runs with, not a set invented here. An empty `[sirius.analysis_params]`,
#: or one whose tool chain omits `classes`, makes SIRIUS reject every job
#: with `400 Cannot create Job Command!`; that is the failure this test
#: exists to catch.
REPO_CONFIG = REPO_ROOT / "config.toml"

#: Small enough that the fixture spectrum's BIO search returns more
#: structure candidates than this, so the Top-k truncation is exercised.
TEST_TOP_K = 3


def _repo_config_with_top_k(tmp_path: Path, top_k: int) -> Path:
    """The checked-in config with only its `[sirius] top_k` value replaced."""
    text, replaced = re.subn(
        r"(?m)^top_k\s*=\s*\d+\s*$", f"top_k = {top_k}", REPO_CONFIG.read_text()
    )
    if replaced != 1:
        raise AssertionError(
            f"expected exactly one `top_k = <int>` line in config.toml, found {replaced}"
        )
    config_path = tmp_path / "config.toml"
    config_path.write_text(text)
    return config_path


def _sirius_available() -> bool:
    """Whether a licensed SIRIUS this test can start is present.

    Mirrors how `sirius.Sirius` finds SIRIUS: `load_dotenv` then
    `SIRIUS_USER`/`SIRIUS_PW` for the account login, plus an executable it
    can start (`SIRIUS_EXE`, or `sirius` on `PATH`).
    """
    load_dotenv()
    if not (os.getenv("SIRIUS_USER") and os.getenv("SIRIUS_PW")):
        return False
    executable = os.getenv("SIRIUS_EXE")
    if executable and Path(executable).is_file():
        return True
    return shutil.which("sirius") is not None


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


pytestmark = [
    pytest.mark.skipif(
        not _sirius_available(),
        reason=(
            "needs a local SIRIUS install plus SIRIUS_USER/SIRIUS_PW; every other "
            "test uses sirius_fake.FakeSirius instead"
        ),
    ),
    pytest.mark.skipif(
        _running_sirius_port() is not None,
        reason=(
            "a SIRIUS instance is already running; SIRIUS allows only one per "
            "user, and these tests would attach to it and shut it down"
        ),
    ),
]


@pytest.fixture(autouse=True, scope="module")
def _shut_down_started_sirius() -> Iterator[None]:
    """Kill the SIRIUS instance these tests started, if one is still alive afterwards.

    `generate-groundtruth` shuts its instance down itself; this covers tests
    that build a `Sirius` directly and tests that fail before their shutdown.
    """
    yield
    process = SiriusSDK.process
    if process is not None and process.poll() is None:
        process.kill()
        process.wait(timeout=30)
    SiriusSDK().reset_sdk_class()


@contextmanager
def _open_db(db_path: Path) -> Iterator[Session]:
    engine = create_database(str(db_path))
    try:
        with Session(engine) as session:
            yield session
    finally:
        engine.dispose()


def _open_project_ids(sirius: Sirius) -> set[str]:
    """Project ids currently registered in `sirius`' instance.

    Takes an existing wrapper rather than building its own: every `Sirius()`
    attaches afresh, and a caller that constructs one per query multiplies
    the setup work for a question that only needs one connection.

    Reaches through `Sirius._api` deliberately -- a project left open after
    its chunk, holding its database in a long-lived instance, is invisible
    through `SiriusInterface`. Ask only whether one specific id you created
    is present: the instance is shared with whatever else uses SIRIUS, so
    the set as a whole is not stable.
    """
    return {project.project_id for project in sirius._api.projects().get_projects()}


def test_single_negative_msnlib_spectrum_runs_through_real_sirius(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also pins the real wrapper's Top-k read-back (ADR 0001).

    SIRIUS's paged-candidates sort is inverted (`rank,asc` returns the
    *worst* candidates first), so a wrong sort or page size keeps the wrong
    candidates -- only a real SIRIUS can catch that, the fake cannot.
    """
    db_path = tmp_path / "groundtruth.duckdb"
    _patch_msnlib(monkeypatch)
    result = CliRunner().invoke(
        main,
        [
            "--config",
            str(_repo_config_with_top_k(tmp_path, TEST_TOP_K)),
            "--db",
            str(db_path),
            "--ionization-mode",
            "negative",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "FAILED" not in result.output

    with _open_db(db_path) as session:
        runs = session.scalars(select(SiriusRun)).all()
        assert len(runs) == 1
        run = runs[0]
        assert (run.ionization_mode, run.instrument_type) == ("negative", "Orbitrap")
        assert run.source_kind == "ground_truth_msnlib"
        assert run.extract_id is None
        assert run.input_file_path.endswith("orbitrap_negative_0.mgf")

        features = session.scalars(select(Feature)).all()
        assert len(features) == 1
        feature = features[0]
        assert feature.run_id == run.run_id
        assert feature.external_feature_id == NEGATIVE_IDENTIFIER
        # SIRIUS read the chunk's `CHARGE=1-`: the imported ion is negative.
        assert feature.charge == -1
        assert feature.ion_mass == pytest.approx(NEGATIVE_PRECURSOR_MZ, abs=0.01)
        assert feature.true_inchikey == NEGATIVE_INCHIKEY_FIRST_BLOCK

        annotations = session.scalars(select(Annotation)).all()
        assert annotations, "structure database search returned no candidates"
        assert {annotation.feature_id for annotation in annotations} == {
            feature.feature_id
        }
        detected_adducts = {annotation.adduct for annotation in annotations}
        assert all(adduct.endswith("-") for adduct in detected_adducts), (
            detected_adducts
        )
        ranked = sorted(
            (annotation.rank, annotation.csi_score) for annotation in annotations
        )
        assert [rank for rank, _ in ranked] == [1, 2, 3]
        scores = [score for _, score in ranked]
        assert scores == sorted(scores, reverse=True)


def test_close_project_releases_the_project_from_the_sirius_instance(
    tmp_path: Path,
) -> None:
    """`Sirius.close_project` must actually deregister the project.

    A project stays registered -- holding its Nitrite database open -- until
    it is closed, even once its directory is deleted, so a batch that
    creates one project per chunk and closes none accumulates them for the
    instance's lifetime. `run_cache._run_and_persist` calls this per chunk;
    here it is exercised against the real instance, asking only about the
    one project id this test created so a shared instance cannot confuse it.
    """
    sirius = Sirius()
    sirius.create_project(tmp_path / "projects" / "close-me")
    project_id = sirius._require_project_id()
    assert project_id in _open_project_ids(sirius)

    sirius.close_project()

    assert project_id not in _open_project_ids(sirius)


def test_rerunning_the_same_negative_spectrum_hits_the_cache_instead_of_sirius(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "groundtruth.duckdb"
    _patch_msnlib(monkeypatch)
    runner = CliRunner()
    args = [
        "--config",
        str(REPO_CONFIG),
        "--db",
        str(db_path),
        "--ionization-mode",
        "negative",
    ]

    first = runner.invoke(main, args)
    assert first.exit_code == 0, first.output
    assert "0 cache hit(s), 1 newly run" in first.output

    second = runner.invoke(main, [*args, "--force"])
    assert second.exit_code == 0, second.output
    assert "0 cache hit(s), 1 newly run" in second.output

    third = runner.invoke(main, args)

    assert third.exit_code == 0, third.output
    assert "1 cache hit(s), 0 newly run" in third.output, (
        "a --force run must stay reachable by a later unforced run"
    )
    with _open_db(db_path) as session:
        assert len(session.scalars(select(SiriusRun)).all()) == 2
        assert len(session.scalars(select(Feature)).all()) == 2
