"""Tests for `training_molecules.fetch_training_molecules`: SIRIUS's published lists."""

from __future__ import annotations

import gzip
import hashlib
import io
import urllib.error
from typing import TYPE_CHECKING, ClassVar

import pytest

from feature_probabilities import training_molecules
from feature_probabilities.training_molecules import (
    TrainingStructuresError,
    fetch_training_molecules,
)

if TYPE_CHECKING:
    from pathlib import Path

ETHANOL = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"
BENZENE = "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H"
L_ALANINE = "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1"

ETHANOL_SKELETON = "LFQSCWFLJHTTHZ"
BENZENE_SKELETON = "UHOVQNZJYSORNB"
ALANINE_SKELETON = "QNAYBMKLOCPYGJ"


class _GzippedResponse(io.BytesIO):
    """The server compresses its response, whether or not the client asks for it."""

    headers: ClassVar = {"Content-Encoding": "gzip"}


def _list(*inchis: str) -> bytes:
    return "".join(f"{inchi}\n" for inchi in inchis).encode()


def _checksums(*lists: bytes) -> dict[int, str]:
    return {
        predictor: hashlib.sha256(content).hexdigest()
        for predictor, content in enumerate(lists, start=1)
    }


def _serve(monkeypatch: pytest.MonkeyPatch, *bodies: bytes) -> list[str]:
    """Answer predictor n's download with the n-th body; returns the URLs requested."""
    requested: list[str] = []

    def urlopen(url: str, timeout: float) -> _GzippedResponse:
        requested.append(url)
        return _GzippedResponse(bodies[int(url[-1]) - 1])

    monkeypatch.setattr(training_molecules.urllib.request, "urlopen", urlopen)
    return requested


def _files(directory: Path) -> list[Path]:
    return [path for path in directory.rglob("*") if path.is_file()]


def test_training_molecules_are_the_skeletons_on_either_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lists = _list(ETHANOL, BENZENE), _list(BENZENE, L_ALANINE)
    _serve(monkeypatch, *map(gzip.compress, lists))

    molecules = fetch_training_molecules(_checksums(*lists), tmp_path)

    assert molecules == {ETHANOL_SKELETON, BENZENE_SKELETON, ALANINE_SKELETON}


def test_each_list_is_downloaded_once_and_then_read_from_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lists = _list(ETHANOL), _list(BENZENE)
    requested = _serve(monkeypatch, *map(gzip.compress, lists))

    first = fetch_training_molecules(_checksums(*lists), tmp_path)
    second = fetch_training_molecules(_checksums(*lists), tmp_path)

    assert first == second == {ETHANOL_SKELETON, BENZENE_SKELETON}
    assert len(requested) == 2


def test_a_cached_list_that_no_longer_matches_the_pinned_checksum_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise a new checksum in the config would silently keep the old list."""
    old, new = _list(ETHANOL), _list(L_ALANINE)
    other = _list(BENZENE)
    _serve(monkeypatch, gzip.compress(old), gzip.compress(other))
    fetch_training_molecules(_checksums(old, other), tmp_path)
    _serve(monkeypatch, gzip.compress(new), gzip.compress(other))

    molecules = fetch_training_molecules(_checksums(new, other), tmp_path)

    assert molecules == {ALANINE_SKELETON, BENZENE_SKELETON}


def test_a_list_with_another_checksum_is_rejected_and_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _checksums(_list(ETHANOL), _list(BENZENE))
    _serve(monkeypatch, *map(gzip.compress, (_list(L_ALANINE), _list(BENZENE))))

    with pytest.raises(TrainingStructuresError, match="predictor_1_sha256") as error:
        fetch_training_molecules(expected, tmp_path)

    assert expected[1] in str(error.value)
    assert _files(tmp_path) == []


def test_a_failed_download_is_reported_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def urlopen(url: str, timeout: float) -> _GzippedResponse:
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(training_molecules.urllib.request, "urlopen", urlopen)

    with pytest.raises(TrainingStructuresError, match="no route to host"):
        fetch_training_molecules(_checksums(b"", b""), tmp_path)

    assert _files(tmp_path) == []


def test_a_download_cut_short_is_reported_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _list(ETHANOL, BENZENE)
    _serve(monkeypatch, gzip.compress(content)[:-12], b"")

    with pytest.raises(TrainingStructuresError, match="Could not download"):
        fetch_training_molecules(_checksums(content, b""), tmp_path)

    assert _files(tmp_path) == []


def test_an_unusable_cache_directory_is_reported(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("not a directory")

    with pytest.raises(TrainingStructuresError, match="Cannot use"):
        fetch_training_molecules(_checksums(b"", b""), tmp_path / "file" / "cache")


def test_a_line_that_is_not_an_inchi_is_an_error_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lists = _list(ETHANOL), _list(BENZENE, "not an InChI")
    _serve(monkeypatch, *map(gzip.compress, lists))

    with pytest.raises(TrainingStructuresError, match="line 2.*not an InChI"):
        fetch_training_molecules(_checksums(*lists), tmp_path)
