"""Training molecules (GLOSSARY.md): the skeletons SIRIUS trained CSI:FingerID on.

SIRIUS publishes the training structures of each CSI:FingerID predictor as a
list of InChIs, one per line. :func:`fetch_training_molecules` downloads each
list once into a local cache, verified against the SHA-256 the config pins,
and returns the union of their InChIKey first blocks.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import urllib.request
import zlib
from http.client import HTTPException
from pathlib import Path
from typing import TYPE_CHECKING

from rdkit import Chem, rdBase

from feature_probabilities.config import TRAINING_STRUCTURE_KEYS

if TYPE_CHECKING:
    from collections.abc import Mapping

#: Where SIRIUS's documentation links the lists ("Training data").
_LIST_URL = (
    "https://csi.bright-giant.com/v3.0/api/fingerid/trainingstructures"
    "?predictor={predictor}"
)

#: Where the lists (7 MB) are kept between runs.
TRAINING_STRUCTURES_CACHE_DIR = (
    Path.home() / ".cache" / "feature-probabilities" / "training-structures"
)


class TrainingStructuresError(Exception):
    """Raised when a published list can't be fetched, verified or converted."""


def fetch_training_molecules(
    checksums: Mapping[int, str], cache_dir: Path
) -> frozenset[str]:
    """The InChIKey first block of every structure on any of the published lists.

    `checksums` gives each predictor's expected SHA-256, over the decompressed
    list. A list in `cache_dir` that matches is not downloaded again, and a
    downloaded one is only moved there once it matches.

    Raises:
        TrainingStructuresError: the cache cannot be used, a download failed,
            its SHA-256 does not match, or RDKit cannot convert one of its
            InChIs.
    """
    skeletons: set[str] = set()
    for predictor, sha256 in checksums.items():
        path = cache_dir / f"predictor-{predictor}.txt"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            content = path.read_bytes() if path.exists() else None
        except OSError as exc:
            raise TrainingStructuresError(
                f"Cannot use the training structures cache {cache_dir} "
                f"(original error: {exc})."
            ) from exc
        if content is None or hashlib.sha256(content).hexdigest() != sha256:
            content = _download(predictor, path, sha256)
        skeletons |= _skeletons(content.decode(), predictor)
    return frozenset(skeletons)


def _download(predictor: int, path: Path, sha256: str) -> bytes:
    """Predictor `predictor`'s list, moved to `path` once its SHA-256 matches."""
    url = _LIST_URL.format(predictor=predictor)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
            # The server compresses even when asked not to; urllib leaves it so.
            if response.headers.get("Content-Encoding") == "gzip":
                content = gzip.decompress(content)
        digest = hashlib.sha256(content).hexdigest()
        if digest != sha256:
            raise TrainingStructuresError(
                f"The training structures of predictor {predictor} from {url} have "
                f"SHA-256 {digest}, expected {sha256}. If SIRIUS published a new "
                f"list, update {TRAINING_STRUCTURE_KEYS[predictor]} in the config "
                "file's [training_structures] section; it changes which Features "
                "are seen."
            )
        partial.write_bytes(content)
        partial.replace(path)
    except (OSError, EOFError, HTTPException, zlib.error) as exc:
        raise TrainingStructuresError(
            f"Could not download the training structures of predictor {predictor} "
            f"from {url} to {path} (original error: {exc}). Rerun with a network "
            "connection; later runs use the cached list."
        ) from exc
    finally:
        partial.unlink(missing_ok=True)
    return content


def _skeletons(content: str, predictor: int) -> set[str]:
    """The InChIKey first block of every line of `content`.

    RDKit hashes each InChI as published. Parsing it into a molecule first
    would also reject a malformed InChI body, but takes 20 s and changes a few
    keys; the pinned checksum already rules out a damaged list.
    """
    skeletons: set[str] = set()
    with rdBase.BlockLogs():
        for number, inchi in enumerate(content.splitlines(), start=1):
            inchikey = Chem.InchiToInchiKey(inchi)
            if not inchikey:
                raise TrainingStructuresError(
                    f"Training structures of predictor {predictor}, line {number}: "
                    f"RDKit cannot convert {inchi!r} to an InChIKey."
                )
            skeletons.add(inchikey.partition("-")[0])
    return skeletons
