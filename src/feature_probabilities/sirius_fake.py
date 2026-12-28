"""`FakeSirius`: the one seam every SIRIUS-touching ticket's tests are built on.

SIRIUS requires a licensed, locally-installed desktop application and cannot
run in CI, so no automated test talks to the real `sirius.Sirius`. Instead,
`FakeSirius` implements `sirius.SiriusInterface` structurally (see
`test_sirius_fake.py`'s Protocol conformance check) and returns canned,
`AlignedFeature`/`StructureCandidateFormula`-shaped PySirius model instances --
the very same pydantic models the real client returns -- instead of talking to
a real SIRIUS process.

`get_features` and `get_structure_candidates` results are each keyed by the
spectra file path passed to `import_spectra` (`canned_features`/
`canned_results`), mirroring how a real SIRIUS project's results actually
depend on what was imported into it: a caller processing several
chunks/mzML files against one long-lived `FakeSirius` instance (as
`generate-groundtruth`/`annotate` do -- one project per input file)
can configure a distinct canned result set per input file. Any file with no
specific entry falls back to `default_features`/`default_results`, so a
test that doesn't care about the exact data still gets a plausible,
non-empty result. The two are configured independently, matching real
SIRIUS: a feature can exist (`get_features`) with zero structure candidates
(absent from `get_structure_candidates`). `get_structure_candidates` returns
only the canned rows whose feature is among the features it is asked about,
as the real wrapper only ever reads candidates for those -- and, like the
real wrapper, only each such feature's Top-k: its canned rows stand for
SIRIUS's full candidate list, of which the `top_k` best by CSI:FingerID
score come back, best first.

`get_formula_candidates` mirrors SIRIUS's invariant that every structure
candidate belongs to a formula candidate: each requested feature's canned
structure candidates (all of them, not only the Top-k) imply their formula
candidates, ranked in order of appearance, each with a normalized SIRIUS score
of 1. `canned_formula_candidates`
(falling back to `default_formula_candidates`), each a mapping from
`(aligned_feature_id, formula_id)`, adds formula candidates without a
structure candidate and replaces implied ones. Both come back reduced by
`sirius.summarise_formula_candidate`, as from the real wrapper.

As with the real wrapper, a feature carries its `top_annotations` only once
`run` has succeeded on the current file: `get_features` leaves them off
before that.

`get_compound_classes` results are keyed the same way
(`canned_compound_classes`, falling back to `default_compound_classes`),
each a mapping from `(aligned_feature_id, formula_id)` to that formula
candidate's best-matching compound classes. A requested formula candidate
missing from the mapping is one CANOPUS made no prediction for, and is
absent from the result, as with the real wrapper.
`canned_classy_fire_predictions`, keyed the same way, adds the full
ClassyFire prediction of a formula candidate that has canned compound
classes; without an entry that prediction is empty.

Every call that would talk to a real SIRIUS process is recorded
(`create_project_calls`, `import_spectra_calls`, `run_calls`), so a test can
assert a cache hit made zero such calls without inspecting any other internal
state.

`fail_on_run` simulates a SIRIUS analysis-job failure for one specific
chunk/file (issue #21's batch-resilience acceptance criteria): keyed by
`Path(spectra_file).name` rather than the full path, since a caller that
writes chunks to a fresh temp directory each invocation (as
`generate-groundtruth` does) doesn't control the full path. The matching
`run_calls` entry is still recorded before the configured exception is
raised, mirroring a real SIRIUS job that was submitted but failed.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PySirius import (
    AlignedFeature,
    CompoundClass,
    CompoundClasses,
    CompoundClassType,
    ConfidenceMode,
    DataQuality,
    DBLink,
    FeatureAnnotations,
    FormulaCandidate,
    JobSubmission,
    LcmsSubmissionParameters,
    StructureCandidateFormula,
)

from .sirius import (
    NO_ACTIVE_PROJECT_MESSAGE,
    CanopusClasses,
    FeatureStructureCandidate,
    FormulaCandidateKey,
    FormulaCandidateSummary,
    NoActiveProjectError,
    summarise_formula_candidate,
)

#: Version string `FakeSirius` reports by default; override via the
#: `version` field to exercise a version-mismatch fail-fast path.
DEFAULT_VERSION = "6.0.0"

_DEFAULT_FEATURE = AlignedFeature(
    aligned_feature_id="fake-feature-1",
    external_feature_id="fake-feature-1",
    ion_mass=301.1234,
    charge=1,
    detected_adducts=["[M+H]+"],
    qualities={
        "PEAK_QUALITY": DataQuality.GOOD,
        "ISOTOPE_QUALITY": DataQuality.GOOD,
        "MS2_QUALITY": DataQuality.GOOD,
        "ADDUCT_QUALITY": DataQuality.GOOD,
    },
    top_annotations=FeatureAnnotations(
        confidence_exact_match=0.8,
        confidence_approx_match=0.9,
        expansive_search_state=ConfidenceMode.OFF,
        expanded_databases=[],
    ),
)

#: A default canned result set: one feature with one structure candidate,
#: used for any spectra file not given a specific entry in `canned_results`.
#: Sets every NOT NULL `annotations` column (including `xlogp`, easy to
#: forget since `StructureCandidateFormula.xlog_p` silently defaults to
#: `None`), so this default is safe to actually persist, not just cache.
DEFAULT_RESULTS: tuple[FeatureStructureCandidate, ...] = (
    FeatureStructureCandidate(
        feature=_DEFAULT_FEATURE,
        candidate=StructureCandidateFormula(
            inchi_key="AXFAVZQXPFQIEI",
            smiles="CCO",
            rank=1,
            csi_score=-120.5,
            tanimoto_similarity=0.91,
            mces_dist_to_top_hit=0.0,
            molecular_formula="C2H6O",
            adduct="[M+H]+",
            formula_id="fake-formula-1",
            xlog_p=0.5,
            structure_name="ethanol",
            db_links=[DBLink(name="PUBCHEM", id="702")],
        ),
    ),
)

#: The default canned compound classes: an NPC pathway for the formula
#: candidate of `DEFAULT_RESULTS`' one structure candidate, used for any
#: spectra file not given a specific entry in `canned_compound_classes`.
DEFAULT_COMPOUND_CLASSES: dict[FormulaCandidateKey, CompoundClasses] = {
    ("fake-feature-1", "fake-formula-1"): CompoundClasses(
        npc_pathway=CompoundClass(
            type=CompoundClassType.NPC,
            level="Pathway",
            level_index=0,
            name="Fatty acids",
            id=0,
            probability=0.9,
        )
    )
}


@dataclass(slots=True)
class FakeSirius:
    """In-memory, canned-data test double satisfying `sirius.SiriusInterface`."""

    version: str = DEFAULT_VERSION
    canned_features: dict[Path, list[AlignedFeature]] = field(default_factory=dict)
    default_features: list[AlignedFeature] = field(
        default_factory=lambda: [_DEFAULT_FEATURE]
    )
    canned_results: dict[Path, list[FeatureStructureCandidate]] = field(
        default_factory=dict
    )
    default_results: list[FeatureStructureCandidate] = field(
        default_factory=lambda: list(DEFAULT_RESULTS)
    )
    canned_formula_candidates: dict[
        Path, dict[FormulaCandidateKey, FormulaCandidate]
    ] = field(default_factory=dict)
    default_formula_candidates: dict[FormulaCandidateKey, FormulaCandidate] = field(
        default_factory=dict
    )
    canned_compound_classes: dict[Path, dict[FormulaCandidateKey, CompoundClasses]] = (
        field(default_factory=dict)
    )
    default_compound_classes: dict[FormulaCandidateKey, CompoundClasses] = field(
        default_factory=lambda: dict(DEFAULT_COMPOUND_CLASSES)
    )
    #: The full ClassyFire prediction of a formula candidate that has canned
    #: compound classes; none is canned by default.
    canned_classy_fire_predictions: dict[
        Path, dict[FormulaCandidateKey, list[CompoundClass]]
    ] = field(default_factory=dict)
    #: Spectra file names (`Path(file).name`) whose `run` call raises the
    #: paired exception instead of succeeding.
    fail_on_run: dict[str, Exception] = field(default_factory=dict)

    #: Every `(project_path, project_name)` passed to `create_project`, in order.
    create_project_calls: list[tuple[Path, str | None]] = field(
        default_factory=list, init=False
    )
    #: Every `(spectra_file, params)` passed to `import_spectra`, in order.
    #: `params is None` marks a pre-picked-path call.
    import_spectra_calls: list[tuple[Path, LcmsSubmissionParameters | None]] = field(
        default_factory=list, init=False
    )
    #: Every `JobSubmission` passed to `run`, in order.
    run_calls: list[JobSubmission] = field(default_factory=list, init=False)
    #: Number of `close_project` calls, so a test can assert a batch closed
    #: every project it created without inspecting any other state.
    close_project_calls: int = field(default=0, init=False)
    #: SIRIUS instances this fake has stood in for: 1 for construction, plus
    #: one per restart -- the first call needing SIRIUS after `shutdown`,
    #: mirroring the real wrapper's lazy attach-or-start.
    instances_started: int = field(default=1, init=False)
    #: Whether an instance is up, i.e. no `shutdown` since the last start.
    running: bool = field(default=True, init=False)

    _current_spectra_file: Path | None = field(default=None, init=False, repr=False)
    _has_project: bool = field(default=False, init=False, repr=False)
    _analysed: bool = field(default=False, init=False, repr=False)

    def get_version(self) -> str:
        self._ensure_running()
        return self.version

    def create_project(
        self, project_path: Path, project_name: str | None = None
    ) -> None:
        self._ensure_running()
        self.create_project_calls.append((Path(project_path), project_name))
        self._has_project = True
        self._current_spectra_file = None
        self._analysed = False

    def close_project(self) -> None:
        self.close_project_calls += 1
        self._has_project = False
        self._current_spectra_file = None

    def shutdown(self) -> None:
        self.running = False
        self._has_project = False
        self._current_spectra_file = None

    def import_spectra(
        self, spectra_file: Path, params: LcmsSubmissionParameters | None = None
    ) -> None:
        self._require_project()
        spectra_path = Path(spectra_file)
        self.import_spectra_calls.append((spectra_path, params))
        self._analysed = False
        self._current_spectra_file = spectra_path

    def run(self, job_submission: JobSubmission) -> None:
        self._require_project()
        self.run_calls.append(job_submission)
        if self._current_spectra_file is not None:
            failure = self.fail_on_run.get(self._current_spectra_file.name)
            if failure is not None:
                raise failure
        self._analysed = True

    def get_features(self) -> list[AlignedFeature]:
        self._require_project()
        features = self.default_features
        if self._current_spectra_file is not None:
            features = self.canned_features.get(self._current_spectra_file, features)
        if self._analysed:
            return list(features)
        return [
            feature.model_copy(update={"top_annotations": None}) for feature in features
        ]

    def get_formula_candidates(
        self, features: Sequence[AlignedFeature]
    ) -> dict[FormulaCandidateKey, FormulaCandidateSummary]:
        self._require_project()
        explicit = self.default_formula_candidates
        if self._current_spectra_file is not None:
            explicit = self.canned_formula_candidates.get(
                self._current_spectra_file, explicit
            )
        candidates: dict[FormulaCandidateKey, FormulaCandidate] = {}
        for aligned_feature_id, rows in self._rows_by_feature(features).items():
            rank = 0
            for row in rows:
                key = (aligned_feature_id, row.candidate.formula_id)
                if row.candidate.formula_id is None or key in candidates:
                    continue
                rank += 1
                candidates[key] = FormulaCandidate(
                    formula_id=row.candidate.formula_id,
                    molecular_formula=row.candidate.molecular_formula,
                    adduct=row.candidate.adduct,
                    rank=rank,
                    sirius_score_normalized=1.0,
                )
        ion_masses = {
            feature.aligned_feature_id: feature.ion_mass for feature in features
        }
        candidates.update(
            (key, candidate)
            for key, candidate in explicit.items()
            if key[0] in ion_masses
        )
        return {
            key: summarise_formula_candidate(candidate, ion_masses[key[0]])
            for key, candidate in candidates.items()
        }

    def get_structure_candidates(
        self, features: Sequence[AlignedFeature], *, top_k: int
    ) -> list[FeatureStructureCandidate]:
        self._require_project()
        return [
            row
            for feature_rows in self._rows_by_feature(features).values()
            for row in sorted(feature_rows, key=_best_csi_score_first)[:top_k]
        ]

    def _rows_by_feature(
        self, features: Sequence[AlignedFeature]
    ) -> dict[str | None, list[FeatureStructureCandidate]]:
        """The current file's canned structure candidates of `features`."""
        rows = self.default_results
        if self._current_spectra_file is not None:
            rows = self.canned_results.get(self._current_spectra_file, rows)
        requested = {feature.aligned_feature_id for feature in features}
        # PySirius types `aligned_feature_id` as optional.
        rows_by_feature: dict[str | None, list[FeatureStructureCandidate]] = {}
        for row in rows:
            if row.feature.aligned_feature_id in requested:
                rows_by_feature.setdefault(row.feature.aligned_feature_id, []).append(
                    row
                )
        return rows_by_feature

    def get_compound_classes(
        self,
        formula_candidates: Mapping[FormulaCandidateKey, FormulaCandidateSummary],
    ) -> Iterator[tuple[FormulaCandidateKey, CanopusClasses]]:
        self._require_project()
        classes = self.default_compound_classes
        predictions: dict[FormulaCandidateKey, list[CompoundClass]] = {}
        if self._current_spectra_file is not None:
            classes = self.canned_compound_classes.get(
                self._current_spectra_file, classes
            )
            predictions = self.canned_classy_fire_predictions.get(
                self._current_spectra_file, predictions
            )
        return iter(
            [
                (
                    key,
                    CanopusClasses(
                        best_matching=classes[key],
                        classy_fire=[c.to_dict() for c in predictions.get(key, [])],
                    ),
                )
                for key in formula_candidates
                if key in classes
            ]
        )

    def _require_project(self) -> None:
        if not self._has_project:
            raise NoActiveProjectError(NO_ACTIVE_PROJECT_MESSAGE)

    def _ensure_running(self) -> None:
        if not self.running:
            self.running = True
            self.instances_started += 1


def _best_csi_score_first(row: FeatureStructureCandidate) -> tuple[float, float]:
    """Sort key ranking a feature's candidates as SIRIUS does: highest CSI:FingerID score first, ties by rank."""
    score = row.candidate.csi_score
    rank = row.candidate.rank
    return (
        float("inf") if score is None else -score,
        float("inf") if rank is None else rank,
    )
