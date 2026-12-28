# Feature Probabilities

Turns an mzML file into a table of probabilities that a given molecule is the correct identity of a detected LC-MS feature, calibrated against MSnLib ground truth via SIRIUS/CSI:FingerID.

## Language

**Feature**:
One MS2 spectrum treated as an analytical unit by SIRIUS — either detected via SIRIUS's peak-picking from an mzML run, or supplied already-picked (e.g. one MSnLib spectrum, imported without peak-picking). The unit being annotated.
_Avoid_: peak, spectrum (ambiguous with a raw, unpicked scan)

**Structure candidate**:
A molecule SIRIUS/CSI:FingerID proposes as a possible identity for a feature, carrying a CSI:FingerID score. Returned by `get_structure_candidates` (PySirius `StructureCandidateFormula`) — this row does NOT itself carry ion mass. Per-feature: the same underlying Molecule can appear as a structure candidate on many features.
_Avoid_: molecule (see the distinct **Molecule** entry below — the two are not interchangeable), hit

**Molecule**:
The globally deduplicated, skeleton-level chemical identity a structure candidate resolves to: a first-block (14-character) InChIKey plus a canonical, stereochemistry-stripped 2D SMILES (or SIRIUS's SMILES verbatim when RDKit can't parse it — SIRIUS's candidate databases contain valence-violating structures). It also carries SIRIUS's structure name, an InChI computed from SIRIUS's SMILES before stereochemistry is stripped (absent when RDKit can't parse it), and its structure database links, PubChem ids included, all as the first SIRIUS run that stored it reported them. Stored once regardless of how many features/structure candidates reference it. SIRIUS's candidate search already operates at this granularity, and the ground truth set's full InChIKeys are cut to their first block before comparison, so a Molecule never distinguishes stereoisomers of the same skeleton.
_Avoid_: structure candidate (that's the per-feature, scored occurrence; a Molecule is the shared, unscored identity)

**Annotation**:
One feature–structure-candidate pair: a structure candidate's CSI:FingerID score, together with its Feature's Ionization mode. **Calibration** reads it together with the other Annotations of its Feature (ADR 0008).

**Extract**:
The physical sample (a species plus, e.g., organ) that one or more SIRIUS runs are acquired from. Purely biological/sample provenance — acquisition-specific detail (ionization mode, instrument type) lives on the SIRIUS run, not here.

**Extraction method**:
The protocol a sample was extracted with, e.g. MeOH/H2O. A property of the Extract, not of the SIRIUS run: every SIRIUS run of one Extract shares it. Free text, taken from the metadata CSV when present.
_Avoid_: extraction protocol, solvent

**SIRIUS run**:
One execution of SIRIUS against one input spectra file (an mzML or an MGF chunk) with one fixed parameter set, identified by the rerun-avoidance caching key. A **field run** processes a real mzML tied to an Extract; a **ground truth run** processes a chunk of the ground truth set and has no Extract. Every SIRIUS run has exactly one Ionization mode. Reprocessing the same input file with different parameters produces a new, coexisting SIRIUS run — never overwrites a prior one.
_Avoid_: job (SIRIUS's own API term for the async task that executes a run — a run is the durable record, a job is how it got produced)

**Top-k**:
The maximum number of best-ranked (by CSI:FingerID score) structure candidates per Feature that a SIRIUS run retains; lower-ranked structure candidates never become Annotations. Part of a SIRIUS run's parameter set, so runs with different k are different SIRIUS runs. Applies to field runs and ground truth runs alike, so calibration is only ever fitted on and applied to the same candidate population. A ground truth Feature whose true structure ranks below k has no correct assignment.
_Avoid_: candidate cap, candidate limit, max candidates

**Ground truth set**:
The `ALL_ENERGIES` spectra of MSnLib (each a merge of one compound's MS2 scans across all collision energies) at a pinned dataset revision, in both Ionization modes, all acquired on Orbitrap. Excludes spectra whose identity is ambiguous (matched to more than one library compound) and spectra whose adduct SIRIUS cannot detect. Each is given to SIRIUS with the measured MS1 scan around its precursor, from MSnLib's raw mzML files. Used to fit the calibration model.
_Avoid_: MassSpecGym (the former ground truth set)

**Training molecule**:
A **Molecule** whose skeleton (InChIKey first block) is among the training structures SIRIUS publishes for CSI:FingerID, in either **Ionization mode**. A ground truth **Feature** is **seen** when its true structure is a Training molecule and **unseen** otherwise, whatever its structure candidates are.
_Avoid_: known molecule, library molecule, leaked molecule

**Ionization mode**:
The charge polarity, positive or negative, a spectrum was acquired in. A property of the SIRIUS run, not of the Extract: one mzML is acquired in one Ionization mode, and the same Extract may be run in both. Calibration is split by Ionization mode and by nothing else.
_Avoid_: polarity, ion mode, ionisation mode

**Instrument type**:
The mass-analyser class a spectrum was acquired on, Orbitrap or QTOF: the only two classes SIRIUS has an instrument profile for. A property of the SIRIUS run, where it selects that run's SIRIUS instrument profile; it does not split calibration. A field run's instrument type is resolved from the instrument model its metadata row names.
_Avoid_: instrument model (the specific product, e.g. "LC-MS QExactive Plus", which resolves to an instrument type), instrument profile (SIRIUS's settings preset an instrument type selects)

**Correct assignment**:
A structure candidate whose InChIKey first block (skeleton/connectivity layer only) matches the ground truth set's known true structure for that spectrum. Stereochemistry and protonation state are ignored, since MS/MS routinely can't resolve them.
_Avoid_: exact match, true positive (without qualifying "skeleton-level")

**Incorrect assignment**:
A ground truth Feature's structure candidate that is not its correct assignment: its InChIKey first block differs from the known true structure's. Includes every structure candidate of a ground truth Feature whose true structure ranks below Top-k.
_Avoid_: decoy, false positive, wrong hit

**Formula candidate**:
A molecular formula, together with an **Adduct**, that SIRIUS proposes for a **Feature**, ranked by its SIRIUS score. Each **Structure candidate** belongs to exactly one formula candidate; a formula candidate may have none.
_Avoid_: formula (unqualified), formula result

**Confidence score**:
SIRIUS's own estimate, one per **Feature**, that its top-ranked **Structure candidate** is correct (exact) or is correct or very similar to the correct structure (approximate). Distinct from the **Evidence ratio**, which **Calibration** gives every candidate and which reads this score among its inputs.
_Avoid_: confidence (unqualified), probability

**Expansive search**:
SIRIUS's widening of a **Feature**'s structure search from the configured databases to PubChem when PubChem gives a more confident top hit.
_Avoid_: PubChem fallback

**Compound class**:
A chemical class CANOPUS predicts, with a probability, for one formula candidate of a Feature: an NPC pathway, superclass or class, or a ClassyFire class. Predicted from the formula candidate's fingerprint, so every structure candidate sharing that formula candidate shares its compound classes. Kept for every formula candidate CANOPUS made a prediction for, with or without a structure candidate: the best-matching classes (the NPC pathway, superclass and class, the most likely ClassyFire lineage, and ClassyFire alternatives) and every further ClassyFire class with probability 0.5 or more (slot `classyfire_other`). SIRIUS's full ClassyFire list is thus every ClassyFire class with probability 0.5 or more, whatever its slot; a lineage class can be below 0.5.
_Avoid_: CANOPUS class, chemical class, classification

**Adduct**:
An ion type: how a neutral molecule became the measured ion, e.g. protonated or sodiated. One adduct can have several spellings (MSnLib's `[M+FA]-` is SIRIUS's `[M + CH2O2 - H]-`); it is the same adduct under every spelling.
_Avoid_: ion type (as a separate term), ion species

**Detected adduct**:
An ion type SIRIUS recognised for a Feature during preprocessing, before any structure candidate is proposed. A Feature has one or more; when none is recognised, its only detected adduct is the unknown ion type of its charge (`[M + ?]+` or `[M + ?]-`). Distinct from a structure candidate's adduct, the ion type under which that candidate explains the Feature.
_Avoid_: adduct (unqualified)

**True adduct**:
The ion type the Ground truth set records for a ground truth Feature's spectrum. Field Features have none. SIRIUS is never shown it.
_Avoid_: MSnLib adduct, library adduct

**Unknown molecule**:
The explanation that a Feature's true identity is none of its structure candidates. A ground truth Feature has the unknown molecule as its truth exactly when it has no correct assignment.
_Avoid_: none-of-the-above, decoy

**Calibration**:
The step that fits the reduced logit on the unseen Features of the ground truth set and gives every feature–candidate pair of a field run its **Evidence ratio** (ADR 0008). Split by Ionization mode and by nothing else. Names the step, not a value.

**Correct density**:
The density of correct assignments over CSI:FingerID score in the pair's Ionization mode, evaluated at a feature–candidate pair. Fitted only by `evaluate-calibration`, as part of the **Likelihood ratio** it compares against. Ion mass is not a dimension: every candidate of a Feature shares its ion mass. Not a probability: its absolute scale is arbitrary, and only its ratio to the incorrect density carries meaning.
_Avoid_: calibration score (former name), probability, confidence

**Incorrect density**:
The density of incorrect assignments over CSI:FingerID score in the pair's Ionization mode, evaluated at a feature–candidate pair. Fitted only by `evaluate-calibration`, like the **Correct density**.
_Avoid_: null density, background density, decoy density

**Likelihood ratio**:
A feature–candidate pair's correct density divided by its incorrect density. Within one Feature, each candidate's posterior weight is proportional to its prior times its likelihood ratio; on its own it is not a probability. The former calibration value: now only the comparison in `evaluate-calibration` (ADR 0008).
_Avoid_: calibration score, relative score

**Evidence ratio**:
How strongly the evidence favours one **Structure candidate** over the **Unknown molecule**: the odds between the two, times the number of the **Feature**'s structure candidates. Unlike the **Likelihood ratio**, it depends on the whole Feature, not on the candidate's score alone. Not a probability.
_Avoid_: likelihood ratio, candidate odds, calibration score

**Feature-probability table**:
`annotate`'s final exported table (one row per feature–structure-candidate pair with its log **Evidence ratio**) — the deliverable the whole pipeline produces for a batch of new mzML files.
