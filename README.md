# feature-probabilities

## SIRIUS credentials

`generate-groundtruth` (and every other CLI that talks to SIRIUS) needs a
locally-installed SIRIUS desktop application plus an account login. Provide
these three variables:

- `SIRIUS_USER` / `SIRIUS_PW` — your SIRIUS account credentials.
- `SIRIUS_EXE` — absolute path to the SIRIUS executable (only needed if
  `sirius` isn't already on your `PATH`, e.g. macOS:
  `/Applications/sirius.app/Contents/MacOS/sirius`).

Set them either by:

1. Adding them to this repo's `.env` file (loaded automatically via
   `python-dotenv`; `.env` is gitignored, never commit real credentials):

   ```
   SIRIUS_USER=you@example.com
   SIRIUS_PW=your-password
   SIRIUS_EXE=/Applications/sirius.app/Contents/MacOS/sirius
   ```

2. Or exporting them in your shell profile (`~/.bashrc`, `~/.zshrc`, etc.):

   ```
   export SIRIUS_USER=you@example.com
   export SIRIUS_PW=your-password
   export SIRIUS_EXE=/Applications/sirius.app/Contents/MacOS/sirius
   ```

Variables already exported in your shell take precedence over `.env` values.

## Real-SIRIUS tests

Every test but those marked `real_sirius` uses `FakeSirius`, so plain
`uv run pytest` needs no SIRIUS and deselects the marked ones. To run them
locally, before pushing:

1. Put `SIRIUS_USER`, `SIRIUS_PW` and (unless `sirius` is on your `PATH`)
   `SIRIUS_EXE` in `.env`, as described above.
2. Make sure no SIRIUS instance is running. SIRIUS allows one per user, and
   the tests would attach to it and shut it down, so with a healthy running
   instance they skip rather than touch it.
3. Select the marker: `uv run pytest -m real_sirius`.

With the marker selected, a missing SIRIUS executable or missing
`SIRIUS_USER`/`SIRIUS_PW` fails the tests, naming what is missing, instead of
skipping them.

### CI

The required `sirius` check (`.github/workflows/check.yml`) runs
`pytest -m real_sirius` against the SIRIUS version in `config.toml`
(`required_sirius_version`), downloaded from the SIRIUS GitHub release,
checksum-verified and cached per version. It needs the repository secrets
`SIRIUS_USER` and `SIRIUS_PW` (the same account login as above). On fork PRs
the secrets are unavailable: the job then skips its steps with a notice and
still passes. A same-repo PR without the secrets (Dependabot PRs, for
instance, get only Dependabot's secrets) fails the job, by design, so CI
never reports green without having run the tests. For fork PRs, run the real-SIRIUS tests locally as described above. Runs
queue on one `sirius` concurrency group, since one account login may run
SIRIUS at a time.

## Stalled SIRIUS jobs

SIRIUS 6.5.4 can deadlock its job pool on lipid-heavy input, leaving a job
stuck forever at 0% CPU. When an analysis job's progress stands still for
20 minutes (`JOB_STALL_TIMEOUT_SECONDS` in `sirius.py`), the SIRIUS process
is killed and the job fails with `SiriusJobStalledError`.
`generate-groundtruth` records the chunk as failed and continues with a
fresh SIRIUS; `annotate` does the same per mzML file. Rerunning retries only
the failed chunks or files.

## SIRIUS run cache

A SIRIUS run is reused, without calling SIRIUS, when the input file, the
import and analysis parameters, the Top-k, the SIRIUS version and the
version number for what a run saves (`SAVED_DATA_VERSION` in
`run_cache.py`) all match a stored run. That version number is never sent
to SIRIUS; it is raised whenever a run starts saving new data, so a run
stored before then is a cache miss and is never reused without that data.

An existing database is not migrated when the version number changes:
[regenerate it](#database-layout) into a fresh database.

## Database layout

Every command that opens a database (`generate-groundtruth`, `fit-kde`,
`fit-calibration`, `evaluate-calibration`, `annotate` and `export-scores`) first compares its
columns and closed enums with the current schema. A database written by a
version of the code with another layout is refused, before any SIRIUS work,
with an error that names it and the columns that differ. It is left unchanged,
so it can still be queried, and it is not migrated (ADR 0007): regenerate it
into a new database. A new or empty database is created normally by the
commands that write one. Two differences are not refused: a narrower `adduct`
enum (below), and missing calibration tables (`kde_models`,
`calibration_densities`, `calibration_models`, `calibration_results`). They
hold only values derived from the SIRIUS results, so the commands that write
create them and `evaluate-calibration` reads the database without them.

To regenerate, move the old file away from `db_path` (or give all three
commands the same `--db` with a new path), then run, in this order:

```
generate-groundtruth
fit-calibration
annotate --mzml-dir mzml --metadata-csv metadata.tsv
```

## Confidence scores on Features

Each row of `features` holds SIRIUS's exact and approximate Confidence score
(`confidence_score_exact`, `confidence_score_approximate`), its peak, isotope,
MS2 and adduct quality, and its Expansive search state with the databases the
search was expanded to, all as SIRIUS returns them.

A Confidence score can be `-Infinity`, which SIRIUS returns and which is stored
as given. NULL means SIRIUS returned no Confidence score: the two are different
cases. A single `-Infinity` ruins an average or a sum, so every aggregate has
to filter with `isfinite(...)`:

```sql
SELECT avg(confidence_score_exact)
FROM features
WHERE isfinite(confidence_score_exact);
```

## Adduct enum

Every stored adduct is a value of the closed `adduct` enum (ADR 0005). When
a version of the code adds a value, `generate-groundtruth`, `fit-kde`,
`fit-calibration` and `annotate` widen an existing database's enum in place the next time they
open it, keeping every stored run, and there is nothing to regenerate or
rerun. A database holding an adduct value the code doesn't know was written
by a newer version: those commands refuse it, naming the value, before any
SIRIUS work.

Widening rewrites every table that holds an adduct (and those referencing
them), so the database file grows (on the production database, 3.6 GB to
5.6 GB, about 90 s) and DuckDB does not hand the freed blocks back. To
reclaim the space, copy the database into a new file and use that one:

```sql
ATTACH 'database.duckdb' AS old (READ_ONLY);
ATTACH 'compacted.duckdb' AS new;
COPY FROM DATABASE old TO new;
```

## Ground truth

`generate-groundtruth` builds the Ground truth set from MSnLib
(`msnlib_ms2.parquet` of the HuggingFace dataset
`salutmoic/msnlib-ms2-parquet`), in both Ionization modes. It fetches the
revision pinned as `ground_truth_revision` in `config.toml` through the
HuggingFace hub cache; `--ground-truth-revision` overrides it for one run.

Only `ALL_ENERGIES` spectra are kept. Spectra MSnLib also matched to other
library compounds are dropped, as are spectra whose adduct SIRIUS cannot
detect (`[M]+`, `[M-H2O]+`, `[M]-`). The run summary reports how many
spectra each filter dropped. A missing column, a blank or malformed value,
an `ionmode` that is not exactly `positive` or `negative` or disagrees with
the sign of `charge`, an unknown instrument, or an adduct label with no
`adduct` enum value (ADR 0005) fails the run before any SIRIUS work, naming
the spectrum.

Each spectrum is sent to SIRIUS with the MS1 scan its precursor was
measured in, so SIRIUS can use the isotope pattern and recognise adducts
outside its fallback list, as it does for field runs (ADR 0003). The MS1
scan comes from MSnLib's raw mzML files: the Zenodo record's 18 zip
archives (21.6 GB, MD5-pinned in `msnlib_ms1.py`). They are downloaded on
the first run, `--smoke-test` included, into
`~/.cache/feature-probabilities/msnlib-mzml/`. Of the MS1 scans preceding
the spectrum's MS2 scans, the one where the precursor is most intense is
used, cut to the precursor m/z ± 50 Da and written right before the MS2
under the same `FEATURE_ID`. Spectra without such a scan go with MS2 only;
the run summary counts them. A raw file or MS2 scan missing from the
archives fails the run before any SIRIUS work.

Spectra are chunked by (Ionization mode, Instrument type), e.g.
`orbitrap_negative_0.mgf`, at most 2,000 spectra per chunk. Each chunk is
written with `CHARGE=1+` or `CHARGE=1-`, analysed under its Instrument
type's SIRIUS profile, and recorded as a ground truth run (source kind
`ground_truth_msnlib`) with its Ionization mode and Instrument type.
`--ionization-mode {positive,negative,all}` restricts which chunks run.
SIRIUS is never shown the answer: no adduct, structure, formula, parent
mass or collision energy reaches the MGF. Each resulting Feature stores the
answer instead: the first block of MSnLib's InChIKey and its True adduct,
MSnLib's adduct label as an `adduct` enum value (`[M+FA]-`, which SIRIUS
spells `[M + CH2O2 - H]-`).

## Calibration

`annotate` calibrates each field run's Features with a calibration model fitted
on the Ground truth set by `fit-calibration` (see below): a reduced logit per
Ionization mode ([ADR 0008](docs/adr/0008-calibration-exports-an-evidence-ratio-from-the-reduced-logit.md)).
It scores all of a Feature's structure candidates and its Unknown molecule
together, from the CSI:FingerID score, the Formula candidate's normalized SIRIUS
score, SIRIUS's rank 1 and the Confidence scores, and stores for every
candidate j the **log evidence ratio**

```
ln r_j = u_j - z_f + ln n_f
```

with u_j the candidate's score, z_f that of the Unknown molecule and n_f the
number of the Feature's structure candidates, in the `calibration_results` table
(one row per annotation and calibration model). Within a Feature,
exp(ln r_j) / (n_f + Σ_k exp(ln r_k)) is the model's posterior of candidate j,
and n_f over the same sum is that of the Unknown molecule. A value therefore
depends on the whole Feature: dropping candidate rows changes what the others
mean.

The MRF weighs the Unknown molecule as ρ·n_f, so **ρ** is a correction to the
odds of the Unknown molecule, and ρ = 1 means "as in the ground truth". A ρ
fitted for the former likelihood ratio does not apply to an evidence ratio.

`annotate --export` carries the value as `log_evidence_ratio`. It applies the
model `--calibration-model <id>` names, or the most recently fitted one, and
stops before any file is analysed when there is none. Calibrating cached runs
again starts no SIRIUS analysis; with the same model it changes nothing, and
another model adds its values next to the earlier ones. A Feature without
structure candidates gets no value. A Feature with candidates that lacks a
Confidence score or a normalized SIRIUS score fails its file, with an error that
names the Feature; its SIRIUS run is kept and the batch goes on. A `-Infinity`
Confidence score is valid and gives finite values.

`export-scores` and `queries/feature_molecule_scores.sql` still carry the two
log densities of `fit-kde`, which `annotate` no longer computes: runs annotated
now have empty cells there.

The exports pick runs differently. `annotate --export` covers the runs the
batch used, cached or not. `export-scores` covers the runs of the files a
metadata table names (see [Exporting the scores](#exporting-the-scores)). `queries/feature_molecule_scores.sql` covers every
mzML in the database, one SIRIUS run each: the most recently created field run
of each input file checksum, so a reprocessed mzML is never counted twice.

### The densities `export-scores` still selects

`fit-kde` fits two densities per Ionization mode, `positive` and `negative`:
the correct density on correct assignments and the incorrect density on
incorrect ones (a candidate whose first-block InChIKey differs from the true
structure's). Each is a 1D Gaussian KDE over CSI:FingerID score, per
Ionization mode, with Scott's-rule bandwidth. Ion mass is not a dimension: it
is the same for every candidate of a Feature, so a mass term would only carry
Feature-level "is the truth listed" odds and inflate the log likelihood ratio
at high mass (see ADR 0006 for the evidence). Rows come from the Features kept
by the (true InChIKey, SIRIUS-detected adduct) dedup, including Features whose
truth ranked below Top-k. Instrument type does not split calibration, and there
is no fallback KDE (ADR 0002). The incorrect density is fitted on a seeded
uniform subsample of at most 20,000 incorrect rows per mode (ADR 0004); the
correct density is never subsampled. The seed and size are stored on the
`kde_models` row, with the rows each mode used. If either mode has no correct
or no incorrect assignments, `fit-kde` fails and names that mode.

The summary also compares, per Ionization mode, incorrect rows of Features
whose truth is listed with those whose truth is unlisted: row count, CSI score
median and q10/q90, and the mean and q10/q90 of ln g0_listed − ln g0_unlisted
at the pooled g0's training subsample. It is diagnostic only: the artifact and
`kde_models` row stay pooled, and an empty subpopulation is reported, not an
error.

### Fitting the calibration model

`fit-calibration` fits the reduced logit (ADR 0008), one per Ionization mode,
on every unseen ground truth Feature, without folds, and stores it in the
database as a `calibration_models` row: the input scaling and weights of each
mode, the checksums of the training structure lists and the number of Features
each mode was fitted on. There is no artifact file. It reads the Features
`evaluate-calibration` reads, after the same (true InChIKey, adduct) dedup, and
needs the same published training structures (see below), which it downloads on
first use, before it reads the ground truth.

It takes `--config`, `--db` and `--smoke-test`, and prints the id of the stored
model and, per Ionization mode, the unseen Features it was fitted on, with and
without a correct assignment, and the seen Features left out. It fails and
stores nothing if a mode has no unseen Feature with a correct assignment or
none without one, or if a fit does not converge.

### Evaluating the weighting

`evaluate-calibration` cross-validates three ways of weighting a Feature's
candidates on the Ground truth set: the **likelihood ratio**, correct density
over incorrect density, with the Unknown molecule weighed the way the MRF does;
the **conditional logit**, one model that scores all candidates of a Feature
and the Unknown molecule together, using the Confidence scores among other
inputs; and the **reduced logit**, the same model without the inputs most likely
to reflect MSnLib's composition. It ends with two checks that say whether the
reduced logit, the method calibration is to use
([ADR 0008](docs/adr/0008-calibration-exports-an-evidence-ratio-from-the-reduced-logit.md)),
beats the likelihood ratio; the conditional logit is there for reference. A fourth column, the **SIRIUS ranking**, ranks candidates by CSI:FingerID score alone and
reports only top-1, top-5 and how often the candidate SIRIUS ranks first is
correct, which can differ from top-1 when scores tie (it has no weights, so no
posterior or log-loss). It takes `--config`, `--db`,
`--seed` (default 0) and `--plot PATH`, reads the same Features as `fit-kde`
and prints all methods side by side, per Ionization mode and for seen and
unseen Features apart. Besides the cached training structures below, it writes
nothing unless `--plot` is given: no artifact, no `kde_models` row, no file.
`--plot PATH` writes exactly that one file, in the format its extension names
(`.png`, `.pdf`, `.svg`, ...;
a path without one is rejected before the run): one panel per Ionization mode
plotting the truth points described below against the identity line y = x, on
linear axes sharing limits set from the finite points. A mode with no finite
point gets an empty panel titled "no data". With no ground truth in the DB it
fails and points at `generate-groundtruth`.

A Feature is **seen** when its true structure is a Training molecule, one of the
structures SIRIUS trained CSI:FingerID on, and **unseen** otherwise. Training
molecules among its incorrect assignments do not make a Feature seen. SIRIUS
publishes one list of training structures per CSI:FingerID predictor (1 and 2);
a structure on either counts in both Ionization modes, compared by InChIKey first
block. It is not confirmed that the lists match the models of the installed
SIRIUS, so "unseen" means absent from the published lists. The first run
downloads both lists (7 MB) into
`~/.cache/feature-probabilities/training-structures/`; later runs work offline.
Their SHA-256, over the decompressed content, are pinned in `config.toml`, which
only `fit-calibration` and `evaluate-calibration` need:

```toml
[training_structures]
predictor_1_sha256 = "..."
predictor_2_sha256 = "..."
```

A missing key, a failed download, a list with another checksum or an InChI RDKit
cannot convert fails the run before the ground truth is read, and no partial
file is left. A cached list that does not match the pinned checksum is downloaded
again.

Each distinct true InChIKey, seen or unseen, goes to exactly one of 5 folds by a
seeded shuffle. In every fold both densities are refitted on the unseen training
Features with the function `fit-kde` uses, so the incorrect density is
subsampled from their rows only; all held-out Features are scored. Nothing is
ever fitted on a seen Feature.

**Likelihood ratio.** Weights are w_j = g1_j / g0_j, with a uniform prior over
candidates. With unknown weight v, a candidate's posterior is w_j / (Σw + v) and
the Unknown molecule's is v / (Σw + v), where v = ρ·n_f, n_f being the number of
the Feature's candidates. ρ is fitted per Ionization mode and fold on the unseen
training Features, by a bounded 1-D search over ln ρ minimising the mean −ln
posterior of the truth (the Unknown molecule for a Feature without a correct
assignment).

**Conditional logit.** With a score u_j per candidate and z for the Unknown
molecule, P(j) = exp(u_j) / (exp(z) + Σ_k exp(u_k)) and P(Unknown) = exp(z) /
(exp(z) + Σ_k exp(u_k)). Both scores are linear in their inputs:

- u_j: the CSI:FingerID score less the Feature's best, the normalized SIRIUS
  score of the candidate's Formula candidate, an indicator for SIRIUS's rank 1,
  and that indicator times each Confidence score input;
- z: an intercept, the Confidence score inputs, the Feature's best CSI:FingerID score,
  ln n_f, the ion mass, and whether Expansive search widened the search;
- the Confidence score inputs: the log-odds of the exact and of the approximate
  Confidence score, clipped to [0.005, 0.9995], and an indicator that is 1 when
  either is `-Infinity`, which itself counts as a score of 0.01.

Inputs are standardised and weights fitted per Ionization mode and fold on the
unseen training Features, minimising the same mean −ln posterior of the truth
plus 1e-6 times the sum of the squared weights (intercept excepted). A NULL
Confidence score, Expansive search state or normalized SIRIUS score on a Feature
with candidates fails the run, naming the Feature. A fit that does not converge
fails the run, naming the Ionization mode.

**Reduced logit.** The conditional logit without ln n_f, the ion mass and
Expansive search in z, and otherwise identical: same Features, folds, scaling
and fitting. Those three say whether the truth is among the candidates, not
which candidate is right, and that may depend on which molecules MSnLib holds
rather than carry over to field data. The gap in log-loss between the two logits
is how much of the conditional logit's gain rests on them.

Within the evaluation, a density is interpolated linearly in log space from an
exactly evaluated grid over the score range, 25 points per kernel bandwidth,
separately for seen and unseen Features. When that grid would need at least as
many points as there are candidates, they are evaluated exactly. `fit-kde` and
`annotate` always evaluate exactly.

Per Ionization mode, the report gives each fold's fitted ρ, then, for
unseen and for seen Features separately, pooled over the held-out folds (`n/a`
for a metric over no Features):

- the number of Features, and the percentage without a correct assignment
  (truth not in Top-k);
- top-1 and top-5 accuracy over Features with a correct assignment, ranking
  candidates only, ties broken by input order;
- the rank-1 candidate (SIRIUS's rank), over all Features: its mean
  posterior under each weighting against the fraction that is correct. A mean
  above the fraction means rank-1 candidates are over-trusted, below it
  under-trusted;
- the mean and median Unknown-molecule posterior over Features without a
  correct assignment;
- the held-out mean log-loss;
- a 10-bin equal-width reliability table over all held-out candidate rows:
  count, mean posterior, fraction correct.

After the modes, the report gives:

- the fitted ρ (`rho`) per Ionization mode, fitted on all unseen Features'
  held-out likelihood ratios at once. It is not used in the comparison, which
  uses the ρ of each mode and fold;
- where the truth sits under the likelihood ratio and under the reduced
  logit: for every unseen Feature with a
  correct assignment, one point x = ln(LR / max LR), LR = g1 / g0, and y = u −
  max u, the reduced logit's score, both against the Feature's own candidates (with several correct
  candidates, the best-weighted one under each of the two). Both are ≤ 0, and 0
  means that weighting ranks the truth first. The report gives the share of
  points above, on (|y − x| ≤ 1e-9) and below the identity line y = x, per
  Ionization mode and overall, with n and the number of non-finite points (a
  density that underflowed) left out; a mode with no points shows `n/a`.
  **Above** favours the reduced logit: it puts the truth closer to the top
  than the likelihood ratio does. On means both rank it equally, typically both first.
  The shares only say how the truth ranks: the normalization by the Feature's
  best candidate removes each weighting's absolute scale, which is what
  weighs the Unknown molecule, so they say nothing about calibration.
- a mass-band table per Ionization mode, over the held-out incorrect rows of
  unseen Features pooled over all folds, in three ion-mass bands: <600, 600–1000
  and ≥1000 Da (a band's lower edge is inclusive). Each band gives the number of rows, the
  mean of g1/g0 (computed in log space, as log-sum-exp minus ln n) and the
  maximum ln(g1/g0); a band with no incorrect rows shows `n/a`. For incorrect
  rows E_g0[g1/g0] = 1, so a mean far from 1 means the fitted densities
  disagree with the held-out rows in that band, and a large maximum makes a
  tail blow-up visible at once. Under the score-only model (ADR 0006) a mean
  of about 1.5–2.3 in the 600 Da and above bands, measured over seen and unseen
  Features together, is the accepted bias of fitting on score alone; a mean far
  outside that, or one in the <600 Da band far from 1, is a problem;
- the two checks of the reduced logit against the likelihood ratio, per
  Ionization mode, on unseen held-out Features, each printed as `pass` or `FAIL`
  with its numbers:
  1. the 95% interval of the log-loss difference, reduced logit minus
     likelihood ratio, lies entirely below zero. The interval comes from 2,000
     seeded bootstrap resamples of the true InChIKeys, each drawn with all its
     Features, so repeated Features of one molecule do not narrow it;
  2. the reduced logit's mean rank-1 posterior is within 0.02 of the
     fraction of rank-1 candidates that is correct.

  The reduced logit wins only if both checks pass in both Ionization modes,
  and the report says whether it does. The conditional logit is not checked. The
  exit status does not depend on the outcome.

A progress bar over the scored candidate rows goes to stderr, so stdout stays the report. The same data and seed give an identical report. Fewer than 5 distinct true
InChIKeys fails the run. So does a training split whose unseen Features leave an
Ionization mode fewer than two distinct scores of correct or of incorrect
candidates: the error names the mode and points at `generate-groundtruth`.

## Annotate

`annotate` reads each mzML's Ionization mode and Instrument type from that
file's row in the metadata table (`--metadata-csv`), so one batch can mix
polarities and instruments. Two columns are required:

- `ionization_mode`: exactly `positive` or `negative`.
- `instrument_model`: the instrument product name, e.g.
  `LC-MS QExactive Plus`. It resolves to an Instrument type, `Orbitrap` or
  `QTOF`, after normalization (lowercased, ASCII letters and digits only), so
  `LCMS – Synapt XS` resolves to `QTOF`. The mapping table is
  `_INSTRUMENT_TYPE_BY_NORMALIZED_VALUE` in `instrument.py`; an unknown model
  needs a line added there.

Each field run records both values, is analysed under its Instrument type's
SIRIUS profile, and is calibrated with the logit for its Ionization mode. Neither
column is copied into the Extract's extra metadata. A missing column, a
blank or invalid `ionization_mode`, or an `instrument_model` with no known
Instrument type fails the run with an error naming the file, just like an
mzML with no metadata row.

### The metadata table as the file list

By default `annotate` processes every mzML file in `--mzml-dir`, and each needs
a metadata row. With `--files-from-metadata`, the table's `filename` column is
the file list instead: only the files it names are processed, and the other
files in the directory are ignored. Files are matched by name without
extension, and a row with a blank `filename` names no file. A named file the
directory lacks is listed by name as missing; the others are still annotated.
When the batch goes through but single files failed or were missing, `annotate`
exits with status 3. Every other error exits with status 1, so a caller can tell
the two apart. Without `--files-from-metadata`, failed files exit with status 1.

### Planning a batch

`--plan` takes the same inputs and only lists what there is left to do. It
never starts SIRIUS and never changes the database, which it does not create
when it is absent. It writes tab-separated lines to stdout:

```
filename	status
run_002.mzML	needs_sirius
run_003.mzML	missing
```

`filename` is the value of the file's `filename` cell. `needs_sirius` marks a
file without a reusable SIRIUS run under the current settings (see [SIRIUS run
cache](#sirius-run-cache); the directory the file is in plays no part).
`missing` marks a named file that `--mzml-dir` lacks, and only appears with
`--files-from-metadata`. Files with a reusable run are not listed, so a batch
with nothing left to do prints the header alone. Metadata errors fail the plan
as they fail `annotate`. `--plan` cannot be combined with `--force`, `--export`
or `--calibration-model`.

```
annotate --mzml-dir mzml --metadata-csv metadata.tsv --files-from-metadata --plan
```

## Exporting the scores

`export-scores` writes the scores of the files a metadata table names, and
nothing else the database holds. It takes the table and directory `annotate
--files-from-metadata` takes, never starts SIRIUS, and opens the database
read-only:

```
export-scores --mzml-dir mzml --metadata-csv metadata.tsv --output scores.csv
```

`--config` and `--db` work as in `annotate`. Each named file gives one SIRIUS
run, the one `annotate` would reuse under the current settings (see [SIRIUS run
cache](#sirius-run-cache)); files with identical bytes share that run, which is
exported once. A named file that `--mzml-dir` lacks, or that has no such run,
stops the export with its name and nothing is written. `--allow-missing`
leaves those files out instead.

`--output` is a comma-separated file with one row per structure candidate of
every feature, sorted by `species`, `extract_id`, `run_id`, `feature_id`, then
SIRIUS rank:

```
species,extract_id,run_id,ionization_mode,instrument_type,extraction_method,feature_id,inchikey_2d,log_correct_density,log_incorrect_density
```

`species`, `extract_id` and `extraction_method` are those stored in the
database by the `annotate` that ran SIRIUS or last reused the run.

`export-scores` compares each named file's row with what the database holds for
its run: species name, Ionization mode, Instrument type and extraction method.
A difference stops the export with the file, both values and the repair, also
under `--allow-missing`, and nothing is written. The repairs are:

- `extraction_method`: rerun `annotate`. It updates the Extract of the row's
  `sample_id` without starting SIRIUS.
- `ionization_mode`, or a `sample_id` other than the one the run was made for:
  rerun `annotate --force`. A cached run keeps its acquisition and its Extract.
- species: the database cannot change an Extract's species. Give the row a new
  `sample_id` and rerun `annotate --force`.
- files with identical bytes share one run: give their rows the same values, or
  remove one. Rows of one `sample_id` must also agree.

`--force` runs SIRIUS on every file of the table it gets, so give it a table
with only the named rows.

The densities are those of the most recently fitted `kde_models` row, or of the
one `--kde-model` names by its stored path, at full precision. A structure
that model never scored keeps its row with both cells empty; `export-scores`
computes no densities, and neither does `annotate` any more.

Stdout is one JSON object:

```json
{"kde_model_id": 2, "kde_model_artifact_path": "models/kde_model.pkl", "rows": 120, "rows_without_densities": 0, "files_without_run": [{"filename": "run_003.mzML", "status": "missing"}]}
```

`status` is `needs_sirius` or `missing`, as in `annotate --plan`.

## Smoke test

`--smoke-test` runs the whole pipeline on a small, isolated input so a change
can be checked end to end in minutes. Every setting lives in `config.toml`'s
`[smoke_test]` section:

```
generate-groundtruth --smoke-test   # resets the smoke DB; first N spectra per Ionization mode
fit-kde --smoke-test                # fits the densities `export-scores` selects
fit-calibration --smoke-test        # fits the reduced logit from the smoke DB
annotate --smoke-test               # annotates data/smoke_test/ into the smoke DB and exports
```

The smoke DB, KDE pickles and export live under `db/smoke_test/` and
`models/smoke_test/`, never touching the real database. `--db` cannot be
combined with `--smoke-test`; `annotate`'s other flags override their
`[smoke_test]` defaults.
