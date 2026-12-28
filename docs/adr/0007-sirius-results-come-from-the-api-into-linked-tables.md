# SIRIUS results come from the API into linked tables, not from the summary TSVs

SIRIUS's command line can write its results as summary TSVs, which hold values the database lacked: formula candidate scores, confidence scores, molecule names, database links and full ClassyFire classifications. We store that information, but keep reading it from the API and put it in linked tables. The TSVs are never imported. They repeat Feature and formula values on every candidate row, and a comparison on two pilot projects (SIRIUS 6.6.4) found the API returns the same values, or enough to compute them.

A new `formula_candidates` table holds every formula candidate of each analysed Feature. `annotations` and `compound_classes` reference it by foreign key instead of carrying SIRIUS's text `formula_id`. A candidate's adduct is stored there only: structure and formula candidate agreed on it in all 369,952 pilot rows. Names and InChI are stored once per Molecule, and database links in `molecule_links`.

## How stored values are to be read

- **A confidence score can be `-Infinity`.** SIRIUS returned it for 5 of 242 Features in one pilot, and it is stored as given. NULL means SIRIUS returned no confidence score. The two are different cases. Averages and other aggregates must filter with `isfinite(...)`.
- **The full ClassyFire list** of a formula candidate is every ClassyFire row with probability ≥ 0.5, whatever its slot (1,465 of 1,465 matched the TSV). Lineage classes can be below 0.5. Classes that are neither lineage nor alternative have the slot `classyfire_other`.
- **The absolute median mass error** is computed over the fragmentation tree's measured fragments (4,701 of 4,701 matched). **The precursor mass error** is the tree root's, or comes from the Feature's ion mass when the tree has no measured precursor peak. 117 of 4,707 differed from the TSV; those inspected were about −55,000 ppm in the TSV, implausible values we do not reproduce.
- **InChI** is computed from SIRIUS's SMILES with RDKit, since the API does not return it (8,000 of 8,000 matched). It is NULL when RDKit cannot parse the SMILES.
- **A Molecule's name and links** are those of the first run that stored it. Later runs do not update them.

## Considered Options

- **Import the TSVs, one table per file.** Rejected: duplicated values, a second route for SIRIUS results, and per-category quality columns that are blank in the TSVs but filled in the API.
- **Store Features of every quality.** Rejected: a Feature without candidates would mean either "none found" or "never analysed".
- **Store every structure candidate.** Rejected: ADR 0001's Top-k stands.
- **Store full CANOPUS probability vectors.** Rejected: about 3,450 values per formula candidate, almost all near-irrelevant.
- **Store fragmentation trees.** Rejected: only the two mass errors are needed from them.

## Consequences

- `dbflags` is not stored: the API does not return it, and the links name the databases.
- Spectral library matches, de novo structures and ZODIAC scores have no table or column, because the pipeline does not run those tools. Enabling one is a separate decision.
- Reading the ClassyFire classes is the slowest addition: about 24 s per 300 Features in a pilot.
- Existing databases are not migrated, since their SIRIUS projects were deleted. Every command refuses a database with the old layout, and it has to be regenerated, ground truth included. The calibration tables are exempt, since they hold only derived values: a database may lack them.
- The columns of the `annotate` and `export-scores` CSVs do not change.
