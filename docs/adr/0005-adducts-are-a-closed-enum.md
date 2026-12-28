# Adducts are a closed enum

The database stores adducts in three places: each Formula candidate's adduct, each Feature's detected adducts, and each ground truth Feature's true adduct. SIRIUS and MSnLib spell the same adduct differently, sometimes by more than whitespace: MSnLib's `[M+FA]-` is SIRIUS's `[M + CH2O2 - H]-`, and `[M+NH4]+` is `[M + H3N + H]+`. All three use one DuckDB `ENUM` type, `adduct`, so "the rank-1 candidate's adduct is the true adduct" is an equality, not string matching. Each spelling maps to exactly one value when it is read. A value is labelled with MSnLib's name where MSnLib has one, otherwise with SIRIUS's spelling with spaces removed (`[2M+Cl]-`, `[M+?]+`).

The values are the config's detectable and fallback adducts, the MSnLib adducts the Ground truth set keeps, the unknown adducts `[M+?]+` and `[M+?]-`, `[M+O+H]+` and `[2M-H]-`. SIRIUS assigned `[M+O+H]+` to structure candidates, and detected `[2M - H]-` on real negative-mode data, even though neither is in either config list, so the config does not bound what SIRIUS returns. MSnLib's `[M]+`, `[M-H2O]+` and `[M]-` are not values: their spectra are dropped before SIRIUS (ADR 0002). A spelling with no value fails the run and names the spelling.

## Considered Options

- **Free-text columns in each source's own spelling.** Rejected: comparing a true adduct with a SIRIUS adduct would need a translation at every query.
- **An enum with a catch-all `other`.** Rejected: an unforeseen adduct would be stored without saying which one it was.

## Consequences

- DuckDB has no `ALTER TYPE … ADD VALUE`, and it refuses to change a column of a table that other tables' foreign keys reference. So when `generate-groundtruth`, `fit-calibration` or `annotate` opens an existing database whose `adduct` type holds a strict subset of the current values, it rebuilds the tables that hold adducts, and the tables referencing them, under the widened type. The rows are parked as text, the tables and the type are re-created from the schema, and the rows go back in, all in one transaction. Every stored value is kept and the type keeps the name `adduct`. A new value needs neither a regenerated database nor a SIRIUS rerun. A database that already holds exactly the current values is left alone.
- A database whose `adduct` type holds a value the code doesn't know was written by newer code. It is refused, naming the value, before any SIRIUS call, and the CLIs report it as an error. `evaluate-calibration` opens the database read-only and neither widens nor refuses it.
- An unforeseen adduct from a new SIRIUS version, or from a new MSnLib revision, stops `generate-groundtruth` or `annotate` until a value is added. Reopening a database after that widens it.
