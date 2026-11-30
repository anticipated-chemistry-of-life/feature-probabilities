# Adducts are a closed enum

The database stores adducts in three places: each structure candidate's adduct, each Feature's detected adducts, and each ground truth Feature's true adduct. SIRIUS and MSnLib spell the same adduct differently, sometimes by more than whitespace: MSnLib's `[M+FA]-` is SIRIUS's `[M + CH2O2 - H]-`, and `[M+NH4]+` is `[M + H3N + H]+`. All three use one DuckDB `ENUM` type, `adduct`, so "the rank-1 candidate's adduct is the true adduct" is an equality, not string matching. Each spelling maps to exactly one value when it is read. A value is labelled with MSnLib's name where MSnLib has one, otherwise with SIRIUS's spelling with spaces removed (`[2M+Cl]-`, `[M+?]+`).

The values are the config's detectable and fallback adducts, the MSnLib adducts the Ground truth set keeps, the unknown adducts `[M+?]+` and `[M+?]-`, and `[M+O+H]+`. SIRIUS assigned `[M+O+H]+` to structure candidates even though it is in neither config list, so the config does not bound what SIRIUS returns. MSnLib's `[M]+`, `[M-H2O]+` and `[M]-` are not values: their spectra are dropped before SIRIUS (ADR 0002). A spelling with no value fails the run and names the spelling.

## Considered Options

- **Free-text columns in each source's own spelling.** Rejected: comparing a true adduct with a SIRIUS adduct would need a translation at every query.
- **An enum with a catch-all `other`.** Rejected: an unforeseen adduct would be stored without saying which one it was.

## Consequences

- DuckDB has no `ALTER TYPE … ADD VALUE`. A new value means rewriting every column of that type, or regenerating the database.
- An unforeseen adduct from a new SIRIUS version, or from a new MSnLib revision, stops `generate-groundtruth` or `annotate` until a value is added.
