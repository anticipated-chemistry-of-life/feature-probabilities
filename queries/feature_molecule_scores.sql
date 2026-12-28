-- Every molecule assigned to every feature of the latest field SIRIUS run
-- of every mzML, per species and extract, with its log evidence ratio.
--
-- One row per annotation (feature-molecule pair). `inchikey_2d` is the
-- first-block (skeleton-level) InChIKey stored in `molecules`.
-- `log_evidence_ratio` comes from the most recently fitted calibration model;
-- it is NULL for an annotation that model never calibrated. Features without any assigned molecule produce no row.
-- Ground truth (MSnLib) runs have no extract and are excluded.
--
-- One SIRIUS run per mzML: only the most recent field run of each input
-- file checksum is exported (latest `created_at`, ties broken by highest
-- `run_id`). Older runs of the same file (any rerun: a new caching key or
-- `--force`; see README "SIRIUS run cache") give no rows, so one
-- acquisition is never counted twice.
--
-- Each row also names the SIRIUS run behind it, the conditions that run was
-- acquired under, and the Extract's Extraction method:
--   run_id             the SIRIUS run's id.
--   ionization_mode    the run's Ionization mode (`positive` / `negative`).
--   instrument_type    the run's Instrument type.
--   extraction_method  the `extraction_method` key of the Extract's extra
--                      metadata; free text, NULL when the key is missing.
--
-- Usage (against the configured database; swap in
-- db/smoke_test/database.duckdb for the smoke-test database):
--   duckdb -readonly -csv db/database.duckdb \
--     < queries/feature_molecule_scores.sql > feature_molecule_scores.csv

WITH latest_calibration_model AS (
    SELECT max(calibration_model_id) AS calibration_model_id
    FROM calibration_models
),
latest_field_runs AS (
    SELECT run_id, extract_id, ionization_mode, instrument_type
    FROM sirius_runs
    WHERE source_kind = 'field_mzml'
    QUALIFY row_number() OVER (
        PARTITION BY input_file_checksum
        ORDER BY created_at DESC, run_id DESC
    ) = 1
)
SELECT
    s.taxon_scientific_name AS species,
    e.extract_id,
    r.run_id,
    r.ionization_mode,
    r.instrument_type,
    e.extra_metadata ->> 'extraction_method' AS extraction_method,
    f.feature_id,
    m.inchikey AS inchikey_2d,
    cr.log_evidence_ratio
FROM species AS s
JOIN extracts AS e ON e.species_id = s.species_id
JOIN latest_field_runs AS r ON r.extract_id = e.extract_id
JOIN features AS f ON f.run_id = r.run_id
JOIN annotations AS a ON a.feature_id = f.feature_id
JOIN molecules AS m ON m.molecule_id = a.molecule_id
LEFT JOIN calibration_results AS cr
    ON cr.annotation_id = a.annotation_id
    AND cr.calibration_model_id = (
        SELECT calibration_model_id FROM latest_calibration_model
    )
ORDER BY species, e.extract_id, r.run_id, f.feature_id, a.rank;
