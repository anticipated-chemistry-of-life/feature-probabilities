# Coding Standards

Judgement rules for review. Mechanical rules live in ruff (`pyproject.toml`) and run in CI (`.github/workflows/check.yml`).

## Docs stay in sync

A change that alters behaviour described in `GLOSSARY.md`, `README.md`, or an ADR's consequences updates that text in the same change. Glossary terms are used verbatim in code, tests and docs.

## Seam-only tests

Tests exercise external seams: public functions, CLI output, written artifacts and database rows. Each test asserts a behaviour a consumer would notice. Tests are seeded and isolated. Private helpers, internal arrays of fitted models, a constant's value, and source text stay untested.

## Clean renames

A renamed symbol, error or CLI message has every caller and test migrated in the same change, with no alias or re-export left behind.
