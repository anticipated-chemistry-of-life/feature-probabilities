#!/bin/bash
#SBATCH --job-name=annotate_dbgi
#SBATCH --partition=pibu_el8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=28-00:00:00         # 28 days
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=marco.visani@unifr.ch

set -euo pipefail

uv run annotate --mzml-dir mzml/ --metadata-csv mzml/dbgi_massive_metadata_20260806.tsv ;
