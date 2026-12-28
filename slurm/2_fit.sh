#!/bin/bash
#SBATCH --job-name=fit_msnlib
#SBATCH --partition=pibu_el8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=2-00:00:00          # 2 days
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=marco.visani@unifr.ch

set -euo pipefail

uv run generate-groundtruth ;
uv run fit-calibration ;
uv run evaluate-calibration --plot logit_vs_lr.svg ;
