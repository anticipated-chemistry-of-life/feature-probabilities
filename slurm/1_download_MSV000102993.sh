#!/bin/bash
#SBATCH --job-name=download_MSV000102993
#SBATCH --partition=pibu_el8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4          # matches --parallel=4 (transfer is I/O-bound)
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00          # 2 days; --continue lets you resubmit if it times out
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=marco.visani@unifr.ch

set -euo pipefail

echo "Job ${SLURM_JOB_ID} started on $(hostname) at $(date)"
echo "Working directory: $(pwd)"

mkdir -p ./mzml
which lftp

lftp -c "
set ftp:ssl-allow-anonymous true
set ftp:ssl-force true
set ftp:ssl-protect-data true
set ssl:verify-certificate yes
open ftp://massive-ftp.ucsd.edu
mirror --parallel=4 --continue --verbose /v14/MSV000102993/peak/peak ./mzml
"

lftp -c "
set ftp:ssl-allow-anonymous true
set ftp:ssl-force true
set ftp:ssl-protect-data true
set ssl:verify-certificate yes
open ftp://massive-ftp.ucsd.edu
mirror --parallel=4 --continue --verbose /v14/MSV000102993/metadata/metadata ./mzml
"

echo "Download finished at $(date)"
echo "Files: $(find ./mzml -type f | wc -l)   Size: $(du -sh ./mzml | cut -f1)"
