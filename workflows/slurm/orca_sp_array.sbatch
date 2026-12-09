#!/bin/bash
# ORCA single points (wB97X-D3/def2-TZVPD, RIJCOSX; continuum chosen at export) on the xtb minima of the
# solvation clusters. One array task per folder written by `dft_sp export`.
#
# Steps (one folder per continuum: dft = ether, dft_gas, dft_dme; see `dft_sp export --continuum`):
#   1. laptop (Anaconda Prompt, repo root):
#        scripts\windows\dft_sp.bat export <run dirs> --out data\campaigns\<name>\dft_gas --continuum gas
#        scp -r data\campaigns\<name>\dft_gas <netid>@grace.hprc.tamu.edu:/scratch/user/<netid>/<name>/
#      (the folder /scratch/user/<netid>/<name> must exist on Grace before the copy)
#   2. Grace (repo root):
#        chmod -R u+w /scratch/user/$USER/<name>          # scp from Windows may copy it read-only
#        mkdir -p /scratch/user/$USER/logs                 # Slurm cannot start without it
#        N=$(ls -d /scratch/user/$USER/<name>/dft_gas/*/ | wc -l)
#        sbatch --array=0-$((N-1)) workflows/slurm/orca_sp_array.sbatch /scratch/user/$USER/<name>/dft_gas
#        bash scripts/grace/dft_collect.sh /scratch/user/$USER/<name>    # status; packs results when all are done
#   3. laptop: copy and extract the archive (commands printed in scripts/grace/dft_collect.sh), then
#        scripts\windows\dft_sp.bat compare data\campaigns\<name>\dft_gas data\campaigns\<name>\dft ...
#
# Each folder keeps input.inp, run.inp (input + %pal), orca.out, orca.status, meta.json and
# geometry.xyz; ORCA scratch files are deleted. A folder whose orca.out already ends normally
# is skipped, so resubmitting the same command only redoes the failed ones.
#
# Cost measured on Grace (8 MPI tasks, CPCM ether, 2026-11-24): 27 s (Li+) to 7.7 min
# (Li(DEE)2+, 45 atoms); 14 calculations for three molecules, about 40 min of wall time in total.
#
# ORCA parallelizes with MPI processes: --ntasks (not --cpus-per-task), full path, no mpirun.
#SBATCH --job-name=paces_orca_sp
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --output=/scratch/user/%u/logs/paces_orca_sp_%A_%a.out

# modules first: Lmod's shell functions are not safe under `set -u`
module purge
module load GCC/13.2.0 OpenMPI/4.1.8 ORCA/6.1.1-avx2
ORCA=$(which orca)

set -euo pipefail
INPUTS=${1:?folder written by dft_sp export}
NPROCS=${SLURM_NTASKS:-8}

mapfile -t DIRS < <(find "$INPUTS" -mindepth 1 -maxdepth 1 -type d | sort)
TASK=${SLURM_ARRAY_TASK_ID:-0}
[ "$TASK" -lt "${#DIRS[@]}" ] || { echo "task $TASK: only ${#DIRS[@]} folders"; exit 0; }
D=${DIRS[$TASK]}
cd "$D"
if [ -f orca.out ] && grep -q "ORCA TERMINATED NORMALLY" orca.out; then echo "$D: already done"; exit 0; fi
if [ ! -w . ]; then
    echo "$D is not writable. Run once on Grace:  chmod -R u+w $INPUTS   and resubmit."
    exit 1
fi
STATUS=orca.status
echo "started $(date) job ${SLURM_ARRAY_JOB_ID:-?}_${TASK} on $(hostname) nprocs=$NPROCS orca=$ORCA" > "$STATUS"
trap 'echo "FAILED (exit $?) $(date); see /scratch/user/$USER/logs/paces_orca_sp_${SLURM_ARRAY_JOB_ID:-?}_${TASK}.out" >> "$STATUS"' ERR

sed "1a %pal nprocs $NPROCS end" input.inp > run.inp
echo "$(date) $D: $ORCA run.inp with $NPROCS MPI processes"
"$ORCA" run.inp > orca.out 2>&1 || true
if ! grep -q "ORCA TERMINATED NORMALLY" orca.out; then
    echo "$D: ORCA did not terminate normally"; tail -30 orca.out
    echo "FAILED: ORCA did not terminate normally $(date)" >> "$STATUS"
    exit 1
fi
find . -maxdepth 1 -type f ! -name 'input.inp' ! -name 'run.inp' ! -name 'orca.out' ! -name 'orca.status' \
     ! -name 'meta.json' ! -name 'geometry.xyz' -delete
echo "done $(date) $(grep 'FINAL SINGLE POINT ENERGY' orca.out | tail -1)" >> "$STATUS"
echo "$(date) $D done: $(grep 'FINAL SINGLE POINT ENERGY' orca.out | tail -1)"
