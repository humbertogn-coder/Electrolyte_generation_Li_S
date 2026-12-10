#!/bin/bash
# Status of the ORCA single points of a campaign on Grace and one small archive with the results.
#
#   bash scripts/grace/dft_collect.sh /scratch/user/$USER/SPV2-DEMO-FINAL
#
# The campaign folder holds one folder per continuum (dft, dft_gas, dft_dme, ...), each written
# by `dft_sp export` and run with workflows/slurm/orca_sp_array.sbatch. The script prints how many
# calculations of each folder are done and, only when all of them are, writes
# <campaign>/dft_results.tar.gz with orca.out, orca.status and run.inp of every calculation
# (no ORCA scratch files). FORCE=1 packs what is finished even if something is missing.
#
# On the laptop (repo root), one copy and one extraction bring everything back:
#   scp <netid>@grace.hprc.tamu.edu:/scratch/user/<netid>/SPV2-DEMO-FINAL/dft_results.tar.gz .
#   tar -xf dft_results.tar.gz -C data\campaigns\SPV2-DEMO-FINAL
set -euo pipefail
ROOT=${1:?campaign folder that holds dft*, e.g. /scratch/user/$USER/SPV2-DEMO-FINAL}
OUT=${2:-$ROOT/dft_results.tar.gz}
cd "$ROOT"
shopt -s nullglob
pending=0
found=0
for d in dft*/; do
    n=0; ok=0; failed=0; open=0
    for c in "$d"*/; do
        [ -f "${c}meta.json" ] || continue
        n=$((n + 1))
        if [ -f "${c}orca.out" ] && grep -q "ORCA TERMINATED NORMALLY" "${c}orca.out"; then
            ok=$((ok + 1))
        elif [ -f "${c}orca.status" ] && grep -q FAILED "${c}orca.status"; then
            failed=$((failed + 1)); echo "  FAILED       $c"
        elif [ -f "${c}orca.status" ]; then
            open=$((open + 1)); echo "  RUNNING (or interrupted) $c"
        else
            echo "  NOT STARTED  $c"
        fi
    done
    [ "$n" -gt 0 ] || continue
    found=1
    echo "${d%/}: $ok of $n done, $failed failed, $open running"
    [ "$ok" -eq "$n" ] || pending=1
done
[ "$found" -eq 1 ] || { echo "no dft* folders with calculations in $ROOT"; exit 2; }
if [ "$pending" -eq 1 ] && [ "${FORCE:-0}" != 1 ]; then
    echo "Not everything is done: nothing packed. Check 'squeue -u \$USER'; resubmitting the same sbatch"
    echo "command only redoes what is missing. FORCE=1 packs the finished ones anyway."
    exit 1
fi
find dft*/ -mindepth 2 -maxdepth 2 -type f \( -name orca.out -o -name orca.status -o -name run.inp \) -print0 \
    | tar --null -czf "$OUT" -T -
echo "packed $(tar -tzf "$OUT" | wc -l) files into $OUT ($(du -h "$OUT" | cut -f1))"
