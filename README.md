# PACE-S

**P**ipeline for **A**ctive generation and s**C**reening of **E**lectrolytes for lithium-metal batteries with **S**ulfur chemistry (Li-S, with transfer to Li-SPAN).

Balbuena Group, Texas A&M University. Independent of the 3D kinetic Monte Carlo morphology model (`kmc3d`): PACE-S may depend on `kmc3d`; `kmc3d` never depends on PACE-S.

Positioning in one sentence: the map of known Li-S solvents exists; what is missing is the machine that proposes unknown ones and carries them all the way to morphology.

## What it does

```
M0  Seeds, design space and calibration data
M1  Fragment-based generator and mutations     -->  20k-60k SMILES
M2  Tier 0: filters + cheap descriptors        -->  ~3k survivors
M3  Surrogate models + qNEHVI acquisition      <--+
M4  Tier 1: MLIP-MD (main oracle)              ---+  active-learning loop
    Tier 2: DFT (finalists)
    Tier 3: AIMD (top 3, mechanism)
M5  SHAP + parameter export                    -->  3D kMC morphology model
```

## Layout

```
contracts/          frozen JSON schemas (week 0) and examples
src/pace_s/
  generate/         seeds, mutation operators, hard and synthesizability filters
  descriptors/      tier 0: xtb, CREST, morfeus, RDKit
  oracles/          cosmors (COSMO-RS solubility, ORCA + openCOSMO-RS), tier 1 MLIP-MD, tier 2 DFT, tier 3 AIMD
  surrogate/        surrogate models with uncertainty
  acquire/          qNEHVI (BoTorch), loop management
  analysis/         SHAP, Pareto, figures
  export/           own format + kmc3d adapter
workflows/
  slurm/            job-array (CPU) and GPU templates for Grace
  configs/          one YAML per campaign; Li-S vs Li-SPAN weights live here
data/
  manifests/        per-campaign indices and checksums (NO trajectories)
  reference/        Joule 2021 Table 1, Sci. Rep. 2023 list, reference molecules
third_party/        vendored openCOSMO-RS conformer pipeline (LGPL-3.0, see its NOTICE.md)
tests/
notebooks/
```

## Installation

```bash
conda env create -f environment.yml          # laptop: generation, surrogates, AL, tests
conda activate pace-s
pip install -e .
pytest
```

To run tier 0 on a laptop (small tests) add xtb to the main environment; it does have a Windows build:

```bash
conda install -c conda-forge xtb
python -m pace_s.descriptors.run_tier0 --config workflows/configs/campaign_LiS.yaml \
    --smiles COCCOC C1COCO1 --workdir data/campaigns/test/tier0 --out data/campaigns/test/tier0_test.csv
```

The full tier-0 campaign runs as a SLURM job array on Grace and is merged back into the candidate table afterwards:

```bash
python -m pace_s.generate.run --config workflows/configs/campaign_LiS.yaml --out data/campaigns/AL-01/candidates_stage1.csv
sbatch --array=0-1199%200 workflows/slurm/tier0_xtb_array.sbatch data/campaigns/AL-01/candidates_stage1.csv
python -m pace_s.descriptors.merge_tier0 --candidates data/campaigns/AL-01/candidates_stage1.csv \
    --blocks data/campaigns/AL-01/tier0 --out data/campaigns/AL-01/candidates_tier0.csv
# candidates_tier0.missing.csv lists what still needs tier 0; feed it back to the job array
```

On Grace (HPRC), xtb is a module and Python comes as a venv rather than conda:

```bash
module load GCC/13.2.0 Python/3.11.5 xtb/6.7.1 FlexiBLAS/3.3.1
python -m venv /scratch/user/$USER/pace_env && source /scratch/user/$USER/pace_env/bin/activate
pip install -r requirements-grace.txt && pip install -e .
sbatch workflows/slurm/tier0_xtb_serial.sbatch data/campaigns/AL-01/candidates_stage1.csv   # or the job array
```

Three environments, because not everything has a Windows build or resolves together:

| File | Where | Purpose |
|---|---|---|
| `environment.yml` | laptop and Grace | generation, filters, surrogates, AL, analysis, tests |
| `environment-tier0.yml` | Grace (Linux) | xtb, CREST, morfeus: tier-0 descriptors |
| `environment-mlip.yml` | Grace (GPU) | MACE / fairchem (UMA), LAMMPS with plugin: tier 1 and the H2 benchmark |

On Grace, LAMMPS with the MACE or DeePMD plugin is compiled separately; ask for the route the group already solved before compiling from scratch.

### COSMO-RS solubility oracle (ORCA 6.1 + openCOSMO-RS)

The H3 gate showed that no tier-0 descriptor ranks the measured Li2S8 solubility. `pace_s.oracles.cosmors` reproduces the COSMO-RS route of *Sci. Rep.* 2023 with open software, to build the group's own calibration set:

```
python -m pace_s.oracles.cosmors prepare --set gate --out data/campaigns/cosmors/gate     # 21 molecules
sbatch workflows/slurm/cosmors_orca_serial.sbatch data/campaigns/cosmors/gate/structures.inp   # Grace
python -m pace_s.oracles.cosmors evaluate --root data/campaigns/cosmors/gate/runs \
    --structures data/campaigns/cosmors/gate/structures.csv --out data/campaigns/cosmors/gate/gate_h3_cosmors.csv
```

`--set known` adds the seeds and the Sci. Rep. 2023 solvents (81 molecules). The Grace venv needs `pip install plotly "opencosmorspy @ git+https://github.com/TUHH-TVT/openCOSMO-RS_py"` and `module load ORCA/6.1.1-avx2`.

## PACE-S 2.0 (in progress, branch `feature/solvation-al-v2`)

Li-SPAN becomes the primary system of a new campaign (`SPV2-01`). A Tier 0.5 of
explicit solvation clusters ([Li(S)]+, [Li(S)2]+, [Li(FSI)], [Li(FSI)(S)] and
coordination-saturated variants) provides a quantum-chemical label, the
ligand-exchange energy [Li(S)n]+ + FSI- -> [Li(FSI)(S)(n-1)] + S, for surrogate
models and an active-learning loop benchmarked against random and diversity
selection. Decisions and physical rules: `docs/adr/0001-solvation-al-v2.md`.

Implemented so far: `pace_s.solvation.species` (species, charges, multiplicity,
stoichiometry, donor atoms, cluster protocols), `pace_s.solvation.reactions`
(balanced reactions, reaction energies that refuse missing or mixed-level
terms), `pace_s.provenance` (stable input hashes), and the versioned contracts
`cluster_record`, `calculation_record`, `selection_record` (v1 contracts are
unchanged and pinned by hash in the tests); `cluster_builder`, `ensemble`,
`runner` and the first demonstration:

```
python -m pace_s.solvation.run_exchange --solvents DME DEE TTE --poses 6 --threads 4 --out data/campaigns/SPV2-DEMO
```

On Windows (Anaconda Prompt): `scripts\windows\run_exchange_demo.bat`. Outputs:
`reactions.csv` (exchange and binding energies with QC flags and a sampling
drift), `convergence.csv`, `poses.csv`, `clusters.jsonl`, `calculations.jsonl`,
`run.json`.

Sampling convergence (ADR D7): merge runs from several machines or seeds, and
send the clusters that did not converge to CREST on Grace:

```
python -m pace_s.solvation.merge_runs RUN_A RUN_B --out MERGED --crest-export MERGED/crest_inputs
sbatch --array=0-<N-1> workflows/slurm/crest_clusters.sbatch MERGED/crest_inputs     # Grace
python -m pace_s.solvation.crest_import MERGED/crest_inputs --out CREST_RUN
python -m pace_s.solvation.merge_runs RUN_A RUN_B CREST_RUN --out MERGED2
```

DFT check of the same minima (ADR D9): `python -m pace_s.solvation.dft_sp export
RUN_A RUN_B CREST_RUN --out MERGED2/dft`, then `workflows/slurm/orca_sp_array.sbatch`
on Grace and `python -m pace_s.solvation.dft_sp import MERGED2/dft`.
The same geometries at other continua (ADR D10): `dft_sp export ... --continuum gas`
(or `dme`, `eps=E,n=N`) into its own folder, then `dft_sp compare DFT_GAS DFT_ETHER DFT_DME`.
`scripts/grace/dft_collect.sh` shows the status on Grace and packs the results.

## Working rules

1. **Versioned manifests.** One CSV per campaign in `data/manifests/` with id, SMILES, config hash, Grace path and checksum. Git keeps the index, Grace keeps the bytes.
2. **`campaign_id` on every output.** Without it, three loop iterations are unreconstructible.
3. **Provenance on every number.** Tier and level of theory, always. No tier-0 value goes into the paper.
4. **Tests from the first commit.** Valid SMILES, JSON that validates against its schema, reference molecules with expected tier-0 values.
5. **Limitations written inside the code.** Nernst-Einstein overestimates conductivity; MLIPs are not reactive; PBE-D3 overestimates decomposition rates by up to nine orders of magnitude (reduction potentials are computed with a hybrid functional).

## Frozen contracts

- `contracts/kmc_interface.schema.json`: what PACE-S hands to the 3D kMC. The three `kinetics` fields are the kMC's mandatory input.
- `contracts/candidate_table.schema.json`: one row of the master candidate table.

Changing a contract requires bumping `schema_version` and updating the adapter `src/pace_s/export/kmc3d_adapter.py`, which is pinned to a specific `kmc3d` version.

## Switching systems

Li-S and Li-SPAN share the code. They differ in `workflows/configs/campaign_LiS.yaml` and `campaign_LiSPAN.yaml`: objective weights (O2, polysulfide solubility, dominates in Li-S; O3, reductive passivation, dominates in Li-SPAN).

## Related documents

Proposal v2 (`propuesta_pipeline_electrolitos_LiS.md`) and literature review v2 (`revision_literatura_generacion_electrolitos.md`), in the project's parent folder.

## License

To be decided before the repository goes public.
