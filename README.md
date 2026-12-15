# Dimensional band-gap reversals in JARVIS-DFT: spin-channel audit and independent recalculation

Data and code for the article

> J. M. Omar, *When is a monolayer band gap really smaller than its parent? A spin-channel audit and an independent
> recalculation of anomalous quantum confinement in JARVIS-DFT*.

Exfoliating a layered crystal usually widens the band gap. This repository audits the 33 monolayer-parent pairs, out of 353
screened pairs in JARVIS-DFT, whose stored residual Δ = E_g(2D) − E_g(3D) lies below −τ, with τ = 0.532 eV. Two tests are
applied: the spin channels of the archived calculations are compared, and both members of 28 pairs are recalculated with
Quantum ESPRESSO. Five candidates are struck by a structural check, 18 are not reproduced, six survive (all hydroxides), one
is undetermined and three cannot be tested.

## Contents

| Path | Content |
|---|---|
| `scripts/run.py` | runs the analysis steps 01 to 10 |
| `scripts/gapaudit/` | the analysis package, one module per step |
| `scripts/ml/` | dataset build, descriptors, models, conformal intervals and attribution (supplementary section S1) |
| `scripts/write_qe_inputs.py` | writes every `pw.x` input and verifies it against the hash stored with the job |
| `scripts/check.py` | verifies checksums and compares reruns with the archived files |
| `data/` | frozen inputs: JARVIS-DFT snapshot, C2DB matches, literature values, machine-learning archive ([details](data/README.md)) |
| `results/` | archived outputs of steps 01 to 04, 06, 08 and 10 |
| `qe_recalculations/` | Quantum ESPRESSO inputs, outputs, job records, pseudopotential checksums and result tables ([details](qe_recalculations/README.md)) |
| `tables/main/`, `tables/supplementary/` | Tables 1 to 5 and Tables S1 to S15 as CSV with full precision |
| `figures/main/`, `figures/supplementary/` | Figures 1 to 7 and Figures S1 to S5 as PDF and PNG |
| `SHA256SUMS` | SHA-256 of every file |

Band gaps and residuals are in eV, cutoffs in Ry for Quantum ESPRESSO and in eV for VASP.

## Software

Python 3.13 with the packages pinned in `requirements.txt`:

```bash
git clone https://github.com/johmar-22/jarvis2d-gap-reversal-audit.git
cd jarvis2d-gap-reversal-audit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The recalculation uses Quantum ESPRESSO 7.6 from conda-forge, which step 05 installs with micromamba.

## Data sources

* **JARVIS-DFT.** The tables `dft_2d` (1103 monolayers, figshare file 38521268) and `dft_3d` (93902 crystals, figshare file
  64391379) are read through `jarvis-tools` 2026.6.12 and cached in `.cache/`. The archived VASP calculations (`vasprun.xml` and
  input files) are downloaded from the links stored in those tables. The SHA-256 of every archive that was read is recorded in
  `results/03_channel_audit/archives.csv` and `results/04_cross_run/alt_runs.csv`.
* **C2DB.** Matched PBE gaps from the Computational 2D Materials Database (`data/c2db/`). The database itself is available from
  its maintainers (https://cmr.fysik.dtu.dk/c2db/c2db.html).
* **Literature.** Values of Choudhary and Tavazza, Phys. Rev. Mater. 5, 054602 (2021), and of three further articles
  (`data/literature/`), each with its source table and page.
* **Pseudopotentials.** pslibrary 1.0.0 projector augmented-wave sets, identified by their SHA-256 and downloaded from the
  Quantum ESPRESSO library when step 05 runs.

## Reproducing the results

All commands run from the repository root. Reruns write to `output/`; the archived files are not modified.

**Tables and figures** (a few minutes; about 60 MB of downloads):

```bash
python scripts/run.py tables      # steps 06, 07, 09: Tables 1-5, S1-S15, Figures 1-7, S1-S5
python scripts/check.py outputs   # compares output/ with tables/, figures/ and results/
```

**Audit from the archived calculations** (steps 01 to 04; about 4 GB of downloads, resumable):

```bash
python scripts/run.py audit
python scripts/run.py 08 10       # plane-wave cutoffs of the pairs; rank of the conformal quantile
python scripts/check.py outputs
```

**Machine-learning analysis** (scripts run in order; 04 and 06 take the longest):

```bash
for s in 01_build_dataset 02_features 03_splits_baselines 04_models_ablation \
         05_uncertainty 06_attribution_stability 07_anomalous_tail; do python scripts/ml/$s.py; done
python scripts/check.py outputs
```

With the pinned versions two of these files are reported as different, and neither changes a value quoted in the article: the rank
correlations between importance vectors in `attribution_stability_v1.csv` move by up to 0.017 for single pairs of runs, because
near-zero importances tie (the medians agree to 0.0002), and one family median in `coverage_by_family_v1.csv`, 0.7425 eV, was rounded
to 0.743 where a rerun gives 0.742. Other package versions can give further small differences.

**Quantum ESPRESSO recalculation** (about 93 h of `pw.x` wall time in total; every finished job is kept):

```bash
python scripts/write_qe_inputs.py # writes and verifies the 240 sets of inputs
python scripts/run.py 05          # reads the finished jobs in qe_recalculations/jobs/ and runs any that are missing
```

Every step prints one line per check (PASS, WARN or FAIL) and writes `run.log` and `provenance.json`, which list the inputs with
their SHA-256. FAIL marks a disagreement with the archived values. WARN marks a property of the data that limits a result and is expected
in steps 01 to 04, for example that τ is set by duplicate groups that are not all repeat calculations of one structure (Section 2.2
of the article). Steps 06 to 08 and 10 stop if an input differs from the archived file.

| Article item | Step | Archived file |
|---|---|---|
| Section 2.2, Tables S8 and S12 | 01, 02 | `results/01_screening_criterion/`, `results/02_structure_match/` |
| Table 2, Figures 4 and 5, Tables S9 to S11 | 03, 04 | `results/03_channel_audit/`, `results/04_cross_run/` |
| Table 3, Figure 6, Tables S13 to S15 | 05 | `qe_recalculations/results/` |
| Tables 1 to 5, Figures 1 to 7 | 06 | `tables/main/`, `figures/main/` |
| Section S1, Figures S1 to S5 | 07 | `figures/supplementary/` |
| Section 2.1, plane-wave cutoffs | 08 | `results/08_cutoff_check/` |
| Tables S1 to S15 | 09 | `tables/supplementary/` |
| Sections S1.1 and S1.3, conformal rank | 10 | `results/10_conformal_rank/` |

## Licence

Code: MIT (`LICENSE`). Data, tables and figures produced in this work: CC BY 4.0 (`LICENSE-DATA.md`). Third-party data keep the
terms of their providers, listed in the same file.

## Citation

Please cite the article and, for this repository, the metadata in `CITATION.cff`.
