# Quantum ESPRESSO recalculation

Both members of 28 pairs, recalculated with Quantum ESPRESSO 7.6 on the structures of JARVIS-DFT: the 25 non-magnetic candidates
retained by the structural audit and three negative controls (CdCl2, AgI, SnS). The records cover 240 jobs: 214 band gaps, 24 spin
tests and 2 spin-orbit calculations.

| Path | Content |
|---|---|
| `inputs/<job>/` | `scf.in`, `nscf.in` and, where the nscf was repeated with more bands, `nscf_more_bands.in` |
| `inputs/inputs.csv` | stored and recomputed hash of every job |
| `jobs/<job>.json` | record of the job: settings, hash, total energy, band edges, gap, outcome of every attempt |
| `jobs/<job>/*.out.gz` | `pw.x` outputs of every attempt |
| `profiles/<job>.csv` | planar averages of the band-edge densities and of the electrostatic potential |
| `pseudopotentials/SHA256.json` | name, source and SHA-256 of the pslibrary 1.0.0 files |
| `pseudopotentials/pseudopotentials.csv` | the file used for each element, with valence, type and functional |
| `results/qe_jobs.csv` | all job records in one table |
| `results/qe_pairs.csv` | residual, uncertainty and class of the 28 pairs |
| `results/qe_cutoff_test.csv` | cutoff ladders |
| `results/qe_vacuum_test.csv`, `results/qe_vacuum_test_top_cutoff.csv` | vacuum tests at 60 Ry and at the highest cutoff |
| `results/qe_functionals_ladder.csv` | four functionals on converged ladders (Table 3) |
| `results/qe_spin.csv`, `results/qe_soc.csv` | spin and spin-orbit tests (Table S15) |
| `results/qe_monolayer_edges.csv` | band-edge character and electron affinity of the monolayers |

Job names read `<jid>_<2d or 3d>_<functional>[_ecut<Ry>][_vac<Å added>]`, with `opt` for optB88-vdW; without a suffix the cutoff
is 60 Ry.

## Workflow

1. Single-point scf with the functional set by `input_dft`, charge-density cutoff eight times the wavefunction cutoff, and a
   Γ-centred mesh of ⌈30 Å/|a|⌉ points along each periodic vector, rounded up to a multiple of six in a hexagonal plane and to an
   even number otherwise.
2. nscf on the same mesh with at least eight empty bands; band edges are read from the XML file of `pw.x`. An nscf that leaves
   eigenvalues unconverged is repeated with more bands.
3. Cutoff ladder of 60, 80, 100, 120, 150 and 180 Ry. A monolayer ladder is converged when three successive gaps agree within
   0.05 eV and a parent ladder when two do. The range of those values is the uncertainty u of the ladder.
4. For pairs below −τ, the vacuum is enlarged by 10 Å at the highest cutoff.
5. A pair is *not reproduced* when its residual lies above −τ by more than max(U, 0.05 eV), *survives* when it lies below −τ by
   more than that margin, and is *undetermined* otherwise. U is the sum of u over the monolayer, parent and vacuum ladders.

The three-cutoff rule of step 3 replaced a two-cutoff rule after the first ladders had shown that the hydroxide monolayer gaps do
not converge monotonically. It is therefore a change made after seeing data, as stated in Section 2.4 of the article.

## Notes on the files

* **Inputs.** The inputs are written by `scripts/write_qe_inputs.py` from the JARVIS structures and the job records. Each record
  stores the hash of the scf input, job settings, pseudopotential checksums and code version at run time; the recomputed hash
  equals the stored one for all 240 jobs. `outdir` and `pseudo_dir` are not part of the hash and are set to `./tmp` and
  `./pseudo`. For 85 repeats with more bands the record does not name the diagonaliser, and the input carries that of the first
  nscf (`more_bands_diagonaliser` in `inputs.csv`).
* **Runs without symmetry.** In seven jobs `pw.x` stopped in a symmetry routine, because the cell is hexagonal only to about
  1e-6. They were repeated with `nosym = .true.`; the hash refers to the first input, and the files in `inputs/` carry the keyword
  (`nosym_rerun` in `inputs.csv`).
* **One scf did not converge.** The PBE run of the AlHO2 monolayer with a total moment of 2 μB (`JVASP-14432_2d_pbe_spin_m2`)
  failed with three mixing settings; its three inputs are given. No band gap depends on it.
* **Scope.** All gaps are Kohn-Sham gaps without Hubbard or quasiparticle corrections, and without spin-orbit coupling except for
  the two tests of PbI2 and CdI2.

## Running it again

`python scripts/run.py 05` installs Quantum ESPRESSO, downloads and verifies the pseudopotentials, reads every finished job whose hash
matches, and computes what is missing. Environment variables: `QE_PREFIX` (installation folder), `QE_SCRATCH` (work folder) and
`QE_MAX_HOURS` (time budget of one run, default 22).
