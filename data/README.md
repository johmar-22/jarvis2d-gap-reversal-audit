# Input data

Identifiers: `jid` is a JARVIS-DFT identifier, `jid_2d` a monolayer and `jid_3d` its layered parent. Δ (`delta_gap`,
`delta_stored`) is the stored monolayer gap minus the stored parent gap, OptB88vdW, in eV.

| File | Content |
|---|---|
| `raw/dft_3d_subset.parquet` | scalar columns of `dft_3d` (figshare 64391379) used in this work, frozen |
| `processed/dataset_v1.parquet` | 995 monolayers paired with a parent, with the selection flags `is_both_metal`, `is_layered_parent`, `is_primary`, `is_exfoliable` |
| `processed/dataset_v1_manifest.json` | row count at every selection step and software versions |
| `processed/noise_floor.json` | gap spread among duplicate database entries; `independent_setting_groups.p95` is τ = 0.53175 eV |
| `processed/quality_flags_v1.csv` | data-quality screens of the 444 primary pairs; `is_clean` marks the 353 screened pairs |
| `processed/table1_dimensionality.csv` | residual statistics by parent structure |
| `candidates/candidates_stage1.csv` | the 33 candidates with their classification before the recalculation (`verdict_v4`), from the archive test, C2DB and the literature |
| `channel_audit/spin_channel_pairs.csv` | channel gaps of the 33 candidates and of 40 randomly drawn controls |
| `channel_audit/occupied_bands_moments.csv` | occupied bands per channel, moment and channel gaps of the 100 archives behind Table S10 |
| `channel_audit/split_threshold.csv` | audit counts against the split threshold |
| `c2db/c2db_match_353.csv` | the 353 screened pairs with their C2DB match, match tier and C2DB gaps |
| `literature/choudhary_tavazza_2021_tables_I_II.csv` | the 140 band gaps of Tables I and II of Phys. Rev. Mater. 5, 054602 (2021) |
| `literature/reference_values.csv` | band gaps from four articles, with source table, page and notes |
| `qe/functionals_60ry.csv` | four functionals for MgCl2, CdI2, AlClO and MgH2O2 at a single cutoff of 60 Ry |
| `cutoffs/run_settings_v1.csv`, `cutoffs/gap_provenance_audit_v1.csv` | settings and availability of the archived runs of the candidates |
| `ml/features/` | descriptor matrix (995 × 161) and the block of each descriptor |
| `ml/splits/` | group labels and folds of the 444 primary pairs |
| `ml/*.csv`, `ml/*.parquet` | archived outputs of `scripts/ml/`: predictions, intervals, scores, importances and SHAP values |

`ml/auc_bootstrap_v1.csv`, `ml/auc_relabelled_v1.csv`, `ml/improvement_over_parent_v1.csv` and `ml/open_numbers_v1.json` are summaries
that step 07 recomputes from the predictions and checks. `ml/block_ablation_table.csv` repeats the means and standard deviations of
`ml/ablation_v1.csv`.

Two label conventions recur in the archived files. `run_id` values that begin with `NB` identify the run of the script with the
same number in `scripts/ml/`. Columns that begin with `qe60_` hold the single-cutoff values of `qe/functionals_60ry.csv`.

`results/` holds the archived output of the step with the same number in `scripts/gapaudit/`; each module lists its files.
