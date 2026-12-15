"""Build the paired monolayer-parent dataset from the frozen JARVIS-DFT tables.

Every paired monolayer is kept as a row with boolean flags (is_both_metal, is_layered_parent, is_primary,
is_exfoliable); selection happens downstream, and the manifest records the count at every stage. The script also
estimates the spread of the OptB88vdW gap among duplicate database entries, whose 95th percentile over groups with
differing settings is the screening criterion tau.

Outputs (under output/ml/): data/processed/dataset_v1.parquet and its manifest, results/table1_dimensionality.csv,
results/table2_p02_validation.csv (compounds of Choudhary and Tavazza), results/noise_floor.json
"""
# -------------------- Setup
from common import (PROJ, STORE, ensure_tree, make_run_id, get_logger, save_config,
                       set_seeds, to_num, sha256, save_table)

import json, re, warnings
from datetime import datetime
import numpy as np
import pandas as pd

ensure_tree()
SEED = set_seeds(42)
RUN_ID = make_run_id('ml_01', SEED)
log = get_logger(RUN_ID)

DATASET_VERSION = 'v1'
COUNTS = {}          # every filter step records its surviving row count here

def step(name, n, note=''):
    """Record and log a row count. Every exclusion goes through here."""
    COUNTS[name] = int(n)
    log.info('COUNT %-38s %6d  %s', name, n, note)

log.info('dataset version %s', DATASET_VERSION)


# -------------------- Load JARVIS-DFT and cache
from jarvis.db.figshare import data

RAW2 = PROJ / 'data/raw/dft_2d.pkl'
RAW3 = PROJ / 'data/raw/dft_3d_subset.parquet'

COLS_3D = ['jid', 'formula', 'reference', 'spg_number', 'dimensionality',
           'optb88vdw_bandgap', 'mbj_bandgap', 'formation_energy_peratom', 'ehull',
           'epsx', 'epsy', 'epsz', 'avg_elec_mass', 'avg_hole_mass',
           'density', 'nat', 'encut', 'kpoint_length_unit', 'optb88vdw_total_energy']

if RAW2.exists():
    d2 = pd.read_pickle(RAW2)
    log.info('dft_2d loaded from cache: %s', RAW2.name)
else:
    d2 = pd.DataFrame(data('dft_2d', store_dir=STORE))
    d2.to_pickle(RAW2)
    log.info('dft_2d downloaded and cached: %s', RAW2.name)

if RAW3.exists():
    d3 = pd.read_parquet(RAW3)
    log.info('dft_3d subset loaded from cache: %s', RAW3.name)
else:
    _d3full = pd.DataFrame(data('dft_3d', store_dir=STORE))
    missing = [c for c in COLS_3D if c not in _d3full.columns]
    if missing:
        log.warning('columns absent from dft_3d and skipped: %s', missing)
    d3 = _d3full[[c for c in COLS_3D if c in _d3full.columns]].copy()
    for col in d3.columns:
        if d3[col].dtype == object:
            d3[col] = d3[col].astype(str)
    d3.to_parquet(RAW3, index=False)
    del _d3full
    log.info('dft_3d downloaded, subset to %d columns, cached: %s', d3.shape[1], RAW3.name)

step('dft_2d_rows', len(d2))
step('dft_3d_rows', len(d3))
assert len(d2) > 1000 and len(d3) > 50000, 'unexpected table sizes'


# -------------------- Numeric coercion
NUMERIC_2D = ['optb88vdw_bandgap', 'mbj_bandgap', 'hse_gap', 'exfoliation_energy',
              'formation_energy_peratom', 'ehull', 'epsx', 'epsy', 'epsz',
              'avg_elec_mass', 'avg_hole_mass', 'n-Seebeck', 'p-Seebeck',
              'slme', 'spillage', 'density', 'nat', 'spg_number']
NUMERIC_3D = ['optb88vdw_bandgap', 'mbj_bandgap', 'formation_energy_peratom', 'ehull',
              'epsx', 'epsy', 'epsz', 'avg_elec_mass', 'avg_hole_mass',
              'density', 'nat', 'spg_number', 'encut', 'kpoint_length_unit',
              'optb88vdw_total_energy']

with warnings.catch_warnings():
    warnings.simplefilter('error', FutureWarning)   # fail loudly if a deprecated path is hit
    for col in NUMERIC_2D:
        if col in d2.columns:
            d2[col] = to_num(d2[col])
    for col in NUMERIC_3D:
        if col in d3.columns:
            d3[col] = to_num(d3[col])

log.info('numeric coercion complete, no FutureWarning raised')
print(d2[['optb88vdw_bandgap', 'exfoliation_energy', 'epsx']].notna().sum())


# -------------------- Parent assignment
SUFFIX = re.compile(r'-\d+L$')

d2['reference_str'] = d2['reference'].astype(str)
d2['parent_mp'] = d2['reference_str'].str.replace(SUFFIX, '', regex=True)

is_mp = d2['parent_mp'].str.match(r'^mp-\d+$')
step('2d_with_mp_style_parent', is_mp.sum(), f'{is_mp.mean():.1%} of {len(d2)}')

non_mp = d2.loc[~is_mp, 'reference_str']
log.info('non-mp reference examples: %s', non_mp.head(8).tolist())
log.info('non-mp reference prefixes: %s',
         non_mp.str.extract(r'^([A-Za-z]+)')[0].value_counts().head(8).to_dict())

d3['reference_str'] = d3['reference'].astype(str)
parents_needed = set(d2.loc[is_mp, 'parent_mp'])
d3_cand = d3[d3['reference_str'].isin(parents_needed)].copy()

step('3d_candidate_parent_rows', len(d3_cand),
     f"for {d3_cand['reference_str'].nunique()} distinct ids")


# -------------------- Ambiguous parents and the spread among duplicate entries
dup_ids = d3_cand['reference_str'][d3_cand['reference_str'].duplicated(keep=False)].unique()
step('ambiguous_parent_ids', len(dup_ids))

aff = d2['parent_mp'].isin(set(dup_ids)) & is_mp
step('monolayers_with_ambiguous_parent', aff.sum())

dups = d3_cand[d3_cand['reference_str'].isin(dup_ids)].copy()
grp = dups.groupby('reference_str')

spread = grp['optb88vdw_bandgap'].agg(lambda s: s.max() - s.min()).dropna()
step('ambiguous_ids_with_gap_spread', len(spread))

# --- are the duplicates independent calculations? ---
# Version-safe: no groupby.apply, so this works on any pandas 2.x.
SETTING_COLS = [c for c in ['encut', 'kpoint_length_unit', 'optb88vdw_total_energy']
                if c in dups.columns]
log.info('settings columns used to test independence: %s', SETTING_COLS)
_uniq = dups[['reference_str'] + SETTING_COLS].round(6).drop_duplicates()
settings_vary = _uniq.groupby('reference_str').size() > 1
n_indep = int(settings_vary.sum())
step('ambiguous_ids_with_differing_settings', n_indep,
     'these are independent calculations')

indep_spread = spread[spread.index.isin(settings_vary[settings_vary].index)]

def describe(s, label):
    if len(s) == 0:
        return {'label': label, 'n': 0, 'note': 'no groups of this kind'}
    return {'label': label, 'n': int(len(s)),
            'frac_exactly_zero': float((s == 0).mean()),
            'median': float(s.median()), 'p90': float(s.quantile(0.90)),
            'p95': float(s.quantile(0.95)), 'max': float(s.max())}

noise = {
    'description': ('Within-id spread of the OptB88vdW band gap across JARVIS-DFT entries sharing '
                    'one Materials Project identifier. Used as an empirical proxy for the '
                    'reproducibility of a JARVIS gap. It is a proxy, not a rigorous error bar: '
                    'duplicate entries may differ in convergence settings, and groups whose '
                    'settings are identical carry no information about reproducibility.'),
    'all_duplicate_groups': describe(spread, 'all duplicate groups'),
    'independent_setting_groups': describe(indep_spread, 'duplicates with differing settings'),
    'usable_as_noise_floor': bool(n_indep >= 20),
    'spread_values_all': [float(x) for x in spread.sort_values().tolist()],
    'run_id': RUN_ID,
}
(PROJ / 'results/noise_floor.json').write_text(json.dumps(noise, indent=2))

print(json.dumps({k: v for k, v in noise.items() if k != 'spread_values_all'}, indent=2))
if not noise['usable_as_noise_floor']:
    log.warning('percentile not estimable from duplicates: only %d groups have differing settings', n_indep)

# --- resolve the parent ---
BAD_SPREAD = 0.1
drop_ids = set(spread[spread > BAD_SPREAD].index)
step('ambiguous_ids_dropped_spread_gt_0p1', len(drop_ids),
     f'max spread {spread.max():.3f} eV' if len(spread) else '')
log.info('dropped ids: %s', sorted(drop_ids))

d3_res = (d3_cand[~d3_cand['reference_str'].isin(drop_ids)]
          .sort_values('ehull', na_position='last')
          .drop_duplicates('reference_str', keep='first')
          .copy())
step('resolved_parent_rows', len(d3_res), 'one row per mp id, lowest ehull kept')


# -------------------- Merge, residual, and the metal exclusion
KEEP_2D = ['jid', 'formula', 'spg_number', 'dimensionality', 'optb88vdw_bandgap', 'mbj_bandgap',
           'hse_gap', 'exfoliation_energy', 'formation_energy_peratom', 'ehull',
           'epsx', 'epsy', 'epsz', 'avg_elec_mass', 'avg_hole_mass',
           'n-Seebeck', 'p-Seebeck', 'slme', 'spillage', 'density', 'nat']
KEEP_3D = ['jid', 'formula', 'spg_number', 'dimensionality', 'optb88vdw_bandgap', 'mbj_bandgap',
           'formation_energy_peratom', 'ehull', 'epsx', 'epsy', 'epsz',
           'avg_elec_mass', 'avg_hole_mass', 'density', 'nat']

a = d2.loc[is_mp, ['parent_mp'] + [c for c in KEEP_2D if c in d2.columns]].copy()
a.columns = ['parent_mp'] + [f'{c}_2d' for c in a.columns[1:]]
a['_row2d'] = d2.loc[is_mp].index          # keeps the link back to the structures

b = d3_res[['reference_str'] + [c for c in KEEP_3D if c in d3_res.columns]].copy()
b.columns = ['parent_mp'] + [f'{c}_3d' for c in b.columns[1:]]

m = a.merge(b, on='parent_mp', how='inner')
step('paired_monolayers', len(m), f'{len(m)/len(d2):.1%} of all 2D entries')
assert m['jid_2d'].is_unique, 'a monolayer was duplicated by the merge'

m['delta_gap'] = m['optb88vdw_bandgap_2d'] - m['optb88vdw_bandgap_3d']

m['is_both_metal'] = (m['optb88vdw_bandgap_2d'] == 0) & (m['optb88vdw_bandgap_3d'] == 0)
step('both_metal_pairs', m['is_both_metal'].sum(), 'delta = 0 by construction')
step('non_metal_pairs', (~m['is_both_metal']).sum())


# -------------------- Table 1: inheritance by parent dimensionality
nm = m[~m['is_both_metal']]

t1 = (nm.groupby('dimensionality_3d')['delta_gap']
        .agg(n='size',
             frac_delta_positive=lambda s: float((s > 0).mean()),
             median_delta='median',
             sd_delta='std')
        .sort_values('n', ascending=False)
        .round(3)
        .reset_index()
        .rename(columns={'dimensionality_3d': 'parent_class'}))

save_table(t1, 'results/table1_dimensionality.csv')
log.info('Table 1 written')
print(t1)


# -------------------- Primary set, exfoliable subset, and the grouping key
m['is_layered_parent'] = m['dimensionality_3d'] == '2D-bulk'
m['is_primary'] = (~m['is_both_metal']) & m['is_layered_parent']
m['is_exfoliable'] = m['exfoliation_energy_2d'] < 200

step('primary_set', m['is_primary'].sum(), 'non-metal AND layered parent')
step('exfoliable_any_parent', (m['is_exfoliable'] & ~m['is_both_metal']).sum())

inter = m['is_primary'] & m['is_exfoliable']
step('primary_AND_exfoliable', inter.sum(), 'primary pairs below the exfoliation threshold')

d_pri = m.loc[m['is_primary'], 'delta_gap']
d_int = m.loc[inter, 'delta_gap']

KEY_VALUES = {
    'primary_frac_delta_positive': float((d_pri > 0).mean()),
    'primary_median_delta': float(d_pri.median()),
    'primary_sd_delta': float(d_pri.std()),
    'primary_n': int(m['is_primary'].sum()),
    'primary_exfoliable_frac_delta_positive': float((d_int > 0).mean()),   
    'primary_exfoliable_median_delta': float(d_int.median()),
    'primary_exfoliable_n': int(inter.sum()),
}
log.info('key values: %s', json.dumps(KEY_VALUES, indent=2))
print(json.dumps(KEY_VALUES, indent=2))
print('\nfraction with delta > 0 among primary and exfoliable pairs: '
      f"{KEY_VALUES['primary_exfoliable_frac_delta_positive']:.1%}")

# --- step 8: are parents shared? ---
per_parent = m.loc[m['is_primary'], 'parent_mp'].value_counts()
log.info('primary set: %d monolayers across %d distinct parents',
         m['is_primary'].sum(), per_parent.size)
print('\nmonolayers per parent:'); print(per_parent.value_counts().sort_index())

SHARED = bool((per_parent > 1).any())
if SHARED:
    print(f'\nPARENTS ARE SHARED: {int((per_parent > 1).sum())} parents carry more than one '
          f'monolayer (max {int(per_parent.max())}).')
    print('=> parent_mp is part of the group key of every split')
else:
    print('\nNo parent is shared.')
log.info('shared_parents=%s', SHARED)


# -------------------- Slab geometry
from jarvis.core.atoms import Atoms

def slab_geometry(atoms_dict):
    """Return (perpendicular cell height, layer thickness) in Angstrom."""
    at = Atoms.from_dict(atoms_dict)
    L = np.asarray(at.lattice_mat, dtype=float)
    n = np.cross(L[0], L[1])
    height = abs(float(np.dot(L[2], n))) / float(np.linalg.norm(n))
    fz = np.sort(np.asarray(at.frac_coords, dtype=float)[:, 2] % 1.0)
    if fz.size < 2:
        return height, 0.0
    gaps = np.diff(np.append(fz, fz[0] + 1.0))
    return height, float((1.0 - gaps.max()) * height)

geo, fails = [], 0
for idx in m['_row2d']:
    try:
        geo.append(slab_geometry(d2.at[idx, 'atoms']))
    except Exception as e:
        geo.append((np.nan, np.nan)); fails += 1
        log.warning('geometry failed for row %s: %s', idx, e)

m['cell_height_2d'] = [g[0] for g in geo]
m['layer_thickness_2d'] = [g[1] for g in geo]
step('geometry_failures', fails, 'left as NaN, not imputed')

log.info('cell height  : %s', m['cell_height_2d'].describe().round(2).to_dict())
log.info('layer thick. : %s', m['layer_thickness_2d'].describe().round(2).to_dict())
print('zero-thickness (single-atom) layers:', int((m['layer_thickness_2d'] == 0).sum()))
assert (m['cell_height_2d'].dropna() > 0).all(), 'negative or zero cell height survived'


# -------------------- Table 2: external validation against Choudhary and Tavazza
LITERATURE = ['AlHO2', 'Mg3(HO2)2', 'RbLiS', 'RbLiSe', 'Mg(HO)2', 'Mg2H2O3', 'Mg4H2O5',
       'SbSBr', 'KCN', 'KAgSe', 'Ni(HO)2', 'SrH2O3', 'SbSeI', 'SN',
       'MgH2O2', 'NiH2O2', 'Mg3H6O6']   # last three are JARVIS spellings of the hydroxides

hit = m[m['formula_2d'].isin(LITERATURE)]
t2 = (hit[['formula_2d', 'jid_2d', 'jid_3d', 'optb88vdw_bandgap_3d',
           'optb88vdw_bandgap_2d', 'delta_gap', 'dimensionality_3d']]
      .sort_values('delta_gap').round(3)
      .rename(columns={'formula_2d': 'formula', 'optb88vdw_bandgap_3d': 'gap_parent',
                       'optb88vdw_bandgap_2d': 'gap_monolayer',
                       'dimensionality_3d': 'parent_class'}))
save_table(t2, 'results/table2_p02_validation.csv')

found, neg = len(t2), int((t2['delta_gap'] < 0).sum())
step('p02_compounds_located', found)
step('p02_compounds_with_negative_delta', neg)
print(t2)

missing = sorted(set(LITERATURE) - set(t2['formula']))
print('not located in the paired set:', missing)
print(f'\n{neg} of {found} located literature compounds have delta < 0.')
if found:
    base = float((m.loc[m['is_primary'], 'delta_gap'] < 0).mean())
    log.info('base rate of negative delta in primary set: %.3f; '
             'probability of %d/%d by chance = %.3g', base, neg, found, base ** neg)
    print(f'Base rate of a negative residual in the primary set: {base:.1%}. '
          f'Probability of {neg}/{found} arising by chance: {base**neg:.3g}')


# -------------------- Freeze the dataset
import importlib.metadata as md_meta, platform

out = m.drop(columns=['_row2d']).copy()
out.insert(0, 'dataset_version', DATASET_VERSION)

OUT = PROJ / f'data/processed/dataset_{DATASET_VERSION}.parquet'
out.to_parquet(OUT, index=False)
digest = sha256(OUT)

PKGS = ['jarvis-tools', 'pymatgen', 'pandas', 'numpy', 'pyarrow', 'scikit-learn']
versions = {}
for p in PKGS:
    try:
        versions[p] = md_meta.version(p)
    except md_meta.PackageNotFoundError:
        versions[p] = 'NOT INSTALLED'

manifest = {
    'dataset_version': DATASET_VERSION,
    'run_id': RUN_ID,
    'created_at': datetime.now().isoformat(timespec='seconds'),
    'file': str(OUT.relative_to(PROJ)),
    'sha256': digest,
    'n_rows': int(len(out)),
    'n_cols': int(out.shape[1]),
    'counts': COUNTS,
    'confirm_values': KEY_VALUES,
    'shared_parents': SHARED,
    'ambiguous_parent_rule': f'drop ids with gap spread > {BAD_SPREAD} eV, else keep lowest ehull',
    'flags': ['is_both_metal', 'is_layered_parent', 'is_primary', 'is_exfoliable'],
    'dft_3d_cached_columns': COLS_3D,
    'python': platform.python_version(),
    'packages': versions,
    'seed': SEED,
}
(PROJ / f'data/processed/dataset_{DATASET_VERSION}_manifest.json').write_text(
    json.dumps(manifest, indent=2))
save_config(RUN_ID, manifest)

log.info('dataset frozen: %s  sha256=%s', OUT.name, digest[:16])
print(json.dumps({k: v for k, v in manifest.items()
                  if k not in ('dft_3d_cached_columns',)}, indent=2))
