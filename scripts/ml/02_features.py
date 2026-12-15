"""Build four separable feature blocks from dataset_v1.parquet.

  A  parent (three-dimensional) properties     C  monolayer structure
  B  composition (Magpie statistics)           D  dimensional and interlayer quantities

No scaler, imputer or selector is fitted here; all of that belongs inside the cross-validation loop.

Outputs (under output/ml/): features/X_v1.parquet, features/block_map.json
"""
# -------------------- Setup
from common import (PROJ, STORE, ensure_tree, make_run_id, get_logger, save_config,
                       set_seeds, to_num, save_table)

import json, time
import numpy as np, pandas as pd

ensure_tree(); SEED = set_seeds(42)
RUN_ID = make_run_id('ml_02', SEED); log = get_logger(RUN_ID)

COMPUTE_COORDINATION = True   # set False to skip block D's coordination-change feature

ds = pd.read_parquet(PROJ / 'data/processed/dataset_v1.parquet')
d2raw = pd.read_pickle(PROJ / 'data/raw/dft_2d.pkl')
log.info('dataset_v1: %s rows, %s cols', *ds.shape)
log.info('primary set: %d', int(ds['is_primary'].sum()))

# index the raw 2D table by jid so structures can be looked up
d2raw = d2raw.set_index('jid', drop=False)
assert ds['jid_2d'].isin(d2raw.index).all(), 'a paired monolayer is missing from the raw dump'


# -------------------- Block A: parent properties
A_SRC = ['optb88vdw_bandgap_3d', 'formation_energy_peratom_3d', 'ehull_3d',
         'density_3d', 'spg_number_3d', 'nat_3d']
A = ds[A_SRC].apply(to_num)
A.columns = ['A_' + c.replace('_3d', '') for c in A.columns]
log.info('block A: %d features', A.shape[1])
print(A.describe().T[['count', 'mean', 'std']].round(3))


# -------------------- Block B: composition (Magpie)
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

ep = ElementProperty.from_preset('magpie')

comps, bad = [], []
for f in ds['formula_2d']:
    try:
        comps.append(Composition(str(f)))
    except Exception as e:
        comps.append(None); bad.append((f, str(e)))
log.info('composition parse failures: %d', len(bad))
if bad:
    log.warning('unparsed formulas: %s', bad[:10])

tmp = pd.DataFrame({'composition': comps})
B = ep.featurize_dataframe(tmp, 'composition', ignore_errors=True, pbar=False)
B = B.drop(columns=['composition'])
B.columns = ['B_' + str(c).replace(' ', '_') for c in B.columns]
B.index = ds.index
log.info('block B: %d features, %d rows with any NaN',
         B.shape[1], int(B.isna().any(axis=1).sum()))


# -------------------- Block C: monolayer structure
from jarvis.core.atoms import Atoms

rows = []
for jid in ds['jid_2d']:
    at = Atoms.from_dict(d2raw.at[jid, 'atoms'])
    L = np.asarray(at.lattice_mat, float)
    a, b = np.linalg.norm(L[0]), np.linalg.norm(L[1])
    area = float(np.linalg.norm(np.cross(L[0], L[1])))
    cosg = float(np.dot(L[0], L[1]) / (a * b))
    rows.append({'C_lat_a': a, 'C_lat_b': b, 'C_lat_ratio': b / a if a else np.nan,
                 'C_gamma_deg': np.degrees(np.arccos(np.clip(cosg, -1, 1))),
                 'C_area_inplane': area,
                 'C_areal_density': len(at.elements) / area if area else np.nan})

C = pd.DataFrame(rows, index=ds.index)
C['C_spg_number'] = to_num(ds['spg_number_2d']).values
C['C_nat'] = to_num(ds['nat_2d']).values
C['C_density'] = to_num(ds['density_2d']).values
C['C_layer_thickness'] = to_num(ds['layer_thickness_2d']).values
log.info('block C: %d features', C.shape[1])
print(C.describe().T[['count', 'mean', 'std', 'min', 'max']].round(3))


# -------------------- Block D: dimensional and interlayer
from pymatgen.core.periodic_table import Element

CN_SCALE, CN_RMAX = 1.20, 6.0
_radius_cache = {}

def _radius(sym):
    if sym not in _radius_cache:
        el = Element(sym)
        r = el.atomic_radius_calculated or el.atomic_radius or 1.5
        _radius_cache[sym] = float(r)
    return _radius_cache[sym]

def mean_cn(struct, scale=CN_SCALE, rmax=CN_RMAX):
    """Mean coordination number using a radius-scaled distance cutoff."""
    nbrs = struct.get_all_neighbors(rmax)
    cns = []
    for site, nl in zip(struct.sites, nbrs):
        ri = _radius(site.specie.symbol)
        cns.append(sum(1 for n in nl
                       if n.nn_distance <= scale * (ri + _radius(n.specie.symbol))))
    return float(np.mean(cns)) if cns else np.nan

# parent structures: fetch once, cache only what is needed
PARENT_ATOMS = PROJ / 'data/raw/parent_atoms.pkl'
needed = set(ds['jid_3d'])

if PARENT_ATOMS.exists():
    patoms = pd.read_pickle(PARENT_ATOMS)
    log.info('parent structures loaded from cache: %d', len(patoms))
else:
    from jarvis.db.figshare import data
    t0 = time.time()
    _full = pd.DataFrame(data('dft_3d', store_dir=STORE))
    patoms = (_full.loc[_full['jid'].isin(needed), ['jid', 'atoms']]
                   .drop_duplicates('jid').set_index('jid')['atoms'])
    patoms.to_pickle(PARENT_ATOMS)
    del _full
    log.info('parent structures downloaded and cached: %d in %.0f s', len(patoms), time.time()-t0)

missing_parents = needed - set(patoms.index)
log.info('parents without a cached structure: %d', len(missing_parents))

cn2, cn3, fails = [], [], 0
if COMPUTE_COORDINATION:
    t0 = time.time()
    for i, (jid2, jid3) in enumerate(zip(ds['jid_2d'], ds['jid_3d'])):
        try:
            s2 = Atoms.from_dict(d2raw.at[jid2, 'atoms']).pymatgen_converter()
            cn2.append(mean_cn(s2))
        except Exception:
            cn2.append(np.nan); fails += 1
        try:
            s3 = Atoms.from_dict(patoms.at[jid3]).pymatgen_converter()
            cn3.append(mean_cn(s3))
        except Exception:
            cn3.append(np.nan); fails += 1
        if (i + 1) % 100 == 0:
            log.info('  coordination %d/%d  (%.0f s elapsed)', i + 1, len(ds), time.time() - t0)
    log.info('coordination done in %.0f s, %d individual failures', time.time() - t0, fails)
else:
    cn2 = cn3 = [np.nan] * len(ds)
    log.warning('coordination computation SKIPPED by flag')

D = pd.DataFrame(index=ds.index)
D['D_exfoliation_energy'] = to_num(ds['exfoliation_energy_2d']).values
D['D_cell_height'] = to_num(ds['cell_height_2d']).values
D['D_layer_thickness'] = to_num(ds['layer_thickness_2d']).values
D['D_vacuum_fraction'] = 1 - D['D_layer_thickness'] / D['D_cell_height']
D['D_cn_monolayer'] = cn2
D['D_cn_parent'] = cn3
D['D_cn_change'] = D['D_cn_parent'] - D['D_cn_monolayer']

dim = pd.get_dummies(ds['dimensionality_3d'].astype(str), prefix='D_parentclass')
D = pd.concat([D, dim.astype(float)], axis=1)

log.info('block D: %d features', D.shape[1])
print(D[['D_exfoliation_energy','D_cell_height','D_layer_thickness','D_vacuum_fraction',
         'D_cn_monolayer','D_cn_parent','D_cn_change']].describe().T.round(3))
cn_missing = D['D_cn_change'].isna().mean()
log.info('coordination-change missing fraction: %.1f%%', 100 * cn_missing)
if cn_missing > 0.10:
    log.warning('coordination change missing for >10%% of rows')


# -------------------- Assemble, audit missingness, and save
X = pd.concat([A, B, C, D], axis=1)
X.insert(0, 'jid_2d', ds['jid_2d'].values)

assert X['jid_2d'].tolist() == ds['jid_2d'].tolist(), 'row order diverged from dataset_v1'
assert X.columns.is_unique, 'duplicate feature names'

block_map = {c: c.split('_')[0] for c in X.columns if c != 'jid_2d'}
counts = pd.Series(block_map).value_counts().sort_index()
log.info('feature counts by block: %s', counts.to_dict())

miss = (X.drop(columns='jid_2d').isna().mean() * 100).round(2)
by_block = miss.groupby(pd.Series(block_map)).agg(['mean', 'max']).round(2)
print('\nmissing %% by block:'); print(by_block)
worst = miss.sort_values(ascending=False).head(12)
print('\nworst columns:'); print(worst)

# on the primary set specifically
pri = X.loc[ds['is_primary'].values].drop(columns='jid_2d')
log.info('primary set: %d rows, %d features, %d columns entirely present',
         len(pri), pri.shape[1], int((pri.notna().all()).sum()))

X.to_parquet(PROJ / 'features/X_v1.parquet', index=False)
(PROJ / 'features/block_map.json').write_text(json.dumps(
    {'blocks': block_map,
     'counts': {k: int(v) for k, v in counts.items()},
     'cn_scale': CN_SCALE, 'cn_rmax': CN_RMAX,
     'coordination_computed': bool(COMPUTE_COORDINATION),
     'coordination_missing_frac': float(cn_missing),
     'dataset_version': 'v1', 'run_id': RUN_ID}, indent=2))
save_config(RUN_ID, {'n_features': int(X.shape[1] - 1), 'blocks': counts.to_dict(),
                     'cn_scale': CN_SCALE})
log.info('features written: %s  shape=%s', 'features/X_v1.parquet', X.shape)
