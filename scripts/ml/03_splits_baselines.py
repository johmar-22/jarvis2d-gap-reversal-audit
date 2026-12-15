"""Group labels, frozen folds and the three baselines.

Groups follow the chemical family (or the crystal system) and never split monolayers that share a parent.
Baselines: (a) residual zero, (b) linear rescaling of the parent gap, (c) gradient boosting without parent properties.

Outputs (under output/ml/): splits/folds_v1.csv, splits/group_labels_v1.csv, results/baselines_v1.csv,
results/random_vs_blocked_v1.csv
"""
# -------------------- Setup
from common import (PROJ, ensure_tree, make_run_id, get_logger, save_config,
                       set_seeds, to_num, save_table)

import json
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, RepeatedKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ensure_tree(); SEED = set_seeds(42)
RUN_ID = make_run_id('ml_03', SEED); log = get_logger(RUN_ID)

ds = pd.read_parquet(PROJ / 'data/processed/dataset_v1.parquet')
X  = pd.read_parquet(PROJ / 'features/X_v1.parquet')
blocks = json.loads((PROJ / 'features/block_map.json').read_text())['blocks']
assert (X['jid_2d'].values == ds['jid_2d'].values).all(), 'feature/dataset row order mismatch'

P = ds['is_primary'].values
dsp = ds[P].reset_index(drop=True)
Xp  = X[P].reset_index(drop=True)
log.info('primary set: %d rows', len(dsp))

y      = to_num(dsp['delta_gap']).values
g_par  = to_num(dsp['optb88vdw_bandgap_3d']).values
y_mono = to_num(dsp['optb88vdw_bandgap_2d']).values
assert np.isfinite(y).all() and np.isfinite(g_par).all()


# -------------------- 0b. Missing values in the primary set
miss = Xp.drop(columns='jid_2d').isna().mean().sort_values(ascending=False)
print('columns with any missing value in the primary set:')
print((miss[miss > 0] * 100).round(2).to_string())
log.info('primary-set missingness: %s', (miss[miss > 0] * 100).round(2).to_dict())

FLAGGED = ['C_density']   # defined per cell volume, so it depends on the vacuum width
log.info('features that depend on the vacuum width: %s', FLAGGED)


# -------------------- Chemical family labels
from pymatgen.core import Composition, Element

ANION_SETS = [('oxide', ['O']), ('halide', ['F', 'Cl', 'Br', 'I']),
              ('chalcogenide', ['S', 'Se', 'Te']), ('nitride', ['N']),
              ('pnictide', ['P', 'As', 'Sb', 'Bi'])]

def anion_class(formula):
    try:
        syms = {e.symbol for e in Composition(str(formula)).elements}
    except Exception:
        return 'unparsed'
    if 'O' in syms and 'H' in syms:
        return 'hydroxide'
    for name, els in ANION_SETS:
        if syms & set(els):
            return name
    return 'other'

def has_tm(formula):
    try:
        return any(Element(e.symbol).is_transition_metal
                   for e in Composition(str(formula)).elements)
    except Exception:
        return False

dsp['anion_class'] = [anion_class(f) for f in dsp['formula_2d']]
dsp['has_tm'] = [has_tm(f) for f in dsp['formula_2d']]
dsp['chem_family'] = dsp['anion_class'] + np.where(dsp['has_tm'], '_TM', '_noTM')

print(dsp['anion_class'].value_counts()); print()
print(dsp['chem_family'].value_counts())
log.info('chemical families: %d distinct', dsp['chem_family'].nunique())


# -------------------- Structural group labels (crystal system from space group)
def crystal_system(spg):
    if not np.isfinite(spg):
        return 'unknown'
    s = int(spg)
    for hi, name in [(2, 'triclinic'), (15, 'monoclinic'), (74, 'orthorhombic'),
                     (142, 'tetragonal'), (167, 'trigonal'), (194, 'hexagonal'), (230, 'cubic')]:
        if s <= hi:
            return name
    return 'unknown'

dsp['crystal_system'] = [crystal_system(s) for s in to_num(dsp['spg_number_2d'])]
print(dsp['crystal_system'].value_counts())
log.info('crystal systems: %d distinct', dsp['crystal_system'].nunique())


# -------------------- Union-find: make every grouping respect shared parents
class UF:
    def __init__(self, n):
        self.p = list(range(n))
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra

def grouped_labels(base_labels, parents):
    """Coarsest grouping respecting base_labels that never splits a shared parent."""
    n = len(base_labels)
    uf = UF(n)
    for key in (base_labels, parents):
        first = {}
        for i, k in enumerate(key):
            if k in first:
                uf.union(first[k], i)
            else:
                first[k] = i
    roots = [uf.find(i) for i in range(n)]
    remap = {r: f'G{j:03d}' for j, r in enumerate(sorted(set(roots)))}
    return np.array([remap[r] for r in roots])

parents = dsp['parent_mp'].values
dsp['group_chem']   = grouped_labels(dsp['chem_family'].values, parents)
dsp['group_struct'] = grouped_labels(dsp['crystal_system'].values, parents)

for name in ['group_chem', 'group_struct']:
    sizes = dsp[name].value_counts()
    log.info('%s: %d groups, sizes min=%d median=%d max=%d',
             name, sizes.size, sizes.min(), int(sizes.median()), sizes.max())
    print(f'{name}: {sizes.size} groups; largest ->', sizes.head(8).to_dict())

for name in ['group_chem', 'group_struct']:
    per_parent = dsp.groupby('parent_mp')[name].nunique()
    assert (per_parent == 1).all(), f'{name} splits a shared parent'
log.info('sibling-integrity check passed for both group keys')


# -------------------- Freeze the folds
folds = pd.DataFrame({'jid_2d': dsp['jid_2d'].values,
                      'chem_family': dsp['chem_family'].values,
                      'crystal_system': dsp['crystal_system'].values,
                      'parent_mp': parents,
                      'group_chem': dsp['group_chem'].values,
                      'group_struct': dsp['group_struct'].values})
n = len(dsp)

rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
for r in range(5):
    folds[f'random_r{r}'] = -1
for k, (_, te) in enumerate(rkf.split(np.arange(n))):
    folds.loc[te, f'random_r{k // 5}'] = k % 5

for col, gcol in [('grouped_chem', 'group_chem'), ('grouped_struct', 'group_struct')]:
    folds[col] = -1
    gkf = GroupKFold(n_splits=5)
    for k, (_, te) in enumerate(gkf.split(np.arange(n), groups=dsp[gcol].values)):
        folds.loc[te, col] = k

LOGO = {'logo_hydroxide': (dsp['anion_class'] == 'hydroxide').values,
        'logo_sb_halchal': (dsp['formula_2d'].astype(str).str.contains('Sb') &
                            dsp['anion_class'].isin(['halide', 'chalcogenide'])).values}
for name, mask in LOGO.items():
    folds[name] = mask.astype(int)
    log.info('%s: %d held out', name, int(mask.sum()))
    if mask.sum() < 10:
        log.warning('%s holds out only %d materials - illustrative, not a metric',
                    name, int(mask.sum()))

assert (folds[['random_r0', 'grouped_chem', 'grouped_struct']] >= 0).all().all()
save_table(folds, 'splits/folds_v1.csv')
save_table(dsp[['jid_2d', 'anion_class', 'has_tm', 'chem_family', 'crystal_system',
                'group_chem', 'group_struct', 'parent_mp']], 'splits/group_labels_v1.csv')

print('\nfold sizes grouped_chem  :', folds['grouped_chem'].value_counts().sort_index().to_dict())
print('fold sizes grouped_struct:', folds['grouped_struct'].value_counts().sort_index().to_dict())
log.info('folds frozen to splits/folds_v1.csv')


# -------------------- Baselines
BCD = [col for col in X.columns if col != 'jid_2d' and blocks.get(col) in ('B', 'C', 'D')]
log.info('no-parent feature count (B+C+D): %d', len(BCD))

def metrics(t, p):
    return {'MAE': float(mean_absolute_error(t, p)),
            'RMSE': float(np.sqrt(mean_squared_error(t, p))),
            'R2': float(r2_score(t, p))}

def no_parent_pipe():
    # No imputer. HistGradientBoostingRegressor handles NaN natively by learning a
    # default split direction, which is the correct treatment for
    # D_exfoliation_energy: its 28% missingness is informative (JARVIS simply did
    # not compute an exfoliation energy for many systems), not random. Median
    # imputation would invent a value for a quarter of the rows and erase that
    # signal. Scaling is unnecessary for trees.
    return Pipeline([('m', HistGradientBoostingRegressor(random_state=SEED, max_iter=300,
                                                         early_stopping=True))])

def run_scheme(scheme, fold_col):
    out = []
    for k in sorted(v for v in folds[fold_col].unique() if v >= 0):
        te = (folds[fold_col] == k).values
        tr = ~te
        if te.sum() < 5 or tr.sum() < 20:
            log.warning('%s fold %s too small (train=%d test=%d), skipped',
                        scheme, k, int(tr.sum()), int(te.sum()))
            continue
        row = dict(scheme=scheme, fold=int(k), n_test=int(te.sum()))

        m1 = metrics(y[te], np.zeros(int(te.sum())))
        g1 = metrics(y_mono[te], g_par[te])
        out.append({**row, 'baseline': 'a_delta_zero',
                    **{f'delta_{kk}': v for kk, v in m1.items()},
                    **{f'gap_{kk}': v for kk, v in g1.items()}})

        lin = LinearRegression().fit(g_par[tr].reshape(-1, 1), y_mono[tr])
        pg = lin.predict(g_par[te].reshape(-1, 1))
        m2 = metrics(y[te], pg - g_par[te]); g2 = metrics(y_mono[te], pg)
        out.append({**row, 'baseline': 'b_linear_rescale',
                    **{f'delta_{kk}': v for kk, v in m2.items()},
                    **{f'gap_{kk}': v for kk, v in g2.items()}})

        pipe = no_parent_pipe().fit(Xp.loc[tr, BCD], y[tr])
        pdlt = pipe.predict(Xp.loc[te, BCD])
        m3 = metrics(y[te], pdlt); g3 = metrics(y_mono[te], g_par[te] + pdlt)
        out.append({**row, 'baseline': 'c_no_parent_gb',
                    **{f'delta_{kk}': v for kk, v in m3.items()},
                    **{f'gap_{kk}': v for kk, v in g3.items()}})
    return out

records = []
records += run_scheme('random', 'random_r0')
records += run_scheme('grouped_chem', 'grouped_chem')
records += run_scheme('grouped_struct', 'grouped_struct')
for name in LOGO:
    records += [r for r in run_scheme(name, name) if r['fold'] == 1]

base = pd.DataFrame(records)
save_table(base, 'results/baselines_v1.csv')
log.info('baselines written: %d rows', len(base))


# -------------------- Summary, and the random-versus-blocked gap
summ = (base.groupby(['scheme', 'baseline'])[['delta_MAE', 'delta_R2', 'gap_MAE', 'gap_R2']]
            .agg(['mean', 'std']).round(3))
print(summ)

print('\n' + '=' * 74)
print('RANDOM vs CHEMISTRY-BLOCKED')
print('=' * 74)
rows = []
for b in base['baseline'].unique():
    r = base[(base.scheme == 'random') & (base.baseline == b)]
    g = base[(base.scheme == 'grouped_chem') & (base.baseline == b)]
    if len(r) and len(g):
        rows.append({'baseline': b,
                     'random_R2': round(r['delta_R2'].mean(), 3),
                     'blocked_R2': round(g['delta_R2'].mean(), 3),
                     'R2_drop': round(r['delta_R2'].mean() - g['delta_R2'].mean(), 3),
                     'random_MAE': round(r['delta_MAE'].mean(), 3),
                     'blocked_MAE': round(g['delta_MAE'].mean(), 3),
                     'MAE_inflation': round(g['delta_MAE'].mean() - r['delta_MAE'].mean(), 3)})
gap_tbl = pd.DataFrame(rows)
print(gap_tbl)
save_table(gap_tbl, 'results/random_vs_blocked_v1.csv')

bar = base[base.scheme == 'grouped_chem'].groupby('baseline')['delta_MAE'].mean().sort_values()
print('\nChemistry-blocked delta MAE of the baselines:')
print(bar.round(4).to_string())
log.info('blocked delta MAE: %s', bar.round(4).to_dict())
save_config(RUN_ID, {'blocked_delta_MAE': bar.round(4).to_dict(),
                     'n_primary': int(len(dsp)),
                     'n_groups_chem': int(dsp['group_chem'].nunique()),
                     'n_groups_struct': int(dsp['group_struct'].nunique())})
