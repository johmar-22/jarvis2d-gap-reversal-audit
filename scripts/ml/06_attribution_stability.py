"""Stability of permutation importances across models, seeds and folds, with a permuted-label control.

Outputs (under output/ml/results/): importance_runs_v1.parquet, attribution_stability_v1.csv, block_importance_v1.csv,
shap_values_v1.parquet, shap_global_v1.csv, shap_by_family_v1.csv
"""
# -------------------- Setup
from common import (PROJ, ensure_tree, make_run_id, get_logger, save_config,
                       set_seeds, to_num, save_table)

import json, itertools, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy.stats import spearmanr
import lightgbm as lgb
try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False

ensure_tree(); SEED = set_seeds(42)
RUN_ID = make_run_id('ml_06', SEED); log = get_logger(RUN_ID)

# --- data ------------------------------------------------------------------
ds     = pd.read_parquet(PROJ / 'data/processed/dataset_v1.parquet')
X      = pd.read_parquet(PROJ / 'features/X_v1.parquet')
blocks = json.loads((PROJ / 'features/block_map.json').read_text())['blocks']
labels = pd.read_csv(PROJ / 'splits/group_labels_v1.csv')
flags  = pd.read_csv(PROJ / 'results/quality_flags_v1.csv')

P = ds['is_primary'].values
dsp = ds[P].reset_index(drop=True); Xp = X[P].reset_index(drop=True)
clean = flags['is_clean'].values
y      = to_num(dsp['delta_gap']).values
groups = labels['group_chem'].values
fam    = labels['chem_family'].values
pclass = dsp['dimensionality_3d'].values

COLS = [c2 for c2 in Xp.columns if c2 != 'jid_2d' and blocks.get(c2) in ('A', 'B', 'C')]
Xc, yc, gc = Xp.loc[clean, COLS].reset_index(drop=True), y[clean], groups[clean]
BLOCK_OF = {c2: blocks[c2] for c2 in COLS}
log.info('clean subset: n=%d, features=%d', len(Xc), len(COLS))

LGB_PARAMS = dict(objective='regression_l1', n_estimators=300, learning_rate=0.05,
                  num_leaves=16, min_child_samples=15, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=-1)


# -------------------- Model zoo
def build(kind, seed):
    if kind == 'lgbm':
        return lgb.LGBMRegressor(**{**LGB_PARAMS, 'random_state': seed})
    if kind == 'xgb':
        return xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                                subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0,
                                random_state=seed, n_jobs=-1, verbosity=0)
    if kind == 'rf':
        return Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=False)),
                         ('m', RandomForestRegressor(n_estimators=300, random_state=seed,
                                                     n_jobs=-1))])
    if kind == 'ridge':
        return Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=False)),
                         ('sc', StandardScaler()), ('m', Ridge(alpha=10.0))])
    raise ValueError(kind)

MODELS = ['lgbm', 'rf', 'ridge'] + (['xgb'] if HAVE_XGB else [])
SEEDS = [0, 1, 2, 3, 4]
log.info('model classes: %s | seeds: %s', MODELS, SEEDS)


# -------------------- Importance runs, real targets and permuted-label control
def importance_runs(y_use, tag, n_repeats=5):
    rows = []
    for kind in MODELS:
        for seed in SEEDS:
            rng = np.random.default_rng(1000 + seed)
            for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xc, y_use, groups=gc)):
                ytr = y_use[tr].copy()
                if tag == 'permuted':
                    ytr = rng.permutation(ytr)
                m = build(kind, seed)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    m.fit(Xc.iloc[tr], ytr)
                    pi = permutation_importance(m, Xc.iloc[te], y_use[te],
                                                n_repeats=n_repeats, random_state=seed,
                                                scoring='neg_mean_absolute_error', n_jobs=-1)
                rows.append({'tag': tag, 'model': kind, 'seed': seed, 'fold': k,
                             **{c2: float(v) for c2, v in zip(COLS, pi.importances_mean)}})
            log.info('%s %-5s seed %d done', tag, kind, seed)
    return pd.DataFrame(rows)

imp_real = importance_runs(yc, 'real')
imp_null = importance_runs(yc, 'permuted')
imp = pd.concat([imp_real, imp_null], ignore_index=True)
imp.to_parquet(PROJ / 'results/importance_runs_v1.parquet', index=False)
log.info('importance runs: %d rows (%d real, %d permuted)',
         len(imp), len(imp_real), len(imp_null))


# -------------------- Stability: Spearman over the full ranking, and top-15 set overlap
TOPK = 15

def stability(df):
    M = df[COLS].values
    meta = df[['model', 'seed', 'fold']].to_dict('records')
    out = []
    for i, j in itertools.combinations(range(len(M)), 2):
        rho = spearmanr(M[i], M[j]).statistic
        ti = set(np.argsort(-M[i])[:TOPK]); tj = set(np.argsort(-M[j])[:TOPK])
        jac = len(ti & tj) / len(ti | tj)
        same_model = meta[i]['model'] == meta[j]['model']
        same_fold = meta[i]['fold'] == meta[j]['fold']
        out.append({'rho': float(rho), 'jaccard': float(jac),
                    'pair': ('same-model' if same_model else 'cross-model'),
                    'fold_rel': ('same-fold' if same_fold else 'cross-fold')})
    return pd.DataFrame(out)

st_real = stability(imp_real).assign(tag='real')
st_null = stability(imp_null).assign(tag='permuted')
st = pd.concat([st_real, st_null], ignore_index=True)
save_table(st, 'results/attribution_stability_v1.csv')

summ = (st.groupby(['tag', 'pair', 'fold_rel'])[['rho', 'jaccard']]
          .agg(['median', 'mean', 'std', 'count']).round(3))
print(summ)

med_real = float(st_real['rho'].median())
med_null = float(st_null['rho'].median())
jac_real = float(st_real['jaccard'].median())
jac_null = float(st_null['jaccard'].median())
print(f'\nmedian Spearman  real {med_real:.3f}   permuted-label control {med_null:.3f}'
      f'   excess {med_real - med_null:+.3f}')
print(f'median Jaccard   real {jac_real:.3f}   permuted-label control {jac_null:.3f}'
      f'   excess {jac_real - jac_null:+.3f}')
log.info('stability real rho=%.3f null rho=%.3f | real jac=%.3f null jac=%.3f',
         med_real, med_null, jac_real, jac_null)


# -------------------- Summary of the stability test
s4_pass = bool(med_real > 0.6)
signal = bool((med_real - med_null) > 0.15 and (jac_real - jac_null) > 0.10)

print('=' * 74)
print('S4 (median pairwise rank correlation > 0.6):', 'PASS' if s4_pass else 'FAIL')
print('Attributions exceed the permuted-label control:', 'YES' if signal else 'NO')
print('=' * 74)
log.info('S4 pass=%s | above control=%s', s4_pass, signal)


# -------------------- Block-level attributions
def block_importance(df):
    out = df[['tag', 'model', 'seed', 'fold']].copy()
    for b in ['A', 'B', 'C']:
        cols_b = [c2 for c2 in COLS if BLOCK_OF[c2] == b]
        out[b] = df[cols_b].clip(lower=0).sum(axis=1)
    tot = out[['A', 'B', 'C']].sum(axis=1).replace(0, np.nan)
    for b in ['A', 'B', 'C']:
        out[b] = out[b] / tot
    return out

bi_real = block_importance(imp_real)
bi_null = block_importance(imp_null)
bi = pd.concat([bi_real, bi_null], ignore_index=True)
save_table(bi, 'results/block_importance_v1.csv')

bsum = bi.groupby('tag')[['A', 'B', 'C']].agg(['mean', 'std']).round(3)
print(bsum)

def block_stability(df):
    M = df[['A', 'B', 'C']].values
    rhos = [spearmanr(M[i], M[j]).statistic
            for i, j in itertools.combinations(range(len(M)), 2)]
    return float(np.nanmedian(rhos))

bs_real, bs_null = block_stability(bi_real), block_stability(bi_null)
print(f'\nblock-level median rho: real {bs_real:.3f}  permuted {bs_null:.3f}')
print(f'feature-level median rho: real {med_real:.3f}  permuted {med_null:.3f}')
log.info('block-level rho real=%.3f null=%.3f', bs_real, bs_null)


# -------------------- SHAP for the tree model, out of fold
try:
    import shap
    sv = np.zeros((len(Xc), len(COLS)))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xc, yc, groups=gc)):
        m = lgb.LGBMRegressor(**{**LGB_PARAMS, 'random_state': SEED}).fit(Xc.iloc[tr], yc[tr])
        sv[te] = shap.TreeExplainer(m).shap_values(Xc.iloc[te])
    shp = pd.DataFrame(sv, columns=COLS)
    shp.insert(0, 'jid_2d', dsp.loc[clean, 'jid_2d'].values)
    shp.to_parquet(PROJ / 'results/shap_values_v1.parquet', index=False)

    glob = (pd.Series(np.abs(sv).mean(axis=0), index=COLS)
              .sort_values(ascending=False))
    print('top 15 by mean |SHAP| (out of fold):')
    print(glob.head(15).round(4).to_string())
    save_table(glob.rename('mean_abs_shap').reset_index().rename(
        columns={'index': 'feature'}), 'results/shap_global_v1.csv')

    byfam = pd.DataFrame({'chem_family': fam[clean],
                          'A': np.abs(sv[:, [COLS.index(c2) for c2 in COLS
                                             if BLOCK_OF[c2] == 'A']]).sum(axis=1),
                          'B': np.abs(sv[:, [COLS.index(c2) for c2 in COLS
                                             if BLOCK_OF[c2] == 'B']]).sum(axis=1),
                          'C': np.abs(sv[:, [COLS.index(c2) for c2 in COLS
                                             if BLOCK_OF[c2] == 'C']]).sum(axis=1)})
    fam_tbl = byfam.groupby('chem_family').mean().round(3)
    save_table(fam_tbl.reset_index(), 'results/shap_by_family_v1.csv')
    print(fam_tbl)
    log.info('SHAP computed out of fold')
except Exception as e:
    log.warning('SHAP step skipped: %s: %s', type(e).__name__, e)
    print('SHAP skipped:', type(e).__name__, e)
