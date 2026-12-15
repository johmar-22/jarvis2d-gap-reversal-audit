"""Split-conformal intervals under random and chemistry-blocked splits.

The hyperparameters are fixed, not tuned inside the conformal loop. The half-width is the order statistic returned by
np.quantile(..., method='higher'); scripts/gapaudit/step10_conformal_rank.py quantifies its difference from the exact
conformal rank.

Outputs (under output/ml/results/): intervals_v1.parquet, coverage_v1.csv, coverage_by_family_v1.csv,
coverage_by_parentclass_v1.csv, ensemble_uncertainty_v1.csv, partition_v1.csv
"""
# -------------------- Setup
from common import (PROJ, ensure_tree, make_run_id, get_logger, save_config,
                       set_seeds, to_num, save_table)

import json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr
import lightgbm as lgb

ensure_tree(); SEED = set_seeds(42)
RUN_ID = make_run_id('ml_05', SEED); log = get_logger(RUN_ID)

ds     = pd.read_parquet(PROJ / 'data/processed/dataset_v1.parquet')
X      = pd.read_parquet(PROJ / 'features/X_v1.parquet')
blocks = json.loads((PROJ / 'features/block_map.json').read_text())['blocks']
labels = pd.read_csv(PROJ / 'splits/group_labels_v1.csv')
flags  = pd.read_csv(PROJ / 'results/quality_flags_v1.csv')

P = ds['is_primary'].values
dsp = ds[P].reset_index(drop=True)
Xp  = X[P].reset_index(drop=True)
assert (dsp['jid_2d'].values == labels['jid_2d'].values).all()
assert (dsp['jid_2d'].values == flags['jid_2d'].values).all()

y      = to_num(dsp['delta_gap']).values
g_par  = to_num(dsp['optb88vdw_bandgap_3d']).values
y_mono = to_num(dsp['optb88vdw_bandgap_2d']).values
fam    = labels['chem_family'].values
groups = labels['group_chem'].values
pclass = dsp['dimensionality_3d'].values
clean  = flags['is_clean'].values

# blocks A to C
COLS = [c2 for c2 in Xp.columns if c2 != 'jid_2d' and blocks.get(c2) in ('A', 'B', 'C')]
log.info('n=%d (clean %d), features=%d', len(dsp), int(clean.sum()), len(COLS))

ALPHAS = [0.20, 0.10]          # nominal 80% and 90%

# The hyperparameters are fixed and are not the winners of the search in 04_models_ablation.py, so that no coverage
# number inherits selection bias from a search run on the same data.
LGB_PARAMS = dict(objective='regression_l1', n_estimators=300, learning_rate=0.05,
                  num_leaves=16, min_child_samples=15, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.6, reg_lambda=1.0, verbose=-1,
                  random_state=SEED, n_jobs=-1)


# -------------------- Predictors and split conformal
def fit_predict(kind, Xtr, ytr, gtr, Xte, par_tr, par_te):
    if kind == 'linear':
        lr = LinearRegression().fit(par_tr.reshape(-1, 1), ytr + par_tr)   # fit on the gap
        return lr.predict(par_te.reshape(-1, 1)) - par_te                  # back to residual
    if kind == 'lgbm':
        return lgb.LGBMRegressor(**LGB_PARAMS).fit(Xtr, ytr).predict(Xte)
    raise ValueError(kind)

def conformal_halfwidth(resid_cal, alpha):
    """Split-conformal quantile with the finite-sample correction."""
    n = len(resid_cal)
    if n < 10:
        return np.nan
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(np.abs(resid_cal), q, method='higher'))

def run_conformal(regime, mask, kind, seed=SEED):
    """Return per-material predictions and intervals under one splitting regime."""
    idx = np.where(mask)[0]
    Xs, ys, ps, gs = Xp.loc[idx, COLS], y[idx], g_par[idx], groups[idx]
    rng = np.random.default_rng(seed)
    rows = []
    splitter = (GroupKFold(n_splits=5).split(Xs, ys, groups=gs) if regime == 'blocked'
                else KFold(n_splits=5, shuffle=True, random_state=seed).split(Xs))
    for k, (tr, te) in enumerate(splitter):
        # carve a calibration set out of the TRAINING portion only
        if regime == 'blocked':
            gtr = gs[tr]
            uniq = np.unique(gtr)
            if len(uniq) < 3:
                log.warning('%s/%s fold %d: too few training groups, skipped', regime, kind, k)
                continue
            cal_groups = rng.choice(uniq, size=max(1, len(uniq) // 3), replace=False)
            cal_mask = np.isin(gtr, cal_groups)
        else:
            cal_mask = rng.random(len(tr)) < 0.30
        if cal_mask.sum() < 15 or (~cal_mask).sum() < 30:
            log.warning('%s/%s fold %d: calibration split too small, skipped', regime, kind, k)
            continue
        prop, cal = tr[~cal_mask], tr[cal_mask]

        pred_cal = fit_predict(kind, Xs.iloc[prop], ys[prop], gs[prop], Xs.iloc[cal],
                               ps[prop], ps[cal])
        resid_cal = ys[cal] - pred_cal
        pred_te = fit_predict(kind, Xs.iloc[prop], ys[prop], gs[prop], Xs.iloc[te],
                              ps[prop], ps[te])
        rec = dict(regime=regime, model=kind, fold=k)
        for a in ALPHAS:
            rec[f'hw_{int((1 - a) * 100)}'] = conformal_halfwidth(resid_cal, a)
        for j, t in enumerate(te):
            row = dict(regime=regime, model=kind, fold=k,
                       jid_2d=dsp['jid_2d'].values[idx[t]],
                       formula=dsp['formula_2d'].values[idx[t]],
                       chem_family=fam[idx[t]], parent_class=pclass[idx[t]],
                       gap_parent=ps[t], gap_mono=y_mono[idx[t]],
                       delta_true=ys[t], delta_pred=pred_te[j],
                       n_cal=int(len(cal)))
            for a in ALPHAS:
                lvl = int((1 - a) * 100)
                hw = rec[f'hw_{lvl}']
                row[f'lo_{lvl}'] = pred_te[j] - hw
                row[f'hi_{lvl}'] = pred_te[j] + hw
                row[f'width_{lvl}'] = 2 * hw
                row[f'covered_{lvl}'] = bool(pred_te[j] - hw <= ys[t] <= pred_te[j] + hw)
            rows.append(row)
    return pd.DataFrame(rows)


# -------------------- Run both regimes for both predictors
parts = []
for subset_name, mask in [('clean', clean), ('all', np.ones(len(dsp), bool))]:
    for regime in ['random', 'blocked']:
        for kind in ['linear', 'lgbm']:
            df = run_conformal(regime, mask, kind)
            if len(df):
                df['subset'] = subset_name
                parts.append(df)
                for a in ALPHAS:
                    lvl = int((1 - a) * 100)
                    log.info('%-5s %-7s %-6s  nominal %d%%  empirical %.1f%%  mean width %.3f eV',
                             subset_name, regime, kind, lvl,
                             100 * df[f'covered_{lvl}'].mean(), df[f'width_{lvl}'].mean())
iv = pd.concat(parts, ignore_index=True)
iv.to_parquet(PROJ / 'results/intervals_v1.parquet', index=False)
log.info('intervals written: %d rows', len(iv))


# -------------------- Coverage table (S2)
rows = []
for (sub, reg, mdl), g in iv.groupby(['subset', 'regime', 'model']):
    for a in ALPHAS:
        lvl = int((1 - a) * 100)
        rows.append({'subset': sub, 'regime': reg, 'model': mdl, 'nominal': lvl,
                     'empirical': round(100 * g[f'covered_{lvl}'].mean(), 1),
                     'mean_width_eV': round(g[f'width_{lvl}'].mean(), 3),
                     'median_width_eV': round(g[f'width_{lvl}'].median(), 3),
                     'n': int(len(g))})
cov = pd.DataFrame(rows).sort_values(['subset', 'nominal', 'regime', 'model'])
save_table(cov, 'results/coverage_v1.csv')
print(cov)

head = cov[(cov.subset == 'clean') & (cov.nominal == 90)]
s2_ok = bool(((head.empirical >= 85) & (head.empirical <= 95)).all())
print('\nS2 (90% nominal within 85-95% empirical, clean subset):',
      'PASS' if s2_ok else 'FAIL')
log.info('S2 pass=%s', s2_ok)
print(head.to_string(index=False))


# -------------------- Coverage by chemical family
sel = iv[(iv.subset == 'clean') & (iv.regime == 'blocked')]
rows = []
for (mdl, f), g in sel.groupby(['model', 'chem_family']):
    if len(g) < 5:
        continue
    rows.append({'model': mdl, 'chem_family': f, 'n': len(g),
                 'cov90': round(100 * g['covered_90'].mean(), 1),
                 'cov80': round(100 * g['covered_80'].mean(), 1),
                 'width90': round(g['width_90'].mean(), 3),
                 'median_delta': round(g['delta_true'].median(), 3)})
cf = pd.DataFrame(rows).sort_values(['model', 'cov90'])
save_table(cf, 'results/coverage_by_family_v1.csv')
print(cf)

rows = []
for (mdl, pc), g in sel.groupby(['model', 'parent_class']):
    if len(g) < 5:
        continue
    rows.append({'model': mdl, 'parent_class': pc, 'n': len(g),
                 'cov90': round(100 * g['covered_90'].mean(), 1),
                 'width90': round(g['width_90'].mean(), 3)})
save_table(pd.DataFrame(rows), 'results/coverage_by_parentclass_v1.csv')
log.info('worst-covered families: %s',
         cf.groupby('chem_family')['cov90'].mean().nsmallest(3).round(1).to_dict())


# -------------------- Ensemble spread
idx = np.where(clean)[0]
Xs, ys, ps, gs = Xp.loc[idx, COLS], y[idx], g_par[idx], groups[idx]
rng = np.random.default_rng(SEED)
spread = np.full(len(idx), np.nan)
err = np.full(len(idx), np.nan)

for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xs, ys, groups=gs)):
    preds = []
    for b in range(5):
        bi = rng.choice(tr, size=len(tr), replace=True)
        m = lgb.LGBMRegressor(**{**LGB_PARAMS, 'random_state': SEED + b})
        m.fit(Xs.iloc[bi], ys[bi])
        preds.append(m.predict(Xs.iloc[te]))
    P_ = np.vstack(preds)
    spread[te] = P_.std(axis=0)
    err[te] = np.abs(ys[te] - P_.mean(axis=0))

ok = np.isfinite(spread) & np.isfinite(err)
rho, pval = spearmanr(spread[ok], err[ok])
print(f'ensemble spread vs |error|: Spearman rho = {rho:.3f}  (p = {pval:.2g}, n = {ok.sum()})')
log.info('ensemble Spearman rho=%.3f p=%.2g', rho, pval)

ens = pd.DataFrame({'jid_2d': dsp['jid_2d'].values[idx], 'ens_spread': spread, 'abs_err': err})
save_table(ens, 'results/ensemble_uncertainty_v1.csv')


# -------------------- Partition from the intervals
print('=' * 74)
print('Criterion S3')
print('=' * 74)
rows = []
for (reg, mdl), g in iv[iv.subset == 'clean'].groupby(['regime', 'model']):
    for lvl in [80, 90]:
        n_anom = int((g[f'hi_{lvl}'] < 0).sum())
        n_conv = int((g[f'lo_{lvl}'] > 0).sum())
        rows.append({'regime': reg, 'model': mdl, 'level': lvl,
                     'confidently_anomalous': n_anom,
                     'confidently_conventional': n_conv,
                     'undetermined': int(len(g) - n_anom - n_conv), 'n': int(len(g))})
part = pd.DataFrame(rows)
save_table(part, 'results/partition_v1.csv')
print(part)

s3_ok = bool((part[(part.regime == 'blocked') & (part.level == 90)]
              ['confidently_anomalous'] >= 20).any())
print('S3 (>=20 confidently anomalous at 90%, blocked):', 'PASS' if s3_ok else 'FAIL')
log.info('S3 pass=%s', s3_ok)

print('\n' + '=' * 74)
print('HALF-WIDTHS')
print('=' * 74)
for mdl in ['linear', 'lgbm']:
    for reg in ['random', 'blocked']:
        g = iv[(iv.subset == 'clean') & (iv.regime == reg) & (iv.model == mdl)]
        if len(g):
            print(f'  {mdl:6s} {reg:8s}  90% half-width = +/- {g["width_90"].mean()/2:.3f} eV'
                  f'   (empirical coverage {100*g["covered_90"].mean():.1f}%)')

g_lin = iv[(iv.subset == 'clean') & (iv.regime == 'blocked') & (iv.model == 'linear')]
g_ml  = iv[(iv.subset == 'clean') & (iv.regime == 'blocked') & (iv.model == 'lgbm')]
if len(g_lin) and len(g_ml):
    diff = g_ml['width_90'].mean() - g_lin['width_90'].mean()
    print(f'\n  ML interval is {diff:+.3f} eV wider than that of the linear rescaling under blocking.')
    log.info('width difference lgbm - linear (blocked): %+.3f eV', diff)

save_config(RUN_ID, {'S2_pass': s2_ok, 'S3_pass': s3_ok,
                     'ensemble_spearman': float(rho),
                     'alphas': ALPHAS, 'features': len(COLS),
                     'lgb_params': LGB_PARAMS,
                     'note': 'hyperparameters fixed, not tuned inside the conformal loop'})
