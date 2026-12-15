"""Data-quality screens, residual models and the feature-block ablation.

Nested chemistry-blocked cross-validation of LightGBM (tuned with Optuna inside the training folds), a random forest
and ridge regression on five block sets, for the primary set (444 pairs) and the screened set (353 pairs).

Outputs (under output/ml/results/): quality_flags_v1.csv, screening_effect_v1.csv, models_v1.csv, ablation_v1.csv,
S1_test_v1.csv, leakage_full_model_v1.csv, oof_predictions_v1.csv, error_by_family_v1.csv
"""
# -------------------- Setup
from common import (PROJ, ensure_tree, make_run_id, get_logger, save_config,
                       set_seeds, to_num, save_table)

import json, warnings, time
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

ensure_tree(); SEED = set_seeds(42)
RUN_ID = make_run_id('ml_04', SEED); log = get_logger(RUN_ID)

ds = pd.read_parquet(PROJ / 'data/processed/dataset_v1.parquet')
X  = pd.read_parquet(PROJ / 'features/X_v1.parquet')
blocks = json.loads((PROJ / 'features/block_map.json').read_text())['blocks']
folds = pd.read_csv(PROJ / 'splits/folds_v1.csv')
labels = pd.read_csv(PROJ / 'splits/group_labels_v1.csv')

P = ds['is_primary'].values
dsp = ds[P].reset_index(drop=True)
Xp  = X[P].reset_index(drop=True)
assert (dsp['jid_2d'].values == folds['jid_2d'].values).all(), 'fold file out of order'
assert (dsp['jid_2d'].values == Xp['jid_2d'].values).all(), 'feature file out of order'

y      = to_num(dsp['delta_gap']).values
g_par  = to_num(dsp['optb88vdw_bandgap_3d']).values
y_mono = to_num(dsp['optb88vdw_bandgap_2d']).values
log.info('primary set loaded: %d rows, %d features', len(dsp), Xp.shape[1] - 1)


# -------------------- Data-quality screens
F_BLOCK = set('La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu '
              'Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr'.split())
from pymatgen.core import Composition

def has_f(formula):
    try:
        return any(e.symbol in F_BLOCK for e in Composition(str(formula)).elements)
    except Exception:
        return False

dsp['has_f_block'] = [has_f(f) for f in dsp['formula_2d']]

key = (dsp['formula_2d'].astype(str) + '|' + dsp['parent_mp'].astype(str) + '|' +
       np.round(y_mono, 3).astype(str))
dsp['dup_key'] = key
dsp['is_duplicate'] = key.duplicated(keep='first')

exf = to_num(dsp['exfoliation_energy_2d']).values
dsp['is_implausible'] = ((y_mono == 0) & (g_par > 2.0)) | (exf > 1000)

dsp['is_clean'] = ~(dsp['is_duplicate'] | dsp['has_f_block'] | dsp['is_implausible'])

for flag in ['is_duplicate', 'has_f_block', 'is_implausible']:
    n = int(dsp[flag].sum())
    log.info('screen %-16s flags %3d of %d (%.1f%%)', flag, n, len(dsp), 100 * n / len(dsp))
    print(f'{flag:16s} {n:3d}')
    if n:
        print('   examples:', dsp.loc[dsp[flag], 'formula_2d'].head(8).tolist())

log.info('clean subset: %d of %d', int(dsp['is_clean'].sum()), len(dsp))
print(f"\nclean subset: {int(dsp['is_clean'].sum())} of {len(dsp)}")

# effect of the screens on the summary statistics
rows = []
for name, mask in [('all primary', np.ones(len(dsp), bool)), ('clean', dsp['is_clean'].values)]:
    d = y[mask]
    rows.append({'set': name, 'n': int(mask.sum()),
                 'frac_delta_positive': round(float((d > 0).mean()), 3),
                 'median_delta': round(float(np.median(d)), 3),
                 'sd_delta': round(float(d.std()), 3)})
scr = pd.DataFrame(rows)
save_table(scr, 'results/screening_effect_v1.csv')
print(scr)
save_table(dsp[['jid_2d', 'formula_2d', 'is_duplicate', 'has_f_block',
                'is_implausible', 'is_clean']], 'results/quality_flags_v1.csv')


# -------------------- Evaluation harness
OUTER = 'grouped_chem'
groups = labels['group_chem'].values

def metrics(t, p):
    return {'MAE': float(mean_absolute_error(t, p)),
            'RMSE': float(np.sqrt(mean_squared_error(t, p))),
            'R2': float(r2_score(t, p))}

def make_ridge():
    return Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)),
                     ('sc', StandardScaler()),
                     ('m', Ridge(alpha=1.0, random_state=SEED))])

def make_rf():
    return Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)),
                     ('m', RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1))])

def tune_lgbm(Xtr, ytr, gtr, n_trials=15):
    """Optuna search inside the training portion only."""
    inner = list(GroupKFold(n_splits=3).split(Xtr, ytr, groups=gtr))
    def objective(trial):
        params = dict(
            objective='regression_l1', verbose=-1, random_state=SEED, n_jobs=-1,
            n_estimators=trial.suggest_int('n_estimators', 100, 600),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int('num_leaves', 4, 64),
            min_child_samples=trial.suggest_int('min_child_samples', 5, 40),
            subsample=trial.suggest_float('subsample', 0.6, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True))
        errs = []
        for tr, va in inner:
            m = lgb.LGBMRegressor(**params).fit(Xtr.iloc[tr], ytr[tr])
            errs.append(mean_absolute_error(ytr[va], m.predict(Xtr.iloc[va])))
        return float(np.mean(errs))
    study = optuna.create_study(direction='minimize',
                               sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(objective='regression_l1', verbose=-1, random_state=SEED, n_jobs=-1,
                subsample_freq=1, **study.best_params)
    return lgb.LGBMRegressor(**best), study.best_params

def evaluate(cols, mask, model_name, tag, n_trials=15):
    """Nested grouped CV of one model on one feature set over one subset of rows."""
    out = []
    Xs, ys, gs = Xp.loc[mask, cols], y[mask], groups[mask]
    par, mono = g_par[mask], y_mono[mask]
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xs, ys, groups=gs)):
        if len(np.unique(gs[tr])) < 3 or len(te) < 5:
            log.warning('%s/%s fold %d unusable, skipped', tag, model_name, k); continue
        if model_name == 'lgbm':
            mdl, bp = tune_lgbm(Xs.iloc[tr], ys[tr], gs[tr], n_trials)
        elif model_name == 'rf':
            mdl, bp = make_rf(), {}
        elif model_name == 'ridge':
            mdl, bp = make_ridge(), {}
        else:
            raise ValueError(model_name)
        mdl.fit(Xs.iloc[tr], ys[tr])
        pred = mdl.predict(Xs.iloc[te])
        rec = dict(tag=tag, model=model_name, fold=k, n_test=int(len(te)))
        rec.update({f'delta_{a}': b for a, b in metrics(ys[te], pred).items()})
        rec.update({f'gap_{a}': b for a, b in metrics(mono[te], par[te] + pred).items()})
        rec['best_params'] = json.dumps(bp)
        out.append(rec)
    return out


# -------------------- Feature-block ablation
def cols_for(letters, reduced_B=False, Xtrain=None):
    cs = [c2 for c2 in Xp.columns if c2 != 'jid_2d' and blocks.get(c2) in letters]
    return cs

BLOCK_SETS = {'A': ('A',), 'AB': ('A', 'B'), 'ABC': ('A', 'B', 'C'),
              'ABCD': ('A', 'B', 'C', 'D'), 'BCD': ('B', 'C', 'D')}

records, t0 = [], time.time()
for subset_name, mask in [('all', np.ones(len(dsp), bool)), ('clean', dsp['is_clean'].values)]:
    for bs_name, letters in BLOCK_SETS.items():
        cols = cols_for(letters)
        for model_name in ['lgbm', 'rf', 'ridge']:
            tag = f'{subset_name}|{bs_name}'
            recs = evaluate(cols, mask, model_name, tag)
            records += recs
            if recs:
                mae = np.mean([r['delta_MAE'] for r in recs])
                r2 = np.mean([r['delta_R2'] for r in recs])
                log.info('%-14s %-6s n_feat=%3d  delta MAE %.4f  delta R2 %+.3f',
                         tag, model_name, len(cols), mae, r2)
log.info('ablation finished in %.0f s', time.time() - t0)

res = pd.DataFrame(records)
save_table(res, 'results/models_v1.csv')

abl = (res.groupby(['tag', 'model'])[['delta_MAE', 'delta_R2', 'gap_MAE', 'gap_R2']]
          .agg(['mean', 'std']).round(3))
save_table(abl.reset_index(), 'results/ablation_v1.csv')
print(abl)


# -------------------- Criterion S1, set before the models were fitted
base = pd.read_csv(PROJ / 'results/baselines_v1.csv')
lin = (base[(base.scheme == 'grouped_chem') & (base.baseline == 'b_linear_rescale')]
       .set_index('fold')[['delta_R2', 'delta_MAE']])

def s1_test(tag, model):
    m = res[(res.tag == tag) & (res.model == model)].set_index('fold')
    common = m.index.intersection(lin.index)
    if len(common) < 3:
        return None
    d = (m.loc[common, 'delta_R2'] - lin.loc[common, 'delta_R2']).values
    rng = np.random.default_rng(SEED)
    boot = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'tag': tag, 'model': model, 'n_folds': len(d),
            'mean_dR2': round(float(d.mean()), 4),
            'ci_lo': round(float(lo), 4), 'ci_hi': round(float(hi), 4),
            'S1_pass': bool(d.mean() > 0.05 and lo > 0)}

s1 = pd.DataFrame([r for t in res['tag'].unique() for m in res['model'].unique()
                   if (r := s1_test(t, m)) is not None])
s1 = s1.sort_values('mean_dR2', ascending=False)
save_table(s1, 'results/S1_test_v1.csv')
print(s1)

passed = s1['S1_pass'].any()
print('\n' + '=' * 70)
print('criterion S1 met' if passed else 'criterion S1 not met by any configuration')
print('=' * 70)
log.info('S1 pass=%s; best mean dR2=%.4f', passed, s1['mean_dR2'].max())


# -------------------- Random versus blocked splits, full model
from sklearn.model_selection import KFold

def evaluate_random(cols, mask, n_trials=15):
    out = []
    Xs, ys = Xp.loc[mask, cols], y[mask]
    par, mono = g_par[mask], y_mono[mask]
    gs = groups[mask]
    for k, (tr, te) in enumerate(KFold(n_splits=5, shuffle=True, random_state=SEED).split(Xs)):
        mdl, _ = tune_lgbm(Xs.iloc[tr], ys[tr], gs[tr], n_trials)
        mdl.fit(Xs.iloc[tr], ys[tr])
        pred = mdl.predict(Xs.iloc[te])
        rec = dict(scheme='random', fold=k, n_test=int(len(te)))
        rec.update({f'delta_{a}': b for a, b in metrics(ys[te], pred).items()})
        rec.update({f'gap_{a}': b for a, b in metrics(mono[te], par[te] + pred).items()})
        out.append(rec)
    return out

cols_full = cols_for(('A', 'B', 'C', 'D'))
rnd = pd.DataFrame(evaluate_random(cols_full, np.ones(len(dsp), bool)))
blk = res[(res.tag == 'all|ABCD') & (res.model == 'lgbm')]

comp = pd.DataFrame([
    {'scheme': 'random 5-fold', 'delta_R2': rnd['delta_R2'].mean(), 'delta_MAE': rnd['delta_MAE'].mean(),
     'gap_R2': rnd['gap_R2'].mean()},
    {'scheme': 'chemistry-blocked', 'delta_R2': blk['delta_R2'].mean(), 'delta_MAE': blk['delta_MAE'].mean(),
     'gap_R2': blk['gap_R2'].mean()}]).round(3)
comp.loc['drop'] = ['random minus blocked',
                    round(comp.loc[0, 'delta_R2'] - comp.loc[1, 'delta_R2'], 3),
                    round(comp.loc[0, 'delta_MAE'] - comp.loc[1, 'delta_MAE'], 3),
                    round(comp.loc[0, 'gap_R2'] - comp.loc[1, 'gap_R2'], 3)]
save_table(comp, 'results/leakage_full_model_v1.csv')
print(comp)
log.info('leakage (full model): delta R2 drop = %.3f',
         comp.loc[0, 'delta_R2'] - comp.loc[1, 'delta_R2'])


# -------------------- Family-resolved errors
fam = labels['chem_family'].values
pred_oof = np.full(len(dsp), np.nan)
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xp[cols_full], y, groups=groups)):
    mdl, _ = tune_lgbm(Xp.loc[tr, cols_full], y[tr], groups[tr], 15)
    mdl.fit(Xp.loc[tr, cols_full], y[tr])
    pred_oof[te] = mdl.predict(Xp.loc[te, cols_full])

oof = pd.DataFrame({'jid_2d': dsp['jid_2d'], 'formula': dsp['formula_2d'],
                    'chem_family': fam, 'parent_class': dsp['dimensionality_3d'],
                    'gap_parent': g_par, 'gap_mono': y_mono,
                    'delta_true': y, 'delta_pred': pred_oof,
                    'abs_err': np.abs(y - pred_oof),
                    'is_clean': dsp['is_clean'].values,
                    'has_f_block': dsp['has_f_block'].values})
save_table(oof, 'results/oof_predictions_v1.csv')

byfam = (oof.groupby('chem_family')
            .agg(n=('abs_err', 'size'), MAE=('abs_err', 'mean'),
                 median_delta=('delta_true', 'median'),
                 frac_positive=('delta_true', lambda s: float((s > 0).mean())))
            .sort_values('MAE', ascending=False).round(3))
save_table(byfam.reset_index(), 'results/error_by_family_v1.csv')
print(byfam)
log.info('worst family MAE: %s', byfam.head(3).to_dict())
