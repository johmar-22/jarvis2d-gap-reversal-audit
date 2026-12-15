"""Observed partition at tau, association with chemistry, ranking of the anomalous tail, and grouped block importance.

Outputs (under output/ml/results/): anomaly_partition_v1.csv, observed_partition_v1.csv, anomaly_association_v1.csv,
anomaly_continuous_v1.csv, predictability_gap_v1.csv, block_importance_grouped_v1.csv, candidate_list_v1.csv
"""
# -------------------- Setup
from common import (PROJ, ensure_tree, make_run_id, get_logger, save_config,
                       set_seeds, to_num, save_table)

import json, warnings
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb

ensure_tree(); SEED = set_seeds(42)
RUN_ID = make_run_id('ml_07', SEED); log = get_logger(RUN_ID)

ds     = pd.read_parquet(PROJ / 'data/processed/dataset_v1.parquet')
X      = pd.read_parquet(PROJ / 'features/X_v1.parquet')
blocks = json.loads((PROJ / 'features/block_map.json').read_text())['blocks']
labels = pd.read_csv(PROJ / 'splits/group_labels_v1.csv')
flags  = pd.read_csv(PROJ / 'results/quality_flags_v1.csv')
iv     = pd.read_parquet(PROJ / 'results/intervals_v1.parquet')
oof    = pd.read_csv(PROJ / 'results/oof_predictions_v1.csv')
noise  = json.loads((PROJ / 'results/noise_floor.json').read_text())

P = ds['is_primary'].values
dsp = ds[P].reset_index(drop=True); Xp = X[P].reset_index(drop=True)
clean = flags['is_clean'].values
y      = to_num(dsp['delta_gap']).values
g_par  = to_num(dsp['optb88vdw_bandgap_3d']).values
y_mono = to_num(dsp['optb88vdw_bandgap_2d']).values
groups = labels['group_chem'].values
fam    = labels['chem_family'].values
pclass = dsp['dimensionality_3d'].values

NF = noise['independent_setting_groups']
TAU90, TAU95 = float(NF['p90']), float(NF['p95'])
log.info('duplicate-entry percentiles: p90 = %.3f eV, p95 = %.3f eV', TAU90, TAU95)
print(f'spread among duplicate entries: p90 = {TAU90:.3f} eV, p95 = {TAU95:.3f} eV '
      f"(n = {NF['n']} independent duplicate groups)")


# -------------------- Partition from the intervals
rows = []
for (sub, reg, mdl), g in iv.groupby(['subset', 'regime', 'model']):
    for lvl in [80, 90]:
        na = int((g[f'hi_{lvl}'] < 0).sum()); nc = int((g[f'lo_{lvl}'] > 0).sum())
        rows.append({'subset': sub, 'regime': reg, 'model': mdl, 'level': lvl,
                     'confidently_anomalous': na, 'confidently_conventional': nc,
                     'undetermined': int(len(g) - na - nc), 'n': int(len(g)),
                     'pct_undetermined': round(100 * (len(g) - na - nc) / len(g), 1)})
part = pd.DataFrame(rows).sort_values(['subset', 'level', 'regime', 'model'])
save_table(part, 'results/anomaly_partition_v1.csv')
print(part[part.subset == 'clean'])

s3 = bool((part[(part.subset == 'clean') & (part.regime == 'blocked') & (part.level == 90)]
           ['confidently_anomalous'] >= 20).any())
print('\nS3 (>=20 confidently anomalous at 90%, blocked):', 'PASS' if s3 else 'FAIL')
log.info('S3 pass=%s', s3)


# -------------------- Observed partition at tau
def observed_partition(tau):
    lab = np.where(y < -tau, 'anomalous',
          np.where(y > tau, 'conventional', 'within noise'))
    return pd.Series(lab, index=dsp.index)

summary = []
for name, tau in [('p90', TAU90), ('p95', TAU95)]:
    for subset, mask in [('clean', clean), ('all', np.ones(len(dsp), bool))]:
        lab = observed_partition(tau)[mask]
        vc = lab.value_counts()
        summary.append({'threshold': name, 'tau_eV': round(tau, 3), 'subset': subset,
                        'n': int(mask.sum()),
                        'anomalous': int(vc.get('anomalous', 0)),
                        'conventional': int(vc.get('conventional', 0)),
                        'within_noise': int(vc.get('within noise', 0)),
                        'pct_anomalous': round(100 * vc.get('anomalous', 0) / mask.sum(), 1)})
obs = pd.DataFrame(summary)
save_table(obs, 'results/observed_partition_v1.csv')
print(obs)

TAU = TAU95
dsp['obs_class'] = observed_partition(TAU).values
log.info('observed-anomalous at tau=%.3f eV: %d of %d clean',
         TAU, int((dsp.loc[clean, 'obs_class'] == 'anomalous').sum()), int(clean.sum()))


# -------------------- What distinguishes the anomalous set
sub = dsp[clean].copy()
sub['chem_family'] = fam[clean]; sub['parent_class'] = pclass[clean]
is_anom = (sub['obs_class'] == 'anomalous').values

def cramers_v(tab):
    chi2, p, dof, _ = chi2_contingency(tab)
    n = tab.values.sum()
    r, k = tab.shape
    v = np.sqrt((chi2 / n) / max(1, min(r - 1, k - 1)))
    return chi2, p, float(v)

rows = []
for col in ['chem_family', 'parent_class']:
    tab = pd.crosstab(sub[col], is_anom)
    tab = tab[tab.sum(axis=1) >= 5]
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        continue
    chi2, p, v = cramers_v(tab)
    rows.append({'variable': col, 'chi2': round(chi2, 2), 'p': f'{p:.2e}',
                 'cramers_V': round(v, 3), 'levels': int(tab.shape[0])})
    print(pd.concat([tab, (100 * tab[True] / tab.sum(axis=1)).round(1).rename('pct_anom')],
                      axis=1))
eff = pd.DataFrame(rows)
save_table(eff, 'results/anomaly_association_v1.csv')
print(eff)

cont = []
for col in ['D_cn_change', 'D_layer_thickness', 'D_exfoliation_energy']:
    if col not in Xp.columns:
        continue
    v = to_num(Xp.loc[clean, col]).values
    a, b = v[is_anom], v[~is_anom]
    ok_a, ok_b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(ok_a) < 5 or len(ok_b) < 5:
        continue
    u, p = mannwhitneyu(ok_a, ok_b, alternative='two-sided')
    rb = 1 - 2 * u / (len(ok_a) * len(ok_b))       # rank-biserial correlation
    cont.append({'feature': col, 'n_anom': len(ok_a), 'n_other': len(ok_b),
                 'median_anom': round(float(np.median(ok_a)), 3),
                 'median_other': round(float(np.median(ok_b)), 3),
                 'p': f'{p:.2e}', 'rank_biserial': round(float(rb), 3)})
cdf = pd.DataFrame(cont)
save_table(cdf, 'results/anomaly_continuous_v1.csv')
print(cdf)
print('\nCramer\'s V: 0.1 small, 0.3 medium, 0.5 large. Rank-biserial: 0.1/0.3/0.5 likewise.')


# -------------------- Ranking of the anomalous tail by predicted residual
o = oof[oof['is_clean'].astype(bool)].copy()
o['obs_anom'] = (o['delta_true'] < -TAU).astype(int)
ok = o['delta_pred'].notna()
o = o[ok]

score = -o['delta_pred'].values          # more negative predicted delta = more anomalous
auc = roc_auc_score(o['obs_anom'], score)
ap  = average_precision_score(o['obs_anom'], score)
base_rate = float(o['obs_anom'].mean())

print(f'observed-anomalous (tau = {TAU:.3f} eV): {int(o["obs_anom"].sum())} of {len(o)} '
      f'({100*base_rate:.1f}%)')
print(f'ranking by predicted delta:  ROC-AUC = {auc:.3f}   average precision = {ap:.3f} '
      f'(chance = {base_rate:.3f})')

rows = []
for k in [10, 20, 50, 100]:
    if k <= len(o):
        top = o.iloc[np.argsort(-score)[:k]]
        rows.append({'k': k, 'precision_at_k': round(float(top['obs_anom'].mean()), 3),
                     'expected_by_chance': round(base_rate, 3),
                     'lift': round(float(top['obs_anom'].mean()) / base_rate, 2)})
pk = pd.DataFrame(rows)
save_table(pk, 'results/predictability_gap_v1.csv')
print(pk)
save_config(RUN_ID, {'roc_auc': float(auc), 'average_precision': float(ap),
                     'base_rate': base_rate, 'tau_eV': float(TAU), 'S3_pass': s3})
log.info('predictability gap: AUC=%.3f AP=%.3f base=%.3f', auc, ap, base_rate)


# -------------------- Block importance by grouped permutation
COLS = [c2 for c2 in Xp.columns if c2 != 'jid_2d' and blocks.get(c2) in ('A', 'B', 'C')]
BLOCK_COLS = {b: [c2 for c2 in COLS if blocks[c2] == b] for b in ['A', 'B', 'C']}
Xc = Xp.loc[clean, COLS].reset_index(drop=True)
yc, gc = y[clean], groups[clean]
LGB = dict(objective='regression_l1', n_estimators=300, learning_rate=0.05, num_leaves=16,
           min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
           reg_lambda=1.0, verbose=-1, n_jobs=-1, random_state=SEED)

def grouped_block_importance(y_use, tag, n_repeat=10):
    rows = []
    rng = np.random.default_rng(SEED)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xc, y_use, groups=gc)):
        ytr = rng.permutation(y_use[tr]) if tag == 'permuted' else y_use[tr]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = lgb.LGBMRegressor(**LGB).fit(Xc.iloc[tr], ytr)
        Xte = Xc.iloc[te]
        base = mean_absolute_error(y_use[te], m.predict(Xte))
        for b, cols_b in BLOCK_COLS.items():
            deltas = []
            for _ in range(n_repeat):
                Xs = Xte.copy()
                perm = rng.permutation(len(Xs))
                Xs[cols_b] = Xs[cols_b].values[perm]      # shuffle the block as a unit
                deltas.append(mean_absolute_error(y_use[te], m.predict(Xs)) - base)
            rows.append({'tag': tag, 'fold': k, 'block': b, 'n_cols': len(cols_b),
                         'delta_MAE': float(np.mean(deltas)),
                         'sd': float(np.std(deltas)), 'base_MAE': float(base)})
    return pd.DataFrame(rows)

gb = pd.concat([grouped_block_importance(yc, 'real'),
                grouped_block_importance(yc, 'permuted')], ignore_index=True)
save_table(gb, 'results/block_importance_grouped_v1.csv')

tbl = (gb.groupby(['tag', 'block'])['delta_MAE'].agg(['mean', 'std', 'count']).round(4))
print(tbl)
print('\ndelta_MAE is the increase in error when the block is destroyed. Larger means the')
print('block matters more. The permuted-label rows are the control.')
log.info('grouped block importance: %s', tbl.to_dict())


# -------------------- The candidate list
cand = dsp[clean].copy()
cand['chem_family'] = fam[clean]
cand = cand[cand['obs_class'] == 'anomalous']
pred_map = dict(zip(oof['jid_2d'], oof['delta_pred']))
cand['delta_pred_oof'] = cand['jid_2d'].map(pred_map)

keep = ['formula_2d', 'jid_2d', 'jid_3d', 'parent_mp', 'chem_family', 'dimensionality_3d',
        'optb88vdw_bandgap_3d', 'optb88vdw_bandgap_2d', 'delta_gap', 'delta_pred_oof',
        'exfoliation_energy_2d', 'layer_thickness_2d', 'ehull_2d']
cand = cand[[c2 for c2 in keep if c2 in cand.columns]].sort_values('delta_gap').round(4)
save_table(cand, 'results/candidate_list_v1.csv')
print(f'{len(cand)} observed-anomalous monolayers (tau = {TAU:.3f} eV, screened subset)')
print(cand.head(25))
log.info('candidate list: %d entries', len(cand))
