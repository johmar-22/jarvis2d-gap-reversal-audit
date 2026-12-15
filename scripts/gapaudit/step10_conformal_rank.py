"""Step 10  The order statistic behind the split-conformal half-widths, and the effect of the exact rank.

scripts/ml/05_uncertainty.py takes np.quantile(|r|, ceil((n+1)(1-alpha))/n, method="higher"). With
k = ceil((n+1)(1-alpha)) that call returns the (k+1)-th smallest calibration residual whenever k < n, one rank above
the k-th that split conformal prediction needs. The archived intervals are therefore valid but slightly wider than
necessary. This step refits the eight screened-set configurations (same folds, calibration sets, seeds and fixed
hyperparameters), checks that the rule as run reproduces data/ml/intervals_v1.parquet, and repeats the evaluation
with the k-th residual. The numbers are quoted in supplementary sections S1.1 and S1.3.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .env import Run, project_root

SEED = 42
ALPHAS = (0.20, 0.10)
PINNED = {
    "data/processed/dataset_v1.parquet": "7c5c8b1c02c2f665f0665bf6d2d40b066022867ac8609eec47fa646bf4842dfb",
    "data/ml/features/X_v1.parquet": "4f5b5569954ad8508933a8e0655febcb037daaabbafa2e87015611bb5515d03e",
    "data/ml/features/block_map.json": "bb69fe2833cf08a0f657f9622c004fd1a4996f66b63a2280db4158069580ef5d",
    "data/ml/splits/group_labels_v1.csv": "c8390b0f2abe0e8a813fe566609a8148625a455f5bbdf20e618c19804d90be7e",
    "data/processed/quality_flags_v1.csv": "b2bd45389e2b90f1b97b6e66c1a8e9297752b9abde602c77a617547f1ef96e6a",
    "data/ml/intervals_v1.parquet": "263d7c6ccba74c39759b68865f464d6ef878ace50ee32fc387760d55c6bce31e",
    "data/processed/noise_floor.json": "3543fc1a5e19329cf17de1a57cd4ff57d68d76c10d7ed8b3542a1e978495ae09",
}
LGB_PARAMS = dict(objective="regression_l1", n_estimators=300, learning_rate=0.05, num_leaves=16, min_child_samples=15,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=SEED, n_jobs=-1)


def rank_k(n, alpha):
    return min(n, int(np.ceil(round((n + 1) * (1 - alpha), 9))))


def hw_as_run(res, alpha):
    n = len(res)
    return float(np.quantile(np.abs(res), min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def hw_exact(res, alpha):
    return float(np.sort(np.abs(res))[rank_k(len(res), alpha) - 1])


def main(override_root: str | None = None):
    import lightgbm as lgb
    import sklearn
    from scipy.stats import beta
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import GroupKFold, KFold
    from .env import sha256
    proj = project_root(override_root)
    with Run(proj, "10_conformal_rank", "step 10") as run:
        run.stage("1. inputs (each pinned by SHA-256)")
        got = {}
        for i, (rel, h) in enumerate(PINNED.items(), 1):
            got[rel] = run.read(proj / rel, f"I{i:02d}")
            d = sha256(got[rel])
            run.check(f"I{i:02d}", f"{rel} is the archived file", d == h, observed=d[:16], expected=h[:16], gate=True)
        run.info("I90", "lightgbm / scikit-learn / numpy", observed=f"{lgb.__version__} / {sklearn.__version__} / {np.__version__}")
        ds = pd.read_parquet(got["data/processed/dataset_v1.parquet"])
        X = pd.read_parquet(got["data/ml/features/X_v1.parquet"])
        blocks = json.loads(got["data/ml/features/block_map.json"].read_text())["blocks"]
        lab = pd.read_csv(got["data/ml/splits/group_labels_v1.csv"])
        fl = pd.read_csv(got["data/processed/quality_flags_v1.csv"])
        tau = float(json.loads(got["data/processed/noise_floor.json"].read_text())["independent_setting_groups"]["p95"])
        prim = ds["is_primary"].values
        dsp, Xp = ds[prim].reset_index(drop=True), X[prim].reset_index(drop=True)
        run.check("D01", "row order of features, labels and flags equals the primary set",
                  bool((dsp.jid_2d.values == lab.jid_2d.values).all() and (dsp.jid_2d.values == fl.jid_2d.values).all()), gate=True)
        num = lambda c: pd.to_numeric(dsp[c], errors="coerce").to_numpy(float)                       # noqa: E731
        idx = np.where(fl["is_clean"].values.astype(bool))[0]
        cols = [c for c in Xp.columns if c != "jid_2d" and blocks.get(c) in ("A", "B", "C")]
        Xs, y, par = Xp.loc[idx, cols], num("delta_gap")[idx], num("optb88vdw_bandgap_3d")[idx]
        grp, fam, jid = lab["group_chem"].values[idx], lab["chem_family"].values[idx], dsp.jid_2d.values[idx]

        def fit_predict(kind, tr, te):
            if kind == "linear":
                return LinearRegression().fit(par[tr].reshape(-1, 1), y[tr] + par[tr]).predict(par[te].reshape(-1, 1)) - par[te]
            return lgb.LGBMRegressor(**LGB_PARAMS).fit(Xs.iloc[tr], y[tr]).predict(Xs.iloc[te])

        run.stage("2. the uncertainty models refitted on the screened set; both half-widths from the same calibration residuals")
        rows, ranks = [], []
        for regime in ("random", "blocked"):
            for kind in ("linear", "lgbm"):
                rng = np.random.default_rng(SEED)
                split = (GroupKFold(n_splits=5).split(Xs, y, groups=grp) if regime == "blocked"
                         else KFold(n_splits=5, shuffle=True, random_state=SEED).split(Xs))
                for k, (tr, te) in enumerate(split):
                    if regime == "blocked":
                        u = np.unique(grp[tr])
                        cm = np.isin(grp[tr], rng.choice(u, size=max(1, len(u) // 3), replace=False))
                    else:
                        cm = rng.random(len(tr)) < 0.30
                    prop, cal = tr[~cm], tr[cm]
                    res, pte = y[cal] - fit_predict(kind, prop, cal), fit_predict(kind, prop, te)
                    for a in ALPHAS:
                        h1, h2 = hw_as_run(res, a), hw_exact(res, a)
                        r1 = int(np.quantile(np.arange(1, len(cal) + 1.0), min(1.0, np.ceil((len(cal) + 1) * (1 - a)) / len(cal)),
                                             method="higher"))
                        ranks.append(dict(regime=regime, model=kind, fold=k, level=round(100 * (1 - a)), n_cal=len(cal),
                                          rank_as_run=r1, rank_exact=rank_k(len(cal), a), hw_as_run=h1, hw_exact=h2))
                        for j, t in enumerate(te):
                            rows.append(dict(regime=regime, model=kind, level=round(100 * (1 - a)), jid_2d=jid[t], family=fam[t],
                                             y=y[t], pred=pte[j], h_as_run=h1, h_exact=h2))
        T, K = pd.DataFrame(rows), pd.DataFrame(ranks)
        iv = pd.read_parquet(got["data/ml/intervals_v1.parquet"])
        iv = iv[iv.subset == "clean"]
        dev = 0.0
        for lv in (80, 90):
            m = T[T.level == lv].merge(iv, on=["regime", "model", "jid_2d"])
            run.check(f"R0{lv // 10 - 7}", f"{lv}%: one archived interval per refitted prediction", len(m) == 4 * len(idx), observed=len(m))
            dev = max(dev, float((m.pred - m.h_as_run - m[f"lo_{lv}"]).abs().max()), float((m.pred + m.h_as_run - m[f"hi_{lv}"]).abs().max()))
        run.check("R03", "the rule as run reproduces the interval bounds of intervals_v1.parquet (to 1e-6 eV)", dev < 1e-6, observed=f"{dev:.1e}",
                  soft=True)
        run.check("R04", "the half-width as run is the (k+1)-th smallest calibration residual, k = ceil((n+1)(1-alpha)), in every fold",
                  bool((K.rank_as_run == K.rank_exact + 1).all()), observed=f"{len(K)} folds and levels, n {K.n_cal.min()} to {K.n_cal.max()}")

        run.stage("3. coverage, width, partition and family coverage under both ranks")
        out, famrows = [], []
        for w in ("as_run", "exact"):
            T[f"cov_{w}"] = (T.y - T.pred).abs() <= T[f"h_{w}"]
            for (rg, mo, lv), g in T.groupby(["regime", "model", "level"]):
                lo, hi = g.pred - g[f"h_{w}"], g.pred + g[f"h_{w}"]
                out.append(dict(rank=w, regime=rg, model=mo, level=lv, n=len(g), coverage=100 * g[f"cov_{w}"].mean(),
                                mean_width_eV=2 * g[f"h_{w}"].mean(), below_minus_tau=int((hi < -tau).sum()), above_tau=int((lo > tau).sum()),
                                below_zero=int((hi < 0).sum())))
            g = T[(T.regime == "blocked") & (T.model == "lgbm") & (T.level == 90)]
            for f_, h_ in g.groupby("family"):
                if len(h_) >= 5:
                    c, n = int(h_[f"cov_{w}"].sum()), len(h_)
                    famrows.append(dict(rank=w, family=f_, covered=c, n=n, coverage=100 * c / n,
                                        cp_high=100.0 if c == n else 100 * float(beta.ppf(0.975, c + 1, n - c))))
        S, F = pd.DataFrame(out), pd.DataFrame(famrows)
        for _, r in S[S.regime == "blocked"].iterrows():
            run.info("S01", f"blocked, {r.model}, {r.level}%, {r['rank']}", observed=f"coverage {r.coverage:.1f}%, mean width {r.mean_width_eV:.3f} eV; "
                     f"wholly below -tau {r.below_minus_tau}, above tau {r.above_tau}, below zero {r.below_zero}")
        b = S[(S.regime == "blocked")]
        run.check("S02", "blocked split, 90% level: no screened pair lies wholly beyond -tau or +tau under either rank, for either predictor",
                  int(b[b.level == 90][["below_minus_tau", "above_tau"]].to_numpy().sum()) == 0)
        for w in ("as_run", "exact"):
            bad = F[(F["rank"] == w) & (F.cp_high < 90)]
            run.check(f"S03{w[0]}", f"non-TM hydroxides are the only family whose exact 95% interval lies below 90% ({w})",
                      bad.family.tolist() == ["hydroxide_noTM"], observed=[f"{r.family} {r.covered}/{r.n}, upper {r.cp_high:.1f}" for r in bad.itertuples()])
        (run.out / "tables").mkdir(exist_ok=True)
        K.to_csv(run.out / "tables/ranks_by_fold.csv", index=False)
        S.to_csv(run.out / "tables/coverage_both_ranks.csv", index=False)
        F.to_csv(run.out / "tables/family_coverage_both_ranks.csv", index=False)
    return run


if __name__ == "__main__":
    main()
