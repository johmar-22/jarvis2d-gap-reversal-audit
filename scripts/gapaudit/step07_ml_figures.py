"""Step 07  Supplementary section S1 (predictability of the residual): Figures S1 to S5 and its numbers.

No model is refitted. Every value is read from the archived outputs of scripts/ml/ (data/ml/), each pinned by its
SHA-256, or recomputed from them with a stated rule and checked against the archived value. Two things relabel
existing predictions:
  * the area under the ROC curve and the precision at k with the outcome classes of step 06: the 23 candidates
    struck by the structural audit or not reproduced by an independent code are moved to the negative class;
  * the model partition at +-tau (whole 90% interval below -tau / above +tau) from the per-pair intervals.

Fold reconstruction. The chemistry-blocked folds are GroupKFold(5) on chem_family. GroupKFold's assignment
depends on how ties in family size are ordered, which differs between library versions, so the rule is written
out here: families in descending size, ties by family name ascending, each to the currently lightest fold (lowest
index on ties). It reproduces folds_v1.csv for the primary set exactly and, for the screened set, the fold sizes
and the per-fold parent error behind improvement_over_parent_v1.csv.

Outputs: output/07_ml_figures/
  figures/  figureS1_leakage, figureS2_blocks, figureS3_coverage, figureS4_attribution, figureS5_ranking
  tables/   si_numbers.csv (every number of section S1 with its source), auc_by_labels.csv,
            precision_at_k_by_labels.csv, candidate_ranks.csv, coverage_by_family_cp.csv, attribution_cells.csv,
            attribution_same_fold_by_model.csv, partition_tau.csv, tables.md
  summary.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import figstyle as FS
from .env import Run, project_root
from .step03_channel_audit import cp_ci

R106 = "results/06_tables_figures"

PINNED = {
    "data/ml/oof_predictions_v1.csv": "9828b729193833f007b9c52dc2453ef83d75fa8cd24d4dd1346e64567b62f29e",
    "data/processed/noise_floor.json": "3543fc1a5e19329cf17de1a57cd4ff57d68d76c10d7ed8b3542a1e978495ae09",
    "data/ml/splits/folds_v1.csv": "3f0d4c99e77d5460215e046f7c4c34f3810e7a6ce1c1f0050adf3599f5728eac",
    "data/ml/models_v1.csv": "bd49ea79a2629eaa46b59314c73a7a3820d336c1f1d1bb19b92b5b2eaf79ed11",
    "data/ml/S1_test_v1.csv": "d01aae77ef9230297f4e925e195c06a30f26bf217abf109a08a6084164746505",
    "data/ml/baselines_v1.csv": "7e57ad729f80c7cd81b04cfd125c39d096b91355c31e70d9d50feb3d3da096fe",
    "data/ml/random_vs_blocked_v1.csv": "c0200e84e2207857ce3bf70fb9120cdad4f1524b5c017f285d802c735e9da676",
    "data/ml/leakage_full_model_v1.csv": "561ac20fdab6532e584df99bd3a80a488e6e6532429a3c3f930eacc75845492f",
    "data/ml/ablation_v1.csv": "5d701b7d5dbfcf7d8788a5f5c2b2eedc0049c3729224f9d43f7999ba4c268fd6",
    "data/ml/block_importance_grouped_v1.csv": "65dcfd97c7f2feedecb6e20a5ddddd417542ff3b6db3b7757828e7337fbd90a6",
    "data/ml/improvement_over_parent_v1.csv": "1ea11c06406b0f5711517b3fa47e3a40b3421629142ff269110e5aae7cc71364",
    "data/ml/screening_effect_v1.csv": "03a3a2dc37deaa074cb342b6bd46716219dbac9991f8e7a6d7e102a7f4a86367",
    "data/ml/error_by_family_v1.csv": "686d9367683ce6afaf96eee497d527e8800c101844d0863982c5b46c9e4c1a73",
    "data/ml/coverage_v1.csv": "bc16f26f7628fee0b92132e1a0e00cbc31df3a4b6f7d768ef5dc1666710ab42e",
    "data/ml/coverage_by_family_v1.csv": "4b041576bdabfdebdeb3baf939e0bdfd563b731a26a6cdf138b072b36b96e5e0",
    "data/ml/intervals_v1.parquet": "263d7c6ccba74c39759b68865f464d6ef878ace50ee32fc387760d55c6bce31e",
    "data/ml/attribution_stability_v1.csv": "fe6ff6a47d86d9b5264059f9430ad979bed0f96114c41f1c8b80982bdf23ecb5",
    "data/ml/importance_runs_v1.parquet": "250c6676445a0d44a2d6ba84076900c55aaf556c5ba695a6c729641e052bcdcd",
    "data/ml/shap_global_v1.csv": "823dab4d8bc2d28636352e7a19ce242b701954ab6ab17d3f1c61b18d53d008e2",
    "data/ml/predictability_gap_v1.csv": "d73e5493d9e924d73d5d2e44df54e8ee9f312e80a8767240ac4fa4a838814320",
    "data/ml/auc_bootstrap_v1.csv": "5ff0a1ef586046ef507cccd7dfdbbe4bdb72f7ff9464f45fb6417c9e24723dc7",
    "data/ml/auc_relabelled_v1.csv": "45edb5644060b624b6e49792dfb7339242c87cf1eaa5bd300549fcc05a7e4fb9",
    "data/ml/open_numbers_v1.json": "adf0724a982f498f05eb7cefe8ebfbda13a49768bc1666ca745247cd0f55b93c",
    f"{R106}/candidates_master.csv": "16ff8c15d7236498e00415da02f2dae70769d948a6f1bbd980cb7b7a80a2322f",
}

# reference values of section S1, rounded as first tabulated
REF = {"pooled_r2": (0.097, 0.114), "per_fold_r2": (0.010, 0.023), "mae_parent": 0.484, "mae_model": 0.393,
       "mae_const": 0.418, "median": 0.229, "sd_pred": 0.155, "sd_target": 0.697, "spread_pct": 22,
       "best_impr": (0.109, 0.018, 0.200), "n_excl_zero": 5, "const_per_fold": 0.060, "model_beyond": 0.049,
       "abl": {"A": 0.427, "AB": 0.391, "ABC": 0.392, "ABCD": 0.400}, "leak": (0.235, 0.010, 0.723, 0.582),
       "base": {"b_linear_rescale": (0.186, 0.017), "c_no_parent_gb": (0.309, -0.242)},
       "cov": {("blocked", "lgbm", 90): 94.1, ("blocked", "linear", 90): 93.2, ("blocked", "lgbm", 80): 84.1,
               ("blocked", "linear", 80): 87.3}, "width": (2.674, 2.459), "hyd": (4, 10, 1.785),
       "cp": (12.2, 73.8), "auc": (0.661, 0.556, 0.758), "auc_archived": (0.661, 0.557, 0.7593),
       "auc_stage1": (0.7017, 0.5762, 0.8251), "pk": {10: (0.40, 4.28), 20: (0.35, 3.74), 50: (0.20, 2.14), 100: (0.15, 1.60)},
       "attr": {("real", "same-model", "same-fold"): 0.415, ("real", "cross-model", "same-fold"): 0.120,
                ("real", "same-model", "cross-fold"): 0.014, ("real", "cross-model", "cross-fold"): 0.021,
                ("permuted", "same-model", "same-fold"): 0.024, ("permuted", "cross-model", "same-fold"): 0.026,
                ("permuted", "same-model", "cross-fold"): 0.009, ("permuted", "cross-model", "cross-fold"): 0.002},
       "attr_overall": (0.037, 0.008, 0.111, 0.071)}
STAGE1 = ["MgAl2S3", "K2PdO2", "CdS", "VCl2O", "Ge2Te", "ZnCl2", "MgCl2", "MgBr2", "AlClO", "CdBr2", "CdI2",
         "ZrP2H2O6", "HfNCl", "Bi2SeO5", "CoH2O2", "FeCl2"]
NOT_GENUINE = ("struck by the structural audit", "not reproduced by an independent code")
N_BOOT, SEED = 2000, 42
FIG_LABEL = {"published": "stored labels", "final relabelling": "revised labels"}   # legend words of Figure S5, as in its caption
KS = (10, 20, 50, 100)
FULL_W = 15.0
FAM_LABEL = lambda s: s.replace("_noTM", " (no TM)").replace("_TM", " (TM)")      # noqa: E731


def group_folds(groups, n_splits=5):
    """GroupKFold assignment with the tie rule written out (see module docstring)."""
    vc = pd.Series(groups).value_counts()
    order = sorted(vc.index, key=lambda g: (-int(vc[g]), str(g)))
    load, fold_of = np.zeros(n_splits), {}
    for g in order:
        k = int(np.argmin(load))
        load[k] += vc[g]
        fold_of[g] = k
    return np.array([fold_of[g] for g in groups])


def auc_mw(y, s):
    """Area under the ROC curve from the Mann-Whitney statistic (average ranks for ties)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    r = rankdata(s)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_auc(y, s, n_boot=N_BOOT, seed=SEED):
    """Percentile bootstrap as in the tail ranking: default_rng(seed), integers(0, n, n), single-class draws skipped."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        if y[ix].sum() in (0, len(ix)):
            continue
        vals.append(auc_mw(y[ix], s[ix]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return auc_mw(y, s), float(lo), float(hi), len(vals)


def roc_points(y, s):
    y = np.asarray(y).astype(int)
    o = np.argsort(-np.asarray(s), kind="stable")
    ys, ss = y[o], np.asarray(s)[o]
    keep = np.r_[np.diff(ss) != 0, True]
    tp, fp = np.cumsum(ys)[keep], np.cumsum(1 - ys)[keep]
    return np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]]


def prec_at_k(y, s, ks=KS):
    y = np.asarray(y).astype(int)
    o = np.argsort(-np.asarray(s), kind="stable")
    base = y.mean()
    return [(k, float(y[o[:k]].mean()), float(base), float(y[o[:k]].mean() / base)) for k in ks]


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main(override_root: str | None = None):
    proj = project_root(override_root)
    with Run(proj, "07_ml_figures", "step 07") as run:
        run.stage("1. inputs (each pinned by SHA-256; a different file stops the run)")
        got = {}
        for i, (rel, want) in enumerate(PINNED.items(), 1):
            p = run.read(proj / rel, f"I{i:02d}")
            h = run.inputs[str(p)]
            run.check(f"I{i:02d}", f"{rel} is the file verified on 26 Nov", h == want, observed=h[:16], expected=want[:16],
                      gate=True)
            got[rel] = p
        rd = lambda rel: pd.read_parquet(got[rel]) if rel.endswith(".parquet") else pd.read_csv(got[rel])  # noqa: E731
        tau = float(json.loads(got["data/processed/noise_floor.json"].read_text())["independent_setting_groups"]["p95"])
        on = json.loads(got["data/ml/open_numbers_v1.json"].read_text())
        import scipy
        import matplotlib
        run.info("I90", "scipy / matplotlib / pandas", observed=f"{scipy.__version__} / {matplotlib.__version__} / {pd.__version__}")
        out = run.out
        tdir, fdir = out / "tables", out / "figures"
        tdir.mkdir(exist_ok=True)
        fdir.mkdir(exist_ok=True)
        nums = []                                            # (key, value, unit, source, note)

        def num(key, val, unit, source, reference=None, note=""):
            nums.append(dict(key=key, value=val, unit=unit, source=source, note=note))
            run.value(key, val, source)
            return val

        # ------------------------------------------------------------------ 2. folds
        run.stage("2. chemistry-blocked folds")
        oof = rd("data/ml/oof_predictions_v1.csv")
        folds = rd("data/ml/splits/folds_v1.csv")
        models = rd("data/ml/models_v1.csv")
        oof = oof.merge(folds[["jid_2d", "grouped_chem"]], on="jid_2d", how="left", validate="one_to_one")
        run.check("K00", "out-of-fold file: 444 primary pairs, 353 screened, every pair in folds_v1", len(oof) == 444 and
                  int(oof.is_clean.sum()) == 353 and oof.grouped_chem.notna().all(), observed=(len(oof), int(oof.is_clean.sum())))
        fa = group_folds(oof.chem_family.values)
        run.check("K01", "fold rule reproduces folds_v1.csv grouped_chem for all 444 primary pairs", bool((fa == oof.grouped_chem.values).all()),
                  observed=int((fa == oof.grouped_chem.values).sum()), expected=444, gate=True)
        cl = oof[oof.is_clean].reset_index(drop=True)
        fc = group_folds(cl.chem_family.values)
        sizes_c = [int((fc == k).sum()) for k in range(5)]
        nt = models[models.tag.str.startswith("clean|")].groupby("fold").n_test.agg(lambda v: sorted(set(v)))
        run.check("K02", "screened-set folds have the test sizes of models_v1, fold by fold", all(nt[k] == [sizes_c[k]] for k in range(5)),
                  observed=sizes_c, expected=[nt[k] for k in range(5)], gate=True)
        nta = models[models.tag.str.startswith("all|")].groupby("fold").n_test.agg(lambda v: sorted(set(v)))
        sizes_a = [int((fa == k).sum()) for k in range(5)]
        run.check("K03", "primary-set folds have the test sizes of models_v1, fold by fold", all(nta[k] == [sizes_a[k]] for k in range(5)),
                  observed=sizes_a)
        try:
            import sklearn
            from sklearn.model_selection import GroupKFold
            sk = np.zeros(len(oof), int)
            for k, (_, te) in enumerate(GroupKFold(5).split(oof, groups=oof.chem_family.values)):
                sk[te] = k
            same = bool((pd.crosstab(sk, fa) > 0).sum(axis=1).eq(1).all())
            run.info("K04", f"scikit-learn {sklearn.__version__} GroupKFold gives the same family partition as folds_v1", observed=same)
        except Exception as e:                                  # informational only
            run.info("K04", "scikit-learn GroupKFold comparison skipped", observed=f"{type(e).__name__}")

        # ------------------------------------------------------------------ 3. section S1.3 numbers
        run.stage("3. model performance against the parent gap (S1.3)")
        y_a, p_a = oof.delta_true.values, oof.delta_pred.values
        y_c, p_c = cl.delta_true.values, cl.delta_pred.values
        pf_a = [r2(y_a[fa == k], p_a[fa == k]) for k in range(5)]
        pf_c = [r2(cl.delta_true[cl.grouped_chem == k], cl.delta_pred[cl.grouped_chem == k]) for k in range(5)]
        run.check("M01", "per-fold blocked R2: primary 0.0103, screened rows inside the primary folds 0.0232 (open_numbers_v1)",
                  round(np.mean(pf_a), 4) == on["blocked_per_fold_R2"]["primary_set"] and
                  round(np.mean(pf_c), 4) == on["blocked_per_fold_R2"]["screened_rows_inside_primary_folds"],
                  observed=(round(np.mean(pf_a), 4), round(np.mean(pf_c), 4)))
        num("per-fold R2, chemistry-blocked, primary set", round(np.mean(pf_a), 4), "", "oof_predictions_v1 + folds_v1", REF["per_fold_r2"][0])
        num("per-fold R2, chemistry-blocked, screened rows inside primary folds", round(np.mean(pf_c), 4), "", "oof_predictions_v1 + folds_v1",
            REF["per_fold_r2"][1])
        pr_a, pr_c = r2(y_a, p_a), r2(y_c, p_c)
        run.check("M02", "pooled out-of-fold R2 0.096 (primary) and 0.114 (screened)",
                  (round(pr_a, 3), round(pr_c, 3)) == (0.096, 0.114), observed=(round(pr_a, 5), round(pr_c, 5)))
        num("pooled R2, primary", round(pr_a, 4), "", "oof_predictions_v1", REF["pooled_r2"][0], "")
        num("pooled R2, screened", round(pr_c, 4), "", "oof_predictions_v1", REF["pooled_r2"][1])
        med = float(np.median(y_c))
        m_par, m_mod, m_con = float(np.abs(y_c).mean()), float(np.abs(y_c - p_c).mean()), float(np.abs(y_c - med).mean())
        sd_p, sd_y = float(np.std(p_c)), float(np.std(y_c))
        se = rd("data/ml/screening_effect_v1.csv").set_index("set")
        run.check("M03", "screened set: MAE parent 0.484, model 0.393, constant median 0.418 (median +0.229), SD 0.155 vs 0.697",
                  (round(m_par, 3), round(m_mod, 3), round(m_con, 3), round(med, 3), round(sd_p, 3), round(sd_y, 3)) ==
                  (REF["mae_parent"], REF["mae_model"], REF["mae_const"], REF["median"], REF["sd_pred"], REF["sd_target"])
                  and round(sd_y, 3) == float(se.loc["clean", "sd_delta"]),
                  observed=(round(m_par, 4), round(m_mod, 4), round(m_con, 4), med, round(sd_p, 4), round(sd_y, 4)))
        gain, gain_c = m_par - m_mod, m_par - m_con
        num("MAE, parent gap unchanged (screened, pooled)", round(m_par, 4), "eV", "oof_predictions_v1", REF["mae_parent"])
        num("MAE, chemistry-blocked model (screened, pooled)", round(m_mod, 4), "eV", "oof_predictions_v1", REF["mae_model"])
        num("MAE, constant median residual (screened, pooled)", round(m_con, 4), "eV", "oof_predictions_v1", REF["mae_const"])
        num("median residual (screened)", round(med, 4), "eV", "oof_predictions_v1", REF["median"])
        num("feature contribution beyond the constant (pooled MAE difference)", round(m_con - m_mod, 4), "eV", "derived", None, "")
        num("share of the model's pooled gain that the constant median supplies", round(gain_c / gain, 3), "", "derived", None,
            f"{gain_c:.4f} of {gain:.4f} eV")
        num("SD of predictions / SD of target (population SD)", f"{sd_p:.4f} / {sd_y:.4f} ({100 * sd_p / sd_y:.1f}%)", "eV", "oof_predictions_v1",
            "0.155 / 0.697 (22%)")

        # improvement over the parent value, per outer fold, all 30 configurations
        imp = rd("data/ml/improvement_over_parent_v1.csv")
        from scipy.stats import t as tdist
        fold_of = {"all": (oof, fa), "clean": (cl, fc)}
        rows = []
        for (tag, model), g in models.groupby(["tag", "model"]):
            sub, bs = tag.split("|")
            d, f_ = fold_of[sub]
            par = np.array([np.abs(d.delta_true.values[f_ == k]).mean() for k in range(5)])
            cfg = g.set_index("fold").delta_MAE.reindex(range(5)).values
            diff = par - cfg
            m_, s_ = diff.mean(), diff.std(ddof=1)
            hw = tdist.ppf(0.975, 4) * s_ / np.sqrt(5)
            rows.append(dict(tag=tag, model=model, parent=par.mean(), config=cfg.mean(), impr=m_, lo=m_ - hw, hi=m_ + hw))
        rec = pd.DataFrame(rows)
        cmp_ = imp.merge(rec, on=["tag", "model"])
        dmax = float(np.abs(cmp_[["parent_MAE_mean", "config_MAE_mean", "improvement_mean_eV", "ci_lo", "ci_hi"]].values -
                            cmp_[["parent", "config", "impr", "lo", "hi"]].values).max())
        run.check("M06", "per-fold improvement over the parent value reproduces improvement_over_parent_v1 (30 rows, to 5e-5 eV)",
                  len(cmp_) == 30 and dmax < 5e-5, observed=f"{len(cmp_)} rows, max |diff| {dmax:.2e}", gate=True)
        best = rec.sort_values("impr", ascending=False).iloc[0]
        nex = int((rec.lo > 0).sum())
        run.check("M07", "five of 30 configurations exclude zero, the best is clean|AB lgbm 0.109 [0.018, 0.200]",
                  nex == REF["n_excl_zero"] and best.tag == "clean|AB" and best.model == "lgbm",
                  observed=f"{nex}; {best.tag} {best.model} {best.impr:.5f} [{best.lo:.5f}, {best.hi:.5f}]")
        num("configurations whose improvement interval excludes zero", f"{nex} of {len(rec)}", "", "models_v1 + folds", REF["n_excl_zero"],
            "all five are LightGBM on the screened set: " + ", ".join(rec[rec.lo > 0].tag))
        num("best improvement over the parent value (clean|AB, LightGBM)", f"{best.impr:.4f} [{best.lo:.4f}, {best.hi:.4f}]", "eV",
            "models_v1 + folds (t, 4 df)", "0.109 [0.018, 0.200]", "the lower bound is 0.01749, so it prints 0.017")
        par_c = np.array([np.abs(y_c[fc == k]).mean() for k in range(5)])
        con_c = np.array([np.abs(y_c[fc == k] - np.median(y_c[fc != k])).mean() for k in range(5)])
        g_const = float((par_c - con_c).mean())
        run.check("M08", "training-fold median, no features, per fold on the screened folds: 0.060 eV of the improvement",
                  round(g_const, 3) == REF["const_per_fold"], observed=round(g_const, 4))
        num("per-fold gain of the training-fold median over the parent value (screened)", round(g_const, 4), "eV", "oof + folds",
            REF["const_per_fold"])
        num("best model beyond the training-fold median (per fold)", round(best.impr - g_const, 4), "eV", "derived", REF["model_beyond"])
        # the block sequence, per fold, LightGBM on the screened set
        lg = models[(models.model == "lgbm") & models.tag.str.startswith("clean|")].copy()
        lg["bs"] = lg.tag.str.split("|").str[1]
        pv = lg.pivot(index="fold", columns="bs", values="delta_MAE")
        abl = rd("data/ml/ablation_v1.csv").iloc[1:]
        for bs, want in REF["abl"].items():
            arch = float(abl[(abl.tag == f"clean|{bs}") & (abl.model == "lgbm")].delta_MAE.iloc[0])
            run.check(f"M09{bs}", f"clean lgbm {bs}: fold-mean MAE equals ablation_v1 ({arch})", round(pv[bs].mean(), 3) == arch,
                      observed=round(pv[bs].mean(), 4))
        steps = {"A over the training-fold median": con_c - pv["A"].values,
                 "B added to A": pv["A"].values - pv["AB"].values,
                 "C added to AB": pv["AB"].values - pv["ABC"].values,
                 "D added to ABC": pv["ABC"].values - pv["ABCD"].values}
        steps_tab = pd.DataFrame([dict(step=k, mean_gain_eV=v.mean(), sd_over_folds=v.std(ddof=1), folds_improved=int((v > 0).sum()))
                                  for k, v in steps.items()])
        steps_tab.to_csv(tdir / "block_steps_per_fold.csv", index=False)
        for _, r in steps_tab.iterrows():
            num(f"MAE gain per fold, {r.step} (screened, LightGBM)", f"{r.mean_gain_eV:+.4f} +- {r.sd_over_folds:.4f} (improves in {r.folds_improved} of 5 folds)",
                "eV", "models_v1 + folds", None)
        s1t = rd("data/ml/S1_test_v1.csv")
        b1 = s1t.sort_values("mean_dR2", ascending=False).iloc[0]
        run.check("M11", "criterion S1, set before the models were fitted (paired gain in R2 over the linear rescaling > 0.05, 95% interval excluding zero) "
                  "is met by none of the 30 configurations", len(s1t) == 30 and not s1t.S1_pass.any(),
                  observed=f"{int(s1t.S1_pass.sum())} of {len(s1t)}; best {b1.tag} {b1.model} {b1.mean_dR2} [{b1.ci_lo}, {b1.ci_hi}]")
        num("criterion S1 (paired R2 gain over the linear rescaling > 0.05, interval excluding zero)", f"met by {int(s1t.S1_pass.sum())} of {len(s1t)}",
            "", "S1_test_v1", None,
            f"best {b1.tag} {b1.model}: {b1.mean_dR2:+.4f} [{b1.ci_lo:+.4f}, {b1.ci_hi:+.4f}]")
        lk = rd("data/ml/leakage_full_model_v1.csv").set_index("scheme")
        rv = rd("data/ml/random_vs_blocked_v1.csv").set_index("baseline")
        run.check("M10", "tuned model 0.235 / 0.010 on the residual, 0.723 / 0.582 on the monolayer gap; baselines 0.186 / 0.017 and 0.309 / -0.242",
                  (lk.loc["random 5-fold", "delta_R2"], lk.loc["chemistry-blocked", "delta_R2"], lk.loc["random 5-fold", "gap_R2"],
                   lk.loc["chemistry-blocked", "gap_R2"]) == REF["leak"] and
                  all((rv.loc[b, "random_R2"], rv.loc[b, "blocked_R2"]) == v for b, v in REF["base"].items()),
                  observed=(lk.loc["random 5-fold", "delta_R2"], lk.loc["chemistry-blocked", "delta_R2"]))

        # ------------------------------------------------------------------ 4. calibration (S1.4)
        run.stage("4. calibration of the prediction intervals (S1.4)")
        iv = rd("data/ml/intervals_v1.parquet")
        cov = rd("data/ml/coverage_v1.csv")
        ivc = iv[iv.subset == "clean"]
        rec_cov = []
        for (reg, mdl), g in ivc.groupby(["regime", "model"]):
            for lv in (80, 90):
                rec_cov.append(dict(subset="clean", regime=reg, model=mdl, nominal=lv, emp=round(100 * g[f"covered_{lv}"].mean(), 1),
                                    w=round(g[f"width_{lv}"].mean(), 3)))
        rec_cov = pd.DataFrame(rec_cov).merge(cov, on=["subset", "regime", "model", "nominal"])
        run.check("V01", "coverage and mean width recomputed from intervals_v1 equal coverage_v1 (8 screened rows)",
                  len(rec_cov) == 8 and (rec_cov.emp == rec_cov.empirical).all() and (rec_cov.w == rec_cov.mean_width_eV).all(),
                  observed=len(rec_cov))
        cv_ = cov[cov.subset == "clean"].set_index(["regime", "model", "nominal"])
        run.check("V02", "S1.4 coverage 94.1 / 93.2 (90%) and 84.1 / 87.3 (80%); widths 2.674 / 2.459",
                  all(cv_.loc[k, "empirical"] == v for k, v in REF["cov"].items()) and
                  (cv_.loc[("blocked", "lgbm", 90), "mean_width_eV"], cv_.loc[("blocked", "linear", 90), "mean_width_eV"]) == REF["width"],
                  observed=[cv_.loc[k, "empirical"] for k in REF["cov"]])
        mae_iv = ivc[ivc.regime == "blocked"].assign(ae=lambda d: (d.delta_true - d.delta_pred).abs()).groupby("model").ae.mean()
        run.check("V07", "the interval models' own accuracy, blocked, screened: LightGBM (A+B+C, fixed settings) vs linear rescaling",
                  set(mae_iv.index) == {"lgbm", "linear"}, observed=f"MAE lgbm {mae_iv['lgbm']:.4f}, linear {mae_iv['linear']:.4f} eV")
        num("MAE of the interval models, blocked, screened (LightGBM / linear rescaling)", f"{mae_iv['lgbm']:.4f} / {mae_iv['linear']:.4f}", "eV",
            "intervals_v1", "'for no gain in accuracy'", "LightGBM is the more accurate of the two")
        num("90% interval width penalty, LightGBM minus linear (blocked)",
            round(cv_.loc[("blocked", "lgbm", 90), "mean_width_eV"] - cv_.loc[("blocked", "linear", 90), "mean_width_eV"], 3), "eV",
            "coverage_v1", 0.215)
        cbf = rd("data/ml/coverage_by_family_v1.csv")
        fam_rows = []
        for (mdl, fam), g in ivc[ivc.regime == "blocked"].groupby(["model", "chem_family"]):
            if len(g) < 5:
                continue
            k90 = int(g.covered_90.sum())
            lo_, hi_ = cp_ci(k90, len(g))
            fam_rows.append(dict(model=mdl, chem_family=fam, n=len(g), covered90=k90, cov90=round(100 * k90 / len(g), 1),
                                 cp_lo=100 * lo_, cp_hi=100 * hi_, cov80=round(100 * g.covered_80.mean(), 1)))
        fam_tab = pd.DataFrame(fam_rows)
        chk = fam_tab.merge(cbf, on=["model", "chem_family"], suffixes=("", "_arch"))
        run.check("V03", "family coverage recomputed from intervals_v1 equals coverage_by_family_v1 (20 rows, families with n >= 5)",
                  len(chk) == 20 and (chk.cov90 == chk.cov90_arch).all() and (chk.n == chk.n_arch).all(), observed=len(chk))
        fam_tab.to_csv(tdir / "coverage_by_family_cp.csv", index=False)
        h = fam_tab[(fam_tab.model == "lgbm") & (fam_tab.chem_family == "hydroxide_noTM")].iloc[0]
        run.check("V04", "non-TM hydroxides covered 4 of 10, exact binomial 95% interval [12.2, 73.8]%",
                  (int(h.covered90), int(h.n)) == REF["hyd"][:2] and (round(h.cp_lo, 1), round(h.cp_hi, 1)) == REF["cp"],
                  observed=f"{int(h.covered90)}/{int(h.n)} [{h.cp_lo:.1f}, {h.cp_hi:.1f}]")
        oth = fam_tab[(fam_tab.model == "lgbm") & (fam_tab.chem_family != "hydroxide_noTM")]
        num("90% coverage, other families with n >= 5 (LightGBM, blocked)", f"{oth.cov90.min():.1f} to {oth.cov90.max():.1f}", "%",
            "intervals_v1", "86 to 100")
        mae_f = cl.assign(ae=np.abs(y_c - p_c)).groupby("chem_family").ae.agg(["size", "mean"])
        run.check("V05", "screened set: non-TM hydroxide MAE 1.785 eV", round(mae_f.loc["hydroxide_noTM", "mean"], 3) == REF["hyd"][2],
                  observed=round(mae_f.loc["hydroxide_noTM", "mean"], 4))
        efa = rd("data/ml/error_by_family_v1.csv").set_index("chem_family")
        mae_fa = oof.assign(ae=np.abs(y_a - p_a)).groupby("chem_family").ae.mean()
        run.check("V06", "primary set: family MAEs equal error_by_family_v1 (1.807 eV for non-TM hydroxides is the 444-pair value)",
                  all(round(mae_fa[f], 3) == efa.loc[f, "MAE"] for f in efa.index), observed=round(mae_fa["hydroxide_noTM"], 4))
        o5 = mae_f[(mae_f["size"] >= 5) & (mae_f.index != "hydroxide_noTM")]
        oall = mae_f[mae_f.index != "hydroxide_noTM"]
        num("screened MAE, other families with n >= 5", f"{o5['mean'].min():.3f} to {o5['mean'].max():.3f}", "eV", "oof_predictions_v1",
            None, f"{len(o5)} families; with the two 2-member families: {oall['mean'].min():.3f} to {oall['mean'].max():.3f}")
        part_rows = []
        for (reg, mdl), g in ivc.groupby(["regime", "model"]):
            for lv in (80, 90):
                a_, c_ = int((g[f"hi_{lv}"] < -tau).sum()), int((g[f"lo_{lv}"] > tau).sum())
                part_rows.append(dict(regime=reg, model=mdl, level=lv, anomalous_below_minus_tau=a_, conventional_above_tau=c_,
                                      undetermined=len(g) - a_ - c_, below_zero_S3=int((g[f"hi_{lv}"] < 0).sum()),
                                      above_zero=int((g[f"lo_{lv}"] > 0).sum()), n=len(g)))
        part = pd.DataFrame(part_rows)
        part.to_csv(tdir / "partition_tau.csv", index=False)
        num("pairs whose whole 90% interval lies below -tau (LightGBM, blocked)",
            int(part[(part.regime == "blocked") & (part.model == "lgbm") & (part.level == 90)].anomalous_below_minus_tau.iloc[0]),
            "pairs", "intervals_v1", None, "largest count in any regime, model and level: " + str(int(part.anomalous_below_minus_tau.max())))
        pb = part[(part.regime == "blocked") & (part.level == 90)].set_index("model")
        num("criterion S3: pairs with the whole 90% interval below zero, blocked (LightGBM / linear); 20 required",
            f"{int(pb.loc['lgbm', 'below_zero_S3'])} / {int(pb.loc['linear', 'below_zero_S3'])}", "pairs", "intervals_v1 (= partition_v1)", None)

        # ------------------------------------------------------------------ 5. attribution (S1.5, first paragraph)
        run.stage("5. attribution stability")
        st = rd("data/ml/attribution_stability_v1.csv")
        cells = st.groupby(["tag", "pair", "fold_rel"]).rho.agg(["median", "size"]).reset_index()
        cells.to_csv(tdir / "attribution_cells.csv", index=False)
        ok = all(round(float(cells[(cells.tag == t) & (cells.pair == p) & (cells.fold_rel == f)]["median"].iloc[0]), 3) == v
                 for (t, p, f), v in REF["attr"].items())
        ov = (st[st.tag == "real"].rho.median(), st[st.tag == "permuted"].rho.median(),
              st[st.tag == "real"].jaccard.median(), st[st.tag == "permuted"].jaccard.median())
        run.check("A01", "median Spearman by cell and overall (0.037 vs 0.008; Jaccard 0.111 vs 0.071) equal the archived summary",
                  ok and tuple(round(float(v), 3) for v in ov) == REF["attr_overall"], observed=tuple(round(float(v), 3) for v in ov))
        imp_runs = rd("data/ml/importance_runs_v1.parquet")
        from scipy.stats import spearmanr
        feat = [c for c in imp_runs.columns if c not in ("tag", "model", "seed", "fold")]
        byk = []
        for tag in ("real", "permuted"):
            d = imp_runs[imp_runs.tag == tag].reset_index(drop=True)
            M_ = d[feat].to_numpy(float)
            for i in range(len(d)):
                for j in range(i + 1, len(d)):
                    if d.model[i] == d.model[j] and d.fold[i] == d.fold[j]:
                        byk.append(dict(tag=tag, model=d.model[i], rho=float(spearmanr(M_[i], M_[j]).statistic)))
        byk = pd.DataFrame(byk)
        run.check("A02", "same model, same fold: recomputed from importance_runs_v1 (148 features) gives 0.415 / 0.024",
                  len(feat) == 148 and round(byk[byk.tag == "real"].rho.median(), 3) == 0.415 and
                  round(byk[byk.tag == "permuted"].rho.median(), 3) == 0.024, observed=(len(feat), round(byk[byk.tag == "real"].rho.median(), 4)))
        bym = byk.groupby(["tag", "model"]).rho.median().unstack(0)
        bym.to_csv(tdir / "attribution_same_fold_by_model.csv")
        num("same model, same fold, median Spearman by model (real)", {m: round(float(v), 3) for m, v in bym["real"].items()}, "",
            "importance_runs_v1", None, "ridge is deterministic: its pairs differ only in the permutation-importance seed")

        # ------------------------------------------------------------------ 6. ranking (S1.5, second paragraph)
        run.stage("6. ranking: ROC area and precision at k, published and revised labels")
        cm = rd(f"{R106}/candidates_master.csv")
        score = -cl.delta_pred.values
        y0 = (cl.delta_true.values < -tau).astype(int)
        run.check("R00", "33 observed anomalies in the screened set, the same 33 jids as candidates_master",
                  int(y0.sum()) == 33 and set(cl.jid_2d[y0 == 1]) == set(cm.jid_2d), observed=int(y0.sum()), gate=True)
        cls = dict(zip(cm.jid_2d, cm.final_class))
        j16 = set(cm[cm.formula.isin(STAGE1)].jid_2d)
        j23 = set(cm[cm.final_class.isin(NOT_GENUINE)].jid_2d)
        jsv = set(cm[cm.final_class == "survives the audit"].jid_2d)
        labels = {
            "published (33 positives)": y0,
            "stage-1 relabelling (16 not genuine -> 17 positives)": y0 * ~cl.jid_2d.isin(j16).values,
            "final relabelling (23 not genuine -> 10 positives)": y0 * ~cl.jid_2d.isin(j23).values,
            "survivors only (6 positives; sensitivity)": y0 * cl.jid_2d.isin(jsv).values,
        }
        arows = []
        for nm, y in labels.items():
            a, lo, hi, nb = boot_auc(y, score)
            arows.append(dict(labels=nm, n_positive=int(y.sum()), auc=a, ci_lo=lo, ci_hi=hi, valid_resamples=nb, n_boot=N_BOOT, seed=SEED))
        at = pd.DataFrame(arows)
        a4 = boot_auc(y0, score, n_boot=4000)
        run.check("R01", "published labels, 2000 resamples: 0.661 [0.5563, 0.7583] (open_numbers_v1)",
                  [round(v, 4) for v in at.iloc[0][["auc", "ci_lo", "ci_hi"]]] == [round(x, 4) for x in on["auc"]["published"]],
                  observed=[round(v, 4) for v in at.iloc[0][["auc", "ci_lo", "ci_hi"]]])
        run.check("R02", "published labels, 4000 resamples: reproduces auc_bootstrap_v1 (0.661 [0.557, 0.7593])",
                  (round(a4[0], 3), round(a4[1], 3), round(a4[2], 4)) == REF["auc_archived"], observed=[round(v, 4) for v in a4[:3]])
        run.check("R03", "stage-1 relabelling of 16 reproduces auc_relabelled_v1 (0.7017 [0.5762, 0.8251], 17 positives)",
                  len(j16) == 16 and int(at.iloc[1].n_positive) == 17 and
                  [round(v, 4) for v in at.iloc[1][["auc", "ci_lo", "ci_hi"]]] == list(REF["auc_stage1"]),
                  observed=[round(v, 4) for v in at.iloc[1][["auc", "ci_lo", "ci_hi"]]])
        try:
            from sklearn.metrics import roc_auc_score
            run.check("R04", "Mann-Whitney AUC equals scikit-learn roc_auc_score (published labels)",
                      abs(roc_auc_score(y0, score) - at.iloc[0].auc) < 1e-12, observed=round(float(roc_auc_score(y0, score)), 6), soft=True)
        except ImportError:
            run.info("R04", "scikit-learn not installed; Mann-Whitney AUC used")
        at.to_csv(tdir / "auc_by_labels.csv", index=False)
        for _, r in at.iterrows():
            num(f"ROC area, {r['labels']}", f"{r.auc:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}]", "", f"oof_predictions_v1; {N_BOOT} resamples, seed {SEED}",
                {0: "0.66 [0.56, 0.76]", 1: "0.702 [0.576, 0.825]"}.get(_), f"{int(r.n_positive)} positives; {int(r.valid_resamples)} resamples with both classes")
        pk_rows = []
        for nm, y in labels.items():
            for k, prec, base, lift in prec_at_k(y, score):
                pk_rows.append(dict(labels=nm, k=k, positives_in_top_k=int(round(prec * k)), precision_at_k=prec, base_rate=base, lift=lift))
        pkt = pd.DataFrame(pk_rows)
        pga = rd("data/ml/predictability_gap_v1.csv").set_index("k")
        p0 = pkt[pkt.labels == list(labels)[0]].set_index("k")
        run.check("R05", "precision at k and lift (published labels) equal predictability_gap_v1 (0.40/0.35/0.20/0.15; 4.28/3.74/2.14/1.60)",
                  all(round(p0.loc[k, "precision_at_k"], 3) == pga.loc[k, "precision_at_k"] and round(p0.loc[k, "lift"], 2) == pga.loc[k, "lift"]
                      for k in KS), observed=[round(p0.loc[k, "lift"], 2) for k in KS])
        pkt.to_csv(tdir / "precision_at_k_by_labels.csv", index=False)
        p2 = pkt[pkt.labels == list(labels)[2]].set_index("k")
        num("final labels, positives in the top k (k = 10/20/50/100)", [int(p2.loc[k, "positives_in_top_k"]) for k in KS], "",
            "oof_predictions_v1", None, f"base rate {p2.base_rate.iloc[0]:.4f}; lift " + "/".join(f"{p2.loc[k, 'lift']:.2f}" for k in KS))
        num("stored anomalies (33) with a negative predicted residual; most negative prediction in the screened set",
            f"{int((p_c[y0 == 1] < 0).sum())} of 33; below -tau: {int((p_c[y0 == 1] < -tau).sum())}; min {p_c.min():.4f}", "eV",
            "oof_predictions_v1")
        rank = pd.Series(score).rank(ascending=False, method="first").astype(int).values
        cr = cl.assign(rank=rank)[cl.jid_2d.isin(cm.jid_2d)][["jid_2d", "formula", "chem_family", "delta_true", "delta_pred", "rank"]]
        cr["final_class"] = cr.jid_2d.map(cls)
        cr = cr.sort_values("rank")
        cr.to_csv(tdir / "candidate_ranks.csv", index=False)
        num("ranks of the six surviving hydroxides among 353 (most negative prediction = 1)",
            sorted(int(v) for v in cr[cr.final_class == "survives the audit"]["rank"]), "", "oof_predictions_v1", None)

        # ------------------------------------------------------------------ 7. figures
        run.stage("7. Figures S1 to S5")
        FS.apply_publication_style(FS.FigureStyle(font_size=16, axes_linewidth=2.0))
        family, found = FS.register_fonts()
        run.check("F00", "bundled Liberation Sans fonts registered", family == FS.FONT_NAME and len(found) == 4, observed=family, soft=True)
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        C, G = FS.PALETTE, FS.GREYS
        figs = {}

        # S1 ------------------------------------------------------------------------------
        fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 5.2), gridspec_kw=dict(width_ratios=[1.05, 1.15, 0.9]))
        ax = axs[0]
        lo2, hi2 = y_c.min() - 0.2, y_c.max() + 0.2
        ax.scatter(y_c, p_c, s=22, color=C["blue_secondary"], alpha=0.75, edgecolor="none")
        ax.plot([lo2, hi2], [lo2, hi2], color="black", ls="--", lw=1.5)
        ax.axhline(0, color=G["grey_1"], lw=0.8)
        ax.axvline(0, color=G["grey_1"], lw=0.8)
        ax.set_xlim(lo2, hi2)
        ax.set_ylim(lo2, hi2)
        ax.set_aspect("equal")
        ax.set_xlabel(r"observed $\Delta$ (eV)")
        ax.set_ylabel(r"predicted $\Delta$ (eV)")
        ax.text(0.04, 0.96, f"screened, n = {len(y_c)}\npooled $R^2$ = {pr_c:.2f}\nper-fold $R^2$ = {np.mean(pf_c):.2f}",
                transform=ax.transAxes, va="top", fontsize=14)
        FS.panel_label(ax, "(a)", x=-0.3)
        ax = axs[1]
        bl = [("a_delta_zero", "parent gap\nunchanged"), ("b_linear_rescale", "linear\nrescaling"), ("c_no_parent_gb", "boosted,\nno block A")]
        xb = np.arange(len(bl))
        bpf = rd("data/ml/baselines_v1.csv").groupby(["scheme", "baseline"]).delta_R2.mean()   # unrounded mean over the five folds
        run.check("F02", "Figure S1(b): per-fold means of baselines_v1 round to random_vs_blocked_v1 (3 decimals)",
                  all(round(bpf[("random", b)], 3) == rv.loc[b, "random_R2"] and round(bpf[("grouped_chem", b)], 3) == rv.loc[b, "blocked_R2"]
                      for b, _ in bl), observed={b: (round(bpf[("random", b)], 4), round(bpf[("grouped_chem", b)], 4)) for b, _ in bl})
        b1 = ax.bar(xb - 0.2, [bpf[("random", b)] for b, _ in bl], 0.38, color=C["blue_main"], edgecolor="black", lw=1.5, label="random 5-fold")
        b2 = ax.bar(xb + 0.2, [bpf[("grouped_chem", b)] for b, _ in bl], 0.38, color=C["red_2"], edgecolor="black", lw=1.5, hatch="//",
                    label="chemistry-blocked")
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + (0.012 if v >= 0 else -0.012), f"{v:.2f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=12)
        ax.axhline(0, color="black", lw=1.2)
        ax.set_xticks(xb)
        ax.set_xticklabels([t for _, t in bl], fontsize=13)
        ax.set_ylabel(r"$R^2$ on $\Delta$")
        ax.set_ylim(-0.42, 0.45)
        ax.legend(loc="upper left", fontsize=13)
        FS.panel_label(ax, "(b)", x=-0.2)
        ax = axs[2]
        xs = np.arange(2)
        for met, lab, col, mk, ls in (("delta_R2", r"residual $\Delta$", C["red_strong"], "o", "-"),
                                      ("gap_R2", r"monolayer gap $E_g^{2D}$", C["blue_main"], "s", "--")):
            vals = [lk.loc["random 5-fold", met], lk.loc["chemistry-blocked", met]]
            ax.plot(xs, vals, marker=mk, ms=10, color=col, ls=ls, lw=2.5, label=lab)
            for x_, v in zip(xs, vals):
                ax.text(x_ + 0.06, v + 0.03, f"{v:.3f}", fontsize=12, color=col)
        ax.set_xticks(xs)
        ax.set_xticklabels(["random", "blocked"])
        ax.set_xlim(-0.3, 1.45)
        ax.set_ylim(-0.05, 0.9)
        ax.set_ylabel(r"$R^2$ (tuned LightGBM)")
        ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=13)
        FS.panel_label(ax, "(c)", x=-0.3)
        figs["figureS1_leakage"] = FS.finalize_figure(fig, fdir / "figureS1_leakage", pad=1.0)

        # S2 ------------------------------------------------------------------------------
        fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 5.6), gridspec_kw=dict(width_ratios=[1.35, 1.0]))
        ax = axs[0]
        order = ["A", "AB", "ABC", "ABCD", "BCD"]
        lgall = models[models.model == "lgbm"].copy()
        lgall["sub"], lgall["bs"] = lgall.tag.str.split("|").str[0], lgall.tag.str.split("|").str[1]
        n_of = {"all": len(oof), "clean": len(cl)}
        for i, (sub, col, mk, ls, lab) in enumerate((("all", C["red_strong"], "s", "--", "primary"), ("clean", C["blue_main"], "o", "-", "screened"))):
            d = lgall[lgall["sub"] == sub]
            g = d.groupby("bs").delta_MAE.agg(["mean", "std"]).reindex(order)
            xs = np.arange(len(order)) + (i - 0.5) * 0.16
            ax.errorbar(xs, g["mean"], yerr=g["std"], marker=mk, ms=9, ls=ls, color=col, capsize=4, lw=2.2,
                        label=f"{lab} set (n = {n_of[sub]})")
            for j, bs in enumerate(order):
                fv = d[d.bs == bs].delta_MAE.values
                ax.scatter(np.full(len(fv), xs[j]), fv, s=16, color=col, alpha=0.35, edgecolor="none", zorder=1)
        ax.axhline(par_c.mean(), color=G["grey_2"], ls=":", lw=2)
        ax.text(4.3, par_c.mean() + 0.006, f"parent gap\nunchanged {par_c.mean():.3f}", ha="left", va="bottom", fontsize=12,
                color=G["grey_2"])
        ax.axhline(con_c.mean(), color=G["grey_1"], ls="-.", lw=2)
        ax.text(4.3, con_c.mean() - 0.006, f"training-fold\nmedian {con_c.mean():.3f}", ha="left", va="top", fontsize=12,
                color=G["grey_1"])
        ax.set_xlim(-0.4, 5.6)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_xlabel("feature blocks")
        ax.set_ylabel(r"MAE on $\Delta$ (eV), per fold")
        ax.legend(loc="upper right", fontsize=13, bbox_to_anchor=(1.0, 1.0))
        FS.panel_label(ax, "(a)", x=-0.14)
        ax = axs[1]
        gb = rd("data/ml/block_importance_grouped_v1.csv")
        piv = gb.groupby(["tag", "block"]).delta_MAE.agg(["mean", "std"]).reset_index()
        xb = np.arange(3)
        for i, (tag, col, hatch, lab) in enumerate((("real", C["blue_main"], "", "real targets"), ("permuted", C["neutral"], "//", "permuted labels"))):
            d = piv[piv.tag == tag].set_index("block").reindex(["A", "B", "C"])
            ax.bar(xb + (i - 0.5) * 0.38, d["mean"], 0.38, yerr=d["std"], capsize=4, color=col, edgecolor="black", lw=1.5, hatch=hatch,
                   label=lab, error_kw=dict(lw=1.5))
        ax.axhline(0, color="black", lw=1.2)
        ax.set_xticks(xb)
        ax.set_xticklabels(["A\nparent", "B\ncomposition", "C\nmonolayer\nstructure"], fontsize=13)
        ax.set_ylabel(r"$\Delta$MAE when block permuted (eV)")
        ax.legend(loc="upper right", fontsize=13)
        FS.panel_label(ax, "(b)", x=-0.2)
        figs["figureS2_blocks"] = FS.finalize_figure(fig, fdir / "figureS2_blocks", pad=1.0)
        run.value("Figure S2(b) blocks", "A, B, C (each block permuted as a unit on the held-out fold, LightGBM on A+B+C, 10 repeats; block D was not part of that test)", "block_importance_grouped_v1")

        # S3 ------------------------------------------------------------------------------
        fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 5.8), gridspec_kw=dict(width_ratios=[0.9, 1.25]))
        ax = axs[0]
        ax.plot([75, 95], [75, 95], color="black", ls="--", lw=1.5, label="ideal")
        sty = {("random", "linear"): (C["green_3"], "^", ":"), ("random", "lgbm"): (C["teal"], "v", "-."),
               ("blocked", "linear"): (C["red_strong"], "s", "--"), ("blocked", "lgbm"): (C["blue_main"], "o", "-")}
        cc = cov[cov.subset == "clean"]
        for (reg, mdl), (col, mk, ls) in sty.items():
            d = cc[(cc.regime == reg) & (cc.model == mdl)].sort_values("nominal")
            ax.plot(d.nominal, d.empirical, marker=mk, ms=10, color=col, ls=ls, lw=2.2,
                    label=f"{reg}, {'LightGBM' if mdl == 'lgbm' else 'linear rescale'}")
        ax.set_xlim(76, 94)
        ax.set_ylim(76, 97)
        ax.set_xticks([80, 90])
        ax.set_xlabel("nominal coverage (%)")
        ax.set_ylabel("empirical coverage (%)")
        ax.legend(loc="upper left", fontsize=12)
        FS.panel_label(ax, "(a)", x=-0.22)
        ax = axs[1]
        d = fam_tab[fam_tab.model == "lgbm"].sort_values(["cov90", "n"]).reset_index(drop=True)
        yy = np.arange(len(d))
        bad = d.cp_hi < 90
        ax.barh(yy, d.cov90, height=0.66, color=[C["red_2"] if b else C["blue_main"] for b in bad], edgecolor="black", lw=1.3,
                hatch=["//" if b else "" for b in bad])
        ax.errorbar(d.cov90, yy, xerr=[d.cov90 - d.cp_lo, d.cp_hi - d.cov90], fmt="none", ecolor="black", capsize=4, lw=1.5)
        ax.axvline(90, color="black", ls="--", lw=1.5)
        for yi, r in d.iterrows():
            ax.text(2, yi, f"{int(r.covered90)}/{int(r.n)}", va="center", fontsize=12, color="white" if not bad[yi] else "black",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.2) if bad[yi] else None)
        ax.set_yticks(yy)
        ax.set_yticklabels([FAM_LABEL(s) for s in d.chem_family], fontsize=13)
        ax.set_xlim(0, 105)
        ax.set_xlabel("empirical coverage at 90% nominal (%)")
        FS.panel_label(ax, "(b)", x=-0.42)
        figs["figureS3_coverage"] = FS.finalize_figure(fig, fdir / "figureS3_coverage", pad=1.0)

        # S4 ------------------------------------------------------------------------------
        fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 6.0), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
        ax = axs[0]
        order_c = [("same-model", "same-fold"), ("cross-model", "same-fold"), ("same-model", "cross-fold"), ("cross-model", "cross-fold")]
        xb = np.arange(4)
        for i, (tag, col, hatch, lab) in enumerate((("real", C["blue_main"], "", "real targets"), ("permuted", C["neutral"], "//", "permuted labels"))):
            vals = [float(cells[(cells.tag == tag) & (cells.pair == p) & (cells.fold_rel == f)]["median"].iloc[0]) for p, f in order_c]
            bars = ax.bar(xb + (i - 0.5) * 0.38, vals, 0.38, color=col, edgecolor="black", lw=1.5, hatch=hatch, label=lab)
            FS.annotate_bars(ax, bars, fmt="{:.3f}", fontsize=11)
        ax.axhline(0.6, color="black", ls=":", lw=1.8)
        ax.text(-0.4, 0.612, "criterion set in advance (0.6)", ha="left", va="bottom", fontsize=12)
        ax.set_xticks(xb)
        ax.set_xticklabels(["same model\nsame fold", "other model\nsame fold", "same model\nother fold", "other model\nother fold"], fontsize=12.5)
        ax.set_ylabel(r"median Spearman $\rho$")
        ax.set_ylim(0, 0.72)
        ax.legend(loc="center right", fontsize=13, bbox_to_anchor=(1.0, 0.6))
        FS.panel_label(ax, "(a)", x=-0.16)
        ax = axs[1]
        sh = rd("data/ml/shap_global_v1.csv").nlargest(12, "mean_abs_shap").iloc[::-1]
        bc = {"A": (C["blue_main"], ""), "B": (C["red_2"], ""), "C": (C["green_3"], "xx")}
        blk = [f.split("_", 1)[0] for f in sh.feature]
        ax.barh(np.arange(len(sh)), sh.mean_abs_shap, color=[bc[b][0] for b in blk], hatch=[bc[b][1] for b in blk], edgecolor="black", lw=1.3)
        ax.set_yticks(np.arange(len(sh)))
        ax.set_yticklabels([f.split("_", 1)[1].replace("MagpieData_", "") for f in sh.feature], fontsize=12)
        ax.set_xlabel(r"mean |SHAP| (eV), out of fold")
        ax.legend(handles=[Patch(fc=bc["A"][0], ec="black", label="A parent"), Patch(fc=bc["B"][0], ec="black", label="B composition"),
                           Patch(fc=bc["C"][0], ec="black", hatch="xx", label="C monolayer structure")], loc="lower right", fontsize=13)
        FS.panel_label(ax, "(b)", x=-0.62)
        figs["figureS4_attribution"] = FS.finalize_figure(fig, fdir / "figureS4_attribution", pad=1.0)

        # S5 ------------------------------------------------------------------------------
        fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 5.4), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.15]))
        ax = axs[0]
        for (nm, y), col, ls in zip(list(labels.items())[:3:2], (C["blue_main"], C["red_strong"]), ("-", "--")):
            fx, ty = roc_points(y, score)
            r = at[at["labels"] == nm].iloc[0]
            ax.plot(fx, ty, color=col, ls=ls, lw=2.5, drawstyle="steps-post",
                    label=f"{FIG_LABEL[nm.split(' (')[0]]}, {int(r.n_positive)} pos.\nAUC {r.auc:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]")
        ax.plot([0, 1], [0, 1], color=G["grey_1"], ls=":", lw=1.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.legend(loc="lower right", fontsize=11.5)
        FS.panel_label(ax, "(a)", x=-0.3)
        ax = axs[1]
        for (nm, _), col, mk, ls, dy, va in zip(list(labels.items())[:3:2], (C["blue_main"], C["red_strong"]), ("o", "s"), ("-", "--"),
                                                (-0.25, 0.25), ("top", "bottom")):
            d = pkt[pkt["labels"] == nm]
            ax.plot(d.k, d.lift, marker=mk, ms=9, color=col, ls=ls, lw=2.2, label=FIG_LABEL[nm.split(" (")[0]])
            for _, r in d.iterrows():
                side = dy > 0 and r.k >= 50          # right of the marker, clear of the falling line
                ax.text(r.k * (1.14 if side else 1.0), r.lift + (0.08 if side else dy), f"{int(r.positives_in_top_k)}/{int(r.k)}",
                        fontsize=11, color=col, va="bottom" if side else va, ha="left" if side else "center")
        ax.axhline(1, color=G["grey_1"], ls=":", lw=1.5)
        ax.set_xscale("log")
        ax.set_xticks(list(KS))
        ax.set_xticklabels([str(k) for k in KS])
        ax.set_xlim(8, 160)
        ax.set_xlabel("shortlist length k")
        ax.set_ylabel("enrichment over chance")
        ax.set_ylim(0.5, 8.0)
        ax.legend(loc="upper right", fontsize=12)
        FS.panel_label(ax, "(b)", x=-0.25)
        ax = axs[2]
        ax.scatter(y_c[y0 == 0], p_c[y0 == 0], s=14, color=C["neutral"], edgecolor="none", label=r"other ($\Delta \geq -\tau$)", zorder=1)
        cand = cl[y0 == 1].assign(cls=lambda d: d.jid_2d.map(cls))
        for cname in FS.CLASS_ORDER:
            d = cand[cand.cls == cname]
            if not len(d):
                continue
            ax.scatter(d.delta_true, d.delta_pred, s=70, marker="D", color=FS.CLASS_COLOR[cname], edgecolor="black", lw=1.0,
                       hatch=FS.CLASS_HATCH.get(cname, ""), label=f"{FS.CLASS_SHORT[cname]} ({len(d)})", zorder=3)
        ax.plot([lo2, hi2], [lo2, hi2], color="black", ls="--", lw=1.2)
        ax.axhline(0, color=G["grey_1"], lw=0.8)
        ax.axvline(-tau, color=G["grey_1"], ls="--", lw=1.2)
        ax.set_xlim(lo2, hi2)
        ax.set_ylim(-1.2, 1.0)
        # inset: the cluster just below -tau, where PbBrCl (undetermined) and MnH2O2 (not testable) overlap in the panel
        zx, zy = (-0.90, -0.55), (0.08, 0.42)
        ins = ax.inset_axes([0.03, 0.04, 0.44, 0.35])
        zoom = cand[cand.delta_true.between(*zx) & cand.delta_pred.between(*zy)]
        for cname in FS.CLASS_ORDER:
            d = zoom[zoom.cls == cname]
            if len(d):
                ins.scatter(d.delta_true, d.delta_pred, s=48, marker="D", color=FS.CLASS_COLOR[cname], edgecolor="black", lw=0.9,
                            hatch=FS.CLASS_HATCH.get(cname, ""), zorder=4 if cname == "undetermined" else 3)
        ins.axvline(-tau, color=G["grey_1"], ls="--", lw=1.0)
        ins.set(xlim=zx, ylim=zy, xticks=[], yticks=[])
        for sp in ins.spines.values():
            sp.set(visible=True, color=G["grey_1"], lw=1.0)
        ax.indicate_inset([zx[0], zy[0], zx[1] - zx[0], zy[1] - zy[0]], edgecolor=G["grey_1"], alpha=1.0, lw=1.0)
        run.check("F03", "Figure S5(c) inset: the undetermined candidate and the three not testable ones are in it",
                  int((zoom.cls == "undetermined").sum()) == 1 and int((zoom.cls == "not testable").sum()) == 3,
                  observed=zoom.cls.value_counts().to_dict())
        ax.set_xlabel(r"observed $\Delta$ (eV)")
        ax.set_ylabel(r"predicted $\Delta$ (eV)")
        ax.legend(loc="lower right", fontsize=10.5, ncol=1, handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(1.04, 0.0))
        FS.panel_label(ax, "(c)", x=-0.25)
        figs["figureS5_ranking"] = FS.finalize_figure(fig, fdir / "figureS5_ranking", pad=1.0)
        run.check("F01", "Figure S5(c): every one of the 33 candidates drawn with its step 06 class",
                  int(cand.cls.notna().sum()) == 33, observed=cand.cls.value_counts().to_dict())
        for k, ps in figs.items():
            run.info("F99", f"written {k}", observed=", ".join(p.name for p in ps))

        # ------------------------------------------------------------------ 7b. the 23 candidates that are not genuine
        run.stage("7b. weight of the 23 candidates that are not genuine in the blocked performance (Section 7.2)")
        ng = cl.jid_2d.map(cls).isin(NOT_GENUINE).values
        run.check("N01", "23 of the 353 screened pairs are not genuine", int(ng.sum()) == 23 and len(cl) == 353, observed=int(ng.sum()))
        ss, se_ = (y_c - y_c.mean()) ** 2, (y_c - p_c) ** 2
        keep = cl[~ng]
        pf_n = [r2(keep.delta_true[keep.grouped_chem == k], keep.delta_pred[keep.grouped_chem == k]) for k in range(5)]
        num("share of the screened target's sum of squares carried by the 23 candidates not genuine", round(float(ss[ng].sum() / ss.sum()), 4), "",
            "oof_predictions_v1 + candidates_master", None, "about the screened mean")
        num("share of the model's squared error carried by the 23", round(float(se_[ng].sum() / se_.sum()), 4), "", "oof_predictions_v1 + candidates_master", None)
        num("per-fold R2, chemistry-blocked, screened rows, with / without the 23 in the evaluation",
            f"{np.mean(pf_c):.4f} / {np.mean(pf_n):.4f}", "", "oof_predictions_v1 + folds_v1 + candidates_master", None,
            "predictions unchanged (no model refitted); the 23 are left out of the evaluation only")

        # ------------------------------------------------------------------ 8. tables
        nt_ = pd.DataFrame(nums)
        nt_["value"] = nt_["value"].astype(str)
        nt_.to_csv(tdir / "si_numbers.csv", index=False)
        md = ["# Numbers of supplementary section S1", "", f"tau = {tau:.4f} eV; bootstrap {N_BOOT} resamples, seed {SEED}.", "",
              "| quantity | value | unit | source | note |", "|---|---|---|---|---|"]
        for r in nums:
            md.append(f"| {r['key']} | {r['value']} | {r['unit']} | {r['source']} | {r['note']} |")
        md += ["", "## ROC area by label set", "", at.round(4).to_string(index=False),
               "", "## Precision at k by label set", "", pkt.round(4).to_string(index=False), "", "## Block steps per fold (screened, LightGBM)", "",
               steps_tab.round(4).to_string(index=False), "", "## Coverage by family (blocked, 90%, exact binomial 95% interval)", "",
               fam_tab.round(1).to_string(index=False), "", "## Partition at +-tau from the intervals (screened)", "", part.to_string(index=False),
               "", "## Attribution, median Spearman by cell", "", cells.round(3).to_string(index=False), "",
               "## Same model, same fold, by model", "", bym.round(3).to_string(), "", "## The 33 candidates, rank by predicted residual", "",
               cr.round(3).to_string(index=False)]
        (tdir / "tables.md").write_text("\n".join(md) + "\n")
        (out / "summary.json").write_text(json.dumps(dict(tau=tau, auc=arows, figures=sorted(figs), numbers=len(nums)), indent=2, default=str))
        run.value("figures written", len(figs), "figures/")
    return run


if __name__ == "__main__":
    main()
