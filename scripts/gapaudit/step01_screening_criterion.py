"""Step 01  The screening criterion tau from duplicate database entries.

  1. Rebuilds tau = Q0.95 of the within-identifier gap spread over the 42 duplicate groups whose
     members differ in settings, and asserts that it equals data/processed/noise_floor.json.
  2. Lists every group with its members' formula, space group, plane-wave cutoff, k-length and gap.
  3. Recomputes the percentile under stated rules:
       A  all 42 groups
       B  members share reduced formula and space group
       C  B, and spread not above the 0.1 eV parent-resolution rule
       D  B, all pairwise differences (the quantity on the footing of a residual)
     with a bootstrap 95% interval on each 95th percentile.
  4. Sweeps the three-class partition of the 353 screened residuals over tau.
  5. Agreement of monolayer gaps between JARVIS (optB88-vdW) and C2DB (PBE).

Inputs
  data/raw/dft_3d_subset.parquet            frozen scalar columns of the three-dimensional table
  dft_2d (figshare 38521268)                frozen two-dimensional table (parent identifiers)
  data/processed/dataset_v1_manifest.json   counts (asserted)
  data/processed/noise_floor.json           tau (asserted)
  data/c2db/c2db_match_353.csv              screened set with its C2DB matches
Outputs: output/01_screening_criterion/
  floor_groups.csv, floor_summary.json, partition_sweep.csv, c2db_agreement.csv
"""
from __future__ import annotations

import json
import math
import re
from functools import reduce

import numpy as np
import pandas as pd

from . import pairing as R
from .env import Run, cache_dir, project_root

QUANTILE = 0.95
N_BOOT = 20000
SEED = 20261114
TAU_GRID = (0.0, 0.03, 0.05, 0.085, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
            0.45, 0.48, 0.50, 0.5317, 0.55, 0.60, 0.65, 0.674, 0.68, 0.70, 0.80, 0.90)


def reduced_formula(f: str) -> tuple:
    cnt: dict[str, int] = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(f)):
        cnt[el] = cnt.get(el, 0) + int(n or 1)
    g = reduce(math.gcd, cnt.values()) if cnt else 1
    return tuple(sorted((k, v // g) for k, v in cnt.items()))


def q(x, p=QUANTILE) -> float:
    return float(np.quantile(np.asarray(x, float), p))


def boot_ci(x, rng, p=QUANTILE, n=N_BOOT):
    x = np.asarray(x, float)
    b = np.quantile(rng.choice(x, size=(n, len(x)), replace=True), p, axis=1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


# values printed in the article that this step tests
ARTICLE_SCREENED = 353          # "238 of the 353 residuals lie inside it"
ARTICLE_WITHIN = 238
ARTICLE_CANDIDATES = 33         # anomalous residuals at the screening criterion (Table S8, 0.5317 row)
CI_WIDTH_OK = 0.10         # eV; a bootstrap 95% interval narrower than this counts as well determined
CI_UPPER_RATIO_OK = 2.0    # or one whose upper end is within this factor of the estimate


def well_determined(est, ci):
    return (ci[1] - ci[0]) <= CI_WIDTH_OK or ci[1] <= CI_UPPER_RATIO_OK * est


def read_2d(proj):
    """The JARVIS dft_2d table (figshare 38521268), downloaded once through jarvis-tools to the cache folder.
    The steps assert the manifest counts afterwards."""
    from jarvis.db.figshare import data
    store = cache_dir(proj) / "jarvis_figshare"
    store.mkdir(parents=True, exist_ok=True)
    return pd.DataFrame(data("dft_2d", store_dir=str(store)))


def group_table(dups: pd.DataFrame, indep: set) -> pd.DataFrame:
    rows = []
    for ref, g in dups[dups["reference_str"].isin(indep)].groupby("reference_str"):
        gaps = g["optb88vdw_bandgap"].to_numpy(float)
        pw = [abs(a - b) for i, a in enumerate(gaps) for b in gaps[i + 1:]]
        rows.append(dict(
            mp_id=ref, n_members=len(g),
            jids=";".join(g["jid"].astype(str)), formulas=";".join(g["formula"].astype(str)),
            spg=";".join(str(int(v)) if pd.notna(v) else "nan" for v in g["spg_number"]),
            dimensionality=";".join(g["dimensionality"].astype(str)),
            encut=";".join(f"{v:g}" for v in g["encut"]),
            kpoint_length_unit=";".join(f"{v:g}" for v in g["kpoint_length_unit"]),
            gaps_eV=";".join(f"{x:.3f}" for x in gaps),
            spread_eV=float(np.nanmax(gaps) - np.nanmin(gaps)),
            pairwise_eV=pw,
            same_formula=g["formula"].map(reduced_formula).nunique() == 1,
            same_spg=g["spg_number"].nunique() == 1,
        ))
    out = pd.DataFrame(rows)
    out["structurally_consistent"] = out["same_formula"] & out["same_spg"]
    out["above_drop_rule"] = out["spread_eV"] > R.PARENT_DROP_SPREAD
    return out


def main(override_root: str | None = None, read_2d_fn=read_2d):
    proj = project_root(override_root)
    with Run(proj, "01_screening_criterion", "step 01") as run:
        rng = np.random.default_rng(SEED)

        run.stage("1. inputs")
        d3 = R.coerce_3d(pd.read_parquet(run.read(proj / "data/raw/dft_3d_subset.parquet", "I01")))
        d2 = read_2d_fn(proj)
        run.info("I02", "dft_2d table (figshare 38521268) read through jarvis-tools", observed=f"{len(d2)} rows")
        manifest = json.loads(run.read(proj / "data/processed/dataset_v1_manifest.json", "I03").read_text())
        published = json.loads(run.read(proj / "data/processed/noise_floor.json", "I04").read_text())
        c2 = pd.read_csv(run.read(proj / "data/c2db/c2db_match_353.csv", "I05"))

        run.stage("2. rebuild the duplicate groups and check them (gating)")
        parents, n_mp = R.mp_parents(d2)
        cand, dups, spread, indep = R.duplicate_groups(d3, parents)
        checks = R.check_against_manifest(run, manifest, n_mp, cand, spread, indep, published)
        tau_pub = checks["tau_published_reproduced"]
        run.value("tau reproduced (eV)", round(tau_pub, 5), "noise_floor.json")

        run.stage("3. the 42 groups and tau under each rule")
        G = group_table(dups, indep)
        variants = {
            "A_as_published": G,
            "B_same_formula_and_spg": G[G["structurally_consistent"]],
            "C_B_and_spread_le_0p1": G[G["structurally_consistent"] & ~G["above_drop_rule"]],
        }
        summary = {"dataset_checks": checks}
        for name, sub in variants.items():
            x = sub["spread_eV"].to_numpy(float)
            ci = boot_ci(x, rng)
            summary[name] = dict(n_groups=int(len(x)), frac_zero=float((x == 0).mean()),
                                 p90=q(x, 0.90), p95=q(x), max=float(x.max()), p95_boot95=ci)
            run.info("F01", f"{name}: n={len(x)} p95={q(x):.4f} eV max={x.max():.3f} eV",
                     observed=f"bootstrap 95% [{ci[0]:.3f}, {ci[1]:.3f}]", source="floor_groups.csv")
            run.value(f"{name}: p95 (eV)", round(q(x), 4), "floor_groups.csv")
            run.check("F02", f"{name}: 95th percentile is well determined (bootstrap 95% interval narrower "
                      f"than {CI_WIDTH_OK:g} eV or upper end within x{CI_UPPER_RATIO_OK:g} of {q(x):.4f})",
                      well_determined(q(x), ci), observed=f"[{ci[0]:.3f}, {ci[1]:.3f}] eV",
                      source=f"{N_BOOT} resamples, seed {SEED}", soft=True)
        pw = np.array([d for L in variants["B_same_formula_and_spg"]["pairwise_eV"] for d in L])
        summary["D_pairwise_of_B"] = dict(n_pairs=int(len(pw)), p95=q(pw), max=float(pw.max()))
        run.info("F01", f"D_pairwise_of_B: n pairs={len(pw)} p95={q(pw):.4f} eV")
        run.value("D_pairwise_of_B: p95 (eV)", round(q(pw), 4), "floor_groups.csv")

        bad = G[~G["structurally_consistent"]].sort_values("spread_eV", ascending=False)
        for _, r in bad.iterrows():
            run.info("F03", f"group {r['mp_id']} members differ in formula or space group",
                     observed=f"formulas {r['formulas']} spg {r['spg']} gaps {r['gaps_eV']} spread {r['spread_eV']:.3f}")
        sets_tail = G[G["spread_eV"] >= tau_pub - 1e-9]
        nonrep = sets_tail[~sets_tail["structurally_consistent"]]
        run.check("F04", "the screening criterion is set by repeat calculations of one compound and structure",
                  nonrep.empty, observed=f"{len(nonrep)} of {len(sets_tail)} groups at or above tau differ: "
                  + ", ".join(nonrep["mp_id"]), source="floor_groups.csv", soft=True)
        a95, b95 = summary["A_as_published"]["p95"], summary["B_same_formula_and_spg"]["p95"]
        run.check("F05", "tau is stable when groups of different structures are removed (within 25%)",
                  abs(a95 - b95) <= 0.25 * a95, observed=f"A {a95:.4f} eV -> B {b95:.4f} eV",
                  source="floor_groups.csv", soft=True)

        run.stage("4. partition of the screened residuals over tau")
        d = c2["delta_gap"].to_numpy(float)
        run.check("P01", "screened set size equals 353", len(d) == ARTICLE_SCREENED,
                  observed=len(d), expected=ARTICLE_SCREENED, source="c2db_match_353.csv", gate=True)
        sweep = pd.DataFrame([dict(tau_eV=t, anomalous=int((d < -t).sum()),
                                   within=int((np.abs(d) <= t).sum()),
                                   conventional=int((d > t).sum())) for t in TAU_GRID])
        run.check("P02", "every row of the sweep adds up to the screened set",
                  bool((sweep[["anomalous", "within", "conventional"]].sum(axis=1) == len(d)).all()),
                  observed=len(sweep), source="partition_sweep.csv")
        n_in, n_an = int((np.abs(d) <= tau_pub).sum()), int((d < -tau_pub).sum())
        run.check("P03", "residuals inside the screening criterion (article: 238 of 353)", n_in == ARTICLE_WITHIN,
                  observed=n_in, expected=ARTICLE_WITHIN, source="delta_gap at tau")
        run.check("P04", "anomalous residuals at the screening criterion (article: 33)", n_an == ARTICLE_CANDIDATES,
                  observed=n_an, expected=ARTICLE_CANDIDATES, source="delta_gap at tau")
        for t in (b95, summary["D_pairwise_of_B"]["p95"]):
            part = dict(anomalous=int((d < -t).sum()), within=int((np.abs(d) <= t).sum()),
                        conventional=int((d > t).sum()))
            run.info("P05", f"partition at tau = {t:.4f} eV", observed=part)
            run.value(f"partition at tau={t:.4f}", part, "c2db_match_353.csv:delta_gap")

        run.stage("5. between-workflow agreement of monolayer gaps (JARVIS optB88vdW vs C2DB PBE)")
        need = {"jarvis_gap_2d", "c2db_gap_pbe", "match_tier", "n_exact", "delta_gap"}
        run.check("W00", "C2DB cross-check file has the columns this step needs", need <= set(c2.columns),
                  observed=sorted(need - set(c2.columns)) or "all present", gate=True)
        gapped = (c2["jarvis_gap_2d"] > 0) & (c2["c2db_gap_pbe"] > 0)
        rules = {
            "exact_one_to_one (source of record)": (c2["match_tier"] == "exact") & (c2["n_exact"] == 1),
            "exact_plus_lattice (sensitivity)": c2["match_tier"].isin(["exact", "lattice"]),
        }
        agree, keep = {}, []
        for rname, sel in rules.items():
            m = c2[sel & gapped].copy()
            m["diff_eV"] = m["jarvis_gap_2d"] - m["c2db_gap_pbe"]
            m["rule"] = rname
            keep.append(m)
            for lab, sub in (("all", m), ("outside_published_tail", m[m["delta_gap"] >= -tau_pub])):
                a = sub["diff_eV"].abs()
                key = f"{rname} | {lab}"
                agree[key] = dict(n=int(len(sub)), median_signed=float(sub["diff_eV"].median()),
                                  median_abs=float(a.median()), p90_abs=float(a.quantile(.9)),
                                  p95_abs=float(a.quantile(.95)))
                run.info("W01", f"{key}", observed=f"n={agree[key]['n']} median|d|={agree[key]['median_abs']:.3f} "
                         f"p95|d|={agree[key]['p95_abs']:.3f} eV", source="c2db_match_353.csv")
                run.value(f"JARVIS-C2DB |diff| p95, {key}", round(agree[key]["p95_abs"], 3),
                          "c2db_match_353.csv")
        summary["between_workflow_monolayer_agreement"] = agree
        rec = agree["exact_one_to_one (source of record) | outside_published_tail"]
        run.check("W02", "between-workflow scale (rule of record) is computed on a usable sample (n >= 100)",
                  rec["n"] >= 100, observed=rec["n"], expected=">= 100", soft=True)

        run.stage("6. write and read back")
        G.assign(pairwise_eV=G["pairwise_eV"].map(lambda L: ";".join(f"{v:.3f}" for v in L))) \
         .to_csv(run.out / "floor_groups.csv", index=False)
        sweep.to_csv(run.out / "partition_sweep.csv", index=False)
        pd.concat(keep).to_csv(run.out / "c2db_agreement.csv", index=False)
        (run.out / "floor_summary.json").write_text(json.dumps(summary, indent=2, default=float))
        back = (len(pd.read_csv(run.out / "floor_groups.csv")), len(pd.read_csv(run.out / "partition_sweep.csv")))
        run.check("O01", "output files read back with the expected row counts", back == (len(G), len(sweep)),
                  observed=back, expected=(len(G), len(sweep)), source=str(run.out))

        run.say("\nGROUPS THAT SET THE TAIL OF THE SPREAD DISTRIBUTION")
        run.say(G.sort_values("spread_eV", ascending=False).head(6)
                [["mp_id", "jids", "formulas", "spg", "encut", "gaps_eV", "spread_eV",
                  "structurally_consistent"]].to_string(index=False))
        run.say("\nPERCENTILE UNDER EACH RULE")
        tab = pd.DataFrame({k: v for k, v in summary.items() if k[:2] in ("A_", "B_", "C_")}).T
        run.say(tab[["n_groups", "frac_zero", "p90", "p95", "max", "p95_boot95"]].to_string())
        run.say(f"D, pairwise differences within B: {summary['D_pairwise_of_B']}")
        run.say("\nPARTITION OF THE SCREENED SET OVER TAU")
        run.say(sweep.to_string(index=False))
        run.say("\nBETWEEN-WORKFLOW AGREEMENT OF MONOLAYER GAPS")
        run.say(pd.DataFrame(agree).T.round(3).to_string())
        run.result = (summary, sweep, G)
    return run


if __name__ == "__main__":
    main()
