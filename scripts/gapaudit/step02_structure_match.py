"""Step 02  Are the duplicate groups behind tau repeat calculations of one structure?

Two entries are the same structure when pymatgen's StructureMatcher, at its default tolerances
(ltol 0.2, stol 0.3, angle_tol 5 deg, primitive_cell=True, scale=True), fits one onto the other.
A group is a repeat group when every pair of its members fits.
  E  repeat groups among the 42 with differing settings
  F  E, all pairwise differences (the footing of a residual)

Before any structure is used, every member's formula, space group, gap, plane-wave cutoff and
k-length is compared with data/raw/dft_3d_subset.parquet. Any disagreement stops the run.

Inputs
  data/raw/dft_3d_subset.parquet, dft_2d and dft_3d (figshare 38521268 and 64391379),
  data/processed/dataset_v1_manifest.json, data/processed/noise_floor.json,
  data/c2db/c2db_match_353.csv
Outputs: output/02_structure_match/
  pair_matches.csv, group_verdicts.csv, floor_rule_E.json
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

from . import pairing as R
from .env import Run, cache_dir, project_root, sha256
from .step01_screening_criterion import CI_UPPER_RATIO_OK, CI_WIDTH_OK, ARTICLE_SCREENED, boot_ci, q, read_2d, well_determined

SEED = 20261114
MATCHER = dict(ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=True, scale=True)
COMPARE = ["formula", "spg_number", "optb88vdw_bandgap", "encut", "kpoint_length_unit"]
MAGNETIC_MUB = 0.5   # |magmom_outcar| above which a member is reported as magnetic


def load_dft3d(proj, run):
    from jarvis.db.figshare import data
    store = cache_dir(proj) / "jarvis_figshare"
    store.mkdir(parents=True, exist_ok=True)
    rows = data("dft_3d", store_dir=str(store))
    zips = sorted(store.glob("*dft_3d*.zip"))
    run.check("S00", "jarvis-tools left a dft_3d archive in the cache folder", bool(zips), observed=len(zips),
              source=str(store), gate=True)
    for z in zips:
        run.read(z, "S00")
    return pd.DataFrame(rows), [z.name for z in zips]


def to_structure(atoms_dict):
    from jarvis.core.atoms import Atoms
    return Atoms.from_dict(atoms_dict).pymatgen_converter()


def _mag(v):
    try:
        return abs(float(v))
    except (TypeError, ValueError):
        return float("nan")


def main(override_root: str | None = None, read_2d_fn=read_2d, load_dft3d_fn=load_dft3d):
    from pymatgen.analysis.structure_matcher import StructureMatcher

    proj = project_root(override_root)
    with Run(proj, "02_structure_match", "step 02") as run:
        rng = np.random.default_rng(SEED)

        run.stage("1. inputs")
        frozen = R.coerce_3d(pd.read_parquet(run.read(proj / "data/raw/dft_3d_subset.parquet", "I01")))
        d2 = read_2d_fn(proj)
        run.info("I02", "dft_2d table (figshare 38521268) read through jarvis-tools", observed=f"{len(d2)} rows")
        manifest = json.loads(run.read(proj / "data/processed/dataset_v1_manifest.json", "I03").read_text())
        published = json.loads(run.read(proj / "data/processed/noise_floor.json", "I04").read_text())
        c2 = pd.read_csv(run.read(proj / "data/c2db/c2db_match_353.csv", "I05"))

        run.stage("2. rebuild the 42 groups (gating)")
        parents, n_mp = R.mp_parents(d2)
        cand, dups, spread, indep = R.duplicate_groups(frozen, parents)
        checks = R.check_against_manifest(run, manifest, n_mp, cand, spread, indep, published)
        members = dups[dups["reference_str"].isin(indep)].copy()
        run.info("G09", "member entries in the setting-differing groups", observed=len(members))

        run.stage("3. dft_3d with atoms, checked against the frozen snapshot (gating)")
        full, zipnames = load_dft3d_fn(proj, run)
        run.value("dft_3d archive used", zipnames, "jarvis_figshare")
        run.check("S01", "downloaded dft_3d has the row count of the frozen snapshot",
                  len(full) == manifest["counts"]["dft_3d_rows"], observed=len(full),
                  expected=manifest["counts"]["dft_3d_rows"], source="dataset_v1_manifest.json", gate=True)
        full = full[full["jid"].isin(members["jid"])].copy()
        fullc = R.coerce_3d(full[["jid"] + COMPARE].copy())
        chk = members[["jid"] + COMPARE].merge(fullc, on="jid", suffixes=("_frozen", "_now"))
        run.check("S02", "every group member is present in the downloaded dft_3d", len(chk) == len(members),
                  observed=len(chk), expected=len(members), gate=True)
        for col in COMPARE:
            a, b = chk[f"{col}_frozen"], chk[f"{col}_now"]
            same = (a.astype(str) == b.astype(str)) if col == "formula" else np.isclose(
                a.astype(float), b.astype(float), atol=1e-9, equal_nan=True)
            diff = chk.loc[~np.asarray(same), "jid"].tolist()
            run.check("S03", f"member field '{col}' identical in the download and the frozen snapshot",
                      not diff, observed=f"{len(diff)} differ" + (f": {diff[:5]}" if diff else ""),
                      source="dft_3d_subset.parquet vs download", gate=True)

        run.stage("4. structure matching of every pair in every group")
        sm = StructureMatcher(**MATCHER)
        atoms = dict(zip(full["jid"], full["atoms"]))
        extra = full.set_index("jid")
        pairs, verdicts = [], []
        for ref, g in members.groupby("reference_str"):
            jids = g["jid"].tolist()
            gi = g.set_index("jid")
            st = {j: to_structure(atoms[j]) for j in jids}
            fits = []
            for a, b in combinations(jids, 2):
                fit = bool(sm.fit(st[a], st[b]))
                rms = sm.get_rms_dist(st[a], st[b]) if fit else None
                ga, gb = float(gi.loc[a, "optb88vdw_bandgap"]), float(gi.loc[b, "optb88vdw_bandgap"])
                pairs.append(dict(
                    mp_id=ref, jid_a=a, jid_b=b,
                    formula_a=st[a].composition.reduced_formula, formula_b=st[b].composition.reduced_formula,
                    spg_a=int(gi.loc[a, "spg_number"]), spg_b=int(gi.loc[b, "spg_number"]),
                    vol_per_atom_a=st[a].volume / len(st[a]), vol_per_atom_b=st[b].volume / len(st[b]),
                    magmom_outcar_a=extra.loc[a].get("magmom_outcar"),
                    magmom_outcar_b=extra.loc[b].get("magmom_outcar"),
                    encut_a=float(gi.loc[a, "encut"]), encut_b=float(gi.loc[b, "encut"]),
                    gap_a=ga, gap_b=gb, abs_gap_diff=abs(ga - gb),
                    structure_match=fit, rms_norm=None if rms is None else float(rms[0]),
                ))
                fits.append(fit)
            gaps = g["optb88vdw_bandgap"].to_numpy(float)
            sp = float(np.nanmax(gaps) - np.nanmin(gaps))
            verdicts.append(dict(mp_id=ref, n_members=len(jids), all_pairs_match=all(fits),
                                 spread_eV=sp, dropped_by_spread_rule=sp > R.PARENT_DROP_SPREAD))
            run.info("M01", f"{ref}: {'repeat group' if all(fits) else 'NOT the same structure'}",
                     observed=f"{len(jids)} members, {sum(fits)}/{len(fits)} pairs match, spread {sp:.3f} eV")
        P, V = pd.DataFrame(pairs), pd.DataFrame(verdicts)
        run.check("M02", "every group was compared", len(V) == len(indep), observed=len(V),
                  expected=len(indep), gate=True)

        run.stage("5. what the matching says about the screening criterion")
        tau_pub = checks["tau_published_reproduced"]
        E = V[V["all_pairs_match"]]
        top = V[V["spread_eV"] >= tau_pub - 1e-9]
        top_nonrep = top[~top["all_pairs_match"]]
        run.check("M03", "groups at or above the tau are repeat calculations of one structure",
                  top_nonrep.empty, observed=f"{len(top_nonrep)} of {len(top)} are not: "
                  + ", ".join(top_nonrep["mp_id"]), source="group_verdicts.csv", soft=True)
        for ref in V.loc[~V["all_pairs_match"], "mp_id"]:
            sub = P[P["mp_id"] == ref]
            mags = [m for m in pd.concat([sub["magmom_outcar_a"], sub["magmom_outcar_b"]]).map(_mag) if m == m]
            run.info("M04", f"non-repeat group {ref}",
                     observed=f"formulas {sorted(set(sub['formula_a']) | set(sub['formula_b']))} spg "
                     f"{sorted(set(sub['spg_a']) | set(sub['spg_b']))} gaps {sorted(set(sub['gap_a']) | set(sub['gap_b']))}"
                     + (f"; max |magmom| {max(mags):.2f} muB" if mags else ""))
            if mags and max(mags) > MAGNETIC_MUB:
                run.warn("M05", f"non-repeat group {ref} has a magnetic member, so its spread mixes structure "
                         "and magnetic state", observed=f"max |magmom_outcar| {max(mags):.2f} muB")
        drop = V[V["dropped_by_spread_rule"]]
        for _, r in drop.iterrows():
            sub = P[P["mp_id"] == r["mp_id"]]
            same_settings = bool(((sub["encut_a"] == sub["encut_b"])).all())
            if r["all_pairs_match"]:
                run.warn("M06", f"the spread rule dropped {r['mp_id']}, but its members "
                         "are the same structure", observed=f"spread {r['spread_eV']:.3f} eV, rms "
                         f"{sub['rms_norm'].max():.3f}, same ENCUT: {same_settings}", source="pair_matches.csv")
            else:
                run.passed("M06", f"the spread rule dropped {r['mp_id']}; its members differ in structure",
                           observed=f"spread {r['spread_eV']:.3f} eV", source="pair_matches.csv")

        xE = E["spread_eV"].to_numpy(float)
        xF = P.loc[P["mp_id"].isin(E["mp_id"]), "abs_gap_diff"].to_numpy(float)
        d = c2["delta_gap"].to_numpy(float)
        run.check("P01", "screened set size equals 353", len(d) == ARTICLE_SCREENED,
                  observed=len(d), expected=ARTICLE_SCREENED, gate=True)
        out = dict(
            matcher=MATCHER,
            groups_total=int(len(V)), repeat_groups=int(len(E)),
            non_repeat_groups=V.loc[~V["all_pairs_match"], "mp_id"].tolist(),
            groups_dropped_by_spread_rule=drop[["mp_id", "all_pairs_match", "spread_eV"]].to_dict("records"),
            E_p90=q(xE, 0.90), E_p95=q(xE), E_max=float(xE.max()), E_frac_zero=float((xE == 0).mean()),
            E_p95_boot95=boot_ci(xE, rng),
            F_n_pairs=int(len(xF)), F_p95=q(xF), F_max=float(xF.max()),
        )
        ci = out["E_p95_boot95"]
        run.info("E01", f"rule E (repeat groups): n={len(xE)} p95={out['E_p95']:.4f} eV max={out['E_max']:.3f} eV",
                 observed=f"bootstrap 95% [{ci[0]:.3f}, {ci[1]:.3f}]")
        run.check("E02", f"rule E 95th percentile is well determined (bootstrap 95% interval narrower than "
                  f"{CI_WIDTH_OK:g} eV or upper end within x{CI_UPPER_RATIO_OK:g} of {out['E_p95']:.4f})",
                  well_determined(out["E_p95"], ci), observed=f"[{ci[0]:.3f}, {ci[1]:.3f}] eV",
                  source=f"seed {SEED}", soft=True)
        run.info("E03", f"rule F (pairwise within E): n={len(xF)} p95={out['F_p95']:.4f} eV max={out['F_max']:.3f} eV")
        for t_name in ("E_p95", "F_p95"):
            t = out[t_name]
            part = dict(anomalous=int((d < -t).sum()), within=int((np.abs(d) <= t).sum()),
                        conventional=int((d > t).sum()))
            out[f"partition_at_{t_name}"] = part
            run.check("E04", f"partition at {t_name} = {t:.4f} eV adds up to the screened set",
                      sum(part.values()) == len(d), observed=part)
            run.value(f"partition_at_{t_name}", part, "c2db_match_353.csv:delta_gap")
        for k in ("groups_total", "repeat_groups", "E_p95", "E_max", "F_n_pairs", "F_p95"):
            v = out[k]
            run.value(k, round(v, 4) if isinstance(v, float) else v, "pair_matches.csv / group_verdicts.csv")
        run.value("E_p95_boot95", [round(x, 4) for x in ci], "group_verdicts.csv")
        run.value("non-repeat groups", out["non_repeat_groups"], "group_verdicts.csv")

        run.stage("6. write and read back")
        P.to_csv(run.out / "pair_matches.csv", index=False)
        V.to_csv(run.out / "group_verdicts.csv", index=False)
        (run.out / "floor_rule_E.json").write_text(json.dumps(out, indent=2, default=str))
        back = (len(pd.read_csv(run.out / "pair_matches.csv")), len(pd.read_csv(run.out / "group_verdicts.csv")))
        run.check("O01", "output files read back with the expected row counts", back == (len(P), len(V)),
                  observed=back, expected=(len(P), len(V)), source=str(run.out))

        run.say("\nGROUPS WHOSE MEMBERS ARE NOT THE SAME STRUCTURE")
        run.say(P[~P["structure_match"]][["mp_id", "jid_a", "jid_b", "formula_a", "formula_b",
                                          "spg_a", "spg_b", "gap_a", "gap_b"]].to_string(index=False))
        run.say("\nTHE GROUPS DROPPED BY THE 0.1 eV SPREAD RULE")
        run.say(P[P["mp_id"].isin(drop["mp_id"])]
                [["mp_id", "formula_a", "formula_b", "spg_a", "spg_b", "vol_per_atom_a", "vol_per_atom_b",
                  "magmom_outcar_a", "magmom_outcar_b", "gap_a", "gap_b", "structure_match", "rms_norm"]]
                .round(3).to_string(index=False))
        run.result = (out, P, V)
    return run


if __name__ == "__main__":
    main()
