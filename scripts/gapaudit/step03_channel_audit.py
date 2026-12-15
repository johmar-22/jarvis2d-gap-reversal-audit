"""Step 03  Spin-channel test of every screened pair and of the duplicate groups behind tau.

Reads the DFT-SCF archive of the monolayer and of the parent for all 353 screened pairs, and of
the 88 entries in the 42 duplicate groups. It answers three questions:

  1. Validation. Does the parser reproduce the occupied-band table and the audit counts
     (21 / 29 / 50 / 20, 16 of 20 against 1 of 29, p = 2.2e-8)? Both are gating.
  2. Population. How often do the channels disagree as a function of the stored residual, and how
     many pairs stay anomalous after the correction, at every tau?
  3. Duplicates. Is the 2.53 eV repeat discrepancy of ZnWO4 (mp-561591, identical settings) itself a
     channel defect, and what is the repeat-calculation percentile once defects are corrected?

Rules: defect = zero-moment archive whose channel gaps differ by more than SPLIT_THRESHOLD = 0.05 eV.
Corrected gap = higher channel for a defective archive, the recomputed stored gap otherwise.
Interval of the residual = [gap2d_lo - gap3d_hi, gap2d_hi - gap3d_lo]. A pair is usable when both
archives parse, have zero moment, form a gap and reproduce the stored gap to 0.02 eV, and the pair
is not one of the five struck by the structural audit.

Inputs
  data/c2db/c2db_match_353.csv, data/channel_audit/spin_channel_pairs.csv,
  data/channel_audit/occupied_bands_moments.csv, data/processed/noise_floor.json,
  dft_2d and dft_3d (figshare), data/raw/dft_3d_subset.parquet,
  data/processed/dataset_v1_manifest.json, results/02_structure_match/group_verdicts.csv
Archives: about 2 GB, downloaded from JARVIS to .cache/jarvis_archives/. The parsed result of each
  archive, with the SHA-256 of its zip, is kept in .cache/jarvis_archives/DFT-SCF_parsed/, so a rerun
  resumes where it stopped.
Outputs: output/03_channel_audit/
  archives.csv, pairs.csv, defect_rate_by_residual.csv, corrected_partition_sweep.csv,
  band_between_tau_and_0p1.csv, duplicate_groups.csv, summary.json
"""
from __future__ import annotations

import json
import pathlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import archive as AR
from . import pairing as R
from .env import Run, cache_dir, project_root
from .step01_screening_criterion import ARTICLE_SCREENED, boot_ci, q, read_2d, well_determined
from .step02_structure_match import load_dft3d

SEED = 20261114
WORKERS = 8
# rules, and the values printed in the article that they reproduce
STRUCTURAL_EXCLUDE_FORMULAS = ["MgAl2S3", "Ge2Te", "K2PdO2", "CdS", "VCl2O"]
ANCHORS = {"JVASP-20007": 4.245, "JVASP-170": 5.641, "JVASP-14432": 1.499, "JVASP-12038": 5.168}
ARTICLE_FUNNEL = {"tail_gated": 21, "control_gated": 29, "parents_gated": 50, "tail_after_structural": 20,
             "tail_defective": 16, "control_defective": 1}
ARTICLE_P = "2.2e-08"
SOURCE_AGREE_TOL = 0.002
S10_TOL = 1e-3
TAU_GRID = (0.072, 0.085, 0.10, 0.20, 0.30, 0.40, 0.48, 0.5317, 0.60, 0.674, 0.678, 0.70, 0.80)
DEFECT_FIX_OK = 0.10   # eV; a corrected repeat spread below the 0.1 eV parent-resolution rule counts as explained
GROSS_REPEAT_FAILURE = 0.50   # eV; a repeat discrepancy this large is reported as a gross failure


def cp_ci(k, n):
    from scipy.stats import binomtest
    if n == 0:
        return (float("nan"), float("nan"))
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return (float(ci.low), float(ci.high))


def fisher_greater(a, n1, b, n2):
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a, n1 - a], [b, n2 - b]], alternative="greater")[1])


def corrected(rec):
    """Higher channel if defective, recomputed stored gap otherwise."""
    if rec.get("split") is not None and rec["split"] > AR.SPLIT_THRESHOLD:
        return rec["gap_hi"]
    return rec.get("E_pub_recomputed")


def main(override_root: str | None = None, read_2d_fn=read_2d, load_dft3d_fn=load_dft3d, workers=WORKERS,
         zip_dir: str | None = None):
    proj = project_root(override_root)
    with Run(proj, "03_channel_audit", "step 03") as run:
        rng = np.random.default_rng(SEED)

        run.stage("1. inputs")
        c2 = pd.read_csv(run.read(proj / "data/c2db/c2db_match_353.csv", "I01"))
        aud = pd.read_csv(run.read(proj / "data/channel_audit/spin_channel_pairs.csv", "I02"))
        s10 = pd.read_csv(run.read(proj / "data/channel_audit/occupied_bands_moments.csv", "I03"))
        published = json.loads(run.read(proj / "data/processed/noise_floor.json", "I04").read_text())
        manifest = json.loads(run.read(proj / "data/processed/dataset_v1_manifest.json", "I05").read_text())
        d3s = R.coerce_3d(pd.read_parquet(run.read(proj / "data/raw/dft_3d_subset.parquet", "I06")))
        d2 = read_2d_fn(proj)
        run.info("I07", "dft_2d table (figshare 38521268) read through jarvis-tools", observed=f"{len(d2)} rows")
        full3, zipnames = load_dft3d_fn(proj, run)
        tau = float(published["independent_setting_groups"]["p95"])
        run.check("I08", "screened set has 353 pairs", len(c2) == ARTICLE_SCREENED,
                  observed=len(c2), expected=ARTICLE_SCREENED, gate=True)

        run.stage("2. stored gaps and archive links (gating anchors)")
        g2 = dict(zip(d2["jid"], R.to_num(d2["optb88vdw_bandgap"])))
        g3 = dict(zip(d3s["jid"], d3s["optb88vdw_bandgap"]))
        stored = {**g3, **g2}
        for j, want in ANCHORS.items():
            got = stored.get(j)
            run.check("A01", f"stored gap anchor {j} (article {want})",
                      got is not None and abs(got - want) <= 0.01, observed=got, expected=want,
                      source="dft_2d.pkl / dft_3d_subset.parquet", gate=True)
        dis = []
        for side, col in (("jid_2d", "2d_stored"), ("jid_3d", "3d_stored")):
            for j, g in zip(aud[side], pd.to_numeric(aud[col], errors="coerce")):
                if np.isfinite(g) and j in stored and abs(stored[j] - g) > SOURCE_AGREE_TOL:
                    dis.append(f"{j} {g} vs {stored[j]}")
        run.check("A02", "stored gaps in the frozen snapshots equal those in the audit file",
                  not dis, observed=f"{len(dis)} differ" + (f": {dis[:4]}" if dis else ""),
                  expected=0, source="spin_channel_pairs.csv")
        url = {j: AR.archive_url(rf) for j, rf in zip(d2["jid"], d2["raw_files"])}
        want3 = set(c2["jid_3d"]) | set(d3s["jid"])
        url.update({j: AR.archive_url(rf) for j, rf in zip(full3["jid"], full3["raw_files"]) if j in want3})

        run.stage("3. duplicate groups (gating) and the structure verdicts of step 02")
        parents, n_mp = R.mp_parents(d2)
        cand, dups, spread, indep = R.duplicate_groups(d3s, parents)
        R.check_against_manifest(run, manifest, n_mp, cand, spread, indep, published)
        members = dups[dups["reference_str"].isin(indep)][["reference_str", "jid", "formula",
                                                           "optb88vdw_bandgap", "encut"]].copy()
        verdicts = pd.read_csv(run.read(proj / "results/02_structure_match/group_verdicts.csv", "I09"))

        run.stage("4. archives: fetch once, then parse")
        parsed_dir = cache_dir(proj) / "jarvis_archives" / f"{AR.KIND}_parsed"
        zip_dirs = [pathlib.Path(zip_dir) if zip_dir else cache_dir(proj) / "jarvis_archives" / AR.KIND]
        jids = sorted(set(c2["jid_2d"]) | set(c2["jid_3d"]) | set(members["jid"]) | set(s10["jid"]))
        n_parsed = sum((parsed_dir / f"{j}.json").is_file() for j in jids)
        run.info("K00", "archives needed / parsed records already cached", observed=f"{len(jids)} / {n_parsed}",
                 source=f"{parsed_dir}; zips go to {zip_dirs[0]}")
        recs = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(AR.audit_one, j, url.get(j), zip_dirs, parsed_dir, stored.get(j)): j for j in jids}
            for i, f in enumerate(as_completed(futs), 1):
                j = futs[f]
                try:
                    recs[j] = f.result()
                except Exception as e:                                  # noqa: BLE001
                    recs[j] = {"jid": j, "verdict": "no archive", "archive_status": f"error {type(e).__name__}: {e}"}
                if i % 50 == 0 or i == len(futs):
                    run.say(f"  archives {i} of {len(futs)}")
        A = pd.DataFrame(recs.values())
        st = A["archive_status"].astype(str).str.split(" (", regex=False).str[0].value_counts().to_dict()
        run.info("K01", "archive status", observed=st)
        failed = A[A["archive_status"].astype(str).str.startswith(("download failed", "error"))]
        run.check("K02", "every listed archive was obtained", failed.empty,
                  observed=f"{len(failed)} failed" + (f": {', '.join(failed['jid'][:8])}" if len(failed) else "")
                  + " (rerun the task to retry; finished archives are kept)", expected=0, soft=True)
        A["gate_ok"], A["gate_reason"] = zip(*[AR.gate(r) for r in A.to_dict("records")])
        A.drop(columns=["eig"], errors="ignore").to_csv(run.out / "archives.csv", index=False)
        rec = recs                     # the original records: None stays None

        run.stage("5. validation against Table S10 and the audit counts (gating)")
        bad = []
        for _, s in s10.iterrows():
            r = rec.get(s["jid"], {})
            for col in ("E_spin1", "E_spin2", "split"):
                a, b = pd.to_numeric(s[col], errors="coerce"), r.get(col)
                same = (pd.isna(a) and AR.missing(b)) or (not pd.isna(a) and not AR.missing(b) and abs(a - b) <= S10_TOL)
                if not same:
                    bad.append(f"{s['jid']} {col} S10={a} here={b}")
            for col in ("N_up", "N_dn"):
                a, b = pd.to_numeric(s[col], errors="coerce"), r.get(col)
                same = (pd.isna(a) and AR.missing(b)) or (not pd.isna(a) and not AR.missing(b) and a == b)
                if not same:
                    bad.append(f"{s['jid']} {col} S10={a} here={b}")
            if str(s["verdict"]) != str(r.get("verdict")):
                bad.append(f"{s['jid']} verdict S10='{s['verdict']}' here='{r.get('verdict')}'")
        run.check("V01", f"all {len(s10)} Table S10 archives reproduce (channel gaps, split to {S10_TOL:g} eV, "
                  "occupied counts, verdict)", not bad, observed=f"{len(bad)} mismatches" +
                  (f": {bad[:5]}" if bad else ""), expected=0, source="occupied_bands_moments.csv", gate=True)

        cc = []
        for _, a in aud.iterrows():
            for side, col, key in (("jid_2d", "2d_split", "split"), ("jid_2d", "2d_published", "E_pub_recomputed"),
                                   ("jid_3d", "3d_split", "split")):
                v = pd.to_numeric(a[col], errors="coerce")
                r = rec.get(a[side], {}).get(key)
                if np.isfinite(v) and not AR.missing(r) and abs(v - r) > 1e-3:
                    cc.append(f"{a[side]} {col} {v} vs {r:.4f}")
        run.check("V02", "audit file reproduced (monolayer split and gap, parent split)", not cc,
                  observed=f"{len(cc)} differ" + (f": {cc[:4]}" if cc else ""), expected=0,
                  source="spin_channel_pairs.csv")

        grp = aud["group"].map({"anomalous tail": "tail", "control": "control"})
        rows = []
        for (_, a), g in zip(aud.iterrows(), grp):
            m_ok, m_why = AR.gate(rec.get(a["jid_2d"]))
            p_ok, p_why = AR.gate(rec.get(a["jid_3d"]))
            rows.append(dict(jid_2d=a["jid_2d"], jid_3d=a["jid_3d"], formula=a["formula"], group=g,
                             mono_ok=m_ok, mono_reason=m_why, parent_ok=p_ok, parent_reason=p_why,
                             passes=m_ok and p_ok))
        Gm = pd.DataFrame(rows)
        Gm["struck"] = Gm["formula"].astype(str).str.replace(r"\s+", "", regex=True).isin(STRUCTURAL_EXCLUDE_FORMULAS)
        got = {"tail_gated": int(((Gm.group == "tail") & Gm.passes).sum()),
               "control_gated": int(((Gm.group == "control") & Gm.passes).sum()),
               "parents_gated": int(Gm.passes.sum())}
        got["tail_after_structural"] = int(((Gm.group == "tail") & Gm.passes & ~Gm.struck).sum())
        ok_rows = Gm[Gm.passes & ~Gm.struck]
        spl = ok_rows["jid_2d"].map(lambda j: rec[j].get("split"))
        got["tail_defective"] = int(((ok_rows.group == "tail") & (spl > AR.SPLIT_THRESHOLD)).sum())
        got["control_defective"] = int(((ok_rows.group == "control") & (spl > AR.SPLIT_THRESHOLD)).sum())
        for k, v in ARTICLE_FUNNEL.items():
            run.check("V03", f"audit counts reproduced: {k}", got[k] == v, observed=got[k], expected=v,
                      source="spin_channel_pairs.csv groups + fresh archives", gate=True)
        nt = int((ok_rows.group == "tail").sum())
        nc = int((ok_rows.group == "control").sum())
        p = fisher_greater(got["tail_defective"], nt, got["control_defective"], nc)
        run.check("V04", "one-sided Fisher p is 2.2e-8", f"{p:.1e}" == ARTICLE_P,
                  observed=f"{p:.4g}", expected=ARTICLE_P, gate=True)

        run.stage("6. all 353 pairs")
        P = c2[["jid_2d", "jid_3d", "formula", "delta_gap"]].copy()
        for side, j in (("2d", "jid_2d"), ("3d", "jid_3d")):
            rr = P[j].map(lambda x: rec.get(x, {}))
            P[f"{side}_ok"], P[f"{side}_reason"] = zip(*[AR.gate(r) for r in rr])
            for k in ("split", "gap_lo", "gap_hi", "E_pub_recomputed", "verdict", "ispin"):
                P[f"{side}_{k}"] = rr.map(lambda r: r.get(k))
            P[f"{side}_corr"] = rr.map(corrected)
        P["struck"] = P["formula"].astype(str).isin(STRUCTURAL_EXCLUDE_FORMULAS)
        P["usable"] = P["2d_ok"] & P["3d_ok"] & ~P["struck"]
        P["defect_2d"] = P["2d_split"].astype(float) > AR.SPLIT_THRESHOLD
        P["defect_3d"] = P["3d_split"].astype(float) > AR.SPLIT_THRESHOLD
        P["delta_corr"] = P["2d_corr"].astype(float) - P["3d_corr"].astype(float)
        P["delta_lo"] = P["2d_gap_lo"].astype(float) - P["3d_gap_hi"].astype(float)
        P["delta_hi"] = P["2d_gap_hi"].astype(float) - P["3d_gap_lo"].astype(float)
        P["recomputed_delta"] = P["2d_E_pub_recomputed"].astype(float) - P["3d_E_pub_recomputed"].astype(float)
        P.to_csv(run.out / "pairs.csv", index=False)
        U = P[P.usable].copy()
        dev = (U["recomputed_delta"] - U["delta_gap"]).abs().max()
        run.check("P01", "for every usable pair the archives reproduce the stored residual (to 0.04 eV)",
                  bool(dev <= 2 * AR.STORED_GAP_TOL), observed=f"max |dev| {dev:.4f} eV", source="pairs.csv")
        neg = P[P.delta_gap < 0]
        run.info("P02", "pairs usable in the population analysis", observed=f"{len(U)} of {len(P)}; "
                 f"negative residuals {int(neg.usable.sum())} of {len(neg)}")
        why = neg[~neg.usable].apply(lambda r: "struck structurally" if r["struck"] else
                                     (f"monolayer: {r['2d_reason']}" if not r["2d_ok"] else f"parent: {r['3d_reason']}"),
                                     axis=1).value_counts().to_dict()
        run.warn("P03", "negative residuals that cannot enter the channel test, by reason", observed=why)

        run.stage("7. defect rate against the stored residual (rule: split > 0.05 eV)")
        edges = [-np.inf, -tau, -R.PARENT_DROP_SPREAD, R.PARENT_DROP_SPREAD, tau, np.inf]
        labels = [f"Delta < -{tau:.3f}", f"-{tau:.3f} to -0.1", "-0.1 to 0.1", f"0.1 to {tau:.3f}", f"Delta > {tau:.3f}"]
        U["bin"] = pd.cut(U["delta_gap"], edges, labels=labels, right=False)
        brow = []
        for lab in labels:
            s = U[U["bin"] == lab]
            k2, k3 = int(s.defect_2d.sum()), int(s.defect_3d.sum())
            lo, hi = cp_ci(k2, len(s))
            brow.append(dict(bin=lab, n=len(s), monolayer_defective=k2, rate=k2 / len(s) if len(s) else np.nan,
                             ci95_low=lo, ci95_high=hi, parent_defective=k3))
            run.info("B01", f"{lab}: monolayer defective {k2} of {len(s)}",
                     observed=f"{100 * k2 / max(len(s), 1):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]; parents defective {k3}")
        pd.DataFrame(brow).to_csv(run.out / "defect_rate_by_residual.csv", index=False)
        t_ = U[U.delta_gap < -tau]
        r_ = U[U.delta_gap >= -tau]
        pf = fisher_greater(int(t_.defect_2d.sum()), len(t_), int(r_.defect_2d.sum()), len(r_))
        run.check("B02", "full population: tail defect rate exceeds that of every other usable pair "
                  "(one-sided Fisher p < 0.01)", pf < 0.01 and t_.defect_2d.mean() > r_.defect_2d.mean(),
                  observed=f"tail {int(t_.defect_2d.sum())}/{len(t_)} vs rest {int(r_.defect_2d.sum())}/{len(r_)}, p={pf:.3g}",
                  source="pairs.csv", soft=True)
        k3 = int(U.defect_3d.sum())
        run.check("B03", "no usable parent archive carries the defect (article: 0 parents)", k3 == 0,
                  observed=f"{k3} of {len(U)}", expected=0, source="pairs.csv", soft=True)
        ispin1 = int((U["3d_ispin"] == 1).sum())
        run.info("B04", "usable parents run without spin polarization (the channel test cannot fail there)",
                 observed=f"{ispin1} of {len(U)}")
        from scipy.stats import beta
        n_sp = len(U) - ispin1
        k_sp = int((U.defect_3d & (U["3d_ispin"] == 2)).sum())
        run.info("B05", "spin-polarized usable parents with a channel defect",
                 observed=f"{k_sp} of {n_sp}; exact one-sided 97.5% upper bound "
                 f"{float(beta.ppf(0.975, k_sp + 1, n_sp - k_sp)):.3f}")
        cut = -R.PARENT_DROP_SPREAD
        a_, b_ = U[U.delta_gap < cut], U[U.delta_gap >= cut]
        pb = fisher_greater(int(a_.defect_2d.sum()), len(a_), int(b_.defect_2d.sum()), len(b_))
        run.info("B06", "without tau: residuals below -0.1 eV (the parent-resolution rule) against the rest",
                 observed=f"{int(a_.defect_2d.sum())}/{len(a_)} vs {int(b_.defect_2d.sum())}/{len(b_)}, "
                 f"one-sided Fisher p={pb:.3g}")

        run.stage("8. how many pairs stay anomalous after the correction, at every tau")
        sw = []
        for t in TAU_GRID:
            sw.append(dict(tau_eV=t, stored_anomalous=int((U.delta_gap < -t).sum()),
                           corrected_anomalous=int((U.delta_corr < -t).sum()),
                           anomalous_on_either_channel=int((U.delta_hi < -t).sum()),
                           dissolved=int(((U.delta_gap < -t) & (U.delta_corr >= -t)).sum()),
                           created=int(((U.delta_gap >= -t) & (U.delta_corr < -t)).sum())))
            r = sw[-1]
            run.info("C01", f"tau {t:.3f} eV", observed=f"stored {r['stored_anomalous']} -> corrected "
                     f"{r['corrected_anomalous']} (either channel {r['anomalous_on_either_channel']}; "
                     f"dissolved {r['dissolved']}, created {r['created']})")
        SW = pd.DataFrame(sw)
        SW.to_csv(run.out / "corrected_partition_sweep.csv", index=False)
        run.info("C02", "pairs that become anomalous only after correction (a defective parent raises "
                 "the parent gap and lowers Delta)", observed=f"{int(SW.created.max())} at most, over the tau grid")
        s1p = proj / "data/candidates/candidates_stage1.csv"
        if s1p.is_file():
            s1 = pd.read_csv(run.read(s1p, "I10"))
            arch = {"anomalous on either channel", "refuted by an independent gap",
                    "undetermined (inside the functional offset)"}
            want_set = set(s1.loc[s1["verdict_v4"].isin(arch), "jid_2d"])
            got_set = set(U.loc[U.delta_corr < -tau, "jid_2d"])
            run.check("C04", "pairs still anomalous after the correction at the tau are exactly the "
                      "Table S1 entries the archive leaves open (survivors, refuted by an independent gap, "
                      "undetermined inside the functional offset)", want_set == got_set,
                      observed=f"{len(got_set)} here, {len(want_set)} in Table S1; only here: "
                      f"{sorted(got_set - want_set)}; only in S1: {sorted(want_set - got_set)}",
                      source="candidates_stage1.csv verdict_v4", soft=True)
        else:
            run.warn("I10", "data/candidates/candidates_stage1.csv not found; C04 reconciliation skipped")
        band = P[(P.delta_gap < -R.PARENT_DROP_SPREAD) & (P.delta_gap >= -tau)].sort_values("delta_gap")
        band[["formula", "jid_2d", "jid_3d", "delta_gap", "usable", "2d_reason", "3d_reason", "2d_split",
              "3d_split", "delta_corr", "delta_lo", "delta_hi"]].to_csv(run.out / "band_between_tau_and_0p1.csv", index=False)
        bu = band[band.usable]
        run.info("C03", f"residuals between -{tau:.3f} and -0.1 eV",
                 observed=f"{len(band)} pairs, {len(bu)} usable, {int(bu.defect_2d.sum())} with a defective monolayer, "
                 f"{int((bu.delta_corr >= -R.PARENT_DROP_SPREAD).sum())} back inside +-0.1 eV once corrected")

        run.stage("9. the duplicate groups behind tau")
        members["split"] = members["jid"].map(lambda j: rec.get(j, {}).get("split"))
        members["verdict"] = members["jid"].map(lambda j: rec.get(j, {}).get("verdict"))
        members["gate_ok"], members["gate_reason"] = zip(*members["jid"].map(lambda j: AR.gate(rec.get(j))))
        # corrected gap only where the archive passes the gate; otherwise the stored gap is kept
        members["gap_corr"] = [corrected(rec[j]) if ok else g for j, ok, g in
                               zip(members["jid"], members["gate_ok"], members["optb88vdw_bandgap"])]
        members.to_csv(run.out / "duplicate_groups.csv", index=False)
        nd = members[members["split"].astype(float) > AR.SPLIT_THRESHOLD]
        run.info("D01", "duplicate-group members with a channel defect",
                 observed=f"{len(nd)} of {len(members)}" + (": " + ", ".join(
                     f"{r.formula} {r.jid} split {r.split:.3f}" for r in nd.itertuples()) if len(nd) else ""))
        zn = members[members["reference_str"] == "mp-561591"]
        if len(zn):
            run.info("D02", "ZnWO4 (mp-561591), stored and corrected gaps",
                     observed="; ".join(f"{r.jid} stored {r.optb88vdw_bandgap:.3f} corrected "
                                        f"{(r.gap_corr if r.gap_corr is not None else float('nan')):.3f} split "
                                        f"{(r.split if r.split is not None else float('nan')):.3f} ({r.verdict})"
                                        for r in zn.itertuples()))
            zc = pd.to_numeric(zn["gap_corr"], errors="coerce")
            run.check("D03", "ZnWO4 repeat discrepancy is explained by a channel defect "
                      f"(corrected spread below {DEFECT_FIX_OK} eV)", bool(zc.notna().all() and zc.max() - zc.min() < DEFECT_FIX_OK),
                      observed=f"corrected spread {zc.max() - zc.min():.3f} eV", soft=True)
        summary = dict(tau_published=tau, n_pairs=len(P), n_usable=int(len(U)), funnel=got, fisher_p=p,
                       bins=brow, sweep=sw, full_population_fisher_p=pf)
        if verdicts is not None:
            rep = set(verdicts.loc[verdicts["all_pairs_match"], "mp_id"])
            sub = members[members["reference_str"].isin(rep)]
            gc = pd.to_numeric(sub["gap_corr"], errors="coerce")
            ok = sub.assign(g=gc).groupby("reference_str")["g"].agg(lambda s: s.max() - s.min() if s.notna().all() else np.nan)
            x = ok.dropna().to_numpy(float)
            run.info("D06", "members whose archive fails the gate keep their stored gap",
                     observed=f"{int((~sub['gate_ok']).sum())} of {len(sub)} in repeat groups: "
                     + str(sub.loc[~sub['gate_ok'], 'gate_reason'].value_counts().to_dict()))
            ci = boot_ci(x, rng)
            run.info("D04", f"rule E recomputed with defect-corrected gaps: n={len(x)} p95={q(x):.4f} eV max={x.max():.3f} eV",
                     observed=f"bootstrap 95% [{ci[0]:.3f}, {ci[1]:.3f}]; groups without a usable gap: {int(ok.isna().sum())}")
            run.check("D05", "corrected repeat percentile is well determined", well_determined(q(x), ci),
                      observed=f"[{ci[0]:.3f}, {ci[1]:.3f}] eV", soft=True)
            gg = sub.assign(g=pd.to_numeric(sub["gap_corr"], errors="coerce")).groupby("reference_str")["g"]
            gmin, gmax = gg.min(), gg.max()
            n_zero = int((gmax == 0).sum())
            run.warn("D07", "repeat groups in which every member is gapless (stored gap 0): their zero spread "
                     "says nothing about a gap residual between two non-metals, which is all the 353 pairs are",
                     observed=f"{n_zero} of {len(gmax)} repeat groups", source="duplicate_groups.csv")
            gap_groups = (gmax - gmin)[gmin > 0]
            xg = gap_groups.to_numpy(float)
            gross = gap_groups[gap_groups > GROSS_REPEAT_FAILURE]
            lo_, hi_ = cp_ci(len(gross), len(xg))
            run.info("D08", "repeat groups in which every member has a gap: the repeat-calculation scale for a residual",
                     observed=f"n={len(xg)}, median {np.median(xg):.3f} eV, p95 {q(xg):.3f} eV, max {xg.max():.3f} eV; "
                     f"without gross failures (> {GROSS_REPEAT_FAILURE:.2f} eV): max "
                     f"{gap_groups[gap_groups <= GROSS_REPEAT_FAILURE].max():.3f} eV")
            run.info("D09", "gross repeat failures among gapped repeat groups",
                     observed=f"{len(gross)} of {len(xg)} ({', '.join(gross.index)}), 95% CI "
                     f"[{100 * lo_:.1f}, {100 * hi_:.1f}]%")
            summary["gapped_repeat_groups"] = dict(n=len(xg), median=float(np.median(xg)), p95=q(xg),
                                                   max=float(xg.max()), gross=list(gross.index),
                                                   max_without_gross=float(gap_groups[gap_groups <= GROSS_REPEAT_FAILURE].max()))
            run.value("rule E, defect-corrected p95 (eV)", round(q(x), 4), "duplicate_groups.csv")
            summary["rule_E_corrected"] = dict(n=len(x), p95=q(x), max=float(x.max()), boot95=ci)

        (run.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        run.value("pairs usable (both archives pass the gate)", f"{len(U)} of {len(P)}", "pairs.csv")
        run.value("full-population tail vs rest", f"{int(t_.defect_2d.sum())}/{len(t_)} vs "
                  f"{int(r_.defect_2d.sum())}/{len(r_)}, p={pf:.3g}", "pairs.csv")
        for r in sw:
            if r["tau_eV"] in (0.085, 0.5317, 0.678):
                run.value(f"tau {r['tau_eV']}: stored -> corrected anomalous",
                          f"{r['stored_anomalous']} -> {r['corrected_anomalous']}", "corrected_partition_sweep.csv")
        run.say("\nDEFECT RATE BY STORED RESIDUAL (usable pairs)")
        run.say(pd.DataFrame(brow).round(3).to_string(index=False))
        run.say("\nANOMALOUS PAIRS, STORED AGAINST CORRECTED")
        run.say(SW.to_string(index=False))
        run.result = (P, SW, summary)
    return run


if __name__ == "__main__":
    main()
