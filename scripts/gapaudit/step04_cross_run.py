"""Step 04  Other OptB88vdW calculations of the same entries, and published values, against the stored gaps.

JARVIS keeps further OptB88vdW calculations of each entry: OPT-LOPTICS, a run on the same k-mesh
with many more empty bands, and OPT-Bandst, a run along the high-symmetry path. Choudhary and
Tavazza (Phys. Rev. Mater. 5, 054602 (2021)) published OptB88vdW gaps for 14 compounds. This step
sets all of them side by side, without choosing between them:

  1. Comparability: an alternative run is compared with the stored gap only if its cell (sorted
     lattice lengths within LATTICE_TOL, volume within VOLUME_TOL, same composition) matches the
     snapshot structure of the entry.
  2. Agreement: an alternative gap agrees with the stored gap when they differ by no more than
     ALT_AGREE = 0.10 eV (the parent-resolution rule).
  3. For every monolayer and parent of the 353 pairs: does OPT-LOPTICS reproduce the stored gap? For
     each defective monolayer: does the alternative run side with the higher or the lower channel?
  4. The residual recomputed from OPT-LOPTICS on both sides, and the anomalous count at every tau.
  5. Every candidate and every residual between -tau and -0.1 eV, with all values side by side.
  6. The 14 compounds of Choudhary and Tavazza against the snapshot.

Inputs
  results/03_channel_audit/pairs.csv and archives.csv, data/c2db/c2db_match_353.csv,
  data/processed/dataset_v1.parquet, data/processed/quality_flags_v1.csv,
  data/candidates/candidates_stage1.csv, data/processed/noise_floor.json,
  dft_2d and dft_3d (figshare), data/raw/dft_3d_subset.parquet,
  data/literature/choudhary_tavazza_2021_tables_I_II.csv (transcription of Tables I and II),
  data/literature/reference_values.csv
Archives: OPT-LOPTICS for all 706 entries of the 353 pairs; OPT-Bandst for the entries of every
  negative residual, of the audit and of the Choudhary-Tavazza pairs; kept in .cache/jarvis_archives/.
Outputs: output/04_cross_run/
  alt_runs.csv, pairs_crossrun.csv, defective_side.csv, loptics_partition_sweep.csv,
  loptics_direction.csv, run_to_run_floor.csv, candidates_all_values.csv,
  choudhary2021_reconciliation.csv, summary.json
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
from .step01_screening_criterion import ARTICLE_SCREENED, read_2d
from .step02_structure_match import load_dft3d
from .step03_channel_audit import cp_ci, fisher_greater

WORKERS = 8
ALT_AGREE = 0.10          # eV, the parent-resolution rule
LATTICE_TOL = 0.02        # Angstrom, sorted lattice lengths
VOLUME_TOL = 0.01         # relative cell volume
KINDS = ("OPT-LOPTICS", "OPT-Bandst")
TAU_GRID = (0.085, 0.10, 0.20, 0.30, 0.40, 0.48, 0.5317, 0.60, 0.678, 0.70, 0.80)
LIT_CT = "data/literature/choudhary_tavazza_2021_tables_I_II.csv"
LIT_REF = "data/literature/reference_values.csv"
SURVIVORS = ("anomalous on either channel", "anomalous after arbitration")


def vc(series):
    """value_counts as a dict in a fixed order (count descending, then label), so the log does not
    depend on thread completion order or on how a pandas version breaks ties."""
    c = series.value_counts()
    return {k: int(n) for k, n in sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0])))}


def snap_struct(atoms):
    """Sorted lattice lengths, volume, composition of a JARVIS atoms dict."""
    try:
        lat = np.array(atoms["lattice_mat"], float)
        el = list(atoms["elements"])
        comp = {e: el.count(e) for e in sorted(set(el))}
        return sorted(float(np.linalg.norm(v)) for v in lat), float(abs(np.linalg.det(lat))), comp
    except Exception:                                           # noqa: BLE001
        return None, None, None


def comparable(meta, snap):
    """(True/False, reason): does the archived run's cell match the snapshot structure?"""
    if not meta or "a_sorted" not in meta:
        return False, "no POSCAR in archive"
    a, v, comp = snap
    if a is None:
        return False, "no snapshot structure"
    if dict(sorted(meta["composition"].items())) != comp:
        # POSCAR species order can repeat an element; compare totals
        tot = {}
        for k, n in meta["composition"].items():
            tot[k] = tot.get(k, 0) + n
        if dict(sorted(tot.items())) != comp:
            return False, f"composition {meta['composition']} vs {comp}"
    da = max(abs(x - y) for x, y in zip(meta["a_sorted"], a))
    dv = abs(meta["volume"] - v) / v
    if da > LATTICE_TOL or dv > VOLUME_TOL:
        return False, f"cell differs (max |da| {da:.3f} A, dV/V {dv:.3%})"
    return True, "same cell"


def side_of(alt, lo, hi, tol=ALT_AGREE):
    if alt is None or lo is None or hi is None or any(x != x for x in (alt, lo, hi)):
        return "no value"
    near_hi, near_lo = abs(alt - hi) <= tol, abs(alt - lo) <= tol
    if near_hi and not near_lo:
        return "higher channel"
    if near_lo and not near_hi:
        return "lower channel"
    if near_hi and near_lo:
        return "both (channels close)"
    if alt < lo:
        return "below both"
    if alt > hi:
        return "above both"
    return "between"


def main(override_root: str | None = None, read_2d_fn=read_2d, load_dft3d_fn=load_dft3d, workers=WORKERS,
         zip_dir: str | None = None):
    proj = project_root(override_root)
    with Run(proj, "04_cross_run", "step 04") as run:

        run.stage("1. inputs")
        P3 = pd.read_csv(run.read(proj / "results/03_channel_audit/pairs.csv", "I01"))
        A3 = pd.read_csv(run.read(proj / "results/03_channel_audit/archives.csv", "I02"))
        run.check("X02", "step 03 pairs table has the 353 screened pairs", len(P3) == ARTICLE_SCREENED,
                  observed=len(P3), expected=ARTICLE_SCREENED, gate=True)
        ds = pd.read_parquet(run.read(proj / "data/processed/dataset_v1.parquet", "I03"))
        qf = pd.read_csv(run.read(proj / "data/processed/quality_flags_v1.csv", "I04"))
        s1 = pd.read_csv(run.read(proj / "data/candidates/candidates_stage1.csv", "I05"))
        tau = float(json.loads(run.read(proj / "data/processed/noise_floor.json", "I06").read_text())
                    ["independent_setting_groups"]["p95"])
        d3s = R.coerce_3d(pd.read_parquet(run.read(proj / "data/raw/dft_3d_subset.parquet", "I07")))
        d2 = read_2d_fn(proj)
        run.info("I08", "dft_2d table (figshare 38521268) read through jarvis-tools", observed=f"{len(d2)} rows")
        full3, _ = load_dft3d_fn(proj, run)
        lit = pd.read_csv(run.read(proj / LIT_CT, "I09"))
        v2p = proj / LIT_REF
        if v2p.is_file():
            v2 = pd.read_csv(run.read(v2p, "I10"))
            sh = v2[v2["ref_key"] == "p02"].merge(lit, on=["jid_2d", "quantity", "method"], suffixes=("_v2", "_v3"))
            bad = sh[(sh["value_eV_v2"] - sh["value_eV_v3"]).abs() > 1e-9]
            run.check("L01", "Choudhary-Tavazza values are the same in both literature files "
                      "wherever both carry them", bad.empty, observed=f"{len(sh)} shared values, {len(bad)} differ",
                      expected=0, source=f"{LIT_REF} vs {LIT_CT}", gate=True)
        else:
            run.warn("L01", "second literature file not found; no cross-check", source=LIT_REF)
        run.check("L02", "literature file carries all 14 compounds of Table I", lit["jid_2d"].nunique() == 14,
                  observed=lit["jid_2d"].nunique(), expected=14, source=LIT_CT)

        run.stage("2. which entries, which runs")
        stored = {**dict(zip(d3s["jid"], d3s["optb88vdw_bandgap"])),
                  **dict(zip(d2["jid"], R.to_num(d2["optb88vdw_bandgap"])))}
        enc = {**dict(zip(d3s["jid"], d3s["encut"])), **dict(zip(d2["jid"], R.to_num(d2["encut"])))}
        want3 = set(P3["jid_3d"]) | set(lit["jid_3d"])
        snap = {j: snap_struct(a) for j, a in zip(d2["jid"], d2["atoms"])}
        snap.update({j: snap_struct(a) for j, a in zip(full3["jid"], full3["atoms"]) if j in want3})
        rawf = {j: rf for j, rf in zip(d2["jid"], d2["raw_files"])}
        rawf.update({j: rf for j, rf in zip(full3["jid"], full3["raw_files"]) if j in want3})
        neg = P3[P3["delta_gap"] < 0]
        lo_jids = sorted(set(P3["jid_2d"]) | set(P3["jid_3d"]) | set(lit["jid_2d"]) | set(lit["jid_3d"]))
        bs_jids = sorted(set(neg["jid_2d"]) | set(neg["jid_3d"]) | set(lit["jid_2d"]) | set(lit["jid_3d"]) |
                         set(s1["jid_2d"]) | set(s1["jid_3d"]))
        bs_jids = [j for j in bs_jids if j in rawf]
        run.info("J01", "entries to read", observed=f"OPT-LOPTICS {len(lo_jids)}, OPT-Bandst {len(bs_jids)}")

        run.stage("3. alternative archives: fetch once, then parse")
        local_root = pathlib.Path(zip_dir) if zip_dir else (
            cache_dir(proj) / "jarvis_archives")
        jobs = [(k, j) for k, js in (("OPT-LOPTICS", lo_jids), ("OPT-Bandst", bs_jids)) for j in js]
        recs = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for k, j in jobs:
                url = AR.archive_url(rawf.get(j), k)
                futs[ex.submit(AR.audit_one, j, url, [local_root / k], cache_dir(proj) / "jarvis_archives" /
                               f"{k}_parsed", stored.get(j), True, k, True)] = (k, j)
            for i, f in enumerate(as_completed(futs), 1):
                k, j = futs[f]
                try:
                    recs[(k, j)] = f.result()
                except Exception as e:                                  # noqa: BLE001
                    recs[(k, j)] = {"jid": j, "verdict": "no archive", "archive_status": f"error {type(e).__name__}: {e}"}
                if i % 100 == 0 or i == len(futs):
                    run.say(f"  archives {i} of {len(futs)}")
        lad_jids = sorted(set(neg["jid_2d"]) | set(s1["jid_2d"]) |
                          set(P3.loc[P3["2d_split"] > AR.SPLIT_THRESHOLD, "jid_2d"]))
        run.say(f"  band-edge ladders of the DFT-SCF runs of {len(lad_jids)} monolayers")
        scf_lad = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(AR.audit_one, j, AR.archive_url(rawf.get(j), AR.KIND),
                              [local_root / AR.KIND],
                              cache_dir(proj) / "jarvis_archives" / f"{AR.KIND}_ladder_parsed", stored.get(j),
                              False, AR.KIND, True): j for j in lad_jids}
            for f in as_completed(futs):
                try:
                    scf_lad[futs[f]] = f.result()
                except Exception as e:                                  # noqa: BLE001
                    scf_lad[futs[f]] = {"verdict": "no archive", "archive_status": f"error {type(e).__name__}: {e}"}
        run.info("K04", "DFT-SCF ladders read", observed=f"{sum(bool(r.get('ladder')) for r in scf_lad.values())} of {len(scf_lad)}")
        run.say("  settings of the DFT-SCF runs behind the stored gaps (INCAR, KPOINTS, POSCAR only)")
        scf_meta = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(AR.meta_only, j, AR.archive_url(rawf.get(j), AR.KIND), [local_root / AR.KIND],
                              cache_dir(proj) / "jarvis_archives" /
                              f"{AR.KIND}_meta"): j for j in lo_jids}
            for f in as_completed(futs):
                try:
                    scf_meta[futs[f]] = f.result()
                except Exception as e:                                  # noqa: BLE001
                    scf_meta[futs[f]] = {"status": f"error {type(e).__name__}: {e}"}
        n_sm = sum("ENCUT" in m for m in scf_meta.values())
        run.info("K03", "DFT-SCF runs whose settings were read", observed=f"{n_sm} of {len(scf_meta)}")
        rows = []
        for (k, j), r in recs.items():
            meta = r.get("meta") or {}
            sm = scf_meta.get(j, {})
            ok_cell, why_cell = comparable(meta, snap.get(j, (None, None, None))) if r.get("verdict") not in (
                None, "no archive") else (False, "no archive")
            rows.append(dict(kind=k, jid=j, status=str(r.get("archive_status")), verdict=r.get("verdict"),
                             ispin=r.get("ispin"), E_spin1=r.get("E_spin1"), E_spin2=r.get("E_spin2"),
                             split=r.get("split"), gap=r.get("E_pub_recomputed"), zero_moment=r.get("zero_moment"),
                             gapped=r.get("gapped"), stored_gap=stored.get(j), encut_run=meta.get("ENCUT"),
                             encut_scf=sm.get("ENCUT"), encut_snapshot=enc.get(j), kmesh=meta.get("KPOINTS_mesh"),
                             kmesh_scf=sm.get("KPOINTS_mesh"), nbands=meta.get("NBANDS"), nbands_scf=sm.get("NBANDS"),
                             same_settings_as_scf=(meta.get("ENCUT") is not None and meta.get("ENCUT") == sm.get("ENCUT")
                                                   and meta.get("KPOINTS_mesh") == sm.get("KPOINTS_mesh")),
                             same_cell=ok_cell, cell_note=why_cell, zip_sha256=r.get("zip_sha256"), url=r.get("url")))
        ALT = pd.DataFrame(rows).sort_values(["kind", "jid"]).reset_index(drop=True)
        ALT.to_csv(run.out / "alt_runs.csv", index=False)
        for k in KINDS:
            s = ALT[ALT.kind == k]
            st = vc(s["status"].str.split(" (", regex=False).str[0])
            run.info("K01", f"{k} archive status", observed=st)
            fl = s[s["status"].str.startswith(("download failed", "error"))]
            run.check("K02", f"every listed {k} archive was obtained", fl.empty, observed=f"{len(fl)} failed "
                      "(rerun the task to retry)", expected=0, soft=True)
            got = s[s["verdict"].notna() & (s["verdict"] != "no archive")]
            run.check("S01", f"{k}: archived cell matches the snapshot structure (lengths {LATTICE_TOL} A, "
                      f"volume {VOLUME_TOL:.0%})", bool(got["same_cell"].all()),
                      observed=f"{int(got['same_cell'].sum())} of {len(got)}" + (
                          "; differ: " + "; ".join(f"{a} ({b})" for a, b in zip(got.loc[~got["same_cell"], "jid"],
                                                                              got.loc[~got["same_cell"], "cell_note"]))
                          if (~got["same_cell"]).any() else ""),
                      soft=True)
            run.info("S02", f"{k}: same ENCUT and k-mesh as the DFT-SCF run behind the stored gap",
                     observed=f"{int(got['same_settings_as_scf'].sum())} of {len(got)}"
                     + ("" if k != "OPT-Bandst" else " (a path run has no mesh, so this is expected to be 0)"))

        same_set = {(r_.kind, r_.jid): bool(r_.same_settings_as_scf) for r_ in ALT.itertuples()}

        def alt(k, j, field="E_pub_recomputed"):
            r = recs.get((k, j))
            if not r or r.get("verdict") in (None, "no archive"):
                return None
            okc, _ = comparable(r.get("meta") or {}, snap.get(j, (None, None, None)))
            if not okc or AR.missing(r.get("zero_moment")) or not bool(r.get("zero_moment")) or not r.get("gapped"):
                return None
            return r.get(field)

        run.stage("4. does OPT-LOPTICS reproduce the stored gap? (comparable, zero-moment, gapped runs only)")
        P = P3.copy()
        for side, col in (("2d", "jid_2d"), ("3d", "jid_3d")):
            P[f"{side}_stored"] = P[col].map(stored)
            P[f"{side}_lo"] = P[col].map(lambda j: alt("OPT-LOPTICS", j))
            P[f"{side}_lo_agrees"] = np.where(P[f"{side}_lo"].isna(), np.nan,
                                              (P[f"{side}_lo"].astype(float) - P[f"{side}_stored"]).abs() <= ALT_AGREE)
            P[f"{side}_bs_lo"] = P[col].map(lambda j: alt("OPT-Bandst", j, "gap_lo"))
            P[f"{side}_bs_hi"] = P[col].map(lambda j: alt("OPT-Bandst", j, "gap_hi"))
        P["2d_lo_same_settings"] = P["jid_2d"].map(lambda j: same_set.get(("OPT-LOPTICS", j), False))
        P["delta_loptics"] = P["2d_lo"].astype(float) - P["3d_lo"].astype(float)
        P["delta_loptics2d_stored3d"] = P["2d_lo"].astype(float) - P["3d_stored"].astype(float)
        P.to_csv(run.out / "pairs_crossrun.csv", index=False)
        edges = [-np.inf, -tau, -R.PARENT_DROP_SPREAD, R.PARENT_DROP_SPREAD, tau, np.inf]
        labels = [f"Delta < -{tau:.3f}", f"-{tau:.3f} to -0.1", "-0.1 to 0.1", f"0.1 to {tau:.3f}", f"Delta > {tau:.3f}"]
        P["bin"] = pd.cut(P["delta_gap"], edges, labels=labels, right=False)
        brows = []
        for lab in labels:
            for side in ("2d", "3d"):
                s = P[(P["bin"] == lab) & P[f"{side}_lo_agrees"].notna()]
                k_dis = int((s[f"{side}_lo_agrees"] == 0).sum())
                lo_, hi_ = cp_ci(k_dis, len(s))
                brows.append(dict(bin=lab, side=side, n=len(s), disagree=k_dis, ci95_low=lo_, ci95_high=hi_))
                run.info("B01", f"{lab}, {'monolayer' if side == '2d' else 'parent'}: OPT-LOPTICS differs from the "
                         f"stored gap by more than {ALT_AGREE} eV", observed=f"{k_dis} of {len(s)} "
                         f"[{100 * lo_:.1f}, {100 * hi_:.1f}]%")
        pd.DataFrame(brows).to_csv(run.out / "loptics_agreement_by_residual.csv", index=False)
        m = P[P["2d_lo_agrees"].notna()]
        t_, r_ = m[m.delta_gap < -tau], m[m.delta_gap >= -tau]
        pf = fisher_greater(int((t_["2d_lo_agrees"] == 0).sum()), len(t_), int((r_["2d_lo_agrees"] == 0).sum()), len(r_))
        run.info("B02", "monolayers whose OPT-LOPTICS gap disagrees with the stored gap: tail against the rest",
                 observed=f"{int((t_['2d_lo_agrees'] == 0).sum())}/{len(t_)} vs {int((r_['2d_lo_agrees'] == 0).sum())}/{len(r_)}, "
                 f"one-sided Fisher p={pf:.3g}")
        ms = m[m["2d_lo_same_settings"]]
        t2_, r2_ = ms[ms.delta_gap < -tau], ms[ms.delta_gap >= -tau]
        pf2 = fisher_greater(int((t2_["2d_lo_agrees"] == 0).sum()), len(t2_), int((r2_["2d_lo_agrees"] == 0).sum()), len(r2_))
        run.info("B04", "the same comparison restricted to OPT-LOPTICS runs with the same ENCUT and k-mesh as the "
                 "DFT-SCF run", observed=f"{int((t2_['2d_lo_agrees'] == 0).sum())}/{len(t2_)} vs "
                 f"{int((r2_['2d_lo_agrees'] == 0).sum())}/{len(r2_)}, one-sided Fisher p={pf2:.3g}")
        # B05: direction of the disagreements (same ENCUT and k-mesh only). If extra low-lying conduction
        # states occur in individual runs at some rate and the tail is selected for a stored gap that is too
        # low, OPT-LOPTICS should mostly be HIGHER than the stored gap in the tail and mostly LOWER outside it.
        dd = ms["2d_lo"].astype(float) - ms["2d_stored"].astype(float)
        drows = []
        for lab, mask in ((f"Delta < -{tau:.3f}", ms.delta_gap < -tau),
                          (f"-{tau:.3f} to -0.1", (ms.delta_gap >= -tau) & (ms.delta_gap < -R.PARENT_DROP_SPREAD)),
                          ("Delta >= -0.1", ms.delta_gap >= -R.PARENT_DROP_SPREAD)):
            dis = mask & (ms["2d_lo_agrees"] == 0)
            drows.append(dict(bin=lab, n=int(mask.sum()), disagree=int(dis.sum()),
                              loptics_higher=int((dis & (dd > 0)).sum()), loptics_lower=int((dis & (dd < 0)).sum())))
            run.info("B05", f"{lab}: direction of OPT-LOPTICS disagreements (same ENCUT and k-mesh)",
                     observed=f"{drows[-1]['disagree']} of {drows[-1]['n']} disagree; OPT-LOPTICS higher "
                     f"{drows[-1]['loptics_higher']}, lower {drows[-1]['loptics_lower']}")
        DIR = pd.DataFrame(drows)
        DIR.to_csv(run.out / "loptics_direction.csv", index=False)
        a_, b_ = DIR.iloc[0], DIR.iloc[2]
        pdir = fisher_greater(int(a_.loptics_higher), int(a_.disagree), int(b_.loptics_higher), int(b_.disagree))
        run.info("B06", "share of disagreements in which OPT-LOPTICS is higher: tail against Delta >= -0.1",
                 observed=f"{int(a_.loptics_higher)}/{int(a_.disagree)} vs {int(b_.loptics_higher)}/{int(b_.disagree)}, "
                 f"one-sided Fisher p={pdir:.3g}")
        # B07: run-to-run reproducibility of the stored gap, a floor estimate independent of the duplicate
        # groups that set tau. Population: entries outside the negative residuals (Delta >= -0.1 eV, so the
        # selection on a low stored monolayer gap is excluded), OPT-LOPTICS comparable, gapped, zero moment.
        same3 = {j: same_set.get(("OPT-LOPTICS", j), False) for j in P["jid_3d"]}
        rng = np.random.default_rng(0)
        frows = []
        for side, lab in (("2d", "monolayer"), ("3d", "parent")):
            for restrict in (False, True):
                sel_ = P[(P.delta_gap >= -R.PARENT_DROP_SPREAD) & P[f"{side}_lo"].notna()]
                if restrict:
                    sel_ = sel_[sel_["2d_lo_same_settings"]] if side == "2d" else sel_[sel_["jid_3d"].map(same3).fillna(False).astype(bool)]
                x = (sel_[f"{side}_lo"].astype(float) - sel_[f"{side}_stored"]).abs().to_numpy()
                if not len(x):
                    continue
                bs = [np.quantile(rng.choice(x, len(x)), 0.95) for _ in range(5000)]
                frows.append(dict(member=lab, same_settings_only=restrict, n=len(x), p50=float(np.median(x)),
                                  p90=float(np.quantile(x, 0.9)), p95=float(np.quantile(x, 0.95)),
                                  p95_ci_low=float(np.quantile(bs, 0.025)), p95_ci_high=float(np.quantile(bs, 0.975)),
                                  share_above_tau=float(np.mean(x > tau))))
                f_ = frows[-1]
                run.info("B07", f"{lab}s, Delta >= -0.1, {'same ENCUT and k-mesh' if restrict else 'all comparable'}: "
                         "|OPT-LOPTICS - stored gap|", observed=f"n {f_['n']}, p50 {f_['p50']:.3f}, p90 {f_['p90']:.3f}, "
                         f"p95 {f_['p95']:.3f} [{f_['p95_ci_low']:.3f}, {f_['p95_ci_high']:.3f}] eV; above tau "
                         f"{100 * f_['share_above_tau']:.1f}%")
        pd.DataFrame(frows).to_csv(run.out / "run_to_run_floor.csv", index=False)
        ctl = m[m.delta_gap >= -R.PARENT_DROP_SPREAD]
        rate = float((ctl["2d_lo_agrees"] == 1).mean()) if len(ctl) else float("nan")
        run.check("B03", "outside the negative residuals, OPT-LOPTICS reproduces the stored monolayer gap for at "
                  "least 90% of entries (the comparison is meaningful)", rate >= 0.90,
                  observed=f"{100 * rate:.1f}% of {len(ctl)}", expected=">= 90%", soft=True)

        run.stage("5. DFT-SCF-defective monolayers: which channel do the other runs side with?")
        dfx = P3[(P3["2d_split"] > AR.SPLIT_THRESHOLD) & P3["usable"]].copy()
        dfx["loptics"] = dfx["jid_2d"].map(lambda j: alt("OPT-LOPTICS", j))
        dfx["bandst_lo"] = dfx["jid_2d"].map(lambda j: alt("OPT-Bandst", j, "gap_lo"))
        dfx["bandst_hi"] = dfx["jid_2d"].map(lambda j: alt("OPT-Bandst", j, "gap_hi"))
        dfx["loptics_side"] = [side_of(a, lo, hi) for a, lo, hi in zip(dfx["loptics"], dfx["2d_gap_lo"], dfx["2d_gap_hi"])]
        dfx["bandst_side"] = [side_of(None if b != b else b, lo, hi) for b, lo, hi in
                              zip(dfx["bandst_lo"], dfx["2d_gap_lo"], dfx["2d_gap_hi"])]
        dfx[["formula", "jid_2d", "delta_gap", "2d_gap_lo", "2d_gap_hi", "2d_split", "loptics", "loptics_side",
             "bandst_lo", "bandst_hi", "bandst_side"]].to_csv(run.out / "defective_side.csv", index=False)
        for col in ("loptics_side", "bandst_side"):
            run.info("D01", f"{len(dfx)} defective usable monolayers, {col.split('_')[0]}: side taken",
                     observed=vc(dfx[col]))
        for r in dfx.rename(columns={"2d_gap_lo": "glo", "2d_gap_hi": "ghi"}).sort_values("delta_gap").itertuples():
            lo_txt = "n/a" if r.loptics is None or r.loptics != r.loptics else f"{r.loptics:.3f}"
            bs_txt = "n/a" if r.bandst_lo is None or r.bandst_lo != r.bandst_lo else f"{r.bandst_lo:.3f}/{r.bandst_hi:.3f}"
            run.info("D02", f"{r.formula} ({r.jid_2d}) DFT-SCF channels {r.glo:.3f}/{r.ghi:.3f}",
                     observed=f"OPT-LOPTICS {lo_txt} ({r.loptics_side}); OPT-Bandst channels {bs_txt} ({r.bandst_side})")

        run.stage("5b. band-edge ladders: is the lower value one extra state below an otherwise identical ladder?")
        lrows = []
        for j in lad_jids:
            r = scf_lad.get(j, {})
            L_ = r.get("ladder") or []
            chans = [c for c in L_ if c and c.get("cb_rel")]
            row = dict(jid=j, formula=P3.set_index("jid_2d")["formula"].get(j), delta_gap=P3.set_index("jid_2d")["delta_gap"].get(j),
                       scf_split=r.get("split"), zero_moment=r.get("zero_moment"))
            if len(chans) == 2 and r.get("zero_moment") and r.get("split") is not None and r["split"] > AR.SPLIT_THRESHOLD:
                lo_c, hi_c = sorted(chans, key=lambda c: c["cb_rel"][0])
                row.update(scf_lower=[round(x, 3) for x in lo_c["cb_rel"][:3]], scf_higher=[round(x, 3) for x in hi_c["cb_rel"][:3]],
                           channels=AR.compare_ladders(lo_c["cb_rel"], hi_c["cb_rel"]))
            lo_r = recs.get(("OPT-LOPTICS", j), {})
            lo_l = [c for c in (lo_r.get("ladder") or []) if c and c.get("cb_rel")]
            if chans and lo_l and same_set.get(("OPT-LOPTICS", j)):
                ref = sorted(chans, key=lambda c: c["cb_rel"][0])
                row.update(loptics=[round(x, 3) for x in lo_l[0]["cb_rel"][:3]],
                           loptics_vs_scf_lower=AR.compare_ladders(lo_l[0]["cb_rel"], ref[0]["cb_rel"]),
                           loptics_vs_scf_higher=AR.compare_ladders(lo_l[0]["cb_rel"], ref[-1]["cb_rel"]))
            lrows.append(row)
        LAD = pd.DataFrame(lrows)
        LAD.to_csv(run.out / "ladders.csv", index=False)
        if "channels" in LAD:
            run.info("L01", "defective zero-moment DFT-SCF monolayers: lower channel against higher channel",
                     observed=vc(LAD["channels"].dropna()))
        if "loptics_vs_scf_higher" in LAD:
            run.info("L02", "OPT-LOPTICS (same settings) against the higher DFT-SCF channel",
                     observed=vc(LAD["loptics_vs_scf_higher"].dropna()))
            run.info("L03", "OPT-LOPTICS (same settings) against the lower DFT-SCF channel",
                     observed=vc(LAD["loptics_vs_scf_lower"].dropna()))
        for r in LAD.dropna(subset=["channels"]).sort_values("delta_gap").itertuples() if "channels" in LAD else []:
            run.info("L04", f"{r.formula} ({r.jid}) ladders relative to the VBM (eV)",
                     observed=f"lower channel {r.scf_lower}, higher channel {r.scf_higher}: {r.channels}"
                     + (f"; OPT-LOPTICS {r.loptics}" if isinstance(getattr(r, 'loptics', None), list) else ""))

        run.stage("6. residual from OPT-LOPTICS on both sides, at every tau")
        L = P[P["delta_loptics"].notna() & ~P["formula"].isin(["MgAl2S3", "Ge2Te", "K2PdO2", "CdS", "VCl2O"])]
        sw = []
        for t in TAU_GRID:
            sw.append(dict(tau_eV=t, n_pairs=len(L), stored_anomalous=int((L.delta_gap < -t).sum()),
                           loptics_anomalous=int((L.delta_loptics < -t).sum()),
                           both=int(((L.delta_gap < -t) & (L.delta_loptics < -t)).sum())))
            run.info("C01", f"tau {t:.3f} eV ({len(L)} pairs with a comparable OPT-LOPTICS gap on both sides)",
                     observed=f"stored {sw[-1]['stored_anomalous']}, OPT-LOPTICS {sw[-1]['loptics_anomalous']}, "
                     f"both {sw[-1]['both']}")
        pd.DataFrame(sw).to_csv(run.out / "loptics_partition_sweep.csv", index=False)

        run.stage("7. every candidate and every residual between -tau and -0.1 eV, all values side by side")
        cj = set(s1["jid_2d"]) | set(P3.loc[(P3.delta_gap < -R.PARENT_DROP_SPREAD), "jid_2d"])
        C = P[P["jid_2d"].isin(cj)].merge(s1[["jid_2d", "verdict_v4", "c2db_gap_2d"]], on="jid_2d", how="left")
        ct2 = lit[(lit.method == "OptB88vdW")].pivot_table(index="jid_2d", columns="quantity", values="value_eV")
        C["ct2021_2d"] = C["jid_2d"].map(ct2.get("monolayer band gap", pd.Series(dtype=float)))
        C["ct2021_3d"] = C["jid_2d"].map(ct2.get("bulk band gap", pd.Series(dtype=float)))
        keep = ["formula", "jid_2d", "jid_3d", "verdict_v4", "delta_gap", "usable", "2d_gap_lo", "2d_gap_hi",
                "2d_lo", "2d_bs_lo", "2d_bs_hi", "ct2021_2d", "c2db_gap_2d", "3d_stored", "3d_lo", "ct2021_3d",
                "delta_corr", "delta_loptics", "delta_loptics2d_stored3d", "2d_lo_same_settings"]
        C = C[keep].sort_values("delta_gap")
        C.to_csv(run.out / "candidates_all_values.csv", index=False)
        def fmt(v):
            return "n/a" if v is None or v != v else f"{v:+.3f}"

        for r in C[C["verdict_v4"].isin(SURVIVORS + ("undetermined", "undetermined (inside the functional offset)"))].rename(
                columns={"delta_loptics2d_stored3d": "dmix"}).itertuples():
            vals = [v for v in (r.delta_gap, r.delta_corr, r.delta_loptics, r.dmix) if v is not None and v == v]
            run.check("V01", f"{r.formula} ({r.verdict_v4}): Delta below -tau under every OptB88vdW value available",
                      all(v < -tau for v in vals),
                      observed=f"stored {fmt(r.delta_gap)}; corrected {fmt(r.delta_corr)}; OPT-LOPTICS both sides "
                      f"{fmt(r.delta_loptics)}; OPT-LOPTICS monolayer vs stored parent {fmt(r.dmix)}",
                      expected=f"< -{tau:.3f}", source="candidates_all_values.csv", soft=True)

        run.stage("8. Choudhary and Tavazza (2021) Table I against the snapshot")
        ct = lit[lit.source_table == "Table I"].pivot_table(index=["compound_as_published", "jid_2d", "jid_3d"],
                                                             columns=["method", "quantity"], values="value_eV")
        ct.columns = [f"{a}|{b}" for a, b in ct.columns]
        ct = ct.reset_index()
        rows = []
        for d in ct.to_dict("records"):
            j2, j3 = d["jid_2d"], d["jid_3d"]
            row = ds[ds["jid_2d"] == j2]
            q = qf[qf["jid_2d"] == j2]
            ds_parent = row["jid_3d"].iloc[0] if len(row) else None
            ct_d2, ct_d3 = d["OptB88vdW|monolayer band gap"], d["OptB88vdW|bulk band gap"]
            why = []
            if not len(row):
                why.append("not paired in the dataset")
            else:
                if not bool(row["is_layered_parent"].iloc[0]):
                    why.append(f"parent class '{row['dimensionality_3d'].iloc[0]}', not layered")
                g2_, g3_ = row["optb88vdw_bandgap_2d"].iloc[0], row["optb88vdw_bandgap_3d"].iloc[0]
                if not (g2_ > 0 and g3_ > 0):
                    why.append("a metallic member")
                if len(q) and not bool(q["is_clean"].iloc[0]):
                    why.append("removed by the data-quality screens")
            where = "in the 353 screened pairs" if j2 in set(P3["jid_2d"]) else ("; ".join(why) or "other")
            r3 = P3[P3["jid_2d"] == j2]
            rows.append(dict(compound=d["compound_as_published"], jid_2d=j2, jid_3d_ct=j3, jid_3d_dataset=ds_parent,
                             same_parent=ds_parent == j3, where=where,
                             ct_opt_2d=ct_d2, snapshot_2d=stored.get(j2), ct_opt_3d=ct_d3, snapshot_3d=stored.get(j3),
                             ct_delta_opt=ct_d2 - ct_d3,
                             snapshot_delta=(stored.get(j2) - stored.get(ds_parent)) if ds_parent in stored and j2 in stored else None,
                             scf_2d_lo=r3["2d_gap_lo"].iloc[0] if len(r3) else None,
                             scf_2d_hi=r3["2d_gap_hi"].iloc[0] if len(r3) else None,
                             loptics_2d=alt("OPT-LOPTICS", j2), bandst_2d_lo=alt("OPT-Bandst", j2, "gap_lo"),
                             bandst_2d_hi=alt("OPT-Bandst", j2, "gap_hi"),
                             ct_hse_delta=d["HSE06|monolayer band gap"] - d["HSE06|bulk band gap"],
                             ct_pbe0_delta=d["PBE0|monolayer band gap"] - d["PBE0|bulk band gap"]))
        CT = pd.DataFrame(rows)
        CT.to_csv(run.out / "choudhary2021_reconciliation.csv", index=False)
        for r in CT.itertuples():
            run.info("T01", f"{r.compound} ({r.jid_2d}): {r.where}; dataset parent "
                     f"{'same as' if r.same_parent else 'differs from'} the published 3D-JID",
                     observed=f"2D OptB88vdW 2021 {r.ct_opt_2d:.2f} vs snapshot {r.snapshot_2d}; 3D 2021 {r.ct_opt_3d:.2f} "
                     f"vs snapshot {r.snapshot_3d}")
        moved = CT[(CT["ct_opt_2d"] - CT["snapshot_2d"].astype(float)).abs() > ALT_AGREE]
        run.check("T02", "the snapshot's monolayer gaps equal the 2021 published OptB88vdW values (within 0.10 eV)",
                  moved.empty, observed=f"{len(moved)} of {len(CT)} differ: " + ", ".join(
                      f"{a} {b:.2f}->{c:.3f}" for a, b, c in zip(moved.compound, moved.ct_opt_2d, moved.snapshot_2d.astype(float))),
                  source="Choudhary and Tavazza 2021 Table I vs frozen snapshot", soft=True)
        moved3 = CT[(CT["ct_opt_3d"] - CT["snapshot_3d"].astype(float)).abs() > ALT_AGREE]
        run.check("T03", "the snapshot's parent gaps equal the 2021 published OptB88vdW values (within 0.10 eV)",
                  moved3.empty, observed=f"{len(moved3)} of {len(CT)} differ", soft=True)
        run.info("T04", "Table I compounds inside the 353 screened pairs",
                 observed=f"{int((CT['where'] == 'in the 353 screened pairs').sum())} of {len(CT)}; "
                 + str(vc(CT["where"])))

        summary = dict(tau=tau, alt_agree=ALT_AGREE, n_loptics_pairs=len(L), sweep=sw,
                       defective_sides={c: vc(dfx[c]) for c in ("loptics_side", "bandst_side")},
                       tail_vs_rest_loptics_disagreement=dict(tail=[int((t_["2d_lo_agrees"] == 0).sum()), len(t_)],
                                                               rest=[int((r_["2d_lo_agrees"] == 0).sum()), len(r_)], p=pf))
        (run.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        run.value("monolayer OPT-LOPTICS disagreement, tail vs rest",
                  f"{int((t_['2d_lo_agrees'] == 0).sum())}/{len(t_)} vs {int((r_['2d_lo_agrees'] == 0).sum())}/{len(r_)}, p={pf:.3g}",
                  "pairs_crossrun.csv")
        run.value("defective monolayers, side taken by OPT-LOPTICS", vc(dfx["loptics_side"]),
                  "defective_side.csv")
        run.value("Choudhary-Tavazza monolayer gaps changed since 2021", f"{len(moved)} of {len(CT)}",
                  "choudhary2021_reconciliation.csv")
        run.say("\nCANDIDATES, ALL VALUES (eV)")
        run.say(C.round(3).to_string(index=False))
        run.say("\nCHOUDHARY AND TAVAZZA 2021 TABLE I AGAINST THE SNAPSHOT")
        run.say(CT[["compound", "jid_2d", "where", "same_parent", "ct_opt_2d", "snapshot_2d", "scf_2d_lo", "scf_2d_hi",
                    "loptics_2d", "bandst_2d_lo", "bandst_2d_hi", "ct_opt_3d", "snapshot_3d"]].round(3).to_string(index=False))
        run.result = (P, C, CT)
    return run


if __name__ == "__main__":
    main()
