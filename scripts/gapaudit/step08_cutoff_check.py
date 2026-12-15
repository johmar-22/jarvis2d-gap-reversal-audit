"""Step 08  Plane-wave cutoff of the two members of each candidate pair (13 of 26 pairs differ).

  1. Population: a candidate counts when both its monolayer and its parent have a DFT-SCF archive.
  2. ENCUT of each run is read from three places in the same zip, which must agree: the INCAR, the OUTCAR and the
     vasprun.xml parameters. The snapshot's own `encut` field is set beside it.
  3. A pair differs when the OUTCAR values of its two members differ. The count is compared with the first
     determination, data/cutoffs/run_settings_v1.csv, value by value.
  4. For context: how the differing pairs split by outcome class. Nothing here changes a gap or a class.

Inputs (pinned by SHA-256)
  data/candidates/candidates_stage1.csv, data/cutoffs/run_settings_v1.csv,
  data/cutoffs/gap_provenance_audit_v1.csv, results/06_tables_figures/candidates_master.csv,
  dft_2d and dft_3d (figshare)
Archives: the DFT-SCF zips of the 66 entries, kept in .cache/jarvis_archives/
Outputs: output/08_cutoff_check/
  encut_runs.csv (one row per entry), encut_pairs.csv (one row per candidate), tables.md, summary.json
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from . import archive as AR
from . import pairing as R
from .env import Run, cache_dir, project_root
from .step01_screening_criterion import read_2d
from .step02_structure_match import load_dft3d

WORKERS = 8
R106 = "results/06_tables_figures"
PINNED = {
    "data/candidates/candidates_stage1.csv": "002406132debfc2a3f00edbec3365519df1427cd7e5da686fea138c3f3819d2c",
    "data/cutoffs/run_settings_v1.csv": "9b82cd58aec84e8e3e119970617020e32f173577e8d3f70a64cfea5fb427d36e",
    "data/cutoffs/gap_provenance_audit_v1.csv": "bdb464245f0f49b50fa4c24a18cf5c6d75274eade948395fb75576d9eb90e722",
    f"{R106}/candidates_master.csv": "16ff8c15d7236498e00415da02f2dae70769d948a6f1bbd980cb7b7a80a2322f",
}
# counts and example printed in the article (Section 2.1), and the differing pairs of the first determination
ARTICLE_N_PAIRS, ARTICLE_N_DIFFER = 26, 13
ARTICLE_EXAMPLE = ("AlH3O3", 750.0, 1200.0)
FIRST_DIFFER = {"AlH3O3", "As2S3", "BN", "CdI2", "CoH2O2", "K2PdO2", "Mg2H2O3", "Mg3H2O4", "Mg4H2O5", "MgCl2",
               "MgH2O2", "MgRe2O8", "MnH2O2"}
ENCUT_VERSION = 1   # version of the cached three-value record
_NUM = re.compile(r"\bENCUT\s*=\s*([-+0-9.eE]+)")


def _members(z, name):
    return sorted((n for n in z.namelist() if n.split("/")[-1] == name), key=len)


def encut_incar(z):
    for n in _members(z, "INCAR")[:1]:
        for line in z.read(n).decode(errors="replace").splitlines():
            m = _NUM.search(line)
            if m:
                return float(m.group(1))
    return None


def encut_outcar(z):
    """First 'ENCUT = <value>' of the OUTCAR, read line by line."""
    for n in _members(z, "OUTCAR")[:1]:
        with z.open(n) as fh:
            for raw in fh:
                m = _NUM.search(raw.decode(errors="replace"))
                if m:
                    return float(m.group(1))
    return None


def encut_vasprun(z):
    """<i name="ENCUT"> of the vasprun.xml (the first one is in <incar>, the one VASP used is in
    <parameters>; the parameters value is returned when present)."""
    for n in _members(z, "vasprun.xml")[:1]:
        first, in_par = None, False
        with z.open(n) as fh:
            for ev, el in ET.iterparse(fh, events=("start", "end")):
                if ev == "start":
                    if el.tag == "parameters":
                        in_par = True
                    continue
                if el.tag == "i" and el.get("name") == "ENCUT":
                    try:
                        v = float((el.text or "").split()[0])
                    except (ValueError, IndexError):
                        v = None
                    if in_par:
                        return v
                    first = v if first is None else first
                elif el.tag == "parameters":
                    break
                elif el.tag in ("calculation", "structure", "eigenvalues", "dos", "projected"):
                    el.clear()
        return first
    return None


def encut_three(jid, url, zip_dirs, cache_dir):
    """ENCUT of one archived run from its INCAR, OUTCAR and vasprun.xml; cached with the zip's
    SHA-256 so a rerun needs neither the zip nor a download."""
    pc = pathlib.Path(cache_dir) / f"{jid}.json"
    if pc.is_file():
        try:
            c = json.loads(pc.read_text())
            if c.get("url") == url and c.get("version") == ENCUT_VERSION:
                return dict(c["rec"], how="cached record")
        except Exception:                                       # noqa: BLE001
            pass
    zpath, how = AR.fetch_zip(jid, url, zip_dirs)
    if zpath is None:
        return {"status": how}
    with zipfile.ZipFile(zpath) as z:
        rec = {"status": "ok", "encut_incar": encut_incar(z), "encut_outcar": encut_outcar(z),
               "encut_vasprun": encut_vasprun(z), "has_outcar": bool(_members(z, "OUTCAR")),
               "zip_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest()}
    try:
        pc.parent.mkdir(parents=True, exist_ok=True)
        pc.write_text(json.dumps({"jid": jid, "url": url, "version": ENCUT_VERSION, "rec": rec}))
    except Exception:                                           # noqa: BLE001
        pass
    return dict(rec, how=how)


def main(override_root: str | None = None, read_2d_fn=read_2d, load_dft3d_fn=load_dft3d, workers=WORKERS,
         zip_dir: str | None = None):
    proj = project_root(override_root)
    with Run(proj, "08_cutoff_check", "step 08") as run:

        run.stage("1. inputs (pinned by SHA-256; a different file stops the run)")
        got = {}
        for i, (rel, want) in enumerate(PINNED.items(), 1):
            p = run.read(proj / rel, f"I{i:02d}")
            h = run.inputs[str(p)]
            run.check(f"I{i:02d}", f"{rel} is the archived file", h == want, observed=h[:16],
                      expected=want[:16], gate=True)
            got[rel] = p
        s1 = pd.read_csv(got["data/candidates/candidates_stage1.csv"])
        first = pd.read_csv(got["data/cutoffs/run_settings_v1.csv"])
        listed = pd.read_csv(got["data/cutoffs/gap_provenance_audit_v1.csv"])
        cm = pd.read_csv(got[f"{R106}/candidates_master.csv"])
        run.check("X01", "the stage-1 candidate list lists the 33 candidates", len(s1) == 33, observed=len(s1), expected=33, gate=True)
        d2 = read_2d_fn(proj)
        run.info("I05", "dft_2d table (figshare 38521268) read through jarvis-tools", observed=f"{len(d2)} rows")
        full3, _ = load_dft3d_fn(proj, run)
        want3 = set(s1["jid_3d"])
        rawf = {j: rf for j, rf in zip(d2["jid"], d2["raw_files"])}
        rawf.update({j: rf for j, rf in zip(full3["jid"], full3["raw_files"]) if j in want3})
        snap_enc = {j: e for j, e in zip(d2["jid"], R.to_num(d2["encut"]))}
        snap_enc.update({j: e for j, e in zip(full3["jid"], R.to_num(full3["encut"])) if j in want3})

        run.stage("2. DFT-SCF archives of both members")
        local_root = pathlib.Path(zip_dir) if zip_dir else (
            cache_dir(proj) / "jarvis_archives")
        zdirs = [local_root / AR.KIND]
        cache = cache_dir(proj) / "jarvis_archives" / f"{AR.KIND}_encut"
        entries = [(r.formula_2d, side, j) for r in s1.itertuples() for side, j in (("2D", r.jid_2d), ("3D", r.jid_3d))]
        recs = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for f, side, j in entries:
                url = AR.archive_url(rawf.get(j), AR.KIND)
                futs[ex.submit(encut_three, j, url, zdirs, cache) if url else ex.submit(
                    lambda: {"status": f"no {AR.KIND} archive listed"})] = (f, side, j, url)
            for fut in as_completed(futs):
                f, side, j, url = futs[fut]
                try:
                    recs[(f, side)] = dict(fut.result(), jid=j, url=url)
                except Exception as e:                                  # noqa: BLE001
                    recs[(f, side)] = {"status": f"error {type(e).__name__}: {e}", "jid": j, "url": url}
        rows = [dict(compound=f, side=side, jid=recs[(f, side)]["jid"], status=recs[(f, side)].get("status"),
                     obtained=recs[(f, side)].get("how"), encut_incar=recs[(f, side)].get("encut_incar"),
                     encut_outcar=recs[(f, side)].get("encut_outcar"), encut_vasprun=recs[(f, side)].get("encut_vasprun"),
                     encut_snapshot=snap_enc.get(recs[(f, side)]["jid"]), zip_sha256=recs[(f, side)].get("zip_sha256"),
                     url=recs[(f, side)].get("url")) for f, side, _ in entries]
        E = pd.DataFrame(rows).sort_values(["compound", "side"]).reset_index(drop=True)
        E.to_csv(run.out / "encut_runs.csv", index=False)
        ok = E[E["status"] == "ok"]
        run.info("E00", "DFT-SCF archives obtained", observed=f"{len(ok)} of {len(E)}; how: "
                 + str(E["obtained"].fillna("not obtained").value_counts().to_dict()))
        failed = E[E["status"].astype(str).str.startswith(("download failed", "error"))]
        run.check("E00b", "every listed DFT-SCF archive was obtained", failed.empty, observed=f"{len(failed)} failed "
                  "(rerun the task to retry)", expected=0, gate=True)
        listed_ok = set(zip(listed.loc[listed.status == "ok", "pair_formula"], listed.loc[listed.status == "ok", "side"]))
        mine_ok = set(zip(ok["compound"], ok["side"]))
        run.check("E01", "the entries with a DFT-SCF archive are those listed in gap_provenance_audit_v1.csv",
                  listed_ok == mine_ok, observed=f"{len(mine_ok)} here, {len(listed_ok)} listed; only here "
                  f"{sorted(mine_ok - listed_ok)}; only listed {sorted(listed_ok - mine_ok)}", expected="same set")
        for r in E[E["status"] != "ok"].itertuples():
            run.info("E02", f"{r.compound} {r.side} ({r.jid}): no DFT-SCF value", observed=r.status)

        run.stage("3. three readings of each run must agree")
        three = ok[["encut_incar", "encut_outcar", "encut_vasprun"]]
        agree = three.notna().all(axis=1) & (three.max(axis=1) - three.min(axis=1) <= 1e-6)
        run.check("E03", "INCAR, OUTCAR and vasprun.xml give the same ENCUT for every run", bool(agree.all()),
                  observed=f"{int(agree.sum())} of {len(ok)}" + ("" if agree.all() else "; differ: " + ", ".join(
                      f"{c} {s}" for c, s in zip(ok.loc[~agree, 'compound'], ok.loc[~agree, 'side']))), expected=len(ok))
        snap_same = (ok["encut_outcar"] - ok["encut_snapshot"]).abs() <= 1e-6
        run.info("E04", "the snapshot's encut field equals the archived run's ENCUT (reported only; the snapshot "
                 "field is the converged cutoff JARVIS records for the entry)",
                 observed=f"{int(snap_same.sum())} of {len(ok)}" + ("" if snap_same.all() else "; differ: " + ", ".join(
                     f"{c} {s} {a:g} vs {b:g}" for c, s, a, b in zip(ok.loc[~snap_same, 'compound'], ok.loc[~snap_same, 'side'],
                                                                     ok.loc[~snap_same, 'encut_outcar'], ok.loc[~snap_same, 'encut_snapshot']))))

        run.stage("4. pairs: does the cutoff differ between monolayer and parent?")
        P = ok.pivot_table(index="compound", columns="side", values="encut_outcar", aggfunc="first")
        P = P.dropna(subset=[c for c in ("2D", "3D") if c in P.columns]).rename(columns={"2D": "encut_2d", "3D": "encut_3d"})
        P["differs"] = (P["encut_2d"] - P["encut_3d"]).abs() > 1e-6
        P["larger"] = P.apply(lambda r: "same" if not r.differs else ("parent" if r.encut_3d > r.encut_2d else "monolayer"), axis=1)
        P["ratio_3d_2d"] = P["encut_3d"] / P["encut_2d"]
        P = P.reset_index()
        cls = dict(zip(cm["formula"], cm["final_class"])) if "final_class" in cm else {}
        P["outcome_class"] = P["compound"].map(cls)
        P.to_csv(run.out / "encut_pairs.csv", index=False)
        n_pairs, n_diff = len(P), int(P["differs"].sum())
        excluded = sorted(set(s1["formula_2d"]) - set(P["compound"]))
        run.check("E05", f"candidate pairs with a DFT-SCF archive on both sides (article: {ARTICLE_N_PAIRS})",
                  n_pairs == ARTICLE_N_PAIRS, observed=f"{n_pairs}; without a pair of archives: {', '.join(excluded)}",
                  expected=ARTICLE_N_PAIRS)
        run.check("E06", f"pairs whose two members have different ENCUT (article: {ARTICLE_N_DIFFER} of {ARTICLE_N_PAIRS})",
                  n_diff == ARTICLE_N_DIFFER, observed=f"{n_diff} of {n_pairs}", expected=f"{ARTICLE_N_DIFFER} of {ARTICLE_N_PAIRS}")
        mine = set(P.loc[P["differs"], "compound"])
        run.check("E07", "the differing pairs are the 13 of the first determination", mine == FIRST_DIFFER,
                  observed=f"only here {sorted(mine - FIRST_DIFFER)}; only first {sorted(FIRST_DIFFER - mine)}", expected="same set")
        nb = first.pivot_table(index="compound", columns="side", values="encut", aggfunc="first")
        cmp_ = P.set_index("compound")[["encut_2d", "encut_3d"]].join(nb.rename(columns={"2D": "first_2d", "3D": "first_3d"}))
        bad = cmp_[((cmp_.encut_2d - cmp_.first_2d).abs() > 1e-6) | ((cmp_.encut_3d - cmp_.first_3d).abs() > 1e-6)]
        run.check("E08", "every ENCUT value equals run_settings_v1.csv", bad.empty,
                  observed=f"{len(cmp_) - len(bad)} of {len(cmp_)} pairs equal" + ("" if bad.empty else "; differ: " + ", ".join(bad.index)),
                  expected=len(cmp_))
        ex = P[P["compound"] == ARTICLE_EXAMPLE[0]]
        okx = len(ex) == 1 and ex.encut_2d.iloc[0] == ARTICLE_EXAMPLE[1] and ex.encut_3d.iloc[0] == ARTICLE_EXAMPLE[2]
        run.check("E09", f"article example: {ARTICLE_EXAMPLE[0]} monolayer {ARTICLE_EXAMPLE[1]:g} eV, parent {ARTICLE_EXAMPLE[2]:g} eV",
                  okx, observed="missing" if not len(ex) else f"{ex.encut_2d.iloc[0]:g} / {ex.encut_3d.iloc[0]:g} eV",
                  expected=f"{ARTICLE_EXAMPLE[1]:g} / {ARTICLE_EXAMPLE[2]:g} eV")

        run.stage("5. context (no class depends on it)")
        d = P[P["differs"]]
        run.info("C01", "which member has the larger cutoff, among the differing pairs",
                 observed=d["larger"].value_counts().to_dict())
        run.info("C02", "parent / monolayer cutoff ratio among the differing pairs",
                 observed=f"{d.ratio_3d_2d.min():.3f} to {d.ratio_3d_2d.max():.3f}")
        run.info("C03", "differing pairs by outcome", observed=d["outcome_class"].fillna("?").value_counts().to_dict())
        run.info("C04", "all 26 pairs by outcome", observed=P["outcome_class"].fillna("?").value_counts().to_dict())
        for r in P.itertuples():
            run.info("P01", f"{r.compound}: monolayer {r.encut_2d:g} eV, parent {r.encut_3d:g} eV"
                     + (" (differ)" if r.differs else ""), observed=r.outcome_class)

        md = [f"# ENCUT of the candidate pairs ({run.id})", "",
              f"{n_diff} of {n_pairs} candidate pairs with a DFT-SCF archive on both sides use a different plane-wave "
              f"cutoff (ENCUT) for the monolayer and the parent. Candidates without a pair of archives: {', '.join(excluded)}.", "",
              "| compound | monolayer ENCUT (eV) | parent ENCUT (eV) | differ | outcome |", "|---|---|---|---|---|"]
        for r in P.sort_values(["differs", "compound"], ascending=[False, True]).itertuples():
            md.append(f"| {r.compound} | {r.encut_2d:g} | {r.encut_3d:g} | {'yes' if r.differs else 'no'} | {r.outcome_class} |")
        md += ["", "ENCUT read from the OUTCAR of each DFT-SCF archive; INCAR and vasprun.xml agree (check E03)."]
        (run.out / "tables.md").write_text("\n".join(md) + "\n")
        (run.out / "summary.json").write_text(json.dumps(dict(n_pairs=n_pairs, n_differ=n_diff, excluded=excluded,
                                                              differing=sorted(mine)), indent=2))
        run.value("candidate pairs with both archives", n_pairs, "encut_pairs.csv")
        run.value("pairs with different ENCUT", n_diff, "encut_pairs.csv")
    return run


if __name__ == "__main__":
    main()
