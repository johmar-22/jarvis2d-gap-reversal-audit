"""Step 06  Tables 1 to 5 and the figures of the article, from the archived outputs of steps 01 to 05.

No new calculation: every number is read from results/, qe_recalculations/results/ and data/, and, for the
band panels of Figures 3 and 4, from five JARVIS archives. Each input is pinned by its SHA-256: a file that
differs stops the run before anything is written.

Outputs: output/06_tables_figures/
  tables/   Tables 1 to 5 of the article and the source tables of Supplementary Tables S1, S8, S9 and S12 to
            S15, as CSV with full precision, and all of them as formatted Markdown in tables.md
  figures/  the seven data figures as PDF (vector) and PNG (600 dpi). Figure 3: the monolayer band panels draw
            the in-plane legs of the archived k path only (legs along the vacuum direction carry no physical
            dispersion); the shaded path gap is that of the whole archived path
  candidates_master.csv  one row per candidate (33) with every value behind Table 4 and Table S1
  summary.json

Classification of the 33 candidates: five are struck by the structural audit; the 25 retained candidates with a
non-magnetic archive take the class of step 05; the three retained candidates whose monolayer archive has a
non-zero moment are not testable with the closed-shell recalculation.
"""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pandas as pd

from . import archive as AR
from . import figstyle as FS
from . import structview as SV
from .env import Run, cache_dir, project_root, sha256
from .step01_screening_criterion import read_2d
from .step02_structure_match import load_dft3d
from .step03_channel_audit import cp_ci, fisher_greater

R101 = "results/01_screening_criterion"
R102 = "results/02_structure_match"
R103 = "results/03_channel_audit"
R104 = "results/04_cross_run"
R105 = "qe_recalculations/results"
LIT_CT = "data/literature/choudhary_tavazza_2021_tables_I_II.csv"
LIT_V2 = "data/literature/reference_values.csv"

# SHA-256 of every file this step reads
PINNED = {
    "data/processed/dataset_v1.parquet": "7c5c8b1c02c2f665f0665bf6d2d40b066022867ac8609eec47fa646bf4842dfb",
    "data/processed/quality_flags_v1.csv": "b2bd45389e2b90f1b97b6e66c1a8e9297752b9abde602c77a617547f1ef96e6a",
    "data/processed/noise_floor.json": "3543fc1a5e19329cf17de1a57cd4ff57d68d76c10d7ed8b3542a1e978495ae09",
    "data/ml/oof_predictions_v1.csv": "9828b729193833f007b9c52dc2453ef83d75fa8cd24d4dd1346e64567b62f29e",
    "data/ml/partition_v1.csv": "40067b929d54c5abd73987adfd308dbd75da22737a8e6d7d96a0f0a662497d7a",
    "data/ml/intervals_v1.parquet": "263d7c6ccba74c39759b68865f464d6ef878ace50ee32fc387760d55c6bce31e",
    "data/processed/table1_dimensionality.csv": "8ffde2a3e313f9a356d41f2ea7545ef175bfedd39433dcb40a66197407b445e5",
    "data/channel_audit/spin_channel_pairs.csv": "d085b503e138a90c8d1e1ac4b4a12ea899bf0fc6523c4d00e6f92d8929ff693b",
    "data/qe/functionals_60ry.csv": "bd6a16f17571cad6f0654d9f2a7b853b9eda5d1039494978cc7e542ade836880",
    "data/candidates/candidates_stage1.csv": "002406132debfc2a3f00edbec3365519df1427cd7e5da686fea138c3f3819d2c",
    LIT_CT: "c0993b6cba88ad4bc2f19b24fa68c946bfbb090afbf7245312d703502194a9af",
    LIT_V2: "06f21b4fc28876e966431c2a74fa2d6a30aedcbbc54a21985e744ee489fa0195",
    f"{R101}/partition_sweep.csv": "13d58cb27798cb414b87101bb5eeacfd976d8b1646e6cae19009648a7c3ea242",
    f"{R101}/floor_groups.csv": "7d09ab099b2f2de7e36e83a933ed54440de9e82f5f4bb35fa6b0936af5ee0f55",
    f"{R101}/floor_summary.json": "40e7654fb5a9ee6230f5a0b8ec07d523dc53e9b661b90b15b86a9233d755cdf8",
    f"{R101}/c2db_agreement.csv": "ad40908b68808be8d8b88e91cc830e128ce158f7da9a7d3a90c47dd790599dc8",
    f"{R102}/group_verdicts.csv": "6a2c2a12f0c9b949348b3ba98a08825ad171cae76435387765bb0749789dd888",
    f"{R103}/pairs.csv": "2b07de900fb6a33b929f362922d7f97e5bfef58284a2cdfe18f64feb5db3b7d4",
    f"{R103}/summary.json": "c325b3662bb7f25babe4275709db8852b3adbb333715304876d0aac6664b4668",
    f"{R103}/defect_rate_by_residual.csv": "48e3a5179888ad75030d85dc931700b0578dd089fd5b8563fb85c2215f92161e",
    f"{R103}/corrected_partition_sweep.csv": "b5462b80b159ca043cb74b25ea95cda0bd80dbb1801ae5f75affbf3ef49ae861",
    f"{R104}/candidates_all_values.csv": "a095fcb7e0837e39288120ef010dc22c97f2b9d5c3d4bc63ac44162699011fe3",
    f"{R104}/choudhary2021_reconciliation.csv": "e63a0b0b3ff74b51dbb39686d07736569ab0774a63151abacbe975230ad53f3d",
    f"{R104}/loptics_partition_sweep.csv": "6b6ab8ee2cda9589cdb3b3c87c7d1db26fee1ad1678778e8181a3ce4d237f541",
    f"{R104}/loptics_agreement_by_residual.csv": "d390ca4956ec135ca9f03a4777f68127c7b000dea91be9a6521dfbbeb4b23e1d",
    f"{R104}/run_to_run_floor.csv": "713b1fe19072fc6f34b6b07cb47dc40c42802c726108e59c2a32fd8ec2c7c848",
    f"{R105}/qe_pairs.csv": "aacc3d7ed97ba626dc3df07c6226210bb8c8b4628686866c9bc4812b9649767d",
    f"{R105}/qe_functionals_ladder.csv": "bf0bbdea295ac4cb481c469582509b5d1a0672740c635b4c26abf6d3b6dcd176",
    f"{R105}/qe_cutoff_test.csv": "baaa4344ef1e38592dc97222fdcee47d678ea8cf77fec0943948fd8053037047",
    f"{R105}/qe_vacuum_test_top_cutoff.csv": "feb26934e6c282c310ed5321d108c235e21e19402d13c9641900a3d378db442e",
    f"{R105}/qe_spin.csv": "fe133478f1b50e903114770eefc53bd6a5279365ed080834e00267687048c184",
    f"{R105}/qe_soc.csv": "ebec68ce306c19a41aa0121ccb039f033d06231966177313e107eb34d9fd9c45",
    f"{R105}/summary.json": "24958951279b2c85ef9a46f8054b2b7b615cfa5982f1c6a891bb2bbe8a0aa13e",
}

SPLIT = AR.SPLIT_THRESHOLD                     # 0.05 eV, rule of the channel test
DIM_ORDER = ["2D-bulk", "intercalated ion", "3D-bulk", "0D-bulk", "1D-bulk"]
FUNCS = ["PBE", "optB88-vdW", "vdW-DF", "vdW-DF2"]
QE_PAIRS_T3 = ["MgCl2", "CdI2", "AlClO", "MgH2O2"]
CT_METHODS = ["OptB88vdW", "PBE", "HSE06", "PBE0"]
FIG3_PAIRS = (("AlHO2", "JVASP-14432", "JVASP-12038"), ("SnO", "JVASP-5888", "JVASP-281"))
FIG4_MONOLAYER = "JVASP-20007"                  # MgCl2, the clearest channel defect (Section 4)
BAND_WINDOW = 3                                 # bands shown on each side of the edges in Figure 4(a)
MAHIDA_KEY, MAHIDA_QTY = "mahida2022", "monolayer band gap (direct)"
FULL_W = 15.0                                   # inches; figures print at half size (190 mm)

# values printed in the article that the rebuilt tables are checked against
ARTICLE = {"t1": {"2D-bulk": (444, 0.804, 0.194, 0.761)}, "t2_tail": (20, 16, 0.809, 3.426), "t2_ctrl": (29, 1, 0.000, 0.998),
      "fisher": 2.2e-8, "slope": 0.75, "cramer_v": 0.470, "chi2": 77.8, "n_families": 12, "within": 238,
      "screened": 353, "candidates": 33, "positive": 291, "cramer_v_stage1": 0.621, "chi2_stage1": 136.2,
      # the 16 entries not genuine at stage 1, before the recalculation (struck 5, not anomalous once corrected 6,
      # refuted by an independent gap 2, literature 1, metallic monolayer 2)
      "stage1_not_genuine": ["MgAl2S3", "K2PdO2", "CdS", "VCl2O", "Ge2Te", "ZnCl2", "MgCl2", "MgBr2", "AlClO",
                                "CdBr2", "CdI2", "ZrP2H2O6", "HfNCl", "Bi2SeO5", "CoH2O2", "FeCl2"]}


# ------------------------------------------------------------------------------------------- helpers
def short_class(c: str) -> str:
    c = str(c)
    for k in ("survives", "undetermined", "not reproduced", "not anomalous in either code"):
        if c.startswith(k):
            return {"survives": "survives the audit", "undetermined": "undetermined",
                    "not reproduced": "not reproduced by an independent code"}.get(k, k)
    return c


def qualifier(c: str) -> str:
    m = re.search(r"\[(.*)\]", str(c))
    return m.group(1) if m else ""


def series(s):
    return [(float(a), float(b)) for a, b in json.loads(s)] if isinstance(s, str) and s.strip() else []


def fmt(v, nd=3, sign=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return str(v)


def _integral_column(s):
    """True for a float column that only holds whole numbers (counts, cutoffs) and is not all zero."""
    if pd.api.types.is_bool_dtype(s):
        return False
    if pd.api.types.is_integer_dtype(s):
        return True                       # iterrows() upcasts ints to float in mixed rows; print them as ints
    nn = s.dropna()
    if nn.empty or not all(isinstance(x, (float, np.floating, int, np.integer)) and not isinstance(x, (bool, np.bool_))
                           for x in nn):
        return False
    v = nn.to_numpy(dtype=float)
    return v.size > 0 and bool(np.all(v == np.round(v))) and bool(np.any(np.abs(v) >= 1))


def md_table(df, title, note="", nd=3, signed=(), nd_cols=None, int_cols=()):
    cols = list(df.columns)
    nd_cols = dict(nd_cols or {})
    ints = {c for c in cols if c not in signed and c not in nd_cols and _integral_column(df[c])} | set(int_cols)
    head = [f"{c:g}" if isinstance(c, (float, np.floating)) else str(c) for c in cols]
    lines = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in ints and isinstance(v, (float, np.floating, int, np.integer)) and np.isfinite(float(v)):
                cells.append(str(int(round(v))))
            else:
                cells.append(fmt(v, nd_cols.get(c, nd), c in signed))
        lines.append("| " + " | ".join(cells) + " |")
    if note:
        lines += ["", note]
    return "\n".join(lines) + "\n"


def label_positions(lines, bands, xmax, ylim, gap, x_frac=(0.55, 1.0)):
    """Place the text of each horizontal reference line just above or just below it, on the right side of a
    band panel, so that labels do not sit on bands, on another line or on each other. lines: list of
    (key, y, text, colour, preferred side +1/-1). bands: list of (x array, E array [k, band]). Returns
    [(y_text, va)] in the order of lines. Exhaustive over the 2^n side choices (n <= 3)."""
    import itertools
    r = ylim[1] - ylim[0]
    h, off = 0.075 * r, 0.015 * r
    Es = [b[1][(b[0] >= x_frac[0] * xmax) & (b[0] <= x_frac[1] * xmax)] for b in bands]
    Es = np.concatenate([e.ravel() for e in Es]) if Es else np.array([])
    ys = [ln[1] for ln in lines]

    def box(y, side):
        return (y + off, y + off + h) if side > 0 else (y - off - h, y - off)

    best, best_cost = None, None
    for sides in itertools.product((+1, -1), repeat=len(lines)):
        boxes = [box(y, sd) for y, sd in zip(ys, sides)]
        cost = 0.0
        for k, (lo, hi) in enumerate(boxes):
            cost += 10.0 * float(((Es > lo) & (Es < hi)).sum())                     # band points under the label
            cost += 100.0 * sum(lo < y < hi for m, y in enumerate(ys) if m != k)     # another reference line
            cost += 100.0 * (lo < ylim[0] or hi > ylim[1])
            for m in range(k + 1, len(boxes)):
                cost += 100.0 * max(0.0, min(hi, boxes[m][1]) - max(lo, boxes[m][0])) / h
            cost += 0.5 * (sides[k] != lines[k][4])                                  # mild preference
        if best_cost is None or cost < best_cost:
            best, best_cost = sides, cost
    return [((y + off) if sd > 0 else (y - off), "bottom" if sd > 0 else "top") for y, sd in zip(ys, best)]


def gap_label_y(gap, line_ys, ylim):
    """Height for the 'path gap' text inside the shaded gap, kept clear of the reference lines."""
    r = ylim[1] - ylim[0]
    if gap < 0.15 * r:
        return gap / 2
    for f in (0.5, 0.3, 0.7, 0.2, 0.8):
        y = f * gap
        if all(abs(y - yl) > 0.06 * r for yl in line_ys):
            return y
    return 0.5 * gap


def cramers_v(table):
    from scipy.stats import chi2_contingency
    chi2, p, dof, _ = chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))), float(chi2), int(dof), float(p)


# ---------------------------------------------------------------------------------------------- main
def main(override_root: str | None = None, read_2d_fn=read_2d, load_dft3d_fn=load_dft3d, zip_dir: str | None = None,
         skip_archives: bool = False):
    proj = project_root(override_root)
    with Run(proj, "06_tables_figures", "step 06") as run:

        run.stage("1. inputs (each pinned by SHA-256; a different file stops the run)")
        got = {}
        for i, (rel, want) in enumerate(PINNED.items(), 1):
            p = run.read(proj / rel, f"I{i:02d}")
            h = run.inputs[str(p)]
            run.check(f"I{i:02d}", f"{rel} is the archived file", h == want,
                      observed=h[:16], expected=want[:16], gate=True)
            got[rel] = p
        rd = lambda rel: pd.read_csv(got[rel])                                    # noqa: E731
        tau = float(json.loads(got["data/processed/noise_floor.json"].read_text())["independent_setting_groups"]["p95"])
        run.value("tau (eV)", tau, "data/processed/noise_floor.json independent_setting_groups.p95")
        ds = pd.read_parquet(got["data/processed/dataset_v1.parquet"])
        qf, oof, s1 = rd("data/processed/quality_flags_v1.csv"), rd("data/ml/oof_predictions_v1.csv"), rd("data/candidates/candidates_stage1.csv")
        P3, Q, FL = rd(f"{R103}/pairs.csv"), rd(f"{R105}/qe_pairs.csv"), rd(f"{R105}/qe_functionals_ladder.csv")
        CAV = rd(f"{R104}/candidates_all_values.csv")
        q5 = json.loads(got[f"{R105}/summary.json"].read_text())
        s3 = json.loads(got[f"{R103}/summary.json"].read_text())
        import matplotlib
        import ase
        import scipy
        run.info("I90", "matplotlib / ase / scipy / pandas", observed=f"{matplotlib.__version__} / {ase.__version__} / "
                 f"{scipy.__version__} / {pd.__version__}")
        family, found = FS.register_fonts()
        run.check("I91", "Liberation Sans fonts registered",
                  family == FS.FONT_NAME and len(found) == 4, observed=f"{family}; {len(found)} files", soft=True)
        out = run.out
        tdir, fdir = out / "tables", out / "figures"
        tdir.mkdir(exist_ok=True)
        fdir.mkdir(exist_ok=True)
        md = ["# Tables 1 to 5 and source tables of the supplementary file", "",
              f"Numbers rounded for print; the CSV files keep full precision. tau = {tau:.4f} eV.", ""]

        # ------------------------------------------------------------------ 2. the population
        run.stage("2. the screened population (frozen snapshot)")
        nm = ds[~ds["is_both_metal"]]
        prim = ds[ds["is_primary"]].merge(qf[["jid_2d", "is_clean"]], on="jid_2d", how="left")
        clean = prim[prim["is_clean"] == True].copy()                          # noqa: E712
        n_screen = len(clean)
        n_cand = int((clean.delta_gap < -tau).sum())
        n_within = int((clean.delta_gap.abs() <= tau).sum())
        n_pos = int((clean.delta_gap > 0).sum())
        run.check("P01", "screened set reproduce the article (353 pairs, 33 below -tau, 238 inside, 291 positive)",
                  (n_screen, n_cand, n_within, n_pos) == (ARTICLE["screened"], ARTICLE["candidates"], ARTICLE["within"], ARTICLE["positive"]),
                  observed=(n_screen, n_cand, n_within, n_pos), expected=(353, 33, 238, 291), gate=True)
        d2 = read_2d_fn(proj)
        run.info("P02", "dft_2d table (figshare 38521268) read through jarvis-tools", observed=f"{len(d2)} rows")
        funnel = [(len(d2), "JARVIS-2D\nmonolayers"), (len(ds), "paired to\na parent"), (len(prim), "layered parent,\nnot both metallic"),
                  (n_screen, "after the\nquality screens"), (n_cand, f"candidates\nΔ < −τ")]
        run.info("P03", "screening funnel", observed=" -> ".join(str(n) for n, _ in funnel))

        # Table 1
        t1 = (nm[nm["dimensionality_3d"].isin(DIM_ORDER)].groupby("dimensionality_3d")["delta_gap"]
              .agg(n="size", frac_positive=lambda x: float((x > 0).mean()), median_eV="median", sd_eV="std")
              .reindex(DIM_ORDER).reset_index().rename(columns={"dimensionality_3d": "parent structure"}))
        na = int((nm["dimensionality_3d"] == "na").sum())
        run.info("T1a", "non-metallic pairs whose parent dimensionality is 'na' (left out of Table 1)", observed=na)
        ref1 = rd("data/processed/table1_dimensionality.csv")
        ok1 = all(abs(round(t1.loc[t1["parent structure"] == r.parent_class, c].iloc[0], 3) - getattr(r, k)) < 5e-4
                  for _, r in ref1.iterrows() if r.parent_class in DIM_ORDER
                  for c, k in (("frac_positive", "frac_delta_positive"), ("median_eV", "median_delta"), ("sd_eV", "sd_delta")))
        run.check("T1", "Table 1 rebuilt from the snapshot equals data/processed/table1_dimensionality.csv (n, fraction, median, SD)", ok1 and
                  list(t1["n"]) == [int(ref1.set_index("parent_class").loc[k, "n"]) for k in DIM_ORDER],
                  observed=list(t1["n"]), source="data/processed/table1_dimensionality.csv")
        t1.to_csv(tdir / "table1_dimensionality.csv", index=False)
        md.append(md_table(t1, "Table 1. Residual by parent structure (non-metallic pairs)", nd=3))

        # ------------------------------------------------------------------ 3. candidates master
        run.stage("3. the 33 candidates: one class each")
        cand = clean[clean.delta_gap < -tau][["jid_2d", "jid_3d", "formula_2d", "delta_gap",
                                               "optb88vdw_bandgap_2d", "optb88vdw_bandgap_3d"]].copy()
        run.check("C01", "the 33 candidates of the snapshot are the 33 rows of the stage-1 candidate list",
                  set(cand.jid_2d) == set(s1.jid_2d) and len(s1) == 33, observed=len(set(cand.jid_2d) & set(s1.jid_2d)),
                  expected=33, gate=True)
        M = s1.rename(columns={"formula_2d": "formula", "delta_optb88": "delta_stored", "gap_2d": "stored_2d",
                               "gap_3d": "stored_3d"})[["formula", "jid_2d", "jid_3d", "chem_family", "stored_3d", "stored_2d",
                                                         "delta_stored", "status", "reason", "verification", "c2db_gap_pbe"]].copy()
        dmax = (M.set_index("jid_2d")["delta_stored"] - cand.set_index("jid_2d")["delta_gap"]).abs().max()
        run.check("C02", "the stage-1 candidate list residuals equal the snapshot residuals", dmax < 1.5e-3, observed=f"max |diff| {dmax:.4f}")
        p3 = P3.set_index("jid_2d")
        for c in ("usable", "2d_ok", "2d_reason", "2d_split", "2d_gap_lo", "2d_gap_hi", "delta_lo", "delta_hi", "defect_2d"):
            M[f"s03_{c}"] = M["jid_2d"].map(p3[c])
        cav = CAV.set_index("jid_2d")
        for c, n in (("2d_lo", "loptics_2d"), ("2d_bs_lo", "bandst_2d_lo"), ("2d_bs_hi", "bandst_2d_hi"), ("ct2021_2d", "ct2021_2d")):
            M[n] = M["jid_2d"].map(cav[c]) if c in cav else np.nan
        qv = Q.set_index("jid_2d")
        for c in ("tier", "delta_qe", "delta_best", "delta_u", "margin_best", "ecut_top_2d", "ecut_top_3d", "qe_2d_best",
                  "qe_3d_best", "classification", "side_calibrated_top", "qe_2d_calibrated_top"):
            M[f"qe_{c}" if not c.startswith("qe_") else c] = M["jid_2d"].map(qv[c])
        cls, why = [], []
        for _, r in M.iterrows():
            if r["status"] == "REMOVED":
                cls.append("struck by the structural audit")
                why.append(str(r["reason"]))
            elif pd.notna(r["qe_classification"]):
                cls.append(short_class(r["qe_classification"]))
                why.append(qualifier(r["qe_classification"]))
            elif str(r["s03_2d_reason"]) == "non-zero moment":
                cls.append("not testable")
                why.append("monolayer archive has a non-zero moment (step 03 gate): outside the channel test and the "
                           "closed-shell independent calculation" + ("; stored monolayer gap 0 (metallic)" if r["stored_2d"] == 0 else ""))
            else:
                cls.append("unclassified")
                why.append("")
        M["final_class"], M["class_note"] = cls, why
        counts = M["final_class"].value_counts().to_dict()
        run.check("C03", "every candidate has one class", "unclassified" not in counts, observed=counts, gate=True)
        q_counts = {short_class(k): 0 for k in q5["classification"].values()}
        for v in q5["classification"].values():
            q_counts[short_class(v)] += 1
        cq = M[M.qe_classification.notna()]["final_class"].value_counts().to_dict()
        run.check("C04", "classes of the 25 QE-computed candidates equal the summary of step 05 (controls excluded)",
                  cq == {k: v for k, v in q_counts.items() if k != "not anomalous in either code"},
                  observed=cq, expected={k: v for k, v in q_counts.items() if k != "not anomalous in either code"},
                  source=f"{R105}/summary.json")
        run.check("C05", "class counts of the 33: struck 5, not reproduced 18, survive 6, undetermined 1, not testable 3",
                  counts == {"not reproduced by an independent code": 18, "survives the audit": 6, "struck by the structural audit": 5,
                             "not testable": 3, "undetermined": 1}, observed=counts)
        M["ev_spin_archive"] = M["s03_usable"].fillna(False).astype(bool)
        M["ev_c2db"] = M["c2db_gap_pbe"].notna()
        M["ev_qe"] = M["qe_classification"].notna()
        M["ev_lit_hybrid"] = M["verification"].astype(str).eq("hybrid-confirmed")
        M = M.sort_values("delta_stored").reset_index(drop=True)
        M.to_csv(out / "candidates_master.csv", index=False)

        # ------------------------------------------------------------------ 4. tables
        run.stage("4. main and supplementary tables")
        # Table 2: channel test
        aud = rd("data/channel_audit/spin_channel_pairs.csv")
        grp = dict(zip(aud.jid_2d, aud.group.map({"anomalous tail": "tail", "control": "control"})))
        U = P3[P3.usable].copy()
        U["group"] = U.jid_2d.map(grp)
        rows = []
        for g, lab in (("tail", "anomalous tail, retained by the structural audit"), ("control", "control, random outside the tail")):
            s = U[U.group == g]
            k = int((s["2d_split"] > SPLIT).sum())
            lo, hi = cp_ci(k, len(s))
            rows.append({"group": lab, "n": len(s), "channels disagree": k, "rate_pct": 100 * k / len(s),
                         "ci95_low_pct": 100 * lo, "ci95_high_pct": 100 * hi, "median split (eV)": float(s["2d_split"].median()),
                         "max split (eV)": float(s["2d_split"].max()), "parents defective": int(s.defect_3d.sum())})
        pa = U[U.group.isin(["tail", "control"])]
        t2a = pd.DataFrame(rows)
        pf = fisher_greater(rows[0]["channels disagree"], rows[0]["n"], rows[1]["channels disagree"], rows[1]["n"])
        run.check("T2a", "Table 2 audit rows reproduce the article (tail 20/16, median 0.809, max 3.426; control 29/1, 0.000, 0.998)",
                  (rows[0]["n"], rows[0]["channels disagree"], round(rows[0]["median split (eV)"], 3), round(rows[0]["max split (eV)"], 3),
                   rows[1]["n"], rows[1]["channels disagree"], round(rows[1]["median split (eV)"], 3), round(rows[1]["max split (eV)"], 3))
                  == ARTICLE["t2_tail"] + ARTICLE["t2_ctrl"], observed=(rows[0]["n"], rows[0]["channels disagree"], rows[0]["median split (eV)"],
                                                              rows[0]["max split (eV)"], rows[1]["n"], rows[1]["channels disagree"],
                                                              rows[1]["median split (eV)"], rows[1]["max split (eV)"]))
        run.check("T2b", "one-sided Fisher p reproduces step 03 (2.18e-8)", abs(pf - s3["fisher_p"]) < 1e-12, observed=f"{pf:.4g}")
        par = {"parents audited": len(pa), "parents defective": int(pa.defect_3d.sum()),
               "of them spin-polarized (ISPIN 2)": int((pa["3d_ispin"] == 2).sum())}
        run.info("T2c", "parents of the 49 audited pairs", observed=par)
        bins = rd(f"{R103}/defect_rate_by_residual.csv")
        t2b = bins.assign(rate_pct=100 * bins.rate, ci95_low_pct=100 * bins.ci95_low, ci95_high_pct=100 * bins.ci95_high)[
            ["bin", "n", "monolayer_defective", "rate_pct", "ci95_low_pct", "ci95_high_pct", "parent_defective"]]
        tail_n = int(bins.iloc[0]["n"])
        rest = bins.iloc[1:]
        pfull = fisher_greater(int(bins.iloc[0].monolayer_defective), tail_n, int(rest.monolayer_defective.sum()), int(rest.n.sum()))
        run.check("T2d", "full population: tail vs rest Fisher p reproduces step 03 (9.3e-12)", abs(pfull - s3["full_population_fisher_p"]) < 1e-15,
                  observed=f"{pfull:.4g}")
        neg = bins.iloc[:2]
        rest2 = bins.iloc[2:]
        p01 = fisher_greater(int(neg.monolayer_defective.sum()), int(neg.n.sum()), int(rest2.monolayer_defective.sum()), int(rest2.n.sum()))
        run.value("Delta < -0.1 vs rest: monolayer defective", f"{int(neg.monolayer_defective.sum())}/{int(neg.n.sum())} vs "
                  f"{int(rest2.monolayer_defective.sum())}/{int(rest2.n.sum())}, p {p01:.2g}", f"{R103}/defect_rate_by_residual.csv")
        t2a.to_csv(tdir / "table2a_channel_test_audit.csv", index=False)
        t2b.to_csv(tdir / "table2b_channel_test_by_residual.csv", index=False)
        md.append(md_table(t2a, "Table 2a. Channel test, audited candidates and controls",
                           f"One-sided Fisher exact p = {pf:.2g}. Parents of these pairs: {par['parents defective']} of "
                           f"{par['parents audited']} defective ({par['of them spin-polarized (ISPIN 2)']} spin-polarized).", nd=3,
                           nd_cols={"rate_pct": 1, "ci95_low_pct": 1, "ci95_high_pct": 1}))
        md.append(md_table(t2b, "Table 2b. Channel test over all usable screened pairs, by stored residual",
                           f"Tail vs rest one-sided Fisher p = {pfull:.2g}; residual below -0.1 eV vs rest p = {p01:.2g}. "
                           "Clopper-Pearson 95% intervals.", nd=1))

        # Table 3: functionals
        rows = []
        for lab in QE_PAIRS_T3:
            g = FL[FL.label == lab].set_index("functional")
            if set(FUNCS) - set(g.index):
                run.fail("T3", f"{lab}: a functional is missing from qe_functionals_ladder.csv", observed=list(g.index))
                continue
            d = {f: float(g.loc[f, "delta_top"]) for f in FUNCS}
            u = {f: float(g.loc[f, "u_delta"]) for f in FUNCS}
            r = {"pair": lab}
            for f in FUNCS:
                r[f"Delta {f}"], r[f"U {f}"] = d[f], u[f]
            r["spread"] = max(d.values()) - min(d.values())
            r["optB88-vdW minus PBE: monolayer"] = float(g.loc["optB88-vdW", "offset_2d_vs_pbe"])
            r["optB88-vdW minus PBE: parent"] = float(g.loc["optB88-vdW", "offset_3d_vs_pbe"])
            r["optB88-vdW minus PBE: Delta"] = float(g.loc["optB88-vdW", "ddelta_vs_pbe"])
            r["monolayer top cutoff (Ry)"] = float(g.loc["optB88-vdW", "ecut_2d_top"])
            r["optB88-vdW Delta, single 60 Ry run"] = float(g.loc["optB88-vdW", "qe60_delta_60"])
            jid = str(g.loc["optB88-vdW", "jid_2d"])
            r["stored Delta"] = float(p3.loc[jid, "delta_gap"])
            r["archive higher-channel Delta"] = float(p3.loc[jid, "delta_hi"])
            same = len({np.sign(x + tau) for x in d.values()}) == 1 and all(abs(x + tau) > max(u[f], 0.05) for f, x in d.items())
            r["same side of -tau in all four"] = same
            rows.append(r)
        t3 = pd.DataFrame(rows)
        run.check("T3", "Table 3: every pair on the same side of -tau in all four functionals",
                  bool(t3["same side of -tau in all four"].all()), observed=dict(zip(t3.pair, t3["same side of -tau in all four"])))
        mg = t3.set_index("pair").loc["MgH2O2"]
        run.check("T3b", "MgH2O2 row of Table 3", abs(mg["Delta optB88-vdW"] + 1.203) < 5e-4 and
                  abs(mg["Delta PBE"] + 1.086) < 5e-4 and abs(mg["spread"] - 0.636) < 1e-3,
                  observed=f"optB88 {mg['Delta optB88-vdW']:.3f}, PBE {mg['Delta PBE']:.3f}, spread {mg['spread']:.3f}")
        t3.to_csv(tdir / "table3_functionals.csv", index=False)
        md.append(md_table(t3, "Table 3. Functional dependence of the residual (QE 7.6, converged cutoff ladders)",
                           "Delta at the top of both ladders (monolayer: three agreeing cutoffs; parent: two), +- U. "
                           "The last cutoff column is a single run at 60 Ry.", signed=[c for c in t3.columns if c.startswith(("Delta", "optB88", "stored", "archive"))]))

        # Table 4: outcome
        t4 = []
        for c in FS.CLASS_ORDER[:5]:
            s = M[M.final_class == c]
            t4.append({"outcome": c, "n": len(s), "compounds": ", ".join(s.formula),
                       "with archive channel test": int(s.ev_spin_archive.sum()), "with QE": int(s.ev_qe.sum()),
                       "with C2DB": int(s.ev_c2db.sum()), "hybrid-level, same workflow (C&T 2021)": int(s.ev_lit_hybrid.sum())})
        t4 = pd.DataFrame(t4)
        run.check("T4", "Table 4 sums to the 33 candidates", int(t4.n.sum()) == 33, observed=int(t4.n.sum()))
        t4.to_csv(tdir / "table4_outcome.csv", index=False)
        md.append(md_table(t4, "Table 4. Outcome for the 33 candidates (steps 03 and 05)",
                           "Survives the audit: semilocal DFT, not a confirmed physical effect. Undetermined: converged "
                           "Delta_QE within 0.05 eV of -tau. Not testable: monolayer archive with a non-zero moment."))

        # Table 5: Choudhary and Tavazza
        lit = rd(LIT_CT)
        rec = rd(f"{R104}/choudhary2021_reconciliation.csv").set_index("jid_2d")
        rows = []
        for jid, g in lit.groupby("jid_2d", sort=False):
            r = {"compound (as published)": g.compound_as_published.iloc[0], "jid_2d": jid}
            for m in CT_METHODS:
                mono = g[(g.method == m) & (g.quantity == "monolayer band gap")].value_eV
                bulk = g[(g.method == m) & (g.quantity == "bulk band gap")].value_eV
                r[m] = float(mono.iloc[0] - bulk.iloc[0]) if len(mono) == 1 and len(bulk) == 1 else np.nan
            r["snapshot stored Delta"] = float(rec.loc[jid, "snapshot_delta"]) if jid in rec.index else np.nan
            r["QE Delta (this work)"] = float(qv.loc[jid, "delta_best"]) if jid in qv.index else np.nan
            r["QE U"] = float(qv.loc[jid, "delta_u"]) if jid in qv.index else np.nan
            r["where in this study"] = rec.loc[jid, "where"] if jid in rec.index else ""
            lv = [r[m] for m in CT_METHODS]
            r["worst level"] = max(lv)
            r["below -tau at every level"] = bool(all(x < -tau for x in lv))
            rows.append(r)
        t5 = pd.DataFrame(rows).sort_values("OptB88vdW")
        chk = [(abs(t5.set_index("jid_2d").loc[j, "OptB88vdW"] - rec.loc[j, "ct_delta_opt"]) < 1e-9 and
                abs(t5.set_index("jid_2d").loc[j, "HSE06"] - rec.loc[j, "ct_hse_delta"]) < 1e-9 and
                abs(t5.set_index("jid_2d").loc[j, "PBE0"] - rec.loc[j, "ct_pbe0_delta"]) < 1e-9) for j in t5.jid_2d]
        run.check("T5", "Table 5: 14 compounds; OptB88vdW, HSE06 and PBE0 residuals equal the reconciliation of step 04",
                  len(t5) == 14 and all(chk), observed=f"{len(t5)} compounds, {sum(chk)} agree")
        t5.to_csv(tdir / "table5_choudhary_tavazza.csv", index=False)
        md.append(md_table(t5, "Table 5. Compounds reported as anomalous by Choudhary and Tavazza (2021), every theory level",
                           f"Residuals from Tables I and II of doi:10.1103/PhysRevMaterials.5.054602 (file {LIT_CT}"
                           "). QE: this work, converged optB88-vdW.", signed=CT_METHODS + ["snapshot stored Delta",
                                                                                                    "QE Delta (this work)", "worst level"]))

        # S1: candidates
        s1o = M[["formula", "jid_2d", "jid_3d", "chem_family", "stored_3d", "stored_2d", "delta_stored", "s03_2d_split",
                 "s03_2d_gap_lo", "s03_2d_gap_hi", "s03_delta_lo", "s03_delta_hi", "loptics_2d", "bandst_2d_lo", "bandst_2d_hi",
                 "c2db_gap_pbe", "qe_tier", "qe_delta_qe", "qe_delta_best", "qe_delta_u", "qe_margin_best", "final_class",
                 "class_note", "ev_spin_archive", "ev_qe", "ev_c2db", "ev_lit_hybrid"]].rename(columns={
            "s03_2d_split": "split", "s03_2d_gap_lo": "lower channel", "s03_2d_gap_hi": "higher channel",
            "s03_delta_lo": "Delta_lo", "s03_delta_hi": "Delta_hi", "c2db_gap_pbe": "C2DB gap (PBE, with SOC)",
            "qe_tier": "QE tier", "qe_delta_qe": "Delta_QE 60 Ry", "qe_delta_best": "Delta_QE converged", "qe_delta_u": "U",
            "qe_margin_best": "margin to -tau"})
        s1o.to_csv(tdir / "candidates.csv", index=False)
        md.append(md_table(s1o.drop(columns=["class_note"]), "Table S1. The 33 candidates",
                           "Channels and Delta_lo/Delta_hi: step 03 (archived DFT-SCF run); LOPTICS and OPT-Bandst: step 04; "
                           "QE: step 05 (Delta_QE converged = monolayer and parent at the top of their ladders). The C2DB gap includes "
                           "spin-orbit coupling. For the three not-testable entries the archived channel values are listed for completeness only: "
                           "the step 03 gate excludes them because the monolayer run carries a non-zero moment.", signed=["delta_stored", "Delta_lo", "Delta_hi", "Delta_QE 60 Ry", "Delta_QE converged"]))

        # S8: sweep over tau
        sw1, sw3, sw4 = rd(f"{R101}/partition_sweep.csv"), rd(f"{R103}/corrected_partition_sweep.csv"), rd(f"{R104}/loptics_partition_sweep.csv")
        grid = sorted(set(sw1.tau_eV) | set(sw3.tau_eV) | set(sw4.tau_eV))
        qc = Q[Q.tier.isin(["A", "B", "C"])]
        rows = []
        for t in grid:
            r = {"tau_eV": t}
            for df, cols, pre in ((sw1, ["anomalous", "within", "conventional"], "stored "),
                                  (sw3, ["corrected_anomalous", "dissolved", "created"], "channel-corrected "),
                                  (sw4, ["loptics_anomalous"], "")):
                hit = df[np.isclose(df.tau_eV, t)]
                for c in cols:
                    r[pre + c] = int(hit[c].iloc[0]) if len(hit) else np.nan
            ins = qc[qc.delta_stored < -t]
            dec = (ins.delta_best + t).abs() > np.maximum(ins.delta_u, 0.05)
            r["QE-computed candidates in the screen"] = len(ins)
            r["QE: below -tau"] = int(((ins.delta_best < -t) & dec).sum())
            r["QE: undetermined"] = int((~dec).sum())
            r["QE: not below -tau"] = int(((ins.delta_best > -t) & dec).sum())
            rows.append(r)
        s8 = pd.DataFrame(rows)
        row0 = s8[np.isclose(s8.tau_eV, 0.5317)].iloc[0]
        run.check("S8", "S8 at tau 0.5317: 33 stored, 11 channel-corrected, QE 6 below / 1 undetermined / 18 not below",
                  (row0["stored anomalous"], row0["channel-corrected corrected_anomalous"], row0["QE: below -tau"],
                   row0["QE: undetermined"], row0["QE: not below -tau"]) == (33, 11, 6, 1, 18),
                  observed=(row0["stored anomalous"], row0["channel-corrected corrected_anomalous"], row0["QE: below -tau"],
                            row0["QE: undetermined"], row0["QE: not below -tau"]))
        s8.to_csv(tdir / "tau_sweep.csv", index=False)
        md.append(md_table(s8, "Table S8. Counts against the criterion tau",
                           "Stored: step 01. Channel-corrected: step 03 (usable pairs only). LOPTICS: step 04. QE: the 25 QE-computed "
                           "candidates that are inside the stored screen at that tau (entries admitted only at lower tau have no "
                           "QE value).", nd=3, nd_cols={"tau_eV": 4}, int_cols=[c for c in s8.columns if c != "tau_eV"]))

        # S9: channel identification
        s9 = Q[Q.tier.isin(["A", "B", "C"])][["formula", "jid_2d", "tier", "scf_2d_lo", "scf_2d_hi", "loptics_2d", "qe_2d_top",
                                              "ecut_top_2d", "offset_parent", "qe_2d_calibrated_top", "side_calibrated_top"]].copy()
        s9["bandst_lo"] = s9.jid_2d.map(cav["2d_bs_lo"]) if "2d_bs_lo" in cav else np.nan
        s9["bandst_hi"] = s9.jid_2d.map(cav["2d_bs_hi"]) if "2d_bs_hi" in cav else np.nan
        s9["C2DB (PBE, with SOC)"] = s9.jid_2d.map(dict(zip(s1.jid_2d, s1.c2db_gap_pbe)))
        soc = rd(f"{R105}/qe_soc.csv").set_index("jid_2d")
        s9["C2DB, SOC removed, optB88-vdW scale"] = s9.jid_2d.map(soc["c2db_without_soc_as_optb88"])
        defect = s9[(s9.scf_2d_hi - s9.scf_2d_lo) > SPLIT]
        sides = defect.side_calibrated_top.value_counts().to_dict()
        run.check("S9", "defective monolayers: the converged, parent-calibrated QE gap never sides with the lower channel",
                  "lower channel" not in sides, observed=sides)
        s9.to_csv(tdir / "channel_identification.csv", index=False)
        md.append(md_table(s9, "Table S9. Which archived channel the independent calculations match",
                           "QE calibrated = QE monolayer gap at the top of its ladder minus the QE-JARVIS parent offset; side within "
                           "0.15 eV."))

        # S12: duplicate groups
        fg, gv = rd(f"{R101}/floor_groups.csv"), rd(f"{R102}/group_verdicts.csv")
        s13 = fg.merge(gv[["mp_id", "all_pairs_match"]], on="mp_id", how="left")[
            ["mp_id", "n_members", "formulas", "spg", "encut", "gaps_eV", "spread_eV", "same_formula", "same_spg", "all_pairs_match"]]
        s13 = s13.rename(columns={"all_pairs_match": "StructureMatcher: same structure"}).sort_values("spread_eV", ascending=False)
        nrep = int(s13["StructureMatcher: same structure"].sum())
        run.check("S12", "42 duplicate groups, 40 of them repeat calculations of one structure (step 02)", len(s13) == 42 and nrep == 40,
                  observed=f"{len(s13)} groups, {nrep} same structure")
        s13.to_csv(tdir / "duplicate_groups.csv", index=False)
        md.append(md_table(s13, "Table S12. The 42 duplicate groups behind tau", nd=3))

        # S13 to S15: recalculation
        s14 = Q[["formula", "jid_2d", "jid_3d", "tier", "delta_stored", "delta_qe", "delta_best", "delta_u", "margin_best",
                 "ecut_top_2d", "ecut_top_3d", "qe_2d_best", "qe_3d_best", "classification"]].copy()
        s14.to_csv(tdir / "qe_pairs.csv", index=False)
        md.append(md_table(s14, "Table S13. Independent calculation, all 28 pairs (step 05)",
                           signed=["delta_stored", "delta_qe", "delta_best"]))
        ct = rd(f"{R105}/qe_cutoff_test.csv")
        long = [{"formula": r.formula, "jid": r.jid, "side": r.side, "ecut_Ry": e, "gap_eV": g, "converged": r.converged, "u": r.u}
                for _, r in ct.iterrows() for e, g in series(r.series)]
        s15 = pd.DataFrame(long)
        s15.to_csv(tdir / "qe_cutoff_ladders.csv", index=False)
        vt = rd(f"{R105}/qe_vacuum_test_top_cutoff.csv")
        vt.to_csv(tdir / "qe_vacuum_at_top_cutoff.csv", index=False)
        wide = s15[s15.side == "2d"].pivot_table(index="formula", columns="ecut_Ry", values="gap_eV")
        md.append(md_table(wide.reset_index(), "Table S14. Monolayer optB88-vdW gap along the cutoff ladder (eV)", nd=3))
        sp = rd(f"{R105}/qe_spin.csv")
        sp.to_csv(tdir / "qe_spin_tests.csv", index=False)
        soc.reset_index().to_csv(tdir / "qe_soc.csv", index=False)
        md.append(md_table(sp, "Table S15. Spin tests (PBE, 60 Ry)",
                           "mag: absolute magnetisation (muB per cell) of the total-moment-0 run from an alternating start. "
                           "dE_m2: E(M = 2) - E(M = 0) with fixed band occupations, an upper bound for the lowest M = 2 state."))
        (tdir / "tables.md").write_text("\n".join(md))

        # ------------------------------------------------------------------ 5. figures
        run.stage("5. figures")
        FS.apply_publication_style(FS.FigureStyle(font_size=16, axes_linewidth=2.0))
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch, Patch
        from matplotlib.lines import Line2D
        figs = {}
        C, G = FS.PALETTE, FS.GREYS

        # Figure 1 -------------------------------------------------------------------------
        fig = plt.figure(figsize=(FULL_W, 8.6))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.42], width_ratios=[1, 1.15], hspace=0.35, wspace=0.28)
        ax = fig.add_subplot(gs[0, 0])
        y0, gp, gm = 0.0, 1.0, -0.6
        for x0, delta, col, lab in ((0.0, gp, C["blue_main"], f"Δ > 0\n{n_pos} of {n_screen}"),
                                    (1.6, gm, C["red_strong"], f"Δ < 0\n{n_screen - n_pos} of {n_screen}")):
            ax.add_patch(FancyBboxPatch((x0, -0.15), 1.0, 0.15, boxstyle="square,pad=0", fc=C["neutral"], ec="black", lw=1.5))
            top = 2.0 + delta
            ax.add_patch(FancyBboxPatch((x0, top), 1.0, 0.15, boxstyle="square,pad=0", fc=col, ec="black", lw=1.5, alpha=0.9))
            ax.annotate("", (x0 + 0.35, top), (x0 + 0.35, 0.0), arrowprops=dict(arrowstyle="<->", lw=2, color="black",
                                                                                 shrinkA=0, shrinkB=0))
            ax.text(x0 + 0.42, top / 2, r"$E_g^{\rm 2D}$", va="center", ha="left")
            ax.annotate("", (x0 + 1.12, top + (0.15 if delta > 0 else 0.0)), (x0 + 1.12, 2.0),
                        arrowprops=dict(arrowstyle="-|>", lw=2.5, color=col, shrinkA=0, shrinkB=0, mutation_scale=22))
            ax.text(x0 + 1.18, 2.0 + delta / 2, "Δ > 0" if delta > 0 else "Δ < 0", color=col, va="center", fontsize=15)
            ax.text(x0 + 0.5, -0.55, lab, ha="center", va="top", color=col, fontsize=17)
        ax.axhline(2.0, color=G["grey_1"], ls="--", lw=2)
        ax.text(1.36, 1.95, r"parent $E_g^{\rm 3D}$", ha="center", va="top", color=G["grey_2"], fontsize=15)
        ax.set_xlim(-0.2, 3.35)
        ax.set_ylim(-1.5, 3.4)
        ax.axis("off")
        FS.panel_label(ax, "(a)", x=-0.02, y=0.98)
        ax = fig.add_subplot(gs[0, 1])
        dv = clean.delta_gap.to_numpy()
        ax.axvspan(-tau, tau, color=C["neutral"], alpha=0.6, lw=0)
        ax.hist(dv, bins=np.arange(-4.2, 2.81, 0.1), color=C["blue_secondary"], edgecolor="black", lw=1.0)
        ax.axvline(0, color="black", lw=1.5, ls="--")
        ax.set_xlabel(r"$\Delta = E_g^{\rm 2D} - E_g^{\rm 3D}$ (eV)")
        ax.set_ylabel(f"pairs (of {n_screen} screened)")
        ax.text(0.03, 0.95, f"Δ < −τ: {n_cand}", transform=ax.transAxes, color=C["red_strong"], va="top")
        ax.text(0.03, 0.86, f"|Δ| ≤ τ: {n_within}", transform=ax.transAxes, color=G["grey_2"], va="top")
        ax.text(0.03, 0.77, f"Δ > τ: {int((dv > tau).sum())}", transform=ax.transAxes, color=C["blue_main"], va="top")
        ax.text(0.03, 0.66, f"gray band: |Δ| ≤ τ = {tau:.3f} eV", transform=ax.transAxes, color=G["grey_2"], va="top",
                fontsize=14)
        FS.panel_label(ax, "(b)")
        ax = fig.add_subplot(gs[1, :])
        nb = len(funnel)
        for i, (n, lab) in enumerate(funnel):
            x = i * 1.25
            last = i == nb - 1
            ax.add_patch(FancyBboxPatch((x, 0), 1.0, 1.0, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        fc=C["red_1"] if last else "#F4F4F4", ec=C["red_strong"] if last else G["grey_2"], lw=2))
            ax.text(x + 0.5, 0.68, f"{n}", ha="center", va="center", fontsize=24, color=C["red_strong"] if last else "black")
            ax.text(x + 0.5, 0.28, lab, ha="center", va="center", fontsize=14, color=G["grey_2"])
            ax.add_patch(FancyBboxPatch((x + 0.1, 0.06), 0.8 * n / funnel[0][0], 0.05, boxstyle="square,pad=0",
                                        fc=C["red_strong"] if last else G["grey_1"], lw=0))
            if not last:
                ax.annotate("", (x + 1.22, 0.5), (x + 1.03, 0.5), arrowprops=dict(arrowstyle="-|>", lw=2, color=G["grey_2"]))
        ax.set_xlim(-0.05, nb * 1.25 - 0.2)
        ax.set_ylim(-0.05, 1.05)
        ax.axis("off")
        FS.panel_label(ax, "(c)", x=-0.01, y=1.0)
        figs["figure1_population"] = FS.finalize_figure(fig, fdir / "figure1_population", tight=False)

        # Figure 2 -------------------------------------------------------------------------
        fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 6.0), gridspec_kw=dict(width_ratios=[1, 1.15, 1.25]))
        ax = axs[0]
        lay, oth = nm[nm.is_primary], nm[~nm.is_primary]
        ax.scatter(oth.optb88vdw_bandgap_3d, oth.optb88vdw_bandgap_2d, s=28, marker="^", facecolor="none",
                   edgecolor=G["grey_1"], lw=1.0, label=f"other parent ({len(oth)})")
        ax.scatter(lay.optb88vdw_bandgap_3d, lay.optb88vdw_bandgap_2d, s=28, color=C["blue_secondary"], alpha=0.75,
                   edgecolor="none", label=f"layered parent ({len(lay)})")
        from scipy.stats import linregress
        lr = linregress(lay.optb88vdw_bandgap_3d, lay.optb88vdw_bandgap_2d)
        xx = np.array([0, 7.5])
        ax.plot(xx, xx, ls="--", color="black", lw=1.8, label="Δ = 0")
        ax.plot(xx, lr.intercept + lr.slope * xx, color=C["red_strong"], lw=2.5, label=f"fit, slope {lr.slope:.2f}")
        run.check("F2a", "least-squares slope of the layered pairs reproduce the article (0.75)", round(lr.slope, 2) == ARTICLE["slope"],
                  observed=f"{lr.slope:.4f}")
        ax.set_xlim(0, 7.5)
        ax.set_ylim(0, 7.5)
        ax.set_xlabel(r"parent gap $E_g^{\rm 3D}$ (eV)")
        ax.set_ylabel(r"monolayer gap $E_g^{\rm 2D}$ (eV)")
        ax.legend(loc="upper left", fontsize=13, handletextpad=0.3, borderaxespad=0.2)
        FS.panel_label(ax, "(a)", x=-0.22)
        ax = axs[1]
        data = [nm[nm.dimensionality_3d == k].delta_gap.to_numpy() for k in DIM_ORDER]
        ax.axhspan(-tau, tau, color=C["neutral"], alpha=0.6, lw=0)
        vp = ax.violinplot(data, showextrema=False, widths=0.8)
        cols_v = [C["blue_main"], C["red_2"], C["green_3"], C["teal"], C["violet"]]
        for b, col in zip(vp["bodies"], cols_v):
            b.set_facecolor(col)
            b.set_edgecolor("black")
            b.set_alpha(0.75)
            b.set_linewidth(1.2)
        ax.scatter(range(1, 6), [np.median(x) for x in data], color="white", edgecolor="black", s=60, zorder=3, lw=1.5)
        ax.axhline(0, color="black", ls="--", lw=1.5)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(["2D\nbulk", "intercal.\nion", "3D\nbulk", "0D\nbulk", "1D\nbulk"], fontsize=13)
        top_ = max(x.max() for x in data)
        for i, x in enumerate(data, 1):
            ax.text(i, top_ + 0.35, f"n={len(x)}", ha="center", va="bottom", fontsize=12)
        ax.set_ylim(min(x.min() for x in data) - 0.3, top_ + 1.0)
        ax.set_ylabel(r"$\Delta$ (eV)")
        ax.set_xlabel("parent structure")
        FS.panel_label(ax, "(b)", x=-0.2)
        ax = axs[2]
        fam = oof[oof.is_clean].copy()
        fam["anom"] = fam.delta_true < -tau
        excluded = set(M[M.final_class.isin(["struck by the structural audit", "not reproduced by an independent code"])].jid_2d)
        fam["anom_after"] = fam.anom & ~fam.jid_2d.isin(excluded)
        before = fam.groupby("chem_family").agg(n=("anom", "size"), k=("anom", "sum"), k_after=("anom_after", "sum"))
        before = before.assign(rate=100 * before.k / before.n, rate_after=100 * before.k_after / before.n).sort_values(["rate", "n"])
        before = before[before.k > 0]
        y = np.arange(len(before))
        ax.barh(y + 0.2, before.rate, height=0.38, color=C["red_2"], edgecolor="black", hatch="//", lw=1.2, label="as stored")
        ax.barh(y - 0.2, before.rate_after, height=0.38, color=C["blue_main"], edgecolor="black", lw=1.2,
                label="after relabeling entries shown\nnot genuine (struck; not reproduced)")
        for yi, (_, r) in zip(y, before.iterrows()):
            ax.text(max(r.rate, r.rate_after) + 2, yi, f"{int(r.k)}→{int(r.k_after)} of {int(r.n)}", va="center", fontsize=12)
        ax.set_yticks(y)
        ax.set_yticklabels([s.replace("_noTM", " (no TM)").replace("_TM", " (TM)") for s in before.index], fontsize=13)
        ax.set_xlabel(r"monolayers with $\Delta < -\tau$ (%)")
        ax.set_xlim(0, 118)
        ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=12, ncol=1)
        tab0 = pd.crosstab(fam.chem_family, fam.anom)
        V0, chi0, dof0, p0 = cramers_v(tab0)
        run.check("F2c", "family association reproduce the article (Cramér's V 0.470, chi2 77.8, 12 families)",
                  round(V0, 3) == ARTICLE["cramer_v"] and round(chi0, 1) == ARTICLE["chi2"] and tab0.shape[0] == ARTICLE["n_families"],
                  observed=f"V {V0:.3f}, chi2 {chi0:.1f}, dof {dof0}, families {tab0.shape[0]}")
        # Every screened pair stays in the table and an entry shown not genuine is relabelled as not anomalous (n stays
        # 353). Dropping those rows instead would be a different statistic.
        sub16 = set(M[M.formula.isin(ARTICLE["stage1_not_genuine"])].jid_2d)
        fam["anom_sub"] = fam.anom & ~fam.jid_2d.isin(sub16)
        Vs, chis, _, _ = cramers_v(pd.crosstab(fam.chem_family, fam.anom_sub))
        run.check("F2d", "stage-1 relabelling of 16 entries gives Cramér's V 0.621 (chi2 136.2)",
                  len(sub16) == 16 and round(Vs, 3) == ARTICLE["cramer_v_stage1"] and round(chis, 1) == ARTICLE["chi2_stage1"],
                  observed=f"{len(sub16)} entries, V {Vs:.4f}, chi2 {chis:.2f}", expected="16, 0.621, 136.2")
        V1, chi1, dof1, p1 = cramers_v(pd.crosstab(fam.chem_family, fam.anom_after))
        run.value("Cramér's V after relabelling struck and not-reproduced candidates as not anomalous (n 353)",
                  f"{V1:.4f} (chi2 {chi1:.2f}, dof {dof1}, p {p1:.2g})", "figure 2(c)")
        ax.text(0.98, 0.04, f"Cramér's V {V0:.2f} → {V1:.2f}", transform=ax.transAxes, ha="right", fontsize=13)
        FS.panel_label(ax, "(c)", x=-0.42)
        figs["figure2_screened_population"] = FS.finalize_figure(fig, fdir / "figure2_screened_population", pad=1.0)

        # archives for Figures 3 and 4(a)
        zips = {}
        if not skip_archives:
            local = pathlib.Path(zip_dir) if zip_dir else cache_dir(proj) / "jarvis_archives"
            need = [("OPT-Bandst", j) for _, a, b in FIG3_PAIRS for j in (a, b)] + [("DFT-SCF", FIG4_MONOLAYER)]
            rawf = dict(zip(d2["jid"], d2["raw_files"]))
            if any(j not in rawf for _, j in need):
                full3, _ = load_dft3d_fn(proj, run)
                rawf.update({j: rf for j, rf in zip(full3["jid"], full3["raw_files"]) if j in {x for _, x in need}})
            for kind, j in need:
                zp, how = AR.fetch_zip(j, AR.archive_url(rawf.get(j), kind), [local / kind], kind=kind)
                zips[(kind, j)] = zp
                run.check("A01", f"{kind} archive of {j} available", zp is not None, observed=how, soft=True)
                if zp is not None:
                    run.info("A02", f"{kind} {j}", observed=f"sha256 {sha256(zp)[:16]}  {zp.stat().st_size} bytes")

        # Figure 3 -------------------------------------------------------------------------
        if not skip_archives and all(zips.get(("OPT-Bandst", j)) for _, a, b in FIG3_PAIRS for j in (a, b)):
            fig = plt.figure(figsize=(FULL_W, 11.0))
            gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.35, 1.35], hspace=0.38, wspace=0.3)
            letters = iter("abcdefgh")
            fig3_dE = {}
            stored = dict(zip(ds.jid_2d, ds.optb88vdw_bandgap_2d)) | dict(zip(ds.jid_3d, ds.optb88vdw_bandgap_3d))
            for row, (form, j2, j3) in enumerate(FIG3_PAIRS):
                bps, svs = {}, {}
                for side, j in (("bulk", j3), ("monolayer", j2)):
                    bp = SV.band_path(zips[("OPT-Bandst", j)], AR.parse_vasprun)
                    bps[side] = bp
                    svs[side] = SV.side_view_atoms(bp["lattice"], bp["elements"], bp["frac"],
                                                   n_layers=3 if side == "bulk" else 1, width=16.0)
                elems = sorted(set(bps["bulk"]["elements"]), key=lambda e: -SV_atomic_number(e))
                xw = max(sv["h"].max() for sv in svs.values()) + 2.0
                for col, side in enumerate(("bulk", "monolayer")):
                    ax = fig.add_subplot(gs[row, col])
                    SV.draw_side_view(ax, svs[side])
                    ax.set_xlim(-1.0, xw - 1.0)          # same width, hence same scale, for bulk and monolayer
                    ax.set_title(f"{FS.formula_tex(form)} {side}", fontsize=18)
                    FS.panel_label(ax, f"({next(letters)})", x=-0.12, y=1.02)
                    if col == 1:
                        SV.legend_elements(ax, elems, loc="upper center")
                        ax.get_legend().set_bbox_to_anchor((0.5, -0.04))
                for col, (side, j) in enumerate((("bulk", j3), ("monolayer", j2))):
                    ax = fig.add_subplot(gs[row, 2 + col])
                    bp = bps[side]
                    nhalf = int(round(bp["nelect"] / 2))
                    if bp["nocc"] != [nhalf] * len(bp["nocc"]):
                        run.warn("F3a", f"{j}: occupied bands on the path differ from NELECT/2", observed=bp["nocc"], expected=nhalf)
                    vbm, cbm, vbs, cbs = SV.path_edges(bp, nhalf)
                    if side == "monolayer":            # drop legs along the vacuum direction (no physical dispersion)
                        nrm_, _, _ = SV.layer_plane(bp["lattice"], bp["elements"], bp["frac"])
                        pv = SV.inplane_path(bp, nrm_)
                        drawn = sorted({i for a_, b_ in pv["segments"] for i in range(a_, b_)})
                        gdrawn = min(bp["E"][s][drawn, nhalf].min() for s in range(bp["E"].shape[0])) - \
                            max(bp["E"][s][drawn, nhalf - 1].max() for s in range(bp["E"].shape[0]))
                        run.info("F3b", f"{j}: k points on out-of-plane legs, not drawn", observed=pv["n_dropped"])
                        run.check("F3c", f"{j}: gap over the drawn in-plane legs equals the archive path gap within 0.01 eV",
                                  abs(gdrawn - (cbm - vbm)) < 0.01, observed=round(gdrawn, 4), expected=round(cbm - vbm, 4))
                    else:
                        pv = dict(x=bp["x"], segments=bp["segments"], ticks=bp["ticks"], tlabels=bp["tlabels"])
                    xmax = float(pv["x"][-1])
                    Eall = []
                    for s, (col_s, ls) in enumerate(((C["blue_main"], "-"), (C["red_strong"], (0, (4, 3))))):
                        if s >= bp["E"].shape[0]:
                            break
                        for a_, b_ in pv["segments"]:
                            ax.plot(pv["x"][a_:b_], bp["E"][s][a_:b_, :] - vbm, color=col_s, ls=ls, lw=1.6 if s == 0 else 1.3)
                            Eall.append((pv["x"][a_:b_], bp["E"][s][a_:b_, :] - vbm))
                    gpath = cbm - vbm
                    ax.axhspan(0, gpath, color=C["neutral"], alpha=0.45, lw=0)
                    gst = float(stored[j])
                    ylim = (-4.0, max(gst, gpath) + 3.0)
                    ax.axhline(gst, color=C["red_strong"], lw=2.2, ls=":", zorder=5)
                    lines_ = [("stored", gst, f"stored {gst:.2f}", C["red_strong"], +1)]
                    qrow = Q[(Q.jid_2d == j) | (Q.jid_3d == j)]
                    if len(qrow):
                        qg = float(qrow.qe_2d_best.iloc[0] if side == "monolayer" else qrow.qe_3d_best.iloc[0])
                        ax.axhline(qg, color=C["blue_main"], lw=2.2, ls="--", zorder=5)
                        lines_.append(("qe", qg, f"QE {qg:.2f}", C["blue_main"], -1))
                    place = label_positions(lines_, Eall, xmax, ylim, gpath)
                    for (key, y_, txt, col_, _), (yl, va) in zip(lines_, place):
                        ax.text(xmax * 0.97, yl, txt, ha="right", va=va, fontsize=13, color=col_, zorder=6,
                                bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
                    ax.text(xmax * 0.03, gap_label_y(gpath, [y_ for _, y_, *_ in lines_], ylim), f"path gap {gpath:.2f} eV",
                            fontsize=13, va="center", bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
                    tk, tl = SV.tick_clusters(pv["ticks"], pv["tlabels"])
                    for t in tk:
                        ax.axvline(t, color=G["grey_1"], lw=0.8, alpha=0.6)
                    ax.set_xticks(tk)
                    ax.set_xticklabels([re.sub(r"_(\d)", r"$_\1$", t) for t in tl], fontsize=10.5)
                    ax.set_xlim(0, xmax)
                    ax.set_ylim(*ylim)
                    ax.axhline(0, color="black", lw=1.0)
                    if col == 0:
                        ax.set_ylabel(r"$E - E_{\rm VBM}$ (eV)")
                    ax.set_title(f"{side}", fontsize=18)
                    FS.panel_label(ax, f"({next(letters)})", x=-0.1 if col else -0.3)
                    run.value(f"{form} {side} ({j}) band-path gap, channels", f"{gpath:.4f} eV ({[round(c - v, 4) for c, v in zip(cbs, vbs)]})",
                              f"OPT-Bandst archive {j}")
                    if bp["E"].shape[0] == 2:            # same-index bands of the two channels, on the drawn k points
                        kk = sorted({i for a_, b_ in pv["segments"] for i in range(a_, b_)})
                        E0, E1 = bp["E"][0][kk, :], bp["E"][1][kk, :]
                        dE = np.abs(E0 - E1)
                        lo_, hi_ = np.minimum(E0, E1) - vbm, np.maximum(E0, E1) - vbm
                        vis = (hi_ >= ylim[0]) & (lo_ <= ylim[1])          # point drawn inside the panel by either channel
                        val_m = vis.copy(); val_m[:, nhalf:] = False
                        con_m = vis.copy(); con_m[:, :nhalf] = False
                        d_cbm = abs(E0[:, nhalf].min() - E1[:, nhalf].min())
                        d_vbm = abs(E0[:, nhalf - 1].max() - E1[:, nhalf - 1].max())
                        dch = [round(float(dE[val_m].max()), 4), round(float(d_vbm), 4), round(float(d_cbm), 4),
                              round(float(dE[con_m].max()), 4), round(float(np.abs(bp["E"][0][:, nhalf:] - bp["E"][1][:, nhalf:]).max()), 4)]
                        run.value(f"{form} {side} ({j}) channel 1 vs 2, same-index bands: max |dE| valence (drawn), |dVBM|, |dCBM|, "
                                  f"max |dE| conduction (drawn), max |dE| all archived conduction bands, whole path (eV)", dch,
                                  f"OPT-Bandst archive {j}; drawn = in-plane k points, {ylim[0]:.1f} to {ylim[1]:.2f} eV from the VBM")
                        fig3_dE[(form, side)] = dch
            hs = [Line2D([], [], color=C["blue_main"], lw=2, label="spin channel 1"),
                  Line2D([], [], color=C["red_strong"], lw=2, ls=(0, (4, 3)), label="spin channel 2"),
                  Line2D([], [], color=C["red_strong"], lw=2.2, ls=":", label="stored gap"),
                  Line2D([], [], color=C["blue_main"], lw=2.2, ls="--", label="QE, converged (this work)")]
            fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005))
            fig.subplots_adjust(bottom=0.09, top=0.95, left=0.03, right=0.99)
            figs["figure3_structures_bands"] = FS.finalize_figure(fig, fdir / "figure3_structures_bands", tight=False)
        else:
            run.warn("F3", "Figure 3 not drawn: a band-path archive is missing (or archives skipped)")

        # Figure 4 -------------------------------------------------------------------------
        fig = plt.figure(figsize=(FULL_W, 12.0))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1.1], hspace=0.42, wspace=0.18)
        ax = fig.add_subplot(gs[0, 0])
        zp = zips.get(("DFT-SCF", FIG4_MONOLAYER))
        if zp is not None:
            v = AR.parse_vasprun((str(zp), AR.vasprun_member(zp)))
            E = np.array([[[e for e, _ in kk] for kk in s] for s in v["eig"]])
            O = np.array([[[o for _, o in kk] for kk in s] for s in v["eig"]])
            nocc = [int(np.bincount((O[s] > AR.OCC_TOL).sum(axis=1)).argmax()) for s in range(E.shape[0])]
            vbm = max(E[s][:, nocc[s] - 1].max() for s in range(E.shape[0]))
            gaps = [E[s][:, nocc[s]].min() - E[s][:, nocc[s] - 1].max() for s in range(E.shape[0])]
            r3 = p3.loc[FIG4_MONOLAYER]
            run.check("F4a", "MgCl2 channel gaps from the archive equal step 03 (4.245 / 6.206 eV)",
                      abs(min(gaps) - r3["2d_gap_lo"]) < 2e-3 and abs(max(gaps) - r3["2d_gap_hi"]) < 2e-3,
                      observed=[round(g, 4) for g in gaps], expected=[r3["2d_gap_lo"], r3["2d_gap_hi"]])
            rel = list(range(-BAND_WINDOW, 0)) + [0] + list(range(1, BAND_WINDOW + 2))
            labels = [f"{r}" if r < 0 else ("VBM" if r == 0 else ("CBM" if r == 1 else f"+{r - 1}")) for r in rel]
            for s, (col, dx) in enumerate(((C["blue_main"], -0.17), (C["red_strong"], 0.17))):
                for i, r in enumerate(rel):
                    b = nocc[s] - 1 + r
                    lo, hi = E[s][:, b].min() - vbm, E[s][:, b].max() - vbm
                    ax.add_patch(plt.Rectangle((i + dx - 0.13, lo), 0.26, max(hi - lo, 0.05), fc=col, ec="black", lw=1.0))
            cdiff = abs(E[1][:, nocc[1]].min() - E[0][:, nocc[0]].min())
            vdiff = max(abs(E[0][:, nocc[0] - 1 - k].max() - E[1][:, nocc[1] - 1 - k].max()) for k in range(BAND_WINDOW + 1))
            ax.axhline(0, color="black", ls="--", lw=1.5)
            ax.set_xlim(-0.6, len(rel) - 0.4)
            ax.set_ylim(min(E[s][:, nocc[s] - 1 - BAND_WINDOW].min() for s in range(2)) - vbm - 0.8,
                        max(E[s][:, nocc[s] + BAND_WINDOW].max() for s in range(2)) - vbm + 0.8)
            ax.set_xticks(range(len(rel)))
            ax.set_xticklabels(labels, fontsize=13)
            ax.set_xlabel("band relative to the band edges")
            ax.set_ylabel(r"$E - E_{\rm VBM}$ (eV)")
            ax.legend(handles=[Patch(fc=C["blue_main"], ec="black", label="spin channel 1"),
                               Patch(fc=C["red_strong"], ec="black", label="spin channel 2")], loc="upper left")
            ax.text(0.98, 0.04, f"valence: channels agree to {vdiff:.3f} eV\nconduction minima differ by {cdiff:.2f} eV",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=13)
            run.value("MgCl2 archive: valence agreement / conduction separation (eV)", f"{vdiff:.4f} / {cdiff:.4f}", f"DFT-SCF {FIG4_MONOLAYER}")
        else:
            ax.text(0.5, 0.5, "archive not available", transform=ax.transAxes, ha="center")
            run.warn("F4a", "Figure 4(a) not drawn: DFT-SCF archive of MgCl2 missing")
        FS.panel_label(ax, "(a)", x=-0.2)
        ax = fig.add_subplot(gs[0, 1])
        lv2 = rd(LIT_V2)
        mah = lv2[(lv2.ref_key == MAHIDA_KEY) & (lv2.quantity == MAHIDA_QTY) & lv2.method.astype(str).str.startswith("PBE")]
        r3 = p3.loc[FIG4_MONOLAYER]
        qmg = qv.loc[FIG4_MONOLAYER]
        c2 = float(s1.set_index("jid_2d").loc[FIG4_MONOLAYER, "c2db_gap_pbe"])
        bars = [("stored (JARVIS, lower channel)", float(r3["2d_gap_lo"]), C["red_2"], "//"),
                ("JARVIS archive, higher channel", float(r3["2d_gap_hi"]), C["red_strong"], ""),
                (f"QE optB88-vdW, {qmg.ecut_top_2d:.0f} Ry (this work)", float(qmg.qe_2d_best), C["blue_main"], ""),
                ("C2DB, PBE with SOC", c2, C["neutral"], "")]
        if len(mah) == 1:
            m = mah.iloc[0]
            bars.append((f"Mahida et al. 2022, PBE (Table {str(m.source_table).split()[-1]})", float(m.value_eV), C["neutral"], ".."))
            run.info("F4b", "literature value", observed=f"{m.value_eV} eV, doi:{m.source_doi}, {m.source_table}, page {m.source_page}",
                     source=LIT_V2)
        else:
            run.warn("F4b", "Mahida et al. 2022 monolayer PBE gap not found once in the verified literature file", observed=len(mah))
        yb = np.arange(len(bars))[::-1]
        for yi, (lab, val, col, h) in zip(yb, bars):
            ax.barh(yi, val, height=0.7, color=col, edgecolor="black", lw=1.5, hatch=h)
            # calculated and database gaps are printed to 3 decimals; Table 1 of Mahida et al. gives 2 (5.96 eV)
            txt = f"{val:.2f}" if lab.startswith("Mahida") else f"{val:.3f}"
            if lab.startswith("Mahida"):
                run.check("F4d", "the literature gap is printed with the two decimals of its source and nothing is rounded away",
                          abs(float(txt) - val) < 1e-9, observed=txt)
            ax.text(val + 0.08, yi, txt, va="center", fontsize=14)
            dark = col in (C["red_strong"], C["blue_main"])
            ax.text(0.12, yi, lab.replace("\n", " "), va="center", ha="left", fontsize=13, color="white" if dark else "black",
                    bbox=None if dark else dict(fc="white", ec="none", pad=1.0, alpha=0.85))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 7.2)
        ax.set_xlabel(r"MgCl$_2$ monolayer gap (eV)")
        FS.panel_label(ax, "(b)", x=-0.05)
        ax = fig.add_subplot(gs[1, :])
        A = M[M.ev_spin_archive].sort_values("delta_stored").reset_index(drop=True)
        xs = np.arange(len(A))
        ax.axhspan(-tau, tau, color=C["neutral"], alpha=0.5, lw=0)
        ax.axhline(-tau, color=G["grey_1"], ls="--", lw=1.5)
        ax.axhline(0, color="black", lw=1.2)
        for x, (_, r) in zip(xs, A.iterrows()):
            span = r.s03_delta_hi >= -tau
            ax.plot([x, x], [r.s03_delta_lo, r.s03_delta_hi], color=G["grey_1"] if span else C["red_strong"], lw=7,
                    solid_capstyle="butt", alpha=0.9)
            ax.scatter(x, r.delta_stored, s=70, color="white", edgecolor="black", zorder=4, lw=1.5)
            if pd.notna(r.qe_delta_best):
                ax.errorbar(x + 0.22, r.qe_delta_best, yerr=max(r.qe_delta_u, 1e-3), fmt="D", ms=8, color=FS.CLASS_COLOR[r.final_class]
                            if r.final_class != "not testable" else "black", mec="black", mew=1.2, ecolor="black", capsize=3, zorder=5)
        ax.set_xticks(xs)
        ax.set_xticklabels([FS.formula_tex(f) for f in A.formula], rotation=55, ha="right", fontsize=13)
        ax.set_ylabel(r"$\Delta$ (eV)")
        hs = [Line2D([], [], color=C["red_strong"], lw=7, label="archive interval, anomalous on either channel"),
              Line2D([], [], color=G["grey_1"], lw=7, label="archive interval spans −τ"),
              Line2D([], [], ls="", marker="o", mfc="white", mec="black", ms=9, label="stored value"),
              Line2D([], [], ls="", marker="D", mfc=FS.CLASS_COLOR["survives the audit"], mec="black", ms=9, label="QE, survives the audit"),
              Line2D([], [], ls="", marker="D", mfc=FS.CLASS_COLOR["not reproduced by an independent code"], mec="black", ms=9,
                     label="QE, not reproduced")]
        ax.legend(handles=hs, loc="lower right", ncol=2, fontsize=13)
        FS.panel_label(ax, "(c)", x=-0.07)
        run.check("F4c", "Figure 4(c) shows the 20 audited candidates", len(A) == 20, observed=len(A))
        figs["figure4_channel_defect"] = FS.finalize_figure(fig, fdir / "figure4_channel_defect", tight=False)

        # Figure 7 -------------------------------------------------------------------------
        fig = plt.figure(figsize=(FULL_W, 9.0))
        gs0 = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.75], wspace=0.3)
        gs1 = gs0[1].subgridspec(1, 2, width_ratios=[1.5, 0.28], wspace=0.04)
        axs = [fig.add_subplot(gs0[0]), fig.add_subplot(gs1[0]), fig.add_subplot(gs1[1])]
        ax = axs[0]
        # partition_v1.csv counts an interval as anomalous when it lies wholly below 0 (hi < 0) and conventional when
        # wholly above 0. The observed partition uses -tau and +tau, so the model partition is recounted here from the
        # per-pair intervals with the same thresholds (whole 90% interval below -tau / above +tau); F5a checks that the
        # zero-referenced recount reproduces partition_v1.csv, i.e. that the intervals are read correctly.
        part = rd("data/ml/partition_v1.csv")
        ivl = pd.read_parquet(got["data/ml/intervals_v1.parquet"])
        ivc = ivl[ivl.subset == "clean"]
        rec0 = []
        for (reg_, mdl_), g_ in ivc.groupby(["regime", "model"]):
            for lv in (80, 90):
                a0, c0 = int((g_[f"hi_{lv}"] < 0).sum()), int((g_[f"lo_{lv}"] > 0).sum())
                rec0.append((reg_, mdl_, lv, a0, c0, len(g_) - a0 - c0, len(g_)))
        rec0 = pd.DataFrame(rec0, columns=["regime", "model", "level", "confidently_anomalous", "confidently_conventional",
                                           "undetermined", "n"])
        cmp_ = part.merge(rec0, on=["regime", "model", "level"], suffixes=("", "_re"))
        run.check("F5a", "zero-referenced recount from intervals_v1.parquet reproduces partition_v1.csv (8 rows)",
                  len(cmp_) == 8 and all((cmp_[c] == cmp_[c + "_re"]).all() for c in
                                         ("confidently_anomalous", "confidently_conventional", "undetermined", "n")),
                  observed=len(cmp_))
        gb_ = ivc[(ivc.regime == "blocked") & (ivc.model == "lgbm")]
        m_an, m_cv = int((gb_.hi_90 < -tau).sum()), int((gb_.lo_90 > tau).sum())
        model = [m_an, m_cv, len(gb_) - m_an - m_cv]
        run.value("model partition at +-tau, LightGBM, chemistry-blocked, 90% interval (anomalous / conventional / undetermined)",
                  model, "data/ml/intervals_v1.parquet (clean, blocked, lgbm)")
        cats = ["anomalous\nΔ < −τ", "conventional\nΔ > τ", "within ±τ\n|Δ| ≤ τ"]
        obs = [n_cand, int((dv > tau).sum()), n_within]
        xb = np.arange(3)
        b1 = ax.bar(xb - 0.2, model, 0.38, color=C["blue_main"], edgecolor="black", lw=1.5, label="model, 90% interval (blocked)")
        b2 = ax.bar(xb + 0.2, obs, 0.38, color=C["red_2"], edgecolor="black", lw=1.5, hatch="//", label=f"observed, τ = {tau:.3f} eV")
        FS.annotate_bars(ax, b1, fmt="{:.0f}", fontsize=14)
        FS.annotate_bars(ax, b2, fmt="{:.0f}", fontsize=14)
        ax.set_xticks(xb)
        ax.set_xticklabels(cats, fontsize=12.5)
        ax.set_ylabel(f"pairs (of {n_screen} screened)")
        ax.set_ylim(0, n_screen * 1.15)
        ax.legend(loc="upper left", fontsize=13)
        FS.panel_label(ax, "(a)", x=-0.25)
        ax = axs[1]
        Mb = M.sort_values("delta_stored", ascending=False).reset_index(drop=True)
        yy = np.arange(len(Mb))
        for yi, (_, r) in zip(yy, Mb.iterrows()):
            ax.barh(yi, r.delta_stored, height=0.72, color=FS.CLASS_COLOR[r.final_class], edgecolor="black", lw=1.2,
                    hatch=FS.CLASS_HATCH.get(r.final_class, ""))
            if pd.notna(r.qe_delta_best):
                ax.plot(r.qe_delta_best, yi, marker="D", ms=7, mfc="white", mec="black", mew=1.4, zorder=5)
        oofm = dict(zip(oof.jid_2d, oof.delta_pred))
        ax.scatter([oofm.get(j, np.nan) for j in Mb.jid_2d], yy, marker="|", s=160, color=G["grey_3"], lw=2, zorder=4)
        ax.axvline(-tau, color=G["grey_1"], ls="--", lw=1.5)
        ax.axvline(0, color="black", lw=1.2)
        ax.set_yticks(yy)
        ax.set_yticklabels([FS.formula_tex(f) for f in Mb.formula], fontsize=12)
        ax.set_xlabel(r"stored $\Delta$ (eV)")
        ax.set_ylim(-0.7, len(Mb) - 0.3)
        ax.set_xlim(Mb.delta_stored.min() - 0.15, max(1.0, float(np.nanmax(Mb.qe_delta_best)) + 0.2))
        axe = axs[2]
        ev = (("ev_spin_archive", "channel test"), ("ev_qe", "QE"), ("ev_c2db", "C2DB"), ("ev_lit_hybrid", "hybrid (C&T)"))
        for k, (col, lab) in enumerate(ev):
            axe.scatter([k] * len(Mb), yy, s=60, marker="o", facecolor=[G["grey_3"] if v else "white" for v in Mb[col]],
                        edgecolor=G["grey_3"], lw=1.2, zorder=5)
        axe.set_xticks(range(len(ev)))
        axe.set_xticklabels([l for _, l in ev], rotation=90, fontsize=12)
        axe.set_xlim(-0.6, len(ev) - 0.4)
        axe.set_ylim(ax.get_ylim())
        axe.set_yticks([])
        for sp in ("left", "bottom"):
            axe.spines[sp].set_visible(False)
        axe.tick_params(axis="x", length=0)
        axe.set_title("evidence", fontsize=14)
        hs = [Patch(fc=FS.CLASS_COLOR[c], ec="black", hatch=FS.CLASS_HATCH.get(c, ""),
                    label=f"{FS.CLASS_SHORT[c]} ({int((M.final_class == c).sum())})") for c in FS.CLASS_ORDER[:5]]
        hs += [Line2D([], [], ls="", marker="D", mfc="white", mec="black", ms=8, label="QE recalculated Δ"),
               Line2D([], [], ls="", marker="|", color=G["grey_3"], ms=14, mew=2, label="model prediction (out of fold)")]
        ax.legend(handles=hs, loc="lower left", fontsize=12)
        FS.panel_label(ax, "(b)", x=-0.2)
        figs["figure7_candidates"] = FS.finalize_figure(fig, fdir / "figure7_candidates", tight=False)

        # Figure 6: independent calculation ------------------------------------------
        fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 5.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
        ax = axs[0]
        lim = (-4.0, 1.6)
        ax.axhspan(-tau, tau, color=C["neutral"], alpha=0.5, lw=0)
        ax.axvspan(-tau, tau, color=C["neutral"], alpha=0.3, lw=0)
        ax.plot(lim, lim, color="black", ls="--", lw=1.5)
        for _, r in Q.iterrows():
            c = short_class(r.classification)
            ax.errorbar(r.delta_stored, r.delta_best, yerr=max(r.delta_u, 1e-3), fmt="o", ms=9, mfc=FS.CLASS_COLOR[c], mec="black",
                        mew=1.2, ecolor="black", capsize=2)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(r"stored $\Delta$, JARVIS (eV)")
        ax.set_ylabel(r"$\Delta$, QE recalculated (eV)")
        short_lab = {"survives the audit": "survives", "undetermined": "undetermined",
                     "not reproduced by an independent code": "not reproduced", "not anomalous in either code": "control"}
        ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=9, mfc=FS.CLASS_COLOR[c], mec="black",
                                  label=f"{short_lab[c]} ({int((Q.classification.map(short_class) == c).sum())})")
                           for c in ("survives the audit", "undetermined", "not reproduced by an independent code", "not anomalous in either code")],
                  loc="lower right", fontsize=12, handletextpad=0.2, borderaxespad=0.1)
        FS.panel_label(ax, "(a)", x=-0.25)
        ax = axs[1]
        hyd = ct[(ct.side == "2d") & ct.formula.isin(Q[Q.classification.str.startswith("survives")].formula)]
        cols_h = [C["blue_main"], C["blue_secondary"], C["teal"], C["green_3"], C["violet"], C["red_strong"]]
        for (_, r), col in zip(hyd.sort_values("formula").iterrows(), cols_h):
            s = series(r.series)
            ax.plot([a for a, _ in s], [b for _, b in s], "-o", color=col, ms=7, mec="black", mew=0.8, label=FS.formula_tex(r.formula))
        ax.set_xlabel("wavefunction cutoff (Ry)")
        ax.set_ylabel("monolayer gap, optB88-vdW (eV)")
        ax.set_xticks([60, 80, 100, 120, 150, 180])
        lo_ = ax.get_ylim()[0]
        ax.set_ylim(lo_ - 0.45, ax.get_ylim()[1])
        ax.legend(loc="lower right", fontsize=11.5, ncol=3, columnspacing=0.8, handletextpad=0.3, handlelength=1.5)
        FS.panel_label(ax, "(b)", x=-0.25)
        ax = axs[2]
        mg = FL[FL.label == "MgH2O2"].set_index("functional")
        for f, col in zip(FUNCS, (C["grey_2"] if False else "black", C["blue_main"], C["green_3"], C["red_strong"])):
            s = series(mg.loc[f, "series_2d"])
            top = s[-1][1]
            ax.plot([a for a, _ in s], [b - top for _, b in s], "-o", color=col, ms=7, mec="black", mew=0.8, label=f)
        ax.axhline(0, color=G["grey_1"], lw=1.2)
        ax.set_xlabel("wavefunction cutoff (Ry)")
        ax.set_ylabel(r"gap $-$ gap at 180 Ry (eV)")
        ax.set_xticks([60, 80, 100, 120, 150, 180])
        ax.set_title(r"MgH$_2$O$_2$ monolayer", fontsize=16)
        ax.legend(loc="lower right", fontsize=12)
        FS.panel_label(ax, "(c)", x=-0.3)
        figs["figure6_qe_independent"] = FS.finalize_figure(fig, fdir / "figure6_qe_independent", pad=1.0)

        # Figure 5: defect rate against the residual ----------------------------------
        fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 5.4))
        lab_b = ["Δ < −τ", "−τ to −0.1", "−0.1 to 0.1", "0.1 to τ", "Δ > τ"]
        ax = axs[0]
        xb = np.arange(len(bins))
        r_ = 100 * bins.rate
        ax.bar(xb, r_, 0.62, color=C["red_2"], edgecolor="black", lw=1.5)
        ax.errorbar(xb, r_, yerr=[r_ - 100 * bins.ci95_low, 100 * bins.ci95_high - r_], fmt="none", ecolor="black", capsize=5, lw=1.5)
        for x, (_, r) in zip(xb, bins.iterrows()):
            ax.text(x, 100 * r.ci95_high + 2, f"{int(r.monolayer_defective)}/{int(r.n)}", ha="center", fontsize=13)
        ax.set_xticks(xb)
        ax.set_xticklabels(lab_b, fontsize=13)
        ax.set_xlabel("stored residual bin")
        ax.set_ylabel("monolayer channels disagree (%)")
        ax.set_ylim(0, 105)
        ax.text(0.97, 0.9, f"parents: {int(bins.parent_defective.sum())} of {int(bins.n.sum())}", transform=ax.transAxes, ha="right")
        FS.panel_label(ax, "(a)", x=-0.15)
        ax = axs[1]
        la = rd(f"{R104}/loptics_agreement_by_residual.csv")
        for side, dx, col, h in (("2d", -0.18, C["red_2"], ""), ("3d", 0.18, C["blue_main"], "")):
            s = la[la.side == side].reset_index(drop=True)
            rr = 100 * s.disagree / s.n
            ax.bar(xb + dx, rr, 0.34, color=col, edgecolor="black", lw=1.5, label="monolayer" if side == "2d" else "parent")
            ax.errorbar(xb + dx, rr, yerr=[rr - 100 * s.ci95_low, 100 * s.ci95_high - rr], fmt="none", ecolor="black", capsize=4, lw=1.2)
        ax.set_xticks(xb)
        ax.set_xticklabels(lab_b, fontsize=13)
        ax.set_xlabel("stored residual bin")
        ax.set_ylabel("OPT-LOPTICS run differs\nby > 0.10 eV (%)")
        ax.set_ylim(0, 105)
        ax.legend(loc="upper right")
        FS.panel_label(ax, "(b)", x=-0.15)
        figs["figure5_defect_rate"] = FS.finalize_figure(fig, fdir / "figure5_defect_rate", pad=1.0)

        for k, ps in figs.items():
            run.info("F99", f"written {k}", observed=", ".join(p.name for p in ps))
        # figure wording: US spelling; "recalculated", not "converged", where not every point drawn sits on a converged ladder
        txt = {k: " | ".join(FS.TEXTS.get(k, [])) for k in figs}
        want = {"figure6_qe_independent": "QE recalculated", "figure7_candidates": "QE recalculated Δ",
                "figure2_screened_population": "after relabeling", "figure1_population": "gray band"}
        for k, w in want.items():
            run.check("F10", f"{k}: drawn text contains '{w}'", w in txt.get(k, ""), observed=w in txt.get(k, ""),
                      expected=True)
        stale = sorted(f"{k}: '{w}'" for k, t in txt.items() for w in ("QE converged", "relabelling", "grey band")
                       if w in t)
        run.check("F11", "no figure draws 'QE converged', 'relabelling' or 'grey band'", not stale,
                  observed="; ".join(stale) or "none", expected="none")
        run.value("figures written", len(figs), "figures/")
        run.value("tables written", len(list(tdir.glob("*.csv"))), "tables/")
        summ = dict(tau=tau, classes=counts, cramers_v_before=V0, cramers_v_after=V1, slope=lr.slope, fisher_p=pf,
                    figures=sorted(figs), tables=sorted(p.name for p in tdir.glob("*.csv")))
        (out / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    return run


def SV_atomic_number(e):
    from ase.data import atomic_numbers
    return atomic_numbers[e]


if __name__ == "__main__":
    main()
