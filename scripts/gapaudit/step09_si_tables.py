"""Step 09  Supplementary Tables S1 to S15, assembled from the outputs of steps 03, 06 and 07.

No new calculation. Every value is read at run time and every table is checked against the numbers printed in the
article and in the supplementary text. Steps 06 and 07 must have run.

Source of each table
  S1   the 33 candidates                        step 06 candidates.csv
  S2   screening funnel                         data/processed/dataset_v1.parquet, quality_flags_v1.csv
  S3   feature-block ablation                   data/ml/block_ablation_table.csv
  S4   conformal coverage and partition at tau  data/ml/coverage_v1.csv; step 07 partition_tau.csv
  S5   ROC area by label set                    step 07 auc_by_labels.csv
  S6   coverage by chemical family              step 07 coverage_by_family_cp.csv
  S7   enrichment at the top of the ranking     step 07 precision_at_k_by_labels.csv
  S8   counts against tau                       step 06 tau_sweep.csv
  S9   channel identification                   step 06 channel_identification.csv
  S10  occupied-band counts and moments         data/channel_audit/occupied_bands_moments.csv, cross-checked
                                                against results/03_channel_audit/archives.csv
  S11  split-threshold sensitivity              recomputed from S10
  S12  the 42 duplicate groups                  step 06 duplicate_groups.csv
  S13  the 28 recalculated pairs                step 06 qe_pairs.csv
  S14  cutoff ladders and vacuum test           step 06 qe_cutoff_ladders.csv, qe_vacuum_at_top_cutoff.csv
  S15  spin and spin-orbit tests                step 06 qe_spin_tests.csv, qe_soc.csv

Outputs: output/09_si_tables/
  tables/tableS01_*.csv ... tableS15_*.csv (full precision), SI_tables.docx, tables.md, summary.json
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pandas as pd

from .env import Run, project_root

R103 = "results/03_channel_audit"
R106 = "output/06_tables_figures"
R107 = "output/07_ml_figures"

# Inputs (relative to the project root). Each is read with its SHA-256 written to the log; every number is then
# checked against the article below.
INPUTS = [
    f"{R106}/tables/candidates.csv",
    f"{R106}/tables/table1_dimensionality.csv",
    f"{R106}/tables/table4_outcome.csv",
    f"{R106}/tables/tau_sweep.csv",
    f"{R106}/tables/channel_identification.csv",
    f"{R106}/tables/duplicate_groups.csv",
    f"{R106}/tables/qe_pairs.csv",
    f"{R106}/tables/qe_cutoff_ladders.csv",
    f"{R106}/tables/qe_vacuum_at_top_cutoff.csv",
    f"{R106}/tables/qe_spin_tests.csv",
    f"{R106}/tables/qe_soc.csv",
    f"{R107}/tables/auc_by_labels.csv",
    f"{R107}/tables/coverage_by_family_cp.csv",
    f"{R107}/tables/precision_at_k_by_labels.csv",
    f"{R107}/tables/partition_tau.csv",
    "data/ml/block_ablation_table.csv",
    "data/ml/coverage_v1.csv",
    "data/channel_audit/occupied_bands_moments.csv",
    "data/channel_audit/split_threshold.csv",
    f"{R106}/tables/table3_functionals.csv",
]
OPTIONAL = {
    "dataset": "data/processed/dataset_v1.parquet",
    "flags": "data/processed/quality_flags_v1.csv",
    "archives": f"{R103}/archives.csv",
}
STRUCK = ["MgAl2S3", "Ge2Te", "K2PdO2", "CdS", "VCl2O"]
SPLIT = 0.05
TAU_PRINT = 0.5317                     # row of Table S8 that the article quotes (tau = 0.53175 eV)

# Values printed in the article and in section S1; used only as expected values of the checks.
ARTICLE = dict(
    outcomes={"survives the audit": 6, "undetermined": 1, "not reproduced by an independent code": 18,
              "not testable": 3, "struck by the structural audit": 5},
    funnel=dict(n2d=1103, paired=995, not_both_metal=684, layered=444, dup=32, fblock=62, implausible=1,
                double=4, screened=353, below=33, within=238, above=82),
    ablation={("clean", "A", "lgbm"): 0.427, ("clean", "AB", "lgbm"): 0.391},
    r2_primary_abcd=0.010, gap_r2_primary_abcd=0.582,
    coverage={("lgbm", 90): 94.1, ("linear", 90): 93.2, ("lgbm", 80): 84.1, ("linear", 80): 87.3},
    width90={"lgbm": 2.674, "linear": 2.459},
    auc={"published": (0.661, 0.556, 0.758), "final": (0.680, 0.490, 0.878), "survivors": (0.896, 0.738, 0.978)},
    hydrox=(4, 10, 12.2, 73.8),
    lift_final={10: 2, 20: 4},
    s8_0532=(33, 238, 82, 11, 6, 1, 18), s8_030=(40, 12),
    s9_sides={"higher channel": 10, "above both": 8},
    s10=(100, 5), s11_max_p=3e-4,
    s12=(42, 40, 38),
    controls_within=0.027,
    spin_max=3.7e-4, soc=(-0.80, -0.32),
)


# ------------------------------------------------------------------------------------------- formatting
def f3(v, nd=3, signed=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)) or (isinstance(v, str) and not v.strip()):
        return "–"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return "–"
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s.replace("-", "−")


def fint(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "–"
    return "–" if not math.isfinite(x) else str(int(round(x)))


def fp(p):
    if p is None or not math.isfinite(float(p)):
        return "–"
    m, e = f"{float(p):.1e}".split("e")
    return f"{m} × 10^{int(e)}"


def chem(s):
    """Plain formula -> formula with subscript markers _{n} (rendered as subscripts in the docx)."""
    import re
    s = str(s)
    return re.sub(r"(?<=[A-Za-z\)])(\d+)", r"_{\1}", s)


def yesno(v):
    return "yes" if str(v).strip().lower() in ("true", "1", "yes") else "no"


OUTCOME_SHORT = {"survives the audit": "survives", "undetermined": "undetermined",
                 "not reproduced by an independent code": "not reproduced", "not testable": "not testable",
                 "struck by the structural audit": "struck"}
FAMILY = {"hydroxide_noTM": "hydroxide, no TM", "hydroxide_TM": "hydroxide, TM", "halide_noTM": "halide, no TM",
          "halide_TM": "halide, TM", "oxide_noTM": "oxide, no TM", "oxide_TM": "oxide, TM",
          "chalcogenide_noTM": "chalcogenide, no TM", "chalcogenide_TM": "chalcogenide, TM",
          "nitride_noTM": "nitride, no TM", "pnictide_noTM": "pnictide, no TM"}
LABELS = {"published (33 positives)": "Stored labels (33 positives)",
          "final relabelling (23 not genuine -> 10 positives)": "Revised labels (10 positives)",
          "survivors only (6 positives; sensitivity)": "Six survivors only (post hoc)"}


class Table:
    def __init__(self, num, title, header, rows, note="", widths=None, data=None, slug=""):
        self.num, self.title, self.header, self.rows, self.note = num, title, header, rows, note
        self.widths, self.data, self.slug = widths, data, slug


# ------------------------------------------------------------------------------------------- builders
def t_s1(s1, tau):
    order = ["survives the audit", "undetermined", "not reproduced by an independent code", "not testable",
             "struck by the structural audit"]
    s = s1.copy()
    s["_o"] = s.final_class.map({k: i for i, k in enumerate(order)})
    s = s.sort_values(["_o", "delta_stored"])
    notes, rows = [], []
    for _, r in s.iterrows():
        mark = ""
        if isinstance(r.class_note, str) and r.class_note.strip() and r.final_class == "struck by the structural audit":
            txt = r.class_note.strip().split(";")[0].replace(". Delta undefined", "; Δ undefined").rstrip(". ")
            notes.append(f"{chem(r.formula)}: {txt}")
            mark = chr(ord("a") + len(notes) - 1)
        rows.append([chem(r.formula) + (f"^{mark}" if mark else ""), r.jid_2d, r.jid_3d, FAMILY.get(r.chem_family, r.chem_family),
                     f3(r.stored_3d), f3(r.stored_2d), f3(r.delta_stored, signed=True), f3(r.split),
                     f3(r.Delta_lo, signed=True), f3(r.Delta_hi, signed=True), f3(r["C2DB gap (PBE, with SOC)"]),
                     f3(r["Delta_QE converged"], signed=True), f3(r.U), OUTCOME_SHORT[r.final_class]])
    note = ("Energies in eV. E3D, E2D: stored OptB88vdW gaps of the parent and the monolayer; Δ: stored residual. "
            "Split: |E(1) − E(2)| of the monolayer archive, equation (7). Δlo, Δhi: interval of equation (8) from the two "
            "archived channels. C2DB: PBE gap with spin-orbit coupling, supporting evidence only (Section 2.4). ΔQE: residual "
            "recalculated with Quantum ESPRESSO at the top of the cutoff ladders; U: its ladder uncertainty. TM, transition "
            "metal. –, not available. For the three not-testable entries the archived channel values are listed for "
            "completeness only; the gate of Section 2.3 excludes them because the monolayer carries a non-zero moment. "
            "Struck entries: " + "; ".join(f"({chr(97 + i)}) {n}" for i, n in enumerate(notes)) + ".")
    hdr = ["Compound", "JVASP (2D)", "JVASP (3D)", "Family", "E3D", "E2D", "Δ", "Split", "Δlo", "Δhi", "C2DB",
           "ΔQE", "U", "Outcome"]
    return Table("S1", f"The 33 candidates with Δ < −τ (τ = {tau:.3f} eV): archived channels, independent gaps and "
                 "outcome. Ordered by outcome, then by stored residual.", hdr, rows, note,
                 widths=[1000, 1150, 1150, 1400, 620, 620, 700, 620, 700, 700, 620, 700, 600, 1300], data=s1, slug="candidates")


def t_s2(fun):
    fun = {k: (v if v is not None else float("nan")) for k, v in fun.items()}
    for k in ("dup", "fblock", "implausible", "double", "n2d"):
        fun.setdefault(k, float("nan"))
    rows = [["Monolayers in the two-dimensional subset", fint(fun["n2d"]), "figshare 38521268"],
            ["Linked to a parent through the reference field", fint(fun["paired"]), ""],
            ["Not metallic on both sides", fint(fun["not_both_metal"]), f"{fun['paired'] - fun['not_both_metal']} pairs with both members metallic removed"],
            ["Layered (2D-bulk) parent: primary set", fint(fun["layered"]), "Table 1"],
            ["Repeated entries removed", fint(fun["dup"]), "same monolayer formula, parent and gap"],
            ["Pairs with an f-block element removed", fint(fun["fblock"]), ""],
            ["Implausible pair removed", fint(fun["implausible"]), "Mg2SiO4"],
            ["Pairs carrying two flags", fint(fun["double"]), "counted once"],
            ["Screened set", fint(fun["screened"]), f"{fun['layered']} − ({fun['dup']} + {fun['fblock']} + {fun['implausible']} − {fun['double']})"],
            ["Δ < −τ (candidates)", fint(fun["below"]), ""],
            ["|Δ| ≤ τ", fint(fun["within"]), ""],
            ["Δ > τ", fint(fun["above"]), ""],
            ["Candidates retained by the structural audit", fint(fun["below"] - fun["struck"]), f"{fun['struck']} struck (Section 3)"]]
    rows[6][2] = "Mg_{2}SiO_{4}"
    return Table("S2", "Screening funnel from the JARVIS-DFT two-dimensional subset to the candidate list.",
                 ["Step", "Pairs", "Note"], rows, "τ = 0.532 eV. Counts are read from the frozen snapshot.",
                 widths=[4600, 1000, 3760], slug="screening_funnel")


def t_s3(ab):
    rows = []
    for _, r in ab.iterrows():
        set_, blocks = str(r.tag).split("|")
        rows.append(["screened" if set_ == "clean" else "primary", blocks, {"lgbm": "LightGBM", "rf": "random forest",
                     "ridge": "ridge"}[r.model], f"{f3(r.delta_MAE)} ± {f3(r['delta_MAE.1'])}",
                     f"{f3(r.delta_R2, signed=True)} ± {f3(r['delta_R2.1'])}", f"{f3(r.gap_R2, signed=True)} ± {f3(r['gap_R2.1'])}"])
    return Table("S3", "Feature-block ablation under nested chemistry-blocked cross-validation.",
                 ["Set", "Blocks", "Model", "MAE on Δ (eV)", "R² on Δ", "R² on E2D"], rows,
                 "Mean ± standard deviation over the five outer folds (per-fold statistics). Blocks as in section S1.1. "
                 "Only LightGBM is tuned, in the inner loop; ridge regression and the random forest use fixed settings. "
                 "The MAE on the monolayer gap equals the MAE on Δ, since the two differ by the parent gap, which is an input.",
                 widths=[1300, 900, 1600, 1900, 1800, 1860], data=ab, slug="block_ablation")


def t_s4(cov, part):
    rows = []
    for _, r in cov.sort_values(["subset", "regime", "nominal", "model"]).iterrows():
        rows.append(["(a)", "screened" if r.subset == "clean" else "primary", "chemistry-blocked" if r.regime == "blocked" else "random",
                     "LightGBM" if r.model == "lgbm" else "linear rescaling", fint(r.nominal), f3(r.empirical, 1),
                     f3(r.mean_width_eV), f3(r.median_width_eV), fint(r.n)])
    rows2 = []
    for _, r in part.iterrows():
        rows2.append(["chemistry-blocked" if r.regime == "blocked" else "random", "LightGBM" if r.model == "lgbm" else "linear rescaling",
                      fint(r.level), fint(r.anomalous_below_minus_tau), fint(r.conventional_above_tau), fint(r.undetermined),
                      fint(r.below_zero_S3), fint(r.above_zero)])
    t = Table("S4", "Split-conformal prediction intervals of equation (S1). (a) Empirical coverage and interval width. "
              "(b) Screened pairs whose whole interval lies beyond ±τ or beyond zero.",
              ["Set", "Split", "Predictor", "Nominal (%)", "Empirical (%)", "Mean width (eV)", "Median width (eV)", "n"],
              [r[1:] for r in rows],
              "(a) Coverage is guaranteed only under exchangeability, which the chemistry-blocked split breaks by design. "
              "(b) Screened set (n = 353); criterion S3 counts pairs whose whole interval lies below zero.",
              widths=[1100, 1600, 1500, 1000, 1100, 1100, 1100, 860], data=cov, slug="conformal_coverage")
    t.sub = Table("S4(b)", "", ["Split", "Predictor", "Level (%)", "Below −τ", "Above +τ", "Undetermined", "Below 0", "Above 0"],
                  rows2, widths=[1600, 1500, 900, 1000, 1000, 1200, 1000, 1160], data=part)
    return t


def t_s5(auc):
    a = auc[auc["labels"].isin(LABELS)]
    rows = [[LABELS[r["labels"]], fint(r.n_positive), f3(r.auc), f"[{f3(r.ci_lo)}, {f3(r.ci_hi)}]", fint(r.valid_resamples)]
            for _, r in a.iterrows()]
    return Table("S5", "Area under the ROC curve for recovering anomalies by ranking the 353 screened pairs on the "
                 "out-of-fold predicted residual (tuned LightGBM, all four blocks, fitted on the primary set, chemistry-blocked).",
                 ["Positive class", "Positives", "AUC", "95% interval", "Resamples used"], rows,
                 "Percentile bootstrap over 2000 resamples of the screened set (seed 42); resamples with one class only are "
                 "skipped. Revised labels: the 23 candidates struck by the structural audit or not reproduced by an independent "
                 "code are moved to the negative class. The survivors-only set was defined after the fact.",
                 widths=[3300, 1200, 1000, 2000, 1860], data=a, slug="roc_by_labels")


def t_s6(fam):
    rows = []
    for _, r in fam.sort_values(["model", "cov90", "chem_family"]).iterrows():
        rows.append(["LightGBM" if r.model == "lgbm" else "linear rescaling", FAMILY.get(r.chem_family, r.chem_family),
                     fint(r.n), f"{fint(r.covered90)} of {fint(r.n)}", f"{f3(r.cov90, 1)} [{f3(r.cp_lo, 1)}, {f3(r.cp_hi, 1)}]",
                     f3(r.cov80, 1)])
    return Table("S6", "Empirical coverage of the split-conformal intervals by chemical family (chemistry-blocked split, "
                 "screened set, families with at least five pairs).",
                 ["Predictor", "Family", "n", "Covered at 90%", "Coverage at 90% (%) [95% interval]", "Coverage at 80% (%)"],
                 rows, "Exact (Clopper-Pearson) 95% binomial intervals. TM, transition metal.",
                 widths=[1700, 2000, 600, 1400, 2300, 1360], data=fam, slug="coverage_by_family")


def t_s7(pk):
    p = pk[pk["labels"].isin(LABELS)]
    rows = [[LABELS[r["labels"]], fint(r.k), fint(r.positives_in_top_k), f3(r.precision_at_k, 2), f3(r.base_rate, 3), f3(r.lift, 2)]
            for _, r in p.iterrows()]
    return Table("S7", "Positives among the k pairs with the most negative predicted residual.",
                 ["Positive class", "k", "Positives in top k", "Precision", "Base rate", "Enrichment"], rows,
                 "Enrichment is precision divided by the base rate. Same ranking and label sets as Table S5.",
                 widths=[3300, 600, 1500, 1200, 1200, 1560], data=p, slug="enrichment_top_k")


def t_s8(s8):
    rows = []
    for _, r in s8.iterrows():
        rows.append([f3(r.tau_eV, 3)] + [fint(r[c]) for c in s8.columns[1:]])
    hdr = ["τ (eV)", "Stored: anomalous", "Stored: within", "Stored: conventional", "Corrected: anomalous",
           "Corrected: dissolved", "Corrected: created", "OPT-LOPTICS: anomalous", "QE: in screen", "QE: below −τ",
           "QE: undetermined", "QE: not below −τ"]
    return Table("S8", "Counts as a function of the screening criterion τ.", hdr, rows,
                 "Stored: the 353 screened pairs classified with equation (4). Corrected: usable pairs only, after replacing a "
                 "defective archive's gap by its higher channel; dissolved and created count candidates that leave or enter "
                 "Δ < −τ. OPT-LOPTICS: classification with JARVIS's second OptB88vdW monolayer run. QE: the 25 recalculated "
                 "candidates that lie inside the stored screen at that τ, classified as in Section 2.4. –, not evaluated at that value.",
                 widths=[700] + [790] * 11, data=s8, slug="tau_sweep")


SIDE = {"above both": "above both", "higher channel": "higher channel", "channels agree": "channels agree",
        "no channels": "no archive channels", "lower channel": "lower channel"}


def t_s9(s9):
    rows = []
    for _, r in s9.iterrows():
        rows.append([chem(r.formula), r.jid_2d, f3(r.scf_2d_lo), f3(r.scf_2d_hi), f3(r.loptics_2d), f3(r.qe_2d_top),
                     fint(r.ecut_top_2d), f3(r.offset_parent, signed=True), f3(r.qe_2d_calibrated_top),
                     SIDE.get(r.side_calibrated_top, r.side_calibrated_top), f3(r["C2DB (PBE, with SOC)"])])
    return Table("S9", "Which archived channel the independent calculation supports, for the 25 recalculated candidates.",
                 ["Compound", "JVASP (2D)", "Lower channel", "Higher channel", "OPT-LOPTICS", "QE", "Cutoff (Ry)",
                  "Parent offset", "QE calibrated", "Side", "C2DB"], rows,
                 "Monolayer gaps in eV. QE: optB88-vdW gap at the top of the monolayer ladder, with the archived vacuum. Parent offset: "
                 "recalculated minus stored parent gap, with the parent at the top of its ladder (80 Ry, or 60 Ry for a pair computed "
                 "only at 60 Ry). QE calibrated: QE minus the parent offset; it is compared with the two archived channels at a "
                 "tolerance of 0.15 eV. C2DB: PBE with spin-orbit coupling, not used to decide any outcome. –, not available.",
                 widths=[1000, 1100, 900, 900, 1000, 800, 800, 900, 1000, 1500, 760], data=s9, slug="channel_identification")


def t_s10(s10):
    rows = []
    for _, r in s10.iterrows():
        v = str(r.verdict)
        v = ("ISPIN = 1" if v.startswith("ISPIN=1") else "defective" if "DISAGREE" in v else "channels agree")
        rows.append([r.jid, chem(r.formula), r.role, r.group, fint(r.ispin), fint(r.N_up), fint(r.N_dn),
                     f3(r.moment_from_occ, 3), yesno(r.integer_occupations), f3(r.E_spin1), f3(r.E_spin2), f3(r.split),
                     f3(r.E_pub_recomputed), f3(r.stored_gap), v])
    return Table("S10", "Occupied-band count per spin channel, total moment and channel gaps of the 100 archives entering "
                 "the audit of the candidates and controls (21 candidates and 29 controls, monolayer and parent).",
                 ["JVASP", "Formula", "Member", "Group", "ISPIN", "N(1)", "N(2)", "M (μB)", "Integer occupations",
                  "E(1)", "E(2)", "Split", "E(pub)", "Stored", "Verdict"], rows,
                 "Gaps in eV. N(1), N(2): occupied bands per channel, from the occupations; M: total moment from the occupations. "
                 "E(1), E(2): equation (5); E(pub): equation (6), which must reproduce the stored gap to 0.02 eV; split: equation (7), "
                 "defective above 0.05 eV. A band counts as occupied when its occupation exceeds 0.5. Integer occupations: every "
                 "occupation lies within 0.001 of 0 or 1, so M follows exactly from N(1) − N(2); otherwise M is the summed moment, and "
                 "zero means |M| ≤ 0.01 μB. Tail entries include MgAl_{2}S_{3}, later struck by the structural audit. An ISPIN = 1 "
                 "archive has a single channel, listed under E(1). –, not applicable.",
                 widths=[1150, 1000, 950, 750, 550, 550, 550, 700, 900, 700, 700, 650, 700, 700, 1350], data=s10, slug="occupied_bands_moments")


def t_s11(sens):
    rows = [[f3(r.threshold_eV, 2), f"{fint(r.tail_defective)} of {fint(r.tail_n)} ({f3(r.tail_rate_pct, 1)}%)",
             f"{fint(r.control_defective)} of {fint(r.control_n)} ({f3(r.control_rate_pct, 1)}%)", fp(r.fisher_one_sided_p)]
            for _, r in sens.iterrows()]
    return Table("S11", "Sensitivity of the channel test to the split threshold.",
                 ["Threshold (eV)", "Candidates defective", "Controls defective", "One-sided Fisher p"], rows,
                 "Candidates: the 20 tail entries retained by the structural audit; controls: the 29 random pairs. "
                 "Recomputed from Table S10.", widths=[1600, 2600, 2600, 2560], data=sens, slug="split_threshold")


def t_s12(dg):
    rows = []
    for _, r in dg.iterrows():
        rows.append([r.mp_id, fint(r.n_members), "; ".join(chem(f) for f in str(r.formulas).split(";")), str(r.spg).replace(";", "; "),
                     str(r.encut).replace(";", "; "), str(r.gaps_eV).replace(";", "; "), f3(r.spread_eV),
                     yesno(r.same_formula), yesno(r.same_spg), yesno(r["StructureMatcher: same structure"])])
    return Table("S12", "The 42 duplicate groups behind τ: entries sharing one Materials Project identifier whose settings differ, "
                 "ordered by gap spread.",
                 ["MP id", "n", "Formulas", "Space groups", "ENCUT (eV)", "Gaps (eV)", "Spread (eV)", "Same formula",
                  "Same space group", "Same structure"], rows,
                 "Spread: equation (2). Same structure: all members match under pymatgen's StructureMatcher on the archived cells.",
                 widths=[1100, 450, 2200, 1150, 1300, 1500, 800, 900, 900, 900], data=dg, slug="duplicate_groups")


def t_s13(q):
    rows = []
    for _, r in q.iterrows():
        cls = str(r.classification)
        cls = ("survives" if cls.startswith("survives") else "undetermined" if cls.startswith("undetermined")
               else "not reproduced" if cls.startswith("not reproduced") else "control" if "control" in cls or r.tier == "D" else cls)
        rows.append([chem(r.formula), r.jid_2d, r.jid_3d, f3(r.delta_stored, signed=True), f3(r.delta_qe, signed=True),
                     f3(r.delta_best, signed=True), f3(r.delta_u), f3(r.margin_best), f"{fint(r.ecut_top_2d)} / {fint(r.ecut_top_3d)}",
                     f3(r.qe_2d_best), f3(r.qe_3d_best), cls])
    return Table("S13", "The 28 pairs recalculated with Quantum ESPRESSO (optB88-vdW): 25 candidates and 3 conventional controls.",
                 ["Compound", "JVASP (2D)", "JVASP (3D)", "Δ stored", "ΔQE 60 Ry", "ΔQE", "U", "Margin", "Top cutoff 2D / 3D (Ry)",
                  "QE E2D", "QE E3D", "Outcome"], rows,
                 "Energies in eV. ΔQE: residual at the top of the monolayer and parent ladders, with the monolayer vacuum enlarged by 10 Å for "
                 "the six pairs below −τ (Table S14(b)); QE E2D, QE E3D: the two gaps that form ΔQE; U: sum of the ladder uncertainties; "
                 "margin: |ΔQE + τ|. A pair is not reproduced when ΔQE lies above −τ by more than max(U, 0.05 eV) and survives "
                 "when it lies below −τ by that margin (Section 2.4).",
                 widths=[1000, 1150, 1150, 850, 850, 850, 650, 750, 1200, 750, 750, 1200], data=q, slug="qe_pairs")


def t_s14(lad, vac):
    rows = []
    cut = sorted(lad.ecut_Ry.unique())
    for (f, side), g in lad.groupby(["formula", "side"], sort=False):
        m = dict(zip(g.ecut_Ry, g.gap_eV))
        rows.append([chem(f), "monolayer" if side == "2d" else "parent"] + [f3(m.get(c)) for c in cut]
                    + [f3(g.u.iloc[0]), yesno(g.converged.iloc[0])])
    t = Table("S14", "(a) optB88-vdW gap (eV) along the wavefunction-cutoff ladder; the charge-density cutoff is eight "
              "times larger. (b) Vacuum test at the top cutoff for the pairs that remain below −τ.",
              ["Compound", "Member"] + [f"{c:g} Ry" for c in cut] + ["u (eV)", "Rule met"], rows,
              "(a) u: range of the last three points (last two for a parent or a two-point ladder). Rule met: three successive "
              "monolayer gaps (two for a parent) within 0.05 eV. –, not computed. (b) Gap with the vacuum as archived and "
              "enlarged by 10 Å; CBM outside: fraction of the conduction-band-minimum density more than 2 Å beyond the "
              "outermost nuclei; electron affinity: vacuum level minus conduction-band minimum.",
              widths=[1100, 1100] + [800] * len(cut) + [800, 760], data=lad, slug="cutoff_ladders")
    rows2 = []
    for _, r in vac.iterrows():
        ser = json.loads(r.series)
        g0 = next((g for d, g in ser if d == 0), None)
        g10 = next((g for d, g in ser if d == 10), None)
        rows2.append([chem(r.formula), fint(r.ecut), f3(g0), f3(g10), f3(r.u), f"{100 * float(r.cbm_outside_top):.0f}%",
                      f3(r.electron_affinity_top, 2)])
    t.sub = Table("S14(b)", "", ["Compound", "Cutoff (Ry)", "Gap, archived vacuum", "Gap, +10 Å", "u (eV)", "CBM outside",
                                 "Electron affinity (eV)"], rows2,
                  widths=[1300, 1100, 1500, 1300, 1100, 1300, 1760], data=vac)
    return t


def t_s15(spin, soc):
    rows = [[chem(r.formula), f"{float(r.mag_2d):.1e}", f"{float(r.mag_3d):.1e}", f3(r.dE_m2_2d, 2), f3(r.dE_m2_3d, 2)]
            for _, r in spin.iterrows()]
    t = Table("S15", "(a) Spin tests of the six surviving hydroxide pairs (PBE, 60 Ry). (b) Spin-orbit coupling in the "
              "PbI₂ and CdI₂ monolayers.",
              ["Compound", "|m|, monolayer (μB/cell)", "|m|, parent (μB/cell)", "E(M=2) − E(M=0), monolayer (eV)",
               "E(M=2) − E(M=0), parent (eV)"], rows,
              "(a) |m|: absolute magnetization of the zero-total-moment run started from an alternating-sign moment. "
              "E(M=2) − E(M=0): fixed-occupation energy difference, an upper bound for the lowest M = 2 state; – , did not "
              "converge. (b) Gaps in eV on the JARVIS structures; C2DB, SOC removed: C2DB gap with the SOC shift of this work "
              "removed and the optB88-vdW − PBE offset applied.",
              widths=[1500, 2000, 2000, 1930, 1930], data=spin, slug="spin_soc")
    rows2 = [[chem(r.formula), f3(r.qe_pbe), f3(r.qe_pbe_soc), f3(r.soc_shift, signed=True), f3(r.qe_opt),
              f3(r.c2db_soc), f3(r.c2db_without_soc_as_optb88), f3(r.scf_lo), f3(r.scf_hi)] for _, r in soc.iterrows()]
    t.sub = Table("S15(b)", "", ["Compound", "PBE", "PBE + SOC", "SOC shift", "optB88-vdW", "C2DB (PBE + SOC)",
                                 "C2DB, SOC removed", "Lower channel", "Higher channel"], rows2,
                  widths=[1100, 900, 1000, 1000, 1100, 1300, 1300, 1000, 1000], data=soc)
    return t


# ------------------------------------------------------------------------------------------- docx writer
def write_docx(tables, path, landscape=True):
    import re
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, Twips

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(0)
    st.paragraph_format.space_before = Pt(0)
    st.paragraph_format.line_spacing = 1.0
    sec = doc.sections[0]
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = Twips(15840), Twips(12240)
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Twips(1440))
    usable = 15840 - 2880 if landscape else 12240 - 2880

    def runs(par, text, size, bold=False, italic=False):
        for tok in re.split(r"(_\{[^}]*\}|\^\{?[−\-\w]+\}?)", str(text)):
            if not tok:
                continue
            r = par.add_run(tok[2:-1] if tok.startswith("_{") else tok.lstrip("^").strip("{}") if tok.startswith("^") else tok)
            r.font.size = Pt(size)
            r.bold, r.italic = bold, italic
            if tok.startswith("_{"):
                r.font.subscript = True
            elif tok.startswith("^"):
                r.font.superscript = True

    def borders(tbl):
        tblPr = tbl._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for edge, val in (("top", "single"), ("left", "nil"), ("bottom", "single"), ("right", "nil"),
                          ("insideH", "nil"), ("insideV", "nil")):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), val)
            if val == "single":
                e.set(qn("w:sz"), "8"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
            b.append(e)
        tblPr.append(b)
        if tblPr.find(qn("w:tblLayout")) is None:
            lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)

    ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc",
             "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription"]

    def order_tblpr(tbl):
        tblPr = tbl._tbl.tblPr
        kids = list(tblPr)
        for k in kids:
            tblPr.remove(k)
        rank = lambda e: ORDER.index(e.tag.split("}")[1]) if e.tag.split("}")[1] in ORDER else 99   # noqa: E731
        for k in sorted(kids, key=rank):
            tblPr.append(k)

    def one(t, caption=True, with_note=True):
        if caption:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            runs(p, f"Table {t.num}. ", 9.5, bold=True)
            runs(p, t.title, 9.5)
        elif t.num:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_after = Pt(3)
            runs(p, f"({t.num.split('(')[-1]}", 9.5, bold=True)
        ncol = len(t.header)
        w = t.widths or [usable // ncol] * ncol
        scale = usable / sum(w) if sum(w) > usable else 1.0
        w = [int(x * scale) for x in w]
        size = 8 if ncol <= 10 else 7.5
        tbl = doc.add_table(rows=1 + len(t.rows), cols=ncol)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        borders(tbl)
        for j, h in enumerate(t.header):
            c = tbl.rows[0].cells[j]
            c.width = Twips(w[j])
            c.paragraphs[0].paragraph_format.keep_with_next = True
            runs(c.paragraphs[0], h, size, bold=True)
            tcPr = c._tc.get_or_add_tcPr()
            bb = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
            bb.append(e); tcPr.append(bb)
        trPr = tbl.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader"); trPr.append(th)
        for i, row in enumerate(t.rows, 1):
            for j, v in enumerate(row):
                c = tbl.rows[i].cells[j]
                c.width = Twips(w[j])
                runs(c.paragraphs[0], v, size)
        for j, col in enumerate(tbl.columns):
            col.width = Twips(w[j])
        tw = tbl._tbl.tblPr.find(qn("w:tblW"))
        if tw is None:
            tw = OxmlElement("w:tblW"); tbl._tbl.tblPr.append(tw)
        tw.set(qn("w:w"), str(sum(w))); tw.set(qn("w:type"), "dxa")
        for j, gc in enumerate(tbl._tbl.tblGrid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(w[j]))
        order_tblpr(tbl)
        if t.note and with_note:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(3)
            runs(p, t.note, 8.5)

    first = True
    for t in tables:
        if not first:
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
        first = False
        sub = getattr(t, "sub", None)
        one(t, with_note=sub is None)
        if sub is not None:
            sub.note = t.note
            one(sub, caption=False)
    doc.save(path)


def md_of(t):
    lines = [f"### Table {t.num}. {t.title}", "", "| " + " | ".join(t.header) + " |", "|" + "---|" * len(t.header)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.rows]
    if getattr(t, "sub", None) is not None:
        lines += ["", "| " + " | ".join(t.sub.header) + " |", "|" + "---|" * len(t.sub.header)]
        lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.sub.rows]
    return "\n".join(lines + ["", t.note, ""])


# ------------------------------------------------------------------------------------------- funnel
def funnel_from_data(ds, qf, tau, struck):
    keep = ["jid_2d"] + [c for c in ("is_clean", "is_duplicate", "has_f_block", "is_implausible") if c in qf]
    prim = ds[ds["is_primary"]].merge(qf[keep], on="jid_2d", how="left")
    clean = prim[prim["is_clean"] == True]                                    # noqa: E712
    flags = [c for c in ("is_duplicate", "has_f_block", "is_implausible") if c in prim]
    out = dict(n2d=None, paired=len(ds), not_both_metal=int((~ds["is_both_metal"]).sum()), layered=len(prim),
               screened=len(clean), below=int((clean.delta_gap < -tau).sum()),
               within=int((clean.delta_gap.abs() <= tau).sum()), above=int((clean.delta_gap > tau).sum()), struck=struck)
    if len(flags) == 3:
        f = prim[flags].fillna(False).astype(bool)
        out.update(dup=int(f.is_duplicate.sum()), fblock=int(f.has_f_block.sum()), implausible=int(f.is_implausible.sum()),
                   double=int((f.sum(axis=1) >= 2).sum()))
    return out, flags


# ------------------------------------------------------------------------------------------- main
def main(override_root: str | None = None, funnel_override: dict | None = None):
    proj = project_root(override_root)
    with Run(proj, "09_si_tables", "step 09") as run:
        run.stage("1. inputs")
        got = {}
        for i, rel in enumerate(INPUTS, 1):
            p = run.read(proj / rel, f"I{i:02d}")
            got[rel] = p
        rd = lambda rel: pd.read_csv(got[rel])                                    # noqa: E731
        s1 = rd(f"{R106}/tables/candidates.csv")
        t1 = rd(f"{R106}/tables/table1_dimensionality.csv")
        t4 = rd(f"{R106}/tables/table4_outcome.csv")
        s8 = rd(f"{R106}/tables/tau_sweep.csv")
        s9 = rd(f"{R106}/tables/channel_identification.csv")
        dg = rd(f"{R106}/tables/duplicate_groups.csv")
        q = rd(f"{R106}/tables/qe_pairs.csv")
        lad = rd(f"{R106}/tables/qe_cutoff_ladders.csv")
        vac = rd(f"{R106}/tables/qe_vacuum_at_top_cutoff.csv")
        # Section 2.4: u is the range of the last three points of a monolayer ladder. Step 05 uses the last two for pairs far
        # from -tau, so MgCl2 and CdI2, which have three points because of the functional test, carried a smaller u here
        # than in Table 3. The stated rule is applied to both here; the unrounded U comes from Table 3 (checks T14b, T14c).
        t3 = rd(f"{R106}/tables/table3_functionals.csv").set_index("pair")["U optB88-vdW"].astype(float)
        changed = {}
        for f_, g_ in lad[lad.side == "2d"].groupby("formula"):
            gaps = g_.sort_values("ecut_Ry").gap_eV.to_numpy(float)
            if len(gaps) >= 3 and abs((gaps[-3:].max() - gaps[-3:].min()) - float(g_.u.iloc[0])) > 1.5e-4:
                u3 = float(lad[(lad.formula == f_) & (lad.side == "3d")].u.iloc[0])
                changed[f_] = (float(g_.u.iloc[0]), float(t3[f_]) - u3, float(t3[f_]), gaps[-3:].max() - gaps[-3:].min())
                lad.loc[(lad.formula == f_) & (lad.side == "2d"), "u"] = changed[f_][1]
                q.loc[q.formula == f_, "delta_u"] = changed[f_][2]
                s1.loc[s1.formula == f_, "U"] = changed[f_][2]
        spin = rd(f"{R106}/tables/qe_spin_tests.csv")
        soc = rd(f"{R106}/tables/qe_soc.csv")
        auc = rd(f"{R107}/tables/auc_by_labels.csv")
        fam = rd(f"{R107}/tables/coverage_by_family_cp.csv")
        pk = rd(f"{R107}/tables/precision_at_k_by_labels.csv")
        part = rd(f"{R107}/tables/partition_tau.csv")
        ab = pd.read_csv(got["data/ml/block_ablation_table.csv"])
        ab = ab[ab.tag.astype(str).str.contains("|", regex=False)].reset_index(drop=True)
        for c in ab.columns[2:]:
            ab[c] = pd.to_numeric(ab[c])
        cov = rd("data/ml/coverage_v1.csv")
        s10 = rd("data/channel_audit/occupied_bands_moments.csv")
        sens_old = rd("data/channel_audit/split_threshold.csv")
        tau = float(s8.tau_eV[np.isclose(s8.tau_eV, TAU_PRINT)].iloc[0])

        run.stage("2. S1, S2: candidates and funnel")
        oc = s1.final_class.value_counts().to_dict()
        run.check("C01", "Table S1: 33 candidates in the five outcome classes of Table 4", len(s1) == 33 and oc == ARTICLE["outcomes"],
                  observed=oc, expected=ARTICLE["outcomes"], gate=True)
        t4c = dict(zip(t4.outcome, t4.n))
        run.check("C02", "Table S1 classes equal Table 4 of the article", t4c == ARTICLE["outcomes"], observed=t4c)
        struck = int(oc.get("struck by the structural audit", 0))
        if funnel_override is not None:
            fun = dict(funnel_override, struck=struck)
            run.warn("F00", "funnel counts taken from the override (dataset_v1.parquet not read)", observed=fun)
        else:
            ds = pd.read_parquet(run.read(proj / OPTIONAL["dataset"], "I40"))
            qf = pd.read_csv(run.read(proj / OPTIONAL["flags"], "I41"))
            fun, flags = funnel_from_data(ds, qf, tau, struck)
            run.check("F01", "quality-flag columns present (is_duplicate, has_f_block, is_implausible)", len(flags) == 3,
                      observed=flags, soft=True)
            try:
                from .step01_screening_criterion import read_2d
                fun["n2d"] = len(read_2d(proj))
            except Exception as e:                                              # noqa: BLE001
                run.warn("F02", "two-dimensional subset not readable; its size is not recounted", observed=str(e)[:80])
        for i, (k, want) in enumerate(ARTICLE["funnel"].items(), 10):
            if fun.get(k) is not None:
                run.check(f"F{i}", f"funnel: {k}", fun[k] == want, observed=fun[k], expected=want)
            else:
                run.warn(f"F{i}", f"funnel: {k} not available from the inputs", expected=want)
        run.check("F30", "Table 1 rows sum to 683 (684 not metallic on both sides, one parent 'na')",
                  int(t1.n.sum()) == 683 and int(t1.n.iloc[0]) == ARTICLE["funnel"]["layered"], observed=int(t1.n.sum()))

        run.stage("3. S3 to S7: supplementary section S1")
        g = lambda s, b, m, c: float(ab[(ab.tag == f"{s}|{b}") & (ab.model == m)][c].iloc[0])   # noqa: E731
        for (s, b, m), want in ARTICLE["ablation"].items():
            run.check("M01", f"ablation {s}|{b} {m} MAE (S1.2)", abs(g(s, b, m, "delta_MAE") - want) < 5e-4,
                      observed=g(s, b, m, "delta_MAE"), expected=want)
        run.check("M02", "ablation primary ABCD LightGBM: R2 on the residual 0.010, on the monolayer gap 0.582",
                  abs(g("all", "ABCD", "lgbm", "delta_R2") - ARTICLE["r2_primary_abcd"]) < 5e-4
                  and abs(g("all", "ABCD", "lgbm", "gap_R2") - ARTICLE["gap_r2_primary_abcd"]) < 5e-4,
                  observed=(g("all", "ABCD", "lgbm", "delta_R2"), g("all", "ABCD", "lgbm", "gap_R2")))
        cb = cov[(cov.subset == "clean") & (cov.regime == "blocked")]
        for (m, lvl), want in ARTICLE["coverage"].items():
            got_ = float(cb[(cb.model == m) & (cb.nominal == lvl)].empirical.iloc[0])
            run.check("M03", f"coverage, blocked, screened, {m}, {lvl}%", abs(got_ - want) < 0.05, observed=got_, expected=want)
        for m, want in ARTICLE["width90"].items():
            got_ = float(cb[(cb.model == m) & (cb.nominal == 90)].mean_width_eV.iloc[0])
            run.check("M04", f"mean 90% width, {m}", abs(got_ - want) < 5e-4, observed=got_, expected=want)
        pb = part[(part.regime == "blocked") & (part.level == 90)]
        run.check("M05", "no screened pair has a blocked 90% interval beyond ±tau; criterion S3: 0 (LightGBM) and 2 (linear)",
                  int(pb.anomalous_below_minus_tau.sum()) == 0 and int(pb.conventional_above_tau.sum()) == 0
                  and list(pb.sort_values("model").below_zero_S3) == [0, 2], observed=pb[["model", "below_zero_S3"]].values.tolist())
        for key, lab in (("published", "published (33 positives)"), ("final", "final relabelling (23 not genuine -> 10 positives)"),
                         ("survivors", "survivors only (6 positives; sensitivity)")):
            r = auc[auc["labels"] == lab].iloc[0]
            got_ = (round(r.auc, 3), round(r.ci_lo, 3), round(r.ci_hi, 3))
            run.check("M06", f"ROC area, {key}", got_ == ARTICLE["auc"][key], observed=got_, expected=ARTICLE["auc"][key])
        h = fam[(fam.model == "lgbm") & (fam.chem_family == "hydroxide_noTM")].iloc[0]
        got_ = (int(h.covered90), int(h.n), round(h.cp_lo, 1), round(h.cp_hi, 1))
        run.check("M07", "non-TM hydroxides covered 4 of 10, exact interval [12.2, 73.8]", got_ == ARTICLE["hydrox"], observed=got_)
        other = fam[(fam.model == "lgbm") & (fam.chem_family != "hydroxide_noTM")].cov90
        run.check("M08", "other families covered 86 to 100% (LightGBM)", other.min() >= 86 and other.max() <= 100,
                  observed=(float(other.min()), float(other.max())))
        rv = pk[pk["labels"].str.startswith("final")]
        got_ = dict(zip(rv.k, rv.positives_in_top_k))
        run.check("M09", "final labels: 2 and 4 positives in the top 10 and 20", all(got_[k] == v for k, v in ARTICLE["lift_final"].items()),
                  observed=got_)

        run.stage("4. S8 to S15: main-text supplementary tables")
        r0 = s8[np.isclose(s8.tau_eV, TAU_PRINT)].iloc[0]
        got_ = tuple(int(r0[c]) for c in ("stored anomalous", "stored within", "stored conventional",
                                           "channel-corrected corrected_anomalous", "QE: below -tau", "QE: undetermined", "QE: not below -tau"))
        run.check("T08", "Table S8 at tau = 0.532 eV", got_ == ARTICLE["s8_0532"], observed=got_, expected=ARTICLE["s8_0532"])
        r3 = s8[np.isclose(s8.tau_eV, 0.30)].iloc[0]
        got_ = (int(r3["stored anomalous"]), int(r3["channel-corrected corrected_anomalous"]))
        run.check("T08b", "Table S8 at tau = 0.30 eV: 40 candidates, 12 after correction (Section 2.2)", got_ == ARTICLE["s8_030"], observed=got_)
        # Parent offset with the parent at the top of its ladder (the source table holds the offset of the 60 Ry parent)
        pq, pst = q.set_index("jid_2d"), s1.set_index("jid_2d")
        off60 = s9.offset_parent.to_numpy(float)
        top = np.array([pq.loc[j, "qe_3d_best"] - pst.loc[j, "stored_3d"] for j in s9.jid_2d], float)
        s9 = s9.assign(offset_parent=top)
        err = float(np.nanmax(np.abs(s9.qe_2d_top - s9.offset_parent - s9.qe_2d_calibrated_top)))
        run.check("T09a", "Table S9: parent offset at the top of the parent ladder; QE minus offset reproduces QE calibrated (1e-6 eV)",
                  bool(np.isfinite(top).all()) and len(s9) == 25 and err < 1e-6,
                  observed=f"max residual {err:.1e} eV; largest change against the 60 Ry offset {np.abs(top - off60).max():.4f} eV")
        dfc = s9[(s9.scf_2d_hi - s9.scf_2d_lo) > SPLIT].side_calibrated_top.value_counts().to_dict()
        run.check("T09", "Table S9: 18 defective monolayers, higher channel 10, above both 8, lower channel 0",
                  dfc == ARTICLE["s9_sides"], observed=dfc, expected=ARTICLE["s9_sides"])
        isp = int(((s10.role == "parent") & (s10.ispin == 1)).sum())
        run.check("T10", "Table S10: 100 archives, 5 parents computed with ISPIN = 1", (len(s10), isp) == ARTICLE["s10"], observed=(len(s10), isp))
        # S11 recomputed from S10
        from scipy.stats import fisher_exact
        mono = s10[s10.role == "monolayer"]
        tail = mono[(mono.group == "tail") & ~mono.formula.isin(STRUCK)]
        ctrl = mono[mono.group == "control"]
        rows = []
        for thr in sens_old.threshold_eV:
            a, b = int((tail.split > thr).sum()), int((ctrl.split > thr).sum())
            p = fisher_exact([[a, len(tail) - a], [b, len(ctrl) - b]], alternative="greater")[1]
            rows.append(dict(threshold_eV=thr, tail_n=len(tail), tail_defective=a, tail_rate_pct=100 * a / len(tail),
                             control_n=len(ctrl), control_defective=b, control_rate_pct=100 * b / len(ctrl), fisher_one_sided_p=p))
        sens = pd.DataFrame(rows)
        same = (np.array_equal(sens.tail_defective, sens_old.tail_defective) and np.array_equal(sens.control_defective, sens_old.control_defective)
                and np.allclose(sens.fisher_one_sided_p, sens_old.fisher_one_sided_p, rtol=1e-9))
        run.check("T11", "Table S11 recomputed from Table S10 equals nb23_split_sensitivity.csv", same,
                  observed="identical" if same else "differs")
        run.check("T11b", "one-sided Fisher p below 3e-4 at every threshold; 16 of 20 at 0.05 eV, 1 of 29 controls",
                  sens.fisher_one_sided_p.max() < ARTICLE["s11_max_p"]
                  and tuple(sens[np.isclose(sens.threshold_eV, 0.05)][["tail_defective", "control_defective"]].iloc[0]) == (16, 1),
                  observed=float(sens.fisher_one_sided_p.max()))
        arch_p = proj / OPTIONAL["archives"]
        if arch_p.is_file():
            A = pd.read_csv(run.read(arch_p, "I42")).set_index("jid")
            bad = []
            for _, r in s10.iterrows():
                if r.jid not in A.index:
                    bad.append(f"{r.jid} missing"); continue
                a = A.loc[r.jid]
                a = a.iloc[0] if isinstance(a, pd.DataFrame) else a
                for c in ("E_spin1", "E_spin2", "split"):
                    x, y = pd.to_numeric(r[c], errors="coerce"), pd.to_numeric(a.get(c), errors="coerce")
                    if not ((pd.isna(x) and pd.isna(y)) or (abs(x - y) <= 1e-3)):
                        bad.append(f"{r.jid} {c} {x} vs {y}")
            run.check("T10b", "Table S10 equals the step 03 parse of the archives (channel gaps and split to 1e-3 eV)", not bad,
                      observed=f"{len(bad)} mismatches" + (f": {bad[:4]}" if bad else ""))
        else:
            run.warn("T10b", "step 03 archives.csv not found; Table S10 relies on step 03 check V01", source=OPTIONAL["archives"])
        nrep, n2 = int(dg["StructureMatcher: same structure"].astype(bool).sum()), int((dg.n_members == 2).sum())
        run.check("T12", "Table S12: 42 groups, 40 repeat calculations, 38 two-member groups", (len(dg), nrep, n2) == ARTICLE["s12"],
                  observed=(len(dg), nrep, n2), expected=ARTICLE["s12"])
        ctl = q[q.tier == "D"]
        dmax = float((ctl.delta_best - ctl.delta_stored).abs().max())
        run.check("T13", "Table S13: 28 pairs, 3 controls, controls within 0.027 eV of the stored residual",
                  len(q) == 28 and len(ctl) == 3 and dmax <= ARTICLE["controls_within"] + 5e-4, observed=(len(q), len(ctl), round(dmax, 4)))
        run.check("T14b", "three-point rule of Section 2.4 applied to the two ladders that had kept a two-point range",
                  sorted(changed) == ["CdI2", "MgCl2"] and all(abs(v[1] - v[3]) < 1.5e-4 for v in changed.values()),
                  observed={k: f"u {v[0]:.4f} -> {v[1]:.4f}, U -> {v[2]:.4f}" for k, v in changed.items()})
        qq = q.set_index("formula").delta_u
        run.check("T14c", "Tables S13 and 3 print the same U for the four pairs of the functional test",
                  all(abs(float(qq[k]) - float(t3[k])) < 5e-4 for k in t3.index), observed={k: round(float(qq[k]), 4) for k in t3.index})
        mono_l = lad[lad.side == "2d"]
        step = []
        for f_, g_ in mono_l.groupby("formula"):
            mm = dict(zip(g_.ecut_Ry, g_.gap_eV))
            if 60 in mm and 80 in mm:
                step.append(abs(mm[80] - mm[60]))
        run.check("T14", "Table S14: largest monolayer gap change from 60 to 80 Ry is 0.65 eV (Section 2.4)",
                  abs(max(step) - 0.65) < 0.006, observed=round(max(step), 3), expected=0.65)
        mmax = float(np.nanmax(spin[["mag_2d", "mag_3d"]].values))
        run.check("T15", "Table S15: |m| <= 3.7e-4 muB per cell", mmax <= ARTICLE["spin_max"], observed=mmax)
        shifts = tuple(round(float(x), 2) for x in soc.set_index("formula").loc[["PbI2", "CdI2"], "soc_shift"])
        run.check("T15b", "Table S15: SOC lowers PbI2 by 0.80 eV and CdI2 by 0.32 eV", shifts == ARTICLE["soc"], observed=shifts)

        run.stage("5. tables written")
        tables = [t_s1(s1, tau), t_s2(fun), t_s3(ab), t_s4(cov, part), t_s5(auc), t_s6(fam), t_s7(pk), t_s8(s8), t_s9(s9),
                  t_s10(s10), t_s11(sens), t_s12(dg), t_s13(q), t_s14(lad, vac), t_s15(spin, soc)]
        tdir = run.out / "tables"
        tdir.mkdir(exist_ok=True)
        for t in tables:
            n = int(t.num[1:])
            if t.data is not None:
                t.data.to_csv(tdir / f"tableS{n:02d}_{t.slug}.csv", index=False)
            else:
                pd.DataFrame(t.rows, columns=t.header).to_csv(tdir / f"tableS{n:02d}_{t.slug}.csv", index=False)
            if getattr(t, "sub", None) is not None and t.sub.data is not None:
                t.sub.data.to_csv(tdir / f"tableS{n:02d}b_{t.slug}.csv", index=False)
        (run.out / "tables.md").write_text("# Supplementary tables S1 to S15\n\n" + "\n".join(md_of(t) for t in tables))
        try:
            write_docx(tables, run.out / "SI_tables.docx")
            run.passed("W01", "SI_tables.docx written", observed=f"{len(tables)} tables")
        except ImportError as e:
            run.warn("W01", "python-docx missing; docx not written (CSV and tables.md are)", observed=str(e))
        (run.out / "summary.json").write_text(json.dumps(dict(tau=tau, funnel=fun, tables=[t.num for t in tables]), indent=2,
                                                         default=str))
        run.value("tau (eV)", tau, f"{R106}/tables/tau_sweep.csv")
        run.value("funnel", fun, "dataset_v1 + quality_flags_v1" if funnel_override is None else "override")
        run.result = tables
        return run
