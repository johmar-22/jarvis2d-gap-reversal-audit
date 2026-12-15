"""Rules that pair a monolayer with its parent and define the duplicate groups.

These are the rules of scripts/ml/01_build_dataset.py, written as functions so that every step
rebuilds the same objects. The steps assert the counts of data/processed/dataset_v1_manifest.json
after calling them.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# strings that JARVIS uses where a value is absent
MISSING_SENTINELS = ("na", "NA", "N/A", "None", "none", "nan", "NaN", "", "-")
# numeric columns of the three-dimensional table
NUMERIC_3D = ["optb88vdw_bandgap", "mbj_bandgap", "formation_energy_peratom", "ehull",
              "epsx", "epsy", "epsz", "avg_elec_mass", "avg_hole_mass",
              "density", "nat", "spg_number", "encut", "kpoint_length_unit",
              "optb88vdw_total_energy"]
# settings that distinguish independent calculations
SETTING_COLS = ["encut", "kpoint_length_unit", "optb88vdw_total_energy"]
PARENT_DROP_SPREAD = 0.1          # eV, the parent-resolution rule
SUFFIX = re.compile(r"-\d+L$")  # suffix of a monolayer reference


def to_num(values) -> pd.Series:
    """Sentinels to NaN, then pd.to_numeric(errors='coerce').
    Applied to any dtype."""
    s = pd.Series(values).astype(object)
    s = s.where(~s.isin(MISSING_SENTINELS))
    return pd.to_numeric(s, errors="coerce")


def coerce_3d(d3: pd.DataFrame) -> pd.DataFrame:
    d3 = d3.copy()
    for col in NUMERIC_3D:
        if col in d3.columns:
            d3[col] = to_num(d3[col])
    return d3


def mp_parents(d2: pd.DataFrame) -> tuple[set, int]:
    """Strip the '-<n>L' suffix; keep references that are then
    exactly 'mp-<digits>'. Returns the set of parent ids and the count of
    monolayers with such a parent (1038)."""
    ref = d2["reference"].astype(str)
    parent = ref.str.replace(SUFFIX, "", regex=True)
    is_mp = parent.str.match(r"^mp-\d+$")
    return set(parent[is_mp]), int(is_mp.sum())


def duplicate_groups(d3: pd.DataFrame, parents: set):
    """Returns (candidate rows, duplicate rows, spread over all
    duplicate ids, the set of ids whose settings differ)."""
    d3 = d3.copy()
    d3["reference_str"] = d3["reference"].astype(str)
    cand = d3[d3["reference_str"].isin(parents)].copy()
    dup_ids = cand["reference_str"][cand["reference_str"].duplicated(keep=False)].unique()
    dups = cand[cand["reference_str"].isin(dup_ids)].copy()
    spread = (dups.groupby("reference_str")["optb88vdw_bandgap"]
              .agg(lambda s: s.max() - s.min()).dropna())
    cols = [c for c in SETTING_COLS if c in dups.columns]
    uniq = dups[["reference_str"] + cols].round(6).drop_duplicates()
    vary = uniq.groupby("reference_str").size() > 1
    return cand, dups, spread, set(vary[vary].index)


def check_against_manifest(run, manifest: dict, n_mp_parent: int, cand: pd.DataFrame,
                           spread: pd.Series, indep: set, published: dict) -> dict:
    """Gating checks: every manifest count this rebuild depends on, and tau.
    Any mismatch stops the run (FAIL, gate)."""
    c = manifest["counts"]
    got = {
        "2d_with_mp_style_parent": n_mp_parent,
        "3d_candidate_parent_rows": len(cand),
        "ambiguous_parent_ids": int(spread.index.nunique()),
        "ambiguous_ids_with_gap_spread": int(len(spread)),
        "ambiguous_ids_with_differing_settings": int(len(indep)),
        "ambiguous_ids_dropped_spread_gt_0p1": int((spread > PARENT_DROP_SPREAD).sum()),
    }
    for i, (k, v) in enumerate(got.items(), start=1):
        run.check(f"G0{i}", f"rebuild reproduces count '{k}'", v == c[k], observed=v, expected=c[k],
                  source="dataset_v1_manifest.json:counts", gate=True)
    tau = float(np.quantile(spread[spread.index.isin(indep)].to_numpy(float), 0.95))
    pub = published["independent_setting_groups"]
    run.check("G07", "rebuild reproduces the number of setting-differing groups",
              len(indep) == pub["n"], observed=len(indep), expected=pub["n"],
              source="noise_floor.json:independent_setting_groups.n", gate=True)
    run.check("G08", "rebuild reproduces the tau (eV)", abs(tau - pub["p95"]) < 1e-9,
              observed=tau, expected=pub["p95"], source="noise_floor.json:independent_setting_groups.p95",
              gate=True)
    got["tau_published_reproduced"] = tau
    return got
