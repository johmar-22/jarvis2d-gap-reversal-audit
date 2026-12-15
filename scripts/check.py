"""Verify the repository files and compare rerun outputs with the archived ones.

    python scripts/check.py sums       every file listed in SHA256SUMS has the recorded SHA-256
    python scripts/check.py outputs    every file found in output/ equals its archived counterpart
                                       (numbers to 1e-6 relative or absolute; figures pixel by pixel)
"""
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[1]
TOL = 1e-6
# output folder -> archived folder
PAIRS = [("01_screening_criterion", "results/01_screening_criterion"), ("02_structure_match", "results/02_structure_match"),
         ("03_channel_audit", "results/03_channel_audit"), ("04_cross_run", "results/04_cross_run"),
         ("05_qe_recalculation", "qe_recalculations/results"), ("06_tables_figures", "results/06_tables_figures"),
         ("06_tables_figures/tables", "tables/main"), ("06_tables_figures/figures", "figures/main"),
         ("07_ml_figures/figures", "figures/supplementary"), ("08_cutoff_check", "results/08_cutoff_check"),
         ("09_si_tables/tables", "tables/supplementary"), ("10_conformal_rank/tables", "results/10_conformal_rank"),
         ("ml/data/processed", "data/processed"), ("ml/features", "data/ml/features"), ("ml/splits", "data/ml/splits"),
         ("ml/results", "data/ml"), ("ml/results", "data/processed")]
# columns that describe how a file was obtained, not a result
IGNORE = {"archive_status", "obtained", "cached", "run_id", "created_at", "packages", "python", "sha256", "file"}
OBTAINED = {"parsed record", "cached zip"}      # equivalent to "downloaded"


def sums():
    bad = n = 0
    for line in (REPO / "SHA256SUMS").read_text().splitlines():
        want, rel = line.split("  ", 1)
        p, n = REPO / rel, n + 1
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
            bad += 1
            print("MISMATCH" if p.is_file() else "MISSING ", rel)
    print(f"{n - bad} of {n} files verified")
    return bad


def close(a, b):
    """Equal values: numbers within TOL, sequences element by element, text exactly."""
    if isinstance(a, dict) and isinstance(b, dict):
        return all(close(a[k], b[k]) for k in (a.keys() & b.keys()) - IGNORE) and not (a.keys() ^ b.keys()) - IGNORE
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (a != a and b != b) or bool(np.isclose(a, b, rtol=TOL, atol=TOL))
    if isinstance(a, str) and isinstance(b, str) and a != b and a[:1] in "[{" and b[:1] in "[{":
        try:
            return close(json.loads(a), json.loads(b))
        except json.JSONDecodeError:
            return False
    return a == b


def frame(p):
    d = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    d = d.drop(columns=[c for c in d if c in IGNORE])
    if "status" in d:
        d["status"] = d["status"].replace(dict.fromkeys(OBTAINED, "downloaded"))
    key = next((c for c in ("id", "jid") if c in d and d[c].is_unique), None)
    return d.sort_values(key).reset_index(drop=True) if key else d


def same(new, old):
    if new.suffix in (".csv", ".parquet"):
        a, b = frame(new), frame(old)
        if set(a.columns) != set(b.columns) or len(a) != len(b):
            return f"shape or columns differ: {a.shape} against {b.shape}"
        for c in a:
            x, y = a[c], b[c]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                if not np.isclose(x.astype(float), y.astype(float), rtol=TOL, atol=TOL, equal_nan=True).all():
                    return f"column {c}: largest difference {np.nanmax(np.abs(x.astype(float) - y.astype(float))):.2e}"
            elif not all((pd.isna(u) and pd.isna(v)) or close(u, v) for u, v in zip(x, y)):
                return f"column {c} differs"
        return ""
    if new.suffix == ".json":
        return "" if close(json.loads(new.read_text()), json.loads(old.read_text())) else "values differ"
    if new.suffix == ".png":
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        a, b = np.asarray(Image.open(new)), np.asarray(Image.open(old))
        if a.shape != b.shape:
            return f"size {a.shape} against {b.shape}"
        n = int((a != b).any(axis=-1).sum())
        return f"{n} pixels differ" if n else ""
    return None


def outputs():
    bad = n = 0
    for o, r in PAIRS:
        for new in sorted((REPO / "output" / o).glob("*")):
            old = REPO / r / new.name
            if not new.is_file() or not old.is_file():
                continue
            why = same(new, old)
            if why is None:
                continue
            n, bad = n + 1, bad + bool(why)
            print(f"{'DIFFERS' if why else 'equal  '}  output/{o}/{new.name}" + (f"  ({why})" if why else ""))
    print(f"{n - bad} of {n} compared files equal the archived ones")
    return bad


if __name__ == "__main__":
    what = {"sums": sums, "outputs": outputs}.get(sys.argv[1] if len(sys.argv) == 2 else "")
    if what is None:
        print(__doc__)
        sys.exit(2)
    sys.exit(1 if what() else 0)
