"""Reading one archived JARVIS-DFT calculation: eigenvalues, occupations, channel gaps, settings.

The functions parse a vasprun.xml (directly from its JARVIS zip), count the occupied bands of
each spin channel at every k-point, form the net moment and the gap of each channel, and test
whether the stored database gap is reproduced. The helpers at the end download the archives and
cache the parsed records.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import pathlib
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

# rules of the channel test
OCC_TOL = 0.5
FRAC_LO, FRAC_HI = 1e-3, 1.0 - 1e-3
MOMENT_TOL = 0.01
SPLIT_THRESHOLD = 0.05
STORED_GAP_TOL = 0.02

PARSER_ID = "occupied-bands-1"   # parsed-result caches are tied to this


def _open_maybe_gz(path):
    if isinstance(path, tuple):                      # (zip path, member)
        return zipfile.ZipFile(path[0]).open(path[1])
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


# ----------------------------------------------------------------- vasprun.xml
def _extract_eigen(el):
    arr = el.find("array")
    if arr is None:
        return None
    top = arr.find("set")
    if top is None:
        return None
    spins = []
    for sset in top.findall("set"):
        kpts = []
        for kset in sset.findall("set"):
            rows = []
            for r in kset.findall("r"):
                if not r.text:
                    continue
                parts = r.text.split()
                if len(parts) >= 2:
                    rows.append((float(parts[0]), float(parts[1])))
            if rows:
                kpts.append(rows)
        if kpts:
            spins.append(kpts)
    return spins or None


def parse_vasprun(path):
    out = {"path": path, "ispin": None, "nupdown": None, "nelect": None,
           "weights": None, "elements": [], "eig": None, "error": None}
    in_kpoints, in_projected = False, False
    try:
        with _open_maybe_gz(path) as fh:
            for ev, el in ET.iterparse(fh, events=("start", "end")):
                if ev == "start":
                    if el.tag == "kpoints":
                        in_kpoints = True
                    elif el.tag == "projected":
                        in_projected = True
                    continue
                if el.tag == "i":
                    name, txt = el.get("name"), (el.text or "").strip()
                    if txt and name in ("ISPIN", "NUPDOWN", "NELECT"):
                        try:
                            if name == "ISPIN":
                                out["ispin"] = int(float(txt))
                            elif name == "NUPDOWN":
                                out["nupdown"] = float(txt)
                            else:
                                out["nelect"] = float(txt)
                        except ValueError:
                            pass
                elif el.tag == "varray" and el.get("name") == "weights" and in_kpoints:
                    try:
                        out["weights"] = [float(v.text.split()[0])
                                          for v in el.findall("v") if v.text]
                    except (ValueError, IndexError):
                        out["weights"] = None
                    el.clear()
                elif el.tag == "array" and el.get("name") == "atoms":
                    syms, s = [], el.find("set")
                    if s is not None:
                        for rc in s.findall("rc"):
                            cs = rc.findall("c")
                            if cs and cs[0].text:
                                syms.append(cs[0].text.strip())
                    if syms:
                        out["elements"] = syms
                    el.clear()
                elif el.tag == "eigenvalues":
                    # the decoy block inside <projected> must not be picked up
                    if not in_projected:
                        got = _extract_eigen(el)
                        if got is not None:
                            out["eig"] = got
                    el.clear()
                elif el.tag == "kpoints":
                    in_kpoints = False
                    el.clear()
                elif el.tag == "projected":
                    in_projected = False
                    el.clear()
                elif el.tag in ("dos", "structure", "calculation",
                                "incar", "parameters"):
                    el.clear()
    except Exception as exc:
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
    if out["eig"] is None and out["error"] is None:
        out["error"] = "no eigenvalues block found"
    return out


# -----------------------------------------------------------------------------
# 3. PHYSICS   (unchanged from the validated v1)
# -----------------------------------------------------------------------------

_D_F_BLOCK = set("""
Ti V Cr Mn Fe Co Ni Cu Zr Nb Mo Tc Ru Rh Pd Ag Hf Ta W Re Os Ir Pt Au
Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Th Pa U Np Pu Am Cm
""".split())


def analyse_archive(v):
    r = {"parse_error": v.get("error"), "ispin": v.get("ispin"),
         "nupdown": v.get("nupdown"), "nelect": v.get("nelect")}
    eig = v.get("eig")
    if eig is None:
        r["verdict"] = "unparsed"
        r["zero_moment"] = None
        r["gapped"] = None
        return r

    nspin, nk, nb = len(eig), len(eig[0]), len(eig[0][0])
    r["n_spin_channels"], r["n_kpoints"], r["n_bands"] = nspin, nk, nb

    w = v.get("weights")
    if w is None or len(w) != nk:
        w, r["weights_source"] = [1.0 / nk] * nk, "assumed uniform (NOT archive)"
    else:
        s = float(sum(w))
        w = [x / s for x in w] if s > 0 else [1.0 / nk] * nk
        r["weights_source"] = "archive"

    n_e, n_frac = [], 0
    for s in range(nspin):
        tot = 0.0
        for k in range(nk):
            for _, o in eig[s][k]:
                tot += w[k] * o
                if FRAC_LO < o < FRAC_HI:
                    n_frac += 1
        n_e.append(tot)
    r["n_elec_up"] = n_e[0]
    r["n_elec_dn"] = n_e[1] if nspin == 2 else float("nan")
    r["n_fractional_occ"] = n_frac
    r["moment_from_occ"] = (n_e[0] - n_e[1]) if nspin == 2 else 0.0

    nocc, kconst = [], []
    for s in range(nspin):
        counts = [sum(1 for _, o in eig[s][k] if o > OCC_TOL) for k in range(nk)]
        same = (len(set(counts)) == 1)
        kconst.append(same)
        nocc.append(counts[0] if same else None)
    r["N_up"] = nocc[0]
    r["N_dn"] = nocc[1] if nspin == 2 else nocc[0]
    r["N_k_consistent"] = bool(all(kconst))

    integer_occ = (n_frac == 0) and all(kconst)
    r["integer_occupations"] = integer_occ
    if nspin == 1:
        r["moment_integer"] = 0
    elif nocc[0] is not None and nocc[1] is not None:
        r["moment_integer"] = nocc[0] - nocc[1]
    else:
        r["moment_integer"] = None

    gaps, vbm_all, cbm_all, usable = [], -1e30, 1e30, True
    for s in range(nspin):
        N = nocc[s]
        if N is None or N < 1 or N >= nb:
            gaps.append(None)
            usable = False
            continue
        vbm = max(eig[s][k][N - 1][0] for k in range(nk))
        cbm = min(eig[s][k][N][0] for k in range(nk))
        gaps.append(cbm - vbm)
        vbm_all, cbm_all = max(vbm_all, vbm), min(cbm_all, cbm)
    r["E_spin1"] = gaps[0]
    r["E_spin2"] = gaps[1] if nspin == 2 else None
    r["E_pub_recomputed"] = (cbm_all - vbm_all) if usable else None
    if nspin == 2 and gaps[0] is not None and gaps[1] is not None:
        r["split"] = abs(gaps[0] - gaps[1])
        r["gap_lo"], r["gap_hi"] = min(gaps), max(gaps)
    else:
        r["split"] = 0.0 if nspin == 1 else None
        r["gap_lo"] = r["gap_hi"] = gaps[0] if gaps and gaps[0] is not None else None

    gapped = usable and all(g is not None and g > 0 for g in gaps)
    r["gapped"] = gapped
    r["state"] = "gapped" if gapped else "metallic_or_smeared"

    els = sorted(set(v.get("elements") or []))
    r["elements"] = " ".join(els)
    risky = sorted(set(els) & _D_F_BLOCK)
    r["open_shell_elements"] = " ".join(risky)
    r["open_shell_risk"] = bool(risky)

    if nspin == 1:
        r["zero_moment"] = True
        r["moment_evidence"] = "ISPIN=1, one channel, M = 0 by construction"
    elif integer_occ and r["moment_integer"] is not None:
        r["zero_moment"] = (r["moment_integer"] == 0)
        r["moment_evidence"] = (
            "EXACT: integer occupations, N_up = N_dn = %d at every k, M = 0 exactly"
            % nocc[0] if r["moment_integer"] == 0 else
            "EXACT: integer occupations, N_up - N_dn = %d, M = %d mu_B"
            % (r["moment_integer"], r["moment_integer"]))
    else:
        m = r["moment_from_occ"]
        r["zero_moment"] = bool(abs(m) <= MOMENT_TOL)
        r["moment_evidence"] = ("APPROXIMATE: %d fractional occupations, summed "
                                "moment %.4f mu_B vs tolerance %.3f"
                                % (n_frac, m, MOMENT_TOL))

    if not r["zero_moment"]:
        r["verdict"] = "magnetic: channel test does not apply"
    elif not gapped:
        r["verdict"] = "metallic or smeared: gap undefined"
    elif nspin == 1:
        r["verdict"] = "ISPIN=1: single channel, no split possible"
    elif r["split"] > SPLIT_THRESHOLD:
        r["verdict"] = "zero moment, CHANNELS DISAGREE (defective)"
    else:
        r["verdict"] = "zero moment, channels agree"
    return r



def reproduce_flag(e_recomputed, stored_gap, tol=STORED_GAP_TOL):
    """Does this archive reproduce its stored band gap?

    Returns (absolute difference, flag).

    An archive that parses but yields no gap, because a band crosses the Fermi
    level in at least one channel, returns (nan, False). Against a stored gap
    of zero or more that is a failure to reproduce, not an absence of evidence.
    """
    if e_recomputed is None:
        return float("nan"), False
    delta = abs(e_recomputed - stored_gap)
    return delta, bool(delta <= tol)



# ----------------------------------------------------------------- fetch and cache
KIND = "DFT-SCF"


def archive_url(raw_files, kind=KIND):
    """URL of one archive; the entries of raw_files are 'KIND,filename,url'."""
    if raw_files is None:
        return None
    for e in list(raw_files):
        p = str(e).split(",")
        if len(p) >= 3 and p[0] == kind:
            return p[2]
    return None


def vasprun_member(zpath):
    names = [n for n in zipfile.ZipFile(zpath).namelist() if n.split("/")[-1] == "vasprun.xml"]
    return sorted(names, key=len)[0] if names else None


def fetch_zip(jid, url, zip_dirs, tries=3, timeout=600, kind=KIND):
    """Return (path to the zip, how it was obtained). Looks in every directory of
    zip_dirs first; otherwise downloads to zip_dirs[0] through a .part file, so an
    interrupted download never leaves a truncated zip behind."""
    for d in zip_dirs:
        p = pathlib.Path(d) / f"{jid}.zip"
        if p.is_file():
            try:
                if vasprun_member(p):
                    return p, "cached zip"
            except zipfile.BadZipFile:
                pass
    if url is None:
        return None, f"no {kind} archive listed"
    import requests
    dest = pathlib.Path(zip_dirs[0]) / f"{jid}.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            zipfile.ZipFile(io.BytesIO(r.content))            # must be a valid zip
            part = dest.with_suffix(".zip.part")
            part.write_bytes(r.content)
            part.replace(dest)
            return dest, "downloaded"
        except Exception as e:                                  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(3 * (k + 1))
    return None, f"download failed ({last})"


def _member(z, name):
    hits = sorted((n for n in z.namelist() if n.split("/")[-1] == name), key=len)
    return z.read(hits[0]).decode(errors="replace") if hits else None


def run_meta(zpath):
    """Settings and structure of one archived run, read from its INCAR, KPOINTS and POSCAR:
    ENCUT, ISPIN, NBANDS, the k-mesh line, the cell lengths, volume, atom count and
    composition. Used to say whether two runs of one entry are comparable."""
    out = {}
    with zipfile.ZipFile(zpath) as z:
        inc = _member(z, "INCAR") or ""
        for line in inc.splitlines():
            if "=" in line:
                k, v = (t.strip() for t in line.split("=", 1))
                if k.upper() in ("ENCUT", "ISPIN", "NBANDS", "ICHARG", "LOPTICS", "ISMEAR", "SIGMA"):
                    out[k.upper()] = v.split()[0] if v else v
        kp = (_member(z, "KPOINTS") or "").splitlines()
        out["KPOINTS_mode"] = kp[2].strip() if len(kp) > 2 else None
        out["KPOINTS_mesh"] = kp[3].strip() if len(kp) > 3 and kp[2].strip()[:1].lower() in ("g", "m") else (
            f"{kp[1].strip()} explicit points" if len(kp) > 1 else None)
        pos = (_member(z, "POSCAR") or "").splitlines()
    try:
        scale = float(pos[1].split()[0])
        lat = np.array([[float(x) for x in pos[i].split()[:3]] for i in (2, 3, 4)]) * scale
        species = pos[5].split()
        counts = [int(x) for x in pos[6].split()]
        if len(species) != len(counts):
            raise ValueError(f"POSCAR species line {species} and counts line {counts} differ in length")
        lengths = sorted(float(np.linalg.norm(v)) for v in lat)
        comp = {}
        for s_, n_ in zip(species, counts):     # an element may appear more than once
            comp[s_] = comp.get(s_, 0) + n_
        out.update(a_sorted=lengths, volume=float(abs(np.linalg.det(lat))), natoms=int(sum(counts)),
                   composition=comp)
    except Exception as e:                                      # noqa: BLE001
        out["poscar_error"] = f"{type(e).__name__}: {e}"
    out["meta_version"] = META_VERSION
    return out


META_VERSION = 2   # version of the cached settings record


def meta_trusted(m):
    """Can a cached run_meta record be used as it is? Records of the current version always; an older one only
    when its composition sums to its number of atoms."""
    if not m:
        return False
    if m.get("meta_version", 1) >= META_VERSION:
        return True
    comp, nat = m.get("composition"), m.get("natoms")
    if comp is None or nat is None:
        return "poscar_error" in m or "a_sorted" not in m    # nothing composition-dependent was stored
    return sum(comp.values()) == nat


LADDER_N = 6   # conduction bands kept per channel in a ladder


def ladder(v, n_cb=LADDER_N):
    """Band-edge ladder of one parsed archive, per spin channel: the valence maximum and the
    minima over k of the lowest n_cb conduction bands, all relative to that channel's own
    valence maximum (absolute energies of separate runs need not share a reference). The
    occupied count is taken per k-point exactly as analyse_archive does (occupation > 0.5).
    Returns None for a channel where the count varies over k."""
    eig = v.get("eig")
    if not eig:
        return None
    out = []
    for s_ in eig:
        counts = {sum(1 for _, o in k if o > OCC_TOL) for k in s_}
        if len(counts) != 1:
            out.append(None)
            continue
        n = counts.pop()
        nb = len(s_[0])
        if n < 1 or n >= nb:
            out.append(None)
            continue
        vbm = max(k[n - 1][0] for k in s_)
        cb = [min(k[n + i][0] for k in s_) - vbm for i in range(min(n_cb, nb - n))]
        out.append({"nocc": n, "vbm_abs": vbm, "cb_rel": cb})
    return out


def compare_ladders(a, b, tol=0.10):
    """How two conduction ladders (each relative to its own VBM) relate.
    'same' when their lowest levels agree within tol. 'first has m extra state(s) below' when
    the second ladder's lowest level reappears, within tol, as level m+1 of the first and the
    first starts lower: the first is the second's spectrum with m additional states inserted
    beneath it. The reverse likewise. Otherwise 'differ'. Only the position of the other
    ladder's lowest level is matched, because the higher unoccupied bands of a run with few
    empty bands are poorly converged."""
    if not a or not b:
        return "no ladder"
    if abs(a[0] - b[0]) <= tol:
        return "same"
    for first, second, label in ((a, b, "first"), (b, a, "second")):
        if first[0] < second[0] - tol:
            for m in range(1, len(first)):
                if abs(first[m] - second[0]) <= tol:
                    return f"{label} has {m} extra state{'s' if m > 1 else ''} below"
    return "differ"


def meta_only(jid, url, zip_dirs, meta_dir, kind=KIND):
    """Settings and cell of one archived run (run_meta), without parsing its vasprun.xml.
    Kept in meta_dir/<jid>.json, so a rerun needs neither the zip nor a download."""
    pc = pathlib.Path(meta_dir) / f"{jid}.json"
    if pc.is_file():
        try:
            c = json.loads(pc.read_text())
            if c.get("url") == url and meta_trusted(c["meta"]):
                return c["meta"]
        except Exception:                                       # noqa: BLE001
            pass
    zpath, how = fetch_zip(jid, url, zip_dirs, kind=kind)
    if zpath is None:
        return {"status": how}
    m = run_meta(zpath)
    m["zip_sha256"] = hashlib.sha256(zpath.read_bytes()).hexdigest()
    try:
        pc.parent.mkdir(parents=True, exist_ok=True)
        pc.write_text(json.dumps({"jid": jid, "url": url, "meta": m}))
    except Exception:                                           # noqa: BLE001
        pass
    return m


def audit_one(jid, url, zip_dirs, parsed_dir, stored_gap, with_meta=False, kind=KIND, with_ladder=False):
    """Fetch, parse and analyse one archive; return one flat record.

    The parsed result is kept in parsed_dir/<jid>.json together with the SHA-256 of
    the zip it came from and the parser version. A rerun uses that record without
    downloading again."""
    rec = {"jid": jid, "url": url}
    pc = pathlib.Path(parsed_dir) / f"{jid}.json"
    if pc.is_file():
        try:
            c = json.loads(pc.read_text())
            if (c.get("physics") == PARSER_ID and c.get("url") == url
                    and (not with_meta or ("meta" in c["result"] and meta_trusted(c["result"]["meta"])))
                    and (not with_ladder or "ladder" in c["result"])):
                rec.update(archive_status="parsed record", zip_sha256=c["zip_sha256"])
                rec.update(c["result"])
                return _with_stored(rec, stored_gap)
        except Exception:                                       # noqa: BLE001
            pass
    zpath, how = fetch_zip(jid, url, zip_dirs, kind=kind)
    rec["archive_status"] = how
    if zpath is None:
        rec["verdict"] = "no archive"
        return rec
    member = vasprun_member(zpath)
    if member is None:
        rec["verdict"] = "no vasprun.xml in archive"
        return rec
    rec["zip_sha256"] = hashlib.sha256(zpath.read_bytes()).hexdigest()
    parsed = parse_vasprun((str(zpath), member))
    r = analyse_archive(parsed)
    r.pop("path", None)
    if with_ladder:
        r["ladder"] = ladder(parsed)
    if with_meta:
        r["meta"] = run_meta(zpath)
    try:
        pc.parent.mkdir(parents=True, exist_ok=True)
        pc.write_text(json.dumps({"jid": jid, "url": url, "zip_sha256": rec["zip_sha256"],
                                  "physics": PARSER_ID, "result": r}, default=float))
    except Exception:                                           # noqa: BLE001
        pass
    rec.update(r)
    return _with_stored(rec, stored_gap)


def _with_stored(rec, stored_gap):
    rec["stored_gap"] = stored_gap
    if stored_gap is not None and np.isfinite(stored_gap):
        rec["stored_gap_delta"], rec["reproduces_stored_gap"] = \
            reproduce_flag(rec.get("E_pub_recomputed"), stored_gap)
    return rec


def missing(v):
    """None, or a float NaN (what None becomes after a pandas round trip)."""
    return v is None or (isinstance(v, float) and v != v)


def gate(rec):
    """(passes, reason) for one archive record: parsed, zero net moment, a gap can be formed, and the
    stored gap is reproduced. Missing values count as missing whether they arrive as None or as NaN,
    and an archive with no stored gap to check fails."""
    if rec is None or missing(rec.get("verdict")) or rec.get("verdict") in (
            "no archive", "no vasprun.xml in archive", "unparsed"):
        return False, "no archive" if rec is None or missing(rec.get("verdict")) else str(rec.get("verdict"))
    zm = rec.get("zero_moment")
    if missing(zm):
        return False, "moment not determined"
    if not bool(zm):
        return False, "non-zero moment"
    rep = rec.get("reproduces_stored_gap")
    if missing(rep):
        return False, "no stored gap to check"
    if not bool(rep):
        if missing(rec.get("E_pub_recomputed")):
            return False, "no gap can be formed from the archive"
        return False, "does not reproduce stored gap"
    return True, "ok"
