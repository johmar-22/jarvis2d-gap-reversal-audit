"""Step 05  Recalculation with a second code: Quantum ESPRESSO, the same functional (optB88-vdW).

Selection rules
  tier A  entries that the archive and the published values leave open
  tier B  entries already removed by the channel correction or by an independent gap
  tier C  entries the archive could not audit for want of an archive, if not magnetic
  tier D  negative controls: the three smallest pairs where every JARVIS run agrees, with a residual
          above +tau and both gaps >= 0.5 eV, one per formula
  reference  the MgCl2 monolayer of data/qe/functionals_60ry.csv; if it is not reproduced within REF_TOL
          the run stops

Every pair: single-point optB88-vdW (input_dft = 'vdw-df-obk8') on the JARVIS structure, monolayer and
parent, scf then nscf with empty bands, uniform Gamma-centred mesh, nspin = 1. The residual is
gap(2D) - gap(3D) in one code, so a constant offset between codes cancels.

Convergence
  * A pair that is anomalous at 60 Ry, or within CUT_MARGIN of -tau, gets a cutoff ladder (ECUT_LADDER) on
    both members. The hydroxide monolayer ladders are not monotonic, so a monolayer ladder is converged
    only when three successive cutoffs agree within SHIFT_TOL; a parent ladder when two do.
  * Every ladder carries an uncertainty u, the range of the settings it must agree over. The side of -tau
    is decided only when |residual + tau| > max(U, SHIFT_TOL), with U the sum of the u.
  * Pairs below -tau are repeated with a larger vacuum at the highest cutoff.

Further tests
  * Character of the band edges of the monolayers (pp.x): the share of |psi|^2 beyond the outermost nuclei,
    and the electron affinity from the planar-averaged electrostatic potential.
  * Spin tests with PBE at fixed total moment (M = 0 from a symmetry-broken start, M = 2).
  * PbI2 and CdI2 monolayers with PBE with and without spin-orbit coupling.
  * Four functionals (PBE, optB88-vdW, vdW-DF, vdW-DF2) for MgCl2, CdI2, AlClO and MgH2O2, as cutoff
    ladders with a common top cutoff.

Numerical safeguards
  * A pw.x abort in a symmetry routine (cells hexagonal only to about 1e-6) is rerun with nosym = .true.
  * nscf diagonalisers are tried in the order Davidson, conjugate gradient, ParO.
  * Every nscf that leaves unconverged eigenvalues is repeated with more bands.

The run is resumable: a finished job is kept in qe_recalculations/jobs/ with the hash of its input, and a
rerun reads it instead of computing it again.

Inputs
  results/03_channel_audit/pairs.csv, results/04_cross_run/pairs_crossrun.csv,
  data/candidates/candidates_stage1.csv, data/processed/noise_floor.json, data/c2db/c2db_match_353.csv,
  data/qe/functionals_60ry.csv, dft_2d and dft_3d (figshare), data/raw/dft_3d_subset.parquet,
  qe_recalculations/pseudopotentials/SHA256.json
Outputs: output/05_qe_recalculation/
  qe_jobs.csv, qe_pairs.csv, qe_monolayer_edges.csv, qe_vacuum_test.csv, qe_vacuum_test_top_cutoff.csv,
  qe_cutoff_test.csv, qe_spin.csv, qe_functionals_ladder.csv, qe_soc.csv, pseudopotentials.csv, summary.json
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import time

import numpy as np
import pandas as pd

from . import archive as AR
from . import pairing as R
from . import qe as Q
from .env import Run, cache_dir, project_root
from .step01_screening_criterion import read_2d
from .step02_structure_match import load_dft3d
from .step04_cross_run import side_of, vc

# ------------------------------------------------------------------ named rules (no physical data)
XC_OPT = "vdw-df-obk8"         # optB88-vdW, the functional of every JARVIS value compared here
XC_PBE = "pbe"
ECUT = 60.0                    # Ry, production cutoff (60 vs 80 Ry within 0.02 eV for MgCl2)
DUAL = 8                       # ecutrho = DUAL * ecutwfc
KLEN = 30.0                    # A, k-mesh rule (qe.kmesh); gives 12x12x1 for MgCl2 and MgH2O2
VAC_MIN = 8.0                  # A, an empty slab at least this wide is a vacuum direction
NBND_MIN_EXTRA, NBND_FRAC = 8, 0.3   # empty bands in nscf: max(8, 30% of occupied)
REF_TOL = 0.02                 # eV, reproduction of the reference MgCl2 monolayer value (gate)
VAC_EXTRA = 10.0               # A of vacuum added in the vacuum test at the production cutoff
ECUT_CHECK = 80.0              # Ry, first step of the cutoff ladder
SHIFT_TOL = 0.05               # eV, a gap that moves more than this in a test is not converged in it
# Cutoff and vacuum ladders: the hydroxide monolayer gaps move by up to +0.65 eV from 60 to 80 Ry while their parents
# move by <= 0.002 eV.
ECUT_LADDER = (80.0, 100.0, 120.0, 150.0, 180.0)   # Ry; when a ladder stops: see CONV_POINTS
# The ladders of the Mg hydroxide monolayers are not monotonic (60 low, 80 high, 100 low by 0.25 to 0.45 eV, 120 high), so
# two successive cutoffs can agree by coincidence. A monolayer ladder is therefore converged when CONV_POINTS_2D
# successive cutoffs agree within SHIFT_TOL; a parent (no vacuum, no density tail) when CONV_POINTS_3D do. This rule
# replaced a two-cutoff rule after the first ladders had been computed (Section 2.4 of the article).
CONV_POINTS_2D = 3
CONV_POINTS_3D = 2
PP_FROM = 100.0                # Ry; monolayer ladder steps from this cutoff on also get the band-edge analysis
VAC_LADDER = (10.0, 20.0)      # A added, at the highest cutoff reached; stops at the first step within SHIFT_TOL
CUT_MARGIN = 1.0               # eV; a pair with |Delta_QE(60 Ry) + tau| below this gets the cutoff ladder on both sides
#                                (the largest monolayer shift seen from 60 to 80 Ry was 0.65 eV)
DIAG_DUAL = 16                 # diagnostic: ecutwfc 60 Ry with ecutrho 960 Ry (the density grid of 120 Ry, dual 8) ...
DIAG_LOW_DUAL = 4              # ... and ecutwfc DIAG_ECUT with ecutrho 480 Ry (the density grid of 60 Ry, dual 8):
DIAG_ECUT = 120.0
#                                separates the plane-wave basis from the density/FFT grid as the cause of the shift
ENGINE = "e08"                 # stored with every record; a cached FAILURE is reused only if written by this engine
#                                (or if it is an SCF that genuinely did not converge, see _genuine_scf_failure)
# nscf diagonalisers in order (QE 7.6 no longer supports 'ppcg'). ParO solves the GaHO2 nscf where Davidson and conjugate
# gradient fail.
NSCF_DIAGS = ("david", "cg", "paro")
# pw.x routines whose abort means a symmetry operation of the JARVIS cell (hexagonal only to ~1e-6) is not exact;
# the job is then run again with nosym = .true. (angle_rot: CdI2 with SOC; sym_rho_init_shell 'lone vector':
# MgH2O2 120 Ry and Mg5H2O6 150 Ry monolayers; checkallsym: the general consistency check of the
# symmetry operations against the atomic positions)
SYM_ABORT_ROUTINES = ("angle_rot", "sym_rho_init_shell", "checkallsym")
NFE_MARGIN = 2.0               # A beyond the outermost nuclei
NFE_FRAC = 0.5                 # a band edge with more than half its density beyond NFE_MARGIN is vacuum-localised
MARGINS = (1.0, 2.0, 3.0)
SIDE_TOL = 0.15                # eV, channel identification after the parent calibration (see G03)
MAG_TOL = 0.05                 # mu_B per cell, absolute magnetisation that counts as non-magnetic
START_MAG = 0.4                # spin test: |starting_magnetization|, sign alternating by species
# Spin test with fixed occupations (no smearing: for an insulator a smeared Fermi level is undetermined in the gap
# and can drift to the conduction edge, which in a slab with a vacuum-state CBM makes the scf oscillate):
#   M = 0 with symmetry-broken start -> absolute magnetisation must stay ~0 (no local or antiferromagnetic moments)
#   M = 2 -> must lie higher in energy than M = 0 (no ferromagnetic ground state)
# The spin test uses PBE on the same structure and pseudopotentials: spin-polarised vdW-DF (svdW-DF) scf runs of
# slabs oscillate in this QE build while PBE converges smoothly from the same start. Whether a magnetic state competes in these closed-shell
# compounds does not hinge on the nonlocal correlation term; the optB88-vdW gaps are all nspin = 1.
JOB_TIMEOUT = 5 * 3600         # s per pw.x call (a call that times out is retried in the next run)
BUDGET_H = float(os.environ.get("QE_MAX_HOURS", "22"))
Q60_CSV = "data/qe/functionals_60ry.csv"
JOBROOT = "qe_recalculations"
PSEUDO_MANIFEST = "qe_recalculations/pseudopotentials/SHA256.json"
TIER_A = ("anomalous on either channel", "anomalous after arbitration", "undetermined",
          "undetermined (inside the functional offset)")
TIER_B = ("not anomalous once corrected", "refuted by an independent gap")
N_NEG = 3
SOC_FORMULAS = ("PbI2", "CdI2")

# pslibrary 1.0.0 PAW, scalar-relativistic PBE; the first file of each list that exists is used.
PSEUDO = {
    "H": ["H.pbe-kjpaw_psl.1.0.0.UPF"], "B": ["B.pbe-n-kjpaw_psl.1.0.0.UPF"],
    "N": ["N.pbe-n-kjpaw_psl.1.0.0.UPF"], "O": ["O.pbe-n-kjpaw_psl.1.0.0.UPF"],
    "Mg": ["Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF"], "Al": ["Al.pbe-n-kjpaw_psl.1.0.0.UPF"],
    "P": ["P.pbe-n-kjpaw_psl.1.0.0.UPF"], "S": ["S.pbe-n-kjpaw_psl.1.0.0.UPF"],
    "Cl": ["Cl.pbe-n-kjpaw_psl.1.0.0.UPF"], "Zn": ["Zn.pbe-dnl-kjpaw_psl.1.0.0.UPF"],
    "Ga": ["Ga.pbe-dn-kjpaw_psl.1.0.0.UPF"],
    "As": ["As.pbe-n-kjpaw_psl.1.0.0.UPF"], "Se": ["Se.pbe-n-kjpaw_psl.1.0.0.UPF"],
    "Br": ["Br.pbe-n-kjpaw_psl.1.0.0.UPF"], "Y": ["Y.pbe-spn-kjpaw_psl.1.0.0.UPF"],
    "Zr": ["Zr.pbe-spn-kjpaw_psl.1.0.0.UPF"], "Ag": ["Ag.pbe-n-kjpaw_psl.1.0.0.UPF"],
    "Cd": ["Cd.pbe-n-kjpaw_psl.1.0.0.UPF"], "Sn": ["Sn.pbe-dn-kjpaw_psl.1.0.0.UPF"],
    "I": ["I.pbe-n-kjpaw_psl.1.0.0.UPF"], "Hf": ["Hf.pbe-spn-kjpaw_psl.1.0.0.UPF"],
    "Re": ["Re.pbe-spn-kjpaw_psl.1.0.0.UPF"], "Pb": ["Pb.pbe-dn-kjpaw_psl.1.0.0.UPF"],
    "Bi": ["Bi.pbe-dn-kjpaw_psl.1.0.0.UPF"],
}
PSEUDO_REL = {"Pb": ["Pb.rel-pbe-dn-kjpaw_psl.1.0.0.UPF"], "I": ["I.rel-pbe-n-kjpaw_psl.1.0.0.UPF"],
              "Cd": ["Cd.rel-pbe-n-kjpaw_psl.1.0.0.UPF"]}


def atomic_mass(el):
    from jarvis.core.specie import Specie
    return float(Specie(el).atomic_mass)


class Ctx:
    """Everything a job needs: paths, launcher, pseudopotentials, structures."""

    def __init__(self, run, proj, bindir, launcher, pseudo_dir, structs):
        self.run, self.proj, self.bindir, self.launcher = run, proj, bindir, launcher
        self.pseudo_dir, self.structs = pathlib.Path(pseudo_dir), structs
        self.jobdir = proj / JOBROOT / "jobs"
        self.scratch = pathlib.Path(os.environ.get("QE_SCRATCH", cache_dir(proj) / "qe_scratch"))
        self.upf, self.upf_rel, self.sha = {}, {}, {}
        self.t0 = time.time()


# ------------------------------------------------------------------ one job
def build_structure(ctx, jid, side, vac_extra=0.0):
    lat, frac, els = Q.cell_from_jarvis(ctx.structs[jid])
    widths, flags = Q.vacuum_axes(lat, frac, VAC_MIN)
    if side == "2d":
        if sum(flags) != 1:
            return None, f"monolayer needs exactly one vacuum direction; widest empty slabs {np.round(widths, 2).tolist()} A"
        lat, frac = Q.put_vacuum_last(lat, frac, flags.index(True))
        frac = Q.centre_slab(frac)
        if vac_extra:
            lat, frac = Q.add_vacuum(lat, frac, vac_extra)
        vac = [False, False, True]
    else:
        if any(flags):
            return None, f"parent shows a vacuum direction; widest empty slabs {np.round(widths, 2).tolist()} A"
        vac = [False, False, False]
    return dict(lat=lat, frac=frac, els=els, vac=vac, k=Q.kmesh(lat, vac, KLEN),
                widths=[round(w, 3) for w in widths]), None


def job_hash(texts):
    """Hash of the inputs with the machine-specific paths removed, plus the QE version."""
    clean = [re.sub(r"(outdir|pseudo_dir)\s*=\s*'[^']*'", r"\1=''", t) for t in texts]
    return hashlib.sha256(("\n".join(clean) + Q.QE_VERSION).encode()).hexdigest()[:16]


def _utc():
    return time.strftime("%H:%M:%S UTC", time.gmtime())


def _start(ctx, job, step):
    """One log line when each pw.x / pp.x call starts, so a long step is visible as running."""
    ctx.run.say(f"    > {job['id']}: {step} started {_utc()}")


def _attempt_outcome(rc, o):
    """What one pw.x call did: 'converged', 'scf not converged', 'timeout', or 'stopped: <routine (error n): msg>'."""
    if rc == -9:
        return "timeout"
    why = Q.crash_reason(o)
    if why:
        return f"stopped: {why}"
    if "convergence NOT achieved" in o:
        return "scf not converged"
    if "convergence has been achieved" in o and "JOB DONE" in o:
        return "converged"
    return f"ended without convergence (rc {rc})"


def _sym_abort(o):
    """The symmetry routine in which pw.x stopped, or None."""
    why = Q.crash_reason(o) or ""
    for r in SYM_ABORT_ROUTINES:
        if why.startswith(r) or f"from {r}" in o or f"routine {r}" in o:
            return r
    return None


def _genuine_scf_failure(ctx, old):
    """A recorded failure is still valid if it was an SCF that did not converge in
    every mixing setting (pw.x printed 'convergence NOT achieved' each time and stopped in no routine), and is not
    run again. Read from the stored outputs of the job; if they are missing or show anything else, the job is run again."""
    d = ctx.jobdir / old["id"]
    outs = sorted(d.glob("scf*.out.gz")) if d.is_dir() else []
    if not outs or not str(old.get("reason", "")).startswith("scf did not converge"):
        return False
    import gzip
    for f in outs:
        try:
            o = gzip.open(f, "rt", errors="ignore").read()
        except Exception:                                           # noqa: BLE001
            return False
        if _attempt_outcome(0, o) != "scf not converged":
            return False
    return len(outs) >= 3


def run_job(ctx, job):
    """job: dict(id, jid, side, xc, ecut, vac_extra, kind in {'gap', 'spin', 'soc'}, pp(bool)).
    Returns the result dict (also stored in qe_recalculations/jobs/)."""
    run = ctx.run
    st, why = build_structure(ctx, job["jid"], job["side"], job.get("vac_extra", 0.0))
    res = dict(job, status="failed", reason=why)
    if st is None:
        return res
    soc = job["kind"] == "soc"
    table = ctx.upf_rel if soc else ctx.upf
    miss = sorted(set(st["els"]) - set(table))
    if miss:
        res["reason"] = f"no pseudopotential for {miss}"
        return res
    species = {e: (atomic_mass(e), table[e].name) for e in dict.fromkeys(st["els"])}
    wd = ctx.scratch / job["id"]
    out = wd / "tmp"
    common = dict(lat=st["lat"], frac=st["frac"], elements=st["els"], species=species, pseudo_dir=str(ctx.pseudo_dir),
                  outdir=str(out), ecut=job["ecut"], dual=job.get("dual", DUAL), kpts=st["k"], input_dft=job["xc"])
    if job["kind"] == "spin":
        common.update(nspin=2, tot_mag=job["tot_mag"], start_mag=START_MAG)
    if soc:
        common.update(soc=True)
    if job.get("nosym"):
        common.update(nosym=True)
    scf_txt = Q.pw_input(calc="scf", **common)
    shas = {e: ctx.sha.setdefault(str(table[e]), Q.sha256(table[e])) for e in species}
    h = job_hash([scf_txt, json.dumps({k: job[k] for k in sorted(job) if k != "id"}, default=str),
                  json.dumps(shas, sort_keys=True)])
    store = ctx.jobdir / f"{job['id']}.json"
    if store.is_file():
        try:
            old = json.loads(store.read_text())
            # a finished job is reused if its input is unchanged; a failure if this engine recorded it, or if it is an
            # SCF that genuinely did not converge
            if old.get("hash") == h and (old.get("status") == "ok" or (
                    old.get("deterministic_failure") and (old.get("engine") == ENGINE or _genuine_scf_failure(ctx, old)))):
                old["cached"] = True
                return old
        except Exception:                                           # noqa: BLE001
            pass
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    res.update(hash=h, kmesh="x".join(map(str, st["k"])), natoms=len(st["els"]), vacuum_widths=st["widths"],
               cell=st["lat"].round(6).tolist(), upf={e: table[e].name for e in species}, reason=None, cached=False,
               engine=ENGINE)
    t0 = time.time()
    # scf, with a ladder of mixing settings if it does not converge (results do not depend on them)
    ladder = [dict(mixing_beta=0.3, mixing_mode="plain", diago="david"),
              dict(mixing_beta=0.2, mixing_mode="local-TF", diago="david"),
              dict(mixing_beta=0.1, mixing_mode="local-TF", diago="cg")]
    ok = False
    timeouts = 0
    outcomes = []
    i = 0
    while i < len(ladder):
        mx = ladder[i]
        txt = Q.pw_input(calc="scf", **common, **mx)
        tagi = f"scf{i}" + ("_nosym" if common.get("nosym") and not job.get("nosym") else "")
        fin = wd / f"{tagi}.in"
        fin.write_text(txt)
        _start(ctx, job, f"{tagi} (beta {mx['mixing_beta']} {mx['mixing_mode']} {mx['diago']})")
        rc, o, dt = Q.run_pw(ctx.bindir, ctx.launcher, fin, wd / f"{tagi}.out", JOB_TIMEOUT)
        timeouts += rc == -9
        oc = _attempt_outcome(rc, o)
        outcomes.append(f"{tagi}: {oc} ({dt / 60:.0f} min)")
        ok = oc == "converged"
        Q.gz_copy(wd / f"{tagi}.out", ctx.jobdir / job["id"] / f"{tagi}.out.gz")
        if ok:
            res["scf_attempt"] = f"{i + 1}: beta {mx['mixing_beta']} {mx['mixing_mode']} {mx['diago']}"
            break
        sym = _sym_abort(o)
        if sym and not common.get("nosym"):
            # pw.x stops in a symmetry routine (angle_rot; sym_rho_init_shell 'lone vector') when the JARVIS
            # cell is hexagonal only to ~1e-6: a symmetry operation is then not exact on the FFT grid or in Cartesian
            # coordinates. Symmetry is a computational saving only: run again without it, from the first setting.
            run.say(f"    {job['id']}: pw.x stopped in {sym} ({Q.crash_reason(o)}); running again with nosym = .true.")
            res["nosym_retry"] = sym
            common.update(nosym=True)
            i = 0
            continue
        run.say(f"    {job['id']}: scf attempt {i + 1}: {oc} (rc {rc}); last lines:")
        run.say("\n".join("      " + l for l in Q.tail(o, 15).splitlines()))
        i += 1
    res["scf_outcomes"] = outcomes
    if not ok:
        kinds = {x.split(": ", 1)[1].rsplit(" (", 1)[0] for x in outcomes}
        if kinds == {"scf not converged"}:
            res["reason"] = "scf did not converge in any of 3 attempts"
        else:
            res["reason"] = "scf failed: " + "; ".join(outcomes)
        res["deterministic_failure"] = timeouts == 0      # not retried in later sessions unless the input changes
        return _store(ctx, res, wd)
    x = Q.read_xml(out)
    res.update(nelec=x["nelec"], etot_ry=x["etot_ry"])
    if job["kind"] == "spin":
        res.update(status="ok", mag_total=x.get("mag_total"), mag_absolute=x.get("mag_absolute"), seconds=time.time() - t0)
        return _store(ctx, res, wd)
    per = 1 if soc else 2
    if abs(x["nelec"] / per - round(x["nelec"] / per)) > 1e-6:
        res["reason"] = f"{x['nelec']} electrons: open shell, cannot be run with fixed occupations"
        res["deterministic_failure"] = True
        return _store(ctx, res, wd)
    nocc = int(round(x["nelec"] / per))
    nbnd = nocc + max(NBND_MIN_EXTRA * (2 if soc else 1), int(math.ceil(NBND_FRAC * nocc)))
    ok = False
    timeouts = 0
    nouts = []
    for i, dg in enumerate(NSCF_DIAGS):
        txt = Q.pw_input(calc="nscf", nbnd=nbnd, diago=dg, **common)
        fin = wd / f"nscf{i}.in"
        fin.write_text(txt)
        _start(ctx, job, f"nscf{i} ({dg}, {nbnd} bands)")
        rc, o, dt = Q.run_pw(ctx.bindir, ctx.launcher, fin, wd / f"nscf{i}.out", JOB_TIMEOUT)
        timeouts += rc == -9
        Q.gz_copy(wd / f"nscf{i}.out", ctx.jobdir / job["id"] / f"nscf{i}.out.gz")
        ok = "JOB DONE" in o and "Error" not in o and Q.CRASH_MARK not in o and rc != -9
        nouts.append(f"{dg}: " + ("ok" if ok else "timeout" if rc == -9 else (Q.crash_reason(o) or f"rc {rc}")))
        if ok:
            res["nscf_diagonaliser"] = dg
            res["nscf_unconverged_warnings"] = len(re.findall(r"eigenvalues not converged", o))
            fin_ok = fin
            break
        run.say(f"    {job['id']}: nscf with {dg} failed (rc {rc}); last lines:")
        run.say("\n".join("      " + l for l in Q.tail(o, 15).splitlines()))
    res["nscf_outcomes"] = nouts
    if not ok:
        res["reason"] = "nscf failed: " + "; ".join(nouts)
        res["deterministic_failure"] = timeouts == 0
        return _store(ctx, res, wd)
    x = Q.read_xml(out)
    e = Q.edges(x)
    if "error" in e:
        res["reason"] = e["error"]
        return _store(ctx, res, wd)
    if res.get("nscf_unconverged_warnings"):
        # Some eigenvalues were left unconverged; these are the topmost (buffer) bands. Redo the nscf with more buffer
        # bands and check that the band edges and the conduction ladder used here do not move. The recheck uses
        # Davidson (then ParO if Davidson fails) when the first nscf was Davidson, and ParO otherwise.
        nb2 = nbnd + max(8, int(math.ceil(0.25 * nbnd)))
        first = res["nscf_diagonaliser"]
        rdiags = ("david", "paro") if first == "david" else ("paro",)
        for dg in rdiags:
            txt = Q.pw_input(calc="nscf", nbnd=nb2, diago=dg, **common)
            fin = wd / "nscf_more_bands.in"
            fin.write_text(txt)
            _start(ctx, job, f"nscf recheck ({dg}, {nb2} bands)")
            rc, o, dt = Q.run_pw(ctx.bindir, ctx.launcher, fin, wd / "nscf_more_bands.out", JOB_TIMEOUT)
            Q.gz_copy(wd / "nscf_more_bands.out", ctx.jobdir / job["id"] / f"nscf_more_bands_{dg}.out.gz")
            if "JOB DONE" in o and "Error" not in o and Q.CRASH_MARK not in o and rc != -9:
                x2 = Q.read_xml(out)
                e2 = Q.edges(x2)
                if "error" not in e2:
                    d = max(abs(e2["vbm"] - e["vbm"]), abs(e2["cbm"] - e["cbm"]))
                    lad = max((abs(a - b) for a, b in zip(e2["ladder"], e["ladder"])), default=0.0)
                    res["nscf_recheck"] = dict(nbnd=nb2, diagonaliser=dg,
                                               warnings=len(re.findall(r"eigenvalues not converged", o)),
                                               edge_shift=d, ladder_shift=lad, gap_first=e["gap"], gap_more_bands=e2["gap"])
                    x, e, nbnd = x2, e2, nb2
                    break
            run.say(f"    {job['id']}: nscf recheck with {dg} did not complete (rc {rc}); last lines:")
            run.say("\n".join("      " + l for l in Q.tail(o, 10).splitlines()))
        if "nscf_recheck" not in res:
            run.say(f"    {job['id']}: nscf with more bands did not complete; first result kept")
            if job.get("pp") and job["side"] == "2d":   # restore the wavefunctions of the nscf that succeeded
                _start(ctx, job, "nscf restore")
                Q.run_pw(ctx.bindir, ctx.launcher, fin_ok, wd / "nscf_restore.out", JOB_TIMEOUT)
    res.update(status="ok", nbnd=nbnd, gap=e["gap"], vbm=e["vbm"], cbm=e["cbm"], direct=e["direct"],
               k_vbm=e["k_vbm_frac"], k_cbm=e["k_cbm_frac"], ladder=e["ladder"], nk_irr=len(x["eig"]),
               homo_xml=x["homo_xml"], lumo_xml=x["lumo_xml"])
    if job.get("pp") and job["side"] == "2d":
        _start(ctx, job, "pp.x band-edge analysis")
        res.update(edge_character(ctx, job, st, out, wd, e))
    res["seconds"] = time.time() - t0
    return _store(ctx, res, wd)


def edge_character(ctx, job, st, out, wd, e):
    """|psi|^2 of the CBM and VBM states and the electrostatic potential, planar-averaged."""
    r = {}
    cube = {}
    for tag, pn, k, b in (("cbm", 7, e["k_cbm"], e["band_cbm"]), ("vbm", 7, e["k_vbm"], e["band_vbm"]),
                          ("pot", 11, None, None)):
        data, txt = Q.pp_cube(ctx.bindir, ctx.launcher, out, wd / "pp", tag, pn, k, b, timeout=JOB_TIMEOUT)
        if data is None:
            r["pp_error"] = f"pp.x {tag}: " + Q.tail(txt, 6).replace("\n", " | ")
            return r
        cube[tag] = data
    zat = st["frac"][:, 2] * Q.perp_spacing(st["lat"], 2)
    zmin, zmax = float(zat.min()), float(zat.max())
    prof = {}
    for tag in ("cbm", "vbm", "pot"):
        z, p, d = Q.planar_profile(cube[tag], 2)
        prof[tag] = p
    pot_ev = prof["pot"] * Q.RY
    evac, flat = Q.vacuum_level(z, pot_ev, d, zmin, zmax)
    fc = Q.outside_fraction(z, prof["cbm"], d, zmin, zmax, MARGINS)
    fv = Q.outside_fraction(z, prof["vbm"], d, zmin, zmax, MARGINS)
    # the two vacuum sides must give the same level (no net dipole)
    side_a = pot_ev[(z > zmax + 3.0) & (z < zmax + 4.0)]
    side_b = pot_ev[(z < zmin - 3.0) & (z > zmin - 4.0)]
    asym = float(abs(side_a.mean() - side_b.mean())) if len(side_a) and len(side_b) else float("nan")
    pdir = ctx.proj / JOBROOT / "profiles"
    pdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(z_A=z, cbm_density=prof["cbm"], vbm_density=prof["vbm"], potential_eV=pot_ev)).to_csv(
        pdir / f"{job['id']}.csv", index=False)
    r.update(slab_zmin=zmin, slab_zmax=zmax, slab_thickness=zmax - zmin, cell_perp=d, vacuum_width=d - (zmax - zmin),
             evac=evac, evac_flatness=flat, vacuum_asymmetry=asym, electron_affinity=evac - e["cbm"],
             ionisation_potential=evac - e["vbm"],
             **{f"cbm_outside_{m:g}A": fc[m] for m in MARGINS}, **{f"vbm_outside_{m:g}A": fv[m] for m in MARGINS})
    return r


def _store(ctx, res, wd):
    ctx.jobdir.mkdir(parents=True, exist_ok=True)
    (ctx.jobdir / f"{res['id']}.json").write_text(Q.jdump(res))
    shutil.rmtree(wd, ignore_errors=True)
    return res


# ------------------------------------------------------------------ main
def main(override_root: str | None = None, read_2d_fn=read_2d, load_dft3d_fn=load_dft3d, qe_prefix=None,
         budget_hours=None, only=None):
    proj = project_root(override_root)
    budget = (budget_hours if budget_hours is not None else BUDGET_H) * 3600
    with Run(proj, "05_qe_recalculation", "step 05") as run:

        run.stage("1. inputs")
        P3 = pd.read_csv(run.read(proj / "results/03_channel_audit/pairs.csv", "I01"))
        P4 = pd.read_csv(run.read(proj / "results/04_cross_run/pairs_crossrun.csv", "I02"))
        s1 = pd.read_csv(run.read(proj / "data/candidates/candidates_stage1.csv", "I03"))
        tau = float(json.loads(run.read(proj / "data/processed/noise_floor.json", "I04").read_text())
                    ["independent_setting_groups"]["p95"])
        run.value("tau (eV)", tau, "data/processed/noise_floor.json independent_setting_groups.p95")
        c2 = pd.read_csv(run.read(proj / "data/c2db/c2db_match_353.csv", "I05"))
        q60 = pd.read_csv(run.read(proj / Q60_CSV, "I06"))
        d3s = R.coerce_3d(pd.read_parquet(run.read(proj / "data/raw/dft_3d_subset.parquet", "I07")))
        d2 = read_2d_fn(proj)
        run.info("I08", "dft_2d table (figshare 38521268) read through jarvis-tools", observed=f"{len(d2)} rows")
        full3, _ = load_dft3d_fn(proj, run)
        stored = {**dict(zip(d3s["jid"], d3s["optb88vdw_bandgap"])), **dict(zip(d2["jid"], R.to_num(d2["optb88vdw_bandgap"])))}

        run.stage("2. which pairs, by named rule")
        S = s1.merge(P3, on=["jid_2d", "jid_3d"], how="left", suffixes=("", "_r3"))
        sel = []
        for r in S.itertuples():
            v = r.verdict_v4
            if v in TIER_A:
                sel.append((r.formula_2d, r.jid_2d, r.jid_3d, "A", v))
            elif v in TIER_B:
                sel.append((r.formula_2d, r.jid_2d, r.jid_3d, "B", v))
            elif v == "not audited":
                reasons = {str(S.loc[r.Index, "2d_reason"]), str(S.loc[r.Index, "3d_reason"])}
                if "non-zero moment" in reasons:
                    run.info("T01", f"{r.formula_2d} ({r.jid_2d}) not audited and magnetic: outside a closed-shell check")
                else:
                    sel.append((r.formula_2d, r.jid_2d, r.jid_3d, "C", v))
        a3 = {j: a for j, a in zip(full3["jid"], full3["atoms"])}
        a2 = {j: a for j, a in zip(d2["jid"], d2["atoms"])}
        # tier D, negative controls (rule in the docstring)
        cand = P4[P4["usable"] & ~P4["defect_2d"].astype(bool) & ~P4["defect_3d"].astype(bool) & (P4["delta_gap"] > tau)
                  & ((P4["2d_lo"] - P4["2d_stored"]).abs() <= 0.02) & ((P4["3d_lo"] - P4["3d_stored"]).abs() <= 0.02)
                  & (P4["2d_stored"] >= 0.5) & (P4["3d_stored"] >= 0.5)].copy()
        cand = cand[cand["jid_2d"].isin(a2) & cand["jid_3d"].isin(a3)]
        cand["els2"] = cand["jid_2d"].map(lambda j: frozenset(a2[j]["elements"]))
        cand["els3"] = cand["jid_3d"].map(lambda j: frozenset(a3[j]["elements"]))
        cand = cand[(cand["els2"] == cand["els3"]) & cand["els2"].map(lambda s: s <= set(PSEUDO))]
        cand["n"] = cand["jid_2d"].map(lambda j: len(a2[j]["elements"])) + cand["jid_3d"].map(lambda j: len(a3[j]["elements"]))
        cand = cand.sort_values(["n", "jid_2d"]).drop_duplicates("formula").head(N_NEG)
        for r in cand.itertuples():
            sel.append((r.formula, r.jid_2d, r.jid_3d, "D", "negative control"))
        SEL = pd.DataFrame(sel, columns=["formula", "jid_2d", "jid_3d", "tier", "verdict_v4"]).drop_duplicates(["jid_2d", "jid_3d"])
        for t in "ABCD":
            s = SEL[SEL.tier == t]
            run.info("T02", f"tier {t}: {len(s)} pairs", observed=", ".join(f"{a} ({b})" for a, b in zip(s.formula, s.jid_2d)))
        if only:
            SEL = SEL[SEL["formula"].isin(only) | SEL["jid_2d"].isin(only)]
            run.warn("T04", "run restricted to a subset (test mode)", observed=", ".join(SEL.formula))
        ref_row = q60[(q60["label"] == "MgCl2") & (q60["system"] == "2D") & (q60["functional"] == "optB88-vdW")
                       & (q60["scan"] == "production") & (q60["status"] == "ok")]
        run.check("X02", "reference value for the MgCl2 monolayer (optB88-vdW, 60 Ry) is present", len(ref_row) == 1,
                  observed=len(ref_row), expected=1, source=Q60_CSV, gate=True)
        ref_gap = float(ref_row["gap"].iloc[0])
        ref_jid = str(ref_row["jid"].iloc[0])
        run.value("reference MgCl2 monolayer optB88-vdW gap (eV)", ref_gap, Q60_CSV)
        miss = [j for j in set(SEL.jid_2d) | {ref_jid} if j not in a2] + [j for j in set(SEL.jid_3d) if j not in a3]
        run.check("T03", "every selected entry has a snapshot structure", not miss, observed=miss or "all present", gate=True)
        structs = {**{j: a2[j] for j in set(SEL.jid_2d) | {ref_jid}}, **{j: a3[j] for j in set(SEL.jid_3d)}}

        run.stage("3. definition of the C2DB gap (key names read from the C2DB file itself)")
        c2db_keys(run, proj, c2)

        run.stage("4. Quantum ESPRESSO, launcher and pseudopotentials")
        if qe_prefix:
            Q.QE_PREFIX = pathlib.Path(qe_prefix)
        bindir = Q.install(run, Q.QE_PREFIX)
        pseudo_dir = cache_dir(proj) / "pseudo"
        man = Q.pseudo_manifest(proj / PSEUDO_MANIFEST)
        els_all = sorted({e for a in structs.values() for e in a["elements"]})
        prow = []
        ctx = Ctx(run, proj, bindir, None, pseudo_dir, structs)
        for el in els_all:
            got = None
            for name in PSEUDO.get(el, []):
                p, how = Q.get_pseudo(name, pseudo_dir, man)
                if p:
                    got = (p, how)
                    break
            if got:
                ctx.upf[el] = got[0]
                inf = Q.upf_info(got[0])
                prow.append(dict(element=el, file=got[0].name, how=got[1], sha256=Q.sha256(got[0]), kind="scalar-relativistic", **inf))
            else:
                prow.append(dict(element=el, file=None, how="not available", kind="scalar-relativistic"))
        for el in sorted({e for f, j in zip(SEL.formula, SEL.jid_2d) if f in SOC_FORMULAS for e in structs[j]["elements"]}):
            for name in PSEUDO_REL.get(el, []):
                p, how = Q.get_pseudo(name, pseudo_dir, man)
                if p:
                    ctx.upf_rel[el] = p
                    prow.append(dict(element=el, file=p.name, how=how, sha256=Q.sha256(p), kind="fully relativistic", **Q.upf_info(p)))
                    break
        PS = pd.DataFrame(prow)
        missing = PS[PS["file"].isna()]["element"].tolist()
        run.check("P01", "a pslibrary 1.0.0 PAW file is available for every element", not missing,
                  observed=f"{len(PS) - len(missing)} files" + (f"; missing {missing}" if missing else ""), soft=True)
        bad = PS[PS["file"].notna() & ~PS["is_pbe"].fillna(False).astype(bool)]
        run.check("P02", "every pseudopotential was generated with PBE (input_dft overrides it to optB88-vdW)", bad.empty,
                  observed=f"{len(bad)} not PBE" + (": " + ", ".join(f"{x} ({y})" for x, y in zip(bad["file"], bad["functional"])) if len(bad) else ""),
                  expected=0, gate=True)
        badr = PS[PS["file"].notna() & (PS["relativistic"] != PS["kind"].map({"scalar-relativistic": "scalar", "fully relativistic": "full"}))]
        run.check("P04", "scalar-relativistic files for the optB88-vdW runs, fully relativistic ones for the SOC runs",
                  badr.empty, observed=f"{len(badr)} mismatched", expected=0, gate=True)
        for r in PS.itertuples():
            run.info("P03", f"{r.element}: {r.file}", observed=f"{r.how}; Z_val {getattr(r, 'z_valence', None)}; "
                     f"{getattr(r, 'relativistic', None)}; sha256 {str(getattr(r, 'sha256', ''))[:16]}")
        PS["sha256_used"] = PS["sha256"]
        differ = [p.name for tab in (ctx.upf, ctx.upf_rel) for p in tab.values()
                  if p.name in man and Q.sha256(p) != man[p.name]["sha256"]]
        run.check("P05", "the pseudopotentials used are the files of the manifest", not differ,
                  observed=", ".join(differ) or "all match", gate=True)

        def trial(outdir):
            lat, frac, els = Q.cell_from_jarvis(structs[ref_jid])
            lat, frac = Q.put_vacuum_last(lat, frac, 2)
            return Q.pw_input(calc="scf", lat=lat, frac=Q.centre_slab(frac), elements=els,
                              species={e: (atomic_mass(e), ctx.upf[e].name) for e in set(els)},
                              pseudo_dir=str(ctx.pseudo_dir), outdir=str(outdir), ecut=30, dual=8, kpts=[4, 4, 1],
                              input_dft=XC_OPT, conv_thr=1e-6)
        ctx.launcher, nproc = Q.choose_launcher(run, bindir, trial, ctx.scratch / "_launcher")

        jobs_done = {}

        def do(job):
            if time.time() - run.t0 > budget:
                jobs_done[job["id"]] = dict(job, status="pending", reason=f"time budget {budget / 3600:.0f} h used")
                return jobs_done[job["id"]]
            t0 = time.time()
            r = run_job(ctx, job)
            jobs_done[job["id"]] = r
            gap = f"gap {r['gap']:.4f} eV" if r.get("gap") is not None else (
                f"|m| {r.get('mag_absolute')} mu_B" if job["kind"] == "spin" and r["status"] == "ok" else r.get("reason"))
            run.info("J01", f"{job['id']}", observed=f"{r['status']}{' (cached)' if r.get('cached') else ''}; {gap}; "
                     f"k {r.get('kmesh')}; {time.time() - t0:.0f} s; elapsed {(time.time() - run.t0) / 3600:.2f} h")
            return r

        def gap_job(jid, side, xc=XC_OPT, ecut=ECUT, vac=0.0, tag="opt", pp=True, kind="gap", dual=None, nosym=False):
            j = dict(id=f"{jid}_{side}_{tag}", jid=jid, side=side, xc=xc, ecut=float(ecut), vac_extra=float(vac),
                     kind=kind, pp=pp)
            # keys added only when not the default, so the hash of a default job does not depend on them
            if dual is not None and dual != DUAL:
                j["dual"] = dual
            if nosym:
                j["nosym"] = True
            return j

        run.stage("5. reference: MgCl2 monolayer, same settings")
        rr = do(gap_job(ref_jid, "2d"))
        okr = rr["status"] == "ok" and abs(rr["gap"] - ref_gap) <= REF_TOL
        run.check("R01", "this installation reproduces the reference MgCl2 monolayer optB88-vdW gap", okr,
                  observed=f"{rr.get('gap', float('nan')):.4f} eV" if rr.get("gap") is not None else rr.get("reason"),
                  expected=f"{ref_gap:.4f} +- {REF_TOL}", source=Q60_CSV, gate=True)

        def cost(j):
            a = structs[j]
            return len(a["elements"]) * abs(np.linalg.det(np.array(a["lattice_mat"])))

        def g(j, side, tag="opt"):
            r = jobs_done.get(f"{j}_{side}_{tag}")
            return r.get("gap") if r and r.get("status") == "ok" else None

        def production(tiers):
            for t in tiers:
                s = SEL[SEL.tier == t].copy()
                s["cost"] = [cost(a) + cost(b) for a, b in zip(s.jid_2d, s.jid_3d)]
                for item in s.sort_values("cost").itertuples():
                    do(gap_job(item.jid_2d, "2d"))
                    do(gap_job(item.jid_3d, "3d", pp=False))

        def ladder_done(s, npts):
            """The last npts settings of the ladder agree within SHIFT_TOL (their range)."""
            return ladder_agrees(s, npts)

        def cut_ladder(jid, side, npts=None, xc=XC_OPT, base="opt", min_top=None):
            """Gap at ECUT (production, tag `base`), then at each ECUT_LADDER step until npts successive cutoffs agree
            within SHIFT_TOL (default CONV_POINTS_2D for a monolayer, CONV_POINTS_3D for a parent) or the ladder
            ends or a step fails. With min_top the ladder also reaches at least that cutoff (a common cutoff for
            the functional comparison). Band-edge analysis from PP_FROM on (optB88-vdW monolayers). Returns the
            highest cutoff with a finished job."""
            npts = npts or (CONV_POINTS_2D if side == "2d" else CONV_POINTS_3D)
            g0 = g(jid, side, base)
            if g0 is None:
                return None
            s = [(ECUT, g0)]
            for e in ECUT_LADDER:
                if ladder_done(s, npts) and (min_top is None or s[-1][0] >= min_top):
                    break
                r = do(gap_job(jid, side, xc=xc, ecut=e, tag=f"{base}_ecut{e:g}",
                               pp=side == "2d" and xc == XC_OPT and e >= PP_FROM))
                if r.get("status") != "ok":
                    break
                s.append((e, r["gap"]))
            return s[-1][0]

        def grid_swing():
            """The largest change of any optB88-vdW monolayer gap between two cutoffs of its ladder, among the ladders
            finished so far. Measured, not assumed."""
            sw = 0.0
            for j in set(SEL.jid_2d):
                s = cut_series(jobs_done, j, "2d")
                if len(s) >= 2:
                    sw = max(sw, max(x for _, x in s) - min(x for _, x in s))
            return sw

        def vac_ladder(jid, e):
            """Monolayer at cutoff e with VAC_LADDER more vacuum, until two successive steps agree."""
            base = g(jid, "2d") if e == ECUT else g(jid, "2d", f"opt_ecut{e:g}")
            if base is None:
                return
            prev = base
            for v in VAC_LADDER:
                tag = f"opt_vac{v:g}" if e == ECUT else f"opt_ecut{e:g}_vac{v:g}"
                r = do(gap_job(jid, "2d", ecut=e, vac=v, tag=tag, pp=True))
                if r.get("status") != "ok" or abs(r["gap"] - prev) <= SHIFT_TOL:
                    break
                prev = r["gap"]

        def tests(tiers):
            s = SEL[SEL.tier.isin(list(tiers))].copy()
            s["cost"] = [cost(a) + cost(b) for a, b in zip(s.jid_2d, s.jid_3d)]
            s = s.sort_values("cost")
            dq = {r.jid_2d: (g(r.jid_2d, "2d") - g(r.jid_3d, "3d")) if g(r.jid_2d, "2d") is not None
                  and g(r.jid_3d, "3d") is not None else None for r in s.itertuples()}
            anom = [r for r in s.itertuples() if dq[r.jid_2d] is not None and dq[r.jid_2d] < -tau]
            near = [r for r in s.itertuples() if dq[r.jid_2d] is not None and dq[r.jid_2d] >= -tau
                    and abs(dq[r.jid_2d] + tau) < CUT_MARGIN]
            run.info("A01", f"tiers {'/'.join(tiers)}: pairs with Delta_QE below -tau, to be tested",
                     observed=", ".join(r.formula for r in anom) or "none")
            run.info("A02", f"tiers {'/'.join(tiers)}: pairs not below -tau but within CUT_MARGIN = {CUT_MARGIN:g} eV of it "
                     "(cutoff ladder on both sides)", observed=", ".join(f"{r.formula} ({dq[r.jid_2d]:+.3f})" for r in near)
                     or "none")
            # vacuum and first cutoff step at the production settings
            for r in anom:
                do(gap_job(r.jid_2d, "2d", vac=VAC_EXTRA, tag=f"opt_vac{VAC_EXTRA:g}"))
            for r in anom:
                do(gap_job(r.jid_2d, "2d", ecut=ECUT_CHECK, tag=f"opt_ecut{ECUT_CHECK:g}", pp=False))
                do(gap_job(r.jid_3d, "3d", ecut=ECUT_CHECK, tag=f"opt_ecut{ECUT_CHECK:g}", pp=False))
            # order, most informative first (every step is kept, so a budget stop loses only the tail):
            # basis/grid diagnostic; cutoff ladders of the QE-anomalous pairs to CONV_POINTS_2D agreeing cutoffs;
            # vacuum ladders at the top cutoff; spin tests; near-margin monolayers; their parents
            if anom:
                r = anom[0]
                do(gap_job(r.jid_2d, "2d", tag=f"opt_diag_e{ECUT:g}_d{DIAG_DUAL}", pp=False, dual=DIAG_DUAL))
                do(gap_job(r.jid_2d, "2d", ecut=DIAG_ECUT, tag=f"opt_diag_e{DIAG_ECUT:g}_d{DIAG_LOW_DUAL}", pp=False,
                           dual=DIAG_LOW_DUAL))
            tops = {}
            for r in anom:
                tops[r.jid_2d] = cut_ladder(r.jid_2d, "2d")
                cut_ladder(r.jid_3d, "3d")
            for r in anom:
                if tops.get(r.jid_2d):
                    vac_ladder(r.jid_2d, tops[r.jid_2d])
            for r in anom:
                for j, sd in ((r.jid_2d, "2d"), (r.jid_3d, "3d")):
                    do(dict(gap_job(j, sd, xc=XC_PBE, tag="pbe_spin", pp=False), kind="spin", tot_mag=0))
                    do(dict(gap_job(j, sd, xc=XC_PBE, tag="pbe_spin_m2", pp=False), kind="spin", tot_mag=2))
            # near-margin monolayers: a third cutoff is required unless the pair lies further from -tau than the
            # largest grid-induced change of any monolayer gap measured so far (no grid effect of the size seen in this
            # study could then move it across); parents: CONV_POINTS_3D
            for r in near:
                s2, s3 = cut_series(jobs_done, r.jid_2d, "2d"), cut_series(jobs_done, r.jid_3d, "3d")
                m = abs(s2[-1][1] - s3[-1][1] + tau) if s2 and s3 else 0.0
                sw = grid_swing()
                npts = CONV_POINTS_2D if m <= sw else 2
                run.info("A03", f"{r.formula}: monolayer ladder needs {npts} agreeing cutoffs",
                         observed=f"margin to -tau {m:.3f} eV vs largest grid-induced monolayer change so far {sw:.3f} eV")
                cut_ladder(r.jid_2d, "2d", npts=npts)
            for r in near:
                cut_ladder(r.jid_3d, "3d")

        def functional_ladders():
            """Table 3: the pairs (MgCl2, CdI2, AlClO, MgH2O2) and functionals (xc_qe column) of data/qe/functionals_60ry.csv.
            The optB88-vdW monolayer gets a CONV_POINTS_2D ladder, and each other functional gets monolayer and parent
            ladders on the same rule, with the monolayer ladder taken at least to the top cutoff of the optB88-vdW one, so
            every functional offset is formed at a common converged cutoff."""
            prod = q60[(q60["scan"] == "production") & q60["jid"].notna()]
            for lab, grp in prod.groupby("label"):
                j2 = grp.loc[grp["system"] == "2D", "jid"].dropna().unique()
                j3 = grp.loc[grp["system"] == "3D", "jid"].dropna().unique()
                if len(j2) != 1 or len(j3) != 1:
                    continue
                j2, j3 = str(j2[0]), str(j3[0])
                if j2 not in structs or j3 not in structs:
                    run.warn("F00", f"{lab}: structures not among the selected ones; functional ladders skipped")
                    continue
                top = cut_ladder(j2, "2d", npts=CONV_POINTS_2D)
                cut_ladder(j3, "3d")
                xcs = sorted(set(grp["xc_qe"].dropna()) - {XC_OPT})
                run.info("F00", f"{lab}: functionals as cutoff ladders; monolayers at least to {top:g} Ry (the "
                         "top of the optB88-vdW monolayer ladder)", observed=", ".join(xcs))
                for xc in xcs:
                    base = xc_tag(xc)
                    do(gap_job(j2, "2d", xc=xc, tag=base, pp=False))
                    do(gap_job(j3, "3d", xc=xc, tag=base, pp=False))
                    cut_ladder(j2, "2d", npts=CONV_POINTS_2D, xc=xc, base=base, min_top=top)
                    cut_ladder(j3, "3d", xc=xc, base=base)

        run.stage("6. production, tier A (cheapest first)")
        production("A")
        run.stage("6b. spin-orbit shift of the C2DB comparison (PbI2, CdI2 monolayers, PBE vs PBE+SOC)")
        for r in SEL[SEL.formula.isin(SOC_FORMULAS)].itertuples():
            do(gap_job(r.jid_2d, "2d", xc=XC_PBE, tag="pbe", pp=False))
            rs = do(dict(gap_job(r.jid_2d, "2d", xc=XC_PBE, tag="pbe_soc", pp=False), kind="soc"))
            if rs.get("nosym_retry"):
                # the SOC run needed nosym: the PBE reference without SOC is run the same way, so the shift compares
                # like with like (and the two PBE runs check that dropping symmetry does not move the gap)
                do(gap_job(r.jid_2d, "2d", xc=XC_PBE, tag="pbe_nosym", pp=False, nosym=True))
        run.stage("6c. production, tiers B and D (dissolved and refuted entries; negative controls)")
        production("BD")
        run.stage("7. tiers A, B, D: spin, vacuum and cutoff tests of every QE-anomalous pair; cutoff ladder of every "
                  "pair within CUT_MARGIN of -tau")
        tests("ABD")
        run.stage("7b. production, tier C (entries the archive could not audit; the largest cells are here)")
        production("C")
        tests("C")
        run.stage("7c. Table 3: four pairs and four functionals as cutoff ladders, common top cutoff")
        functional_ladders()

        run.stage("8. results")
        analyse(run, proj, SEL, jobs_done, P3, P4, stored, c2, q60, tau, PS, ref_jid)
    return run


def c2db_keys(run, proj, c2):
    src = [p for p in (cache_dir(proj) / "c2db").rglob("*.db") if p.is_file()] if (cache_dir(proj) / "c2db").is_dir() else []
    if not src:
        run.warn("C00", "no c2db.db under .cache/c2db; the C2DB key check is skipped")
        return
    db_path = max(src, key=lambda p: p.stat().st_size)
    try:
        from ase.db import connect
    except ImportError:
        run.warn("C00", "ase is not installed; the C2DB key check is skipped")
        return
    db = connect(str(db_path))
    keys, n = set(), 0
    for row in db.select(include_data=False):
        keys |= set(row.key_value_pairs)
        n += 1
    gk = sorted(k for k in keys if "gap" in k)
    run.info("C01", f"C2DB file {db_path.name}: {n} rows; keys containing 'gap'", observed=", ".join(gk))
    nosoc = [k for k in gk if "nosoc" in k or "no_soc" in k]
    fund = [k for k in nosoc if not k.startswith("gap_dir") and "halfmetal" not in k]
    run.check("C02", "the C2DB file carries a FUNDAMENTAL band gap without spin-orbit coupling (needed to compare "
              "with the JARVIS gaps directly)", bool(fund),
              observed=(f"fundamental: {fund}" if fund else "none") + f"; SOC-free keys present: {nosoc or 'none'}"
              + ("" if fund else " (a direct gap only; 'gap' is the PBE gap with SOC, so the SOC shift is computed here "
                 "with QE instead)"), soft=True)
    for f in SOC_FORMULAS:
        rows = c2[(c2["formula"] == f) & c2["c2db_uid"].notna()]
        for r in rows.itertuples():
            try:
                row = db.get(uid=r.c2db_uid)
                gd, gdn = row.get("gap_dir"), row.get("gap_dir_nosoc")
                run.info("C03", f"{f} ({r.jid_2d}) C2DB {r.c2db_uid}", observed=f"gap {row.get('gap')} (cross-check file "
                         f"{r.c2db_gap_pbe}); gap_dir {gd}; " + "; ".join(f"{k} {row.get(k)}" for k in nosoc)
                         + (f"; C2DB's own SOC shift of the DIRECT gap {gd - gdn:+.3f} eV" if gd is not None
                            and gdn is not None else ""))
            except Exception as e:                                   # noqa: BLE001
                run.warn("C03", f"{f}: C2DB row {r.c2db_uid} not found", observed=str(e)[:80])


def _de(gg, jid, side):
    """E(M=2) - E(M=0) in eV, both fixed-occupation spin-polarised scf runs of the same cell."""
    e0, e2 = gg(jid, side, "pbe_spin", "etot_ry"), gg(jid, side, "pbe_spin_m2", "etot_ry")
    return (e2 - e0) * Q.RY if e0 is not None and e2 is not None else None


def _ok(J, jid):
    r = J.get(jid)
    return r if r and r.get("status") == "ok" else None


def _true(v):
    return v is not None and v == v and bool(v)


def xc_tag(xc):
    """Job tag of a functional: 'pbe' -> 'pbe', 'vdw-df' -> 'vdwdf', 'vdw-df2' -> 'vdwdf2', optB88-vdW -> 'opt'."""
    return "opt" if xc == XC_OPT else re.sub(r"[^a-z0-9]", "", xc.lower())


def cut_series(J, jid, side, base="opt"):
    """[(ecutwfc, gap)]: production cutoff, then the ECUT_LADDER steps in order up to the first one not finished."""
    s = []
    for e, tag in [(ECUT, base)] + [(e, f"{base}_ecut{e:g}") for e in ECUT_LADDER]:
        r = _ok(J, f"{jid}_{side}_{tag}")
        if r is None:
            break
        s.append((e, r["gap"]))
    return s


def vac_series(J, jid, e):
    """[(vacuum added, gap)] of the monolayer at cutoff e: 0, then the VAC_LADDER steps up to the first not finished."""
    base = _ok(J, f"{jid}_2d_opt" if e == ECUT else f"{jid}_2d_opt_ecut{e:g}")
    if base is None:
        return []
    s = [(0.0, base["gap"])]
    for v in VAC_LADDER:
        r = _ok(J, f"{jid}_2d_" + (f"opt_vac{v:g}" if e == ECUT else f"opt_ecut{e:g}_vac{v:g}"))
        if r is None:
            break
        s.append((v, r["gap"]))
    return s


def ladder_agrees(s, npts):
    """The last npts settings of the ladder [(setting, gap)] agree within SHIFT_TOL: max - min of their gaps <= SHIFT_TOL.
    Successive increments are not tested instead, because a monotonic drift would pass them."""
    if len(s) < npts:
        return False
    g = [x for _, x in s[-npts:]]
    return max(g) - min(g) <= SHIFT_TOL


def conv_state(s, npts=2):
    """Convergence of a ladder [(setting, gap)] . Returns (state, u):
    (None, None)  fewer than two points (no test);
    (True, u)     the last npts settings agree within SHIFT_TOL (their range);
    (False, u)    otherwise.
    u, the empirical uncertainty of the finest value, is the range (max - min) of the last npts settings (of all of
    them when the ladder is shorter)."""
    if len(s) < 2:
        return None, None
    g = [x for _, x in s[-npts:]]
    return ladder_agrees(s, npts), max(g) - min(g)


def classify(row, tau):
    """Outcome class of one recalculated pair.
      * the value that decides is delta_best: monolayer at the highest cutoff and the largest vacuum reached, minus the
        parent at its highest cutoff;
      * each ladder (monolayer cutoff, parent cutoff, monolayer vacuum at the top cutoff) is converged when npts
        successive settings agree within SHIFT_TOL (monolayer cutoff: CONV_POINTS_2D, or 2 when the pair lies further
        from -tau than the largest grid-induced monolayer change measured; parent and vacuum: 2). Each ladder gives an
        empirical uncertainty u (conv_state); U = the sum over the ladders;
      * a ladder that is not converged and whose next step has not run makes the pair 'pending';
      * the side of -tau is decided when |delta_best + tau| > max(U, SHIFT_TOL); otherwise undetermined;
      * qualifiers (vacuum-state CBM, vacuum shift) are read at the finest grid with a band-edge analysis, not at 60 Ry;
      * if lower settings put the pair on the other side of -tau, this is reported as a qualifier.
    Returns one class and its qualifiers."""
    def ok(v):
        return v is not None and v == v
    d = row["delta_qe"]
    if not ok(d):
        return "not computed"
    db = row["delta_best"]
    if not ok(db):
        db = d
    ds = [x for x in row["delta_settings"] if ok(x)]
    is_below = db < -tau
    q = []
    if any((x < -tau) != is_below for x in ds):
        q.append("on the other side of -tau at a lower cutoff or smaller vacuum")
    tests = (("monolayer cutoff", row["cut_conv_2d"], row["cut_u_2d"], row["cut_pending_2d"], row["cut_stopped_2d"]),
             ("parent cutoff", row["cut_conv_3d"], row["cut_u_3d"], row["cut_pending_3d"], row["cut_stopped_3d"]),
             ("vacuum", row["vac_conv"], row["vac_u"], row["vac_pending"], row["vac_stopped"]))
    pend = [n for n, c, u, p, s in tests if c is False and p]
    if pend:
        return "pending (" + ", ".join(pend) + " ladder not finished)"
    U = sum(u for n, c, u, p, s in tests if ok(u))
    margin = abs(db + tau)
    if margin <= max(U, SHIFT_TOL):
        if U <= SHIFT_TOL:
            return f"undetermined (converged Delta_QE within {SHIFT_TOL} eV of -tau)"
        return f"undetermined (Delta_QE within its empirical uncertainty U = {U:.2f} eV of -tau)"
    unconv = [n for n, c, u, p, s in tests if c is False]
    if unconv:
        q.append("not converged in " + ", ".join(unconv) + f"; empirical uncertainty U = {U:.2f} eV < margin "
                 f"{margin:.2f} eV")
    stopped = [n for n, c, u, p, s in tests if c is False and s]
    if stopped:
        q.append(", ".join(stopped) + " ladder stopped by a failed step")
    if row["cut_conv_2d"] is not None and row["cut_conv_3d"] is None:
        q.append("parent cutoff test " + ("pending" if row["cut_pending_3d"] else "failed"))
    if not is_below:
        sd0 = row["delta_stored"]
        base = ("not reproduced by an independent code" if ok(sd0) and sd0 < -tau else "not anomalous in either code")
        if abs(d + tau) < CUT_MARGIN and row["cut_conv_2d"] is None:
            q.append("cutoff test " + ("pending" if row["cut_pending_2d"] else "failed"))
        return base + (f" [{'; '.join(q)}]" if q else "")
    if row["cut_conv_2d"] is None:
        q.append("cutoff test " + ("pending" if row["cut_pending_2d"] else "failed"))
    mags = [m for m in (row["mag_2d"], row["mag_3d"]) if ok(m)]
    des = [x for x in (row["dE_m2_2d"], row["dE_m2_3d"]) if ok(x)]
    if any(m >= MAG_TOL for m in mags) or any(x <= 0 for x in des):
        return "undetermined (a magnetic state is competitive in QE)"
    if len(mags) < 2:
        q.append("spin test failed" if row.get("spin_failed") else "spin test pending")
    elif len(des) < 2:
        miss = [s for s, x in (("monolayer", row["dE_m2_2d"]), ("parent", row["dE_m2_3d"])) if not ok(x)]
        q.append("M = 2 test of the " + " and ".join(miss) + " did not converge")
    sd = row["delta_stored"]
    if not ok(sd) or sd >= -tau:
        base = "anomalous in QE only (not in the stored JARVIS values)"
    elif row["jarvis_all_below_tau"]:
        base = "survives the audit (semilocal DFT; not a confirmed physical effect)"
    else:
        base = "survives in QE; JARVIS runs inconsistent"
    co, vs = row["cbm_outside_best"], row["vacuum_shift_best"]
    if (ok(co) and co > NFE_FRAC) or (ok(vs) and abs(vs) > SHIFT_TOL):
        q.append("vacuum-state CBM")
    if row["vac_conv"] is None:
        q.append("vacuum test at the highest cutoff pending")
    return base + (f" [{'; '.join(q)}]" if q else "")


def analyse(run, proj, SEL, J, P3, P4, stored, c2, q60, tau, PS, ref_jid):
    out = run.out
    PS.to_csv(out / "pseudopotentials.csv", index=False)
    JB = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in J.values()])
    JB.to_csv(out / "qe_jobs.csv", index=False)
    run.info("J02", "jobs", observed=vc(JB["status"]))
    fl = JB[JB["status"] == "failed"]
    for r in fl.itertuples():
        if r.kind == "spin" and str(r.reason).startswith("scf did not converge"):
            # a spin test whose SCF did not converge decides nothing by itself; the pair carries the
            # qualifier in its class (classify) and M02 reports the missing member
            run.warn("J03", f"spin-test job {r.id} did not converge (no gap depends on it; see M02 and the class)",
                     observed=r.reason)
        else:
            run.fail("J03", f"job {r.id} failed", observed=r.reason)
    pend = JB[JB["status"] == "pending"]
    run.check("J04", "every job finished (otherwise run step 05 again: finished jobs are kept)",
              pend.empty, observed=f"{len(pend)} pending", expected=0, soft=True)
    okj = JB[JB["status"] == "ok"]
    if "homo_xml" in okj and okj["homo_xml"].notna().any():
        d = (okj["homo_xml"] - okj["vbm"]).abs().max()
        run.check("E01", "band edges from the eigenvalues equal pw.x's own highest-occupied level", d < 1e-3,
                  observed=f"max |difference| {d:.2e} eV", expected="< 1e-3")
    if "nscf_unconverged_warnings" in okj:
        nw = [r for r in J.values() if r.get("status") == "ok" and r.get("nscf_unconverged_warnings")]
        run.info("E02", "nscf runs in which Davidson left eigenvalues unconverged (each redone with more bands)",
                 observed=f"{len(nw)} of {len(okj)}")
        for r in nw:
            rc = r.get("nscf_recheck")
            run.check("E03", f"{r['id']}: band edges and ladder unchanged when the nscf is redone with more bands",
                      bool(rc) and rc["edge_shift"] < 1e-3 and rc["ladder_shift"] < 1e-2,
                      observed=(f"nbnd {r.get('nbnd')}: edges moved {rc['edge_shift']:.1e} eV, ladder {rc['ladder_shift']:.1e} eV; "
                                f"warnings in the recheck {rc['warnings']}") if rc else "recheck did not complete",
                      expected="< 1e-3 (edges), < 1e-2 (ladder)", soft=True)
        # an nscf whose more-bands recheck did not complete is backed by a COMPLETED recheck of the same structure
        # and functional at another cutoff, if the two gaps agree within SHIFT_TOL (the recheck tests whether the
        # unconverged buffer bands move the band edges; equal gaps at two cutoffs leave no room for that)
        for r in nw:
            if r.get("nscf_recheck"):
                continue
            sib = [s for s in J.values() if s.get("status") == "ok" and s.get("jid") == r["jid"] and s.get("side") == r["side"]
                   and s.get("xc") == r["xc"] and s.get("kind") == r["kind"] and s["id"] != r["id"]
                   and float(s.get("vac_extra", 0) or 0) == float(r.get("vac_extra", 0) or 0)
                   and s.get("nscf_recheck") and s["nscf_recheck"]["edge_shift"] < 1e-3]
            if not sib:
                run.warn("E04", f"{r['id']}: no completed more-bands recheck of the same structure to back it")
                continue
            s = min(sib, key=lambda z: abs(z["ecut"] - r["ecut"]))
            run.check("E04", f"{r['id']}: recheck did not complete; backed by the completed recheck of {s['id']} "
                      "(same structure and functional, another cutoff)", abs(s["gap"] - r["gap"]) <= SHIFT_TOL,
                      observed=f"gaps {r['gap']:.4f} ({r['ecut']:g} Ry) vs {s['gap']:.4f} ({s['ecut']:g} Ry, recheck edges "
                      f"moved {s['nscf_recheck']['edge_shift']:.1e} eV)", expected=f"|difference| <= {SHIFT_TOL}", soft=True)

    def gg(j, side, tag="opt", key="gap"):
        r = J.get(f"{j}_{side}_{tag}")
        return r.get(key) if r and r.get("status") == "ok" else None

    p3 = P3.drop_duplicates(["jid_2d", "jid_3d"]).set_index(["jid_2d", "jid_3d"])
    p4 = P4.drop_duplicates(["jid_2d", "jid_3d"]).set_index(["jid_2d", "jid_3d"])
    c2i = c2.drop_duplicates("jid_2d").set_index("jid_2d")
    # largest grid-induced change of any optB88-vdW monolayer gap along its cutoff ladder, measured
    swing, swing_who = 0.0, None
    for j in sorted(set(SEL.jid_2d)):
        s = cut_series(J, j, "2d")
        if len(s) >= 2 and max(x for _, x in s) - min(x for _, x in s) > swing:
            swing = max(x for _, x in s) - min(x for _, x in s)
            swing_who = f"{SEL.loc[SEL.jid_2d == j, 'formula'].iloc[0]} ({j}): " + " -> ".join(f"{e:g} Ry {x:.3f}" for e, x in s)
    run.info("G07", "largest grid-induced change of a monolayer optB88-vdW gap along a cutoff ladder (decides which "
             "near-margin monolayers need a third cutoff)", observed=f"{swing:.3f} eV; {swing_who}")
    rows = []
    for r in SEL.itertuples():
        k = (r.jid_2d, r.jid_3d)
        q2, q3 = gg(r.jid_2d, "2d"), gg(r.jid_3d, "3d")
        lo = p3.loc[k, "2d_gap_lo"] if k in p3.index else None
        hi = p3.loc[k, "2d_gap_hi"] if k in p3.index else None
        s2, s3 = stored.get(r.jid_2d), stored.get(r.jid_3d)
        off3 = q3 - s3 if q3 is not None and s3 is not None else None
        cal = q2 - off3 if q2 is not None and off3 is not None else None
        row = dict(formula=r.formula, jid_2d=r.jid_2d, jid_3d=r.jid_3d, tier=r.tier, verdict_v4=r.verdict_v4,
                   stored_2d=s2, stored_3d=s3, delta_stored=(s2 - s3) if s2 is not None and s3 is not None else None,
                   scf_2d_lo=lo, scf_2d_hi=hi, loptics_2d=p4.loc[k, "2d_lo"] if k in p4.index else None,
                   loptics_3d=p4.loc[k, "3d_lo"] if k in p4.index else None,
                   c2db_soc_2d=c2i.loc[r.jid_2d, "c2db_gap_pbe"] if r.jid_2d in c2i.index else None,
                   qe_2d=q2, qe_3d=q3, delta_qe=(q2 - q3) if q2 is not None and q3 is not None else None,
                   offset_parent=off3, qe_2d_calibrated=cal,
                   side_calibrated=side_of(cal, lo, hi, SIDE_TOL) if lo is not None and lo == lo and hi is not None
                   and abs(hi - lo) > AR.SPLIT_THRESHOLD else "channels agree" if lo is not None and lo == lo else "no channels",
                   qe_vac=gg(r.jid_2d, "2d", f"opt_vac{VAC_EXTRA:g}"),
                   qe_2d_ecut=gg(r.jid_2d, "2d", f"opt_ecut{ECUT_CHECK:g}"), qe_3d_ecut=gg(r.jid_3d, "3d", f"opt_ecut{ECUT_CHECK:g}"),
                   cbm_outside=gg(r.jid_2d, "2d", key=f"cbm_outside_{NFE_MARGIN:g}A"),
                   vbm_outside=gg(r.jid_2d, "2d", key=f"vbm_outside_{NFE_MARGIN:g}A"),
                   electron_affinity=gg(r.jid_2d, "2d", key="electron_affinity"),
                   cbm_outside_vac=gg(r.jid_2d, "2d", f"opt_vac{VAC_EXTRA:g}", key=f"cbm_outside_{NFE_MARGIN:g}A"),
                   mag_2d=gg(r.jid_2d, "2d", "pbe_spin", "mag_absolute"), mag_3d=gg(r.jid_3d, "3d", "pbe_spin", "mag_absolute"),
                   dE_m2_2d=_de(gg, r.jid_2d, "2d"), dE_m2_3d=_de(gg, r.jid_3d, "3d"))
        d = row["delta_qe"]
        row["vacuum_shift"] = (row["qe_vac"] - q2) if row["qe_vac"] is not None and q2 is not None else None
        row["delta_qe_ecut"] = (row["qe_2d_ecut"] - row["qe_3d_ecut"]) if row["qe_2d_ecut"] is not None and row["qe_3d_ecut"] is not None else None
        # cutoff and vacuum ladders
        c2s, c3s = cut_series(J, r.jid_2d, "2d"), cut_series(J, r.jid_3d, "3d")
        row["cut_series_2d"] = json.dumps([[e, round(x, 4)] for e, x in c2s])
        row["cut_series_3d"] = json.dumps([[e, round(x, 4)] for e, x in c3s])
        row["ecut_top_2d"] = c2s[-1][0] if c2s else None
        row["ecut_top_3d"] = c3s[-1][0] if c3s else None
        vs = vac_series(J, r.jid_2d, row["ecut_top_2d"]) if c2s else []
        row["vac_series_top"] = json.dumps([[v, round(x, 4)] for v, x in vs])
        g2b = vs[-1][1] if vs else None
        g3b = c3s[-1][1] if c3s else None
        row["qe_2d_best"], row["qe_3d_best"] = g2b, g3b
        row["delta_best"] = (g2b - g3b) if g2b is not None and g3b is not None else None
        db0 = row["delta_best"] if row["delta_best"] is not None else d
        # a monolayer ladder needs CONV_POINTS_2D agreeing cutoffs, unless the pair is not QE-anomalous and lies
        # further from -tau than the largest grid-induced monolayer change measured in this run (grid_swing)
        anom_any = (d is not None and d < -tau) or (db0 is not None and db0 < -tau)
        row["margin_best"] = abs(db0 + tau) if db0 is not None else None
        row["npts_2d"] = CONV_POINTS_2D if anom_any or (row["margin_best"] is not None and row["margin_best"] <= swing) else 2
        row["cut_conv_2d"], row["cut_u_2d"] = conv_state(c2s, row["npts_2d"])
        row["cut_conv_3d"], row["cut_u_3d"] = conv_state(c3s, CONV_POINTS_3D)
        # vacuum at the top cutoff; when the top cutoff is the production one, the first vacuum test is that ladder
        row["vac_conv"], row["vac_u"] = conv_state(vs, 2)
        row["vacuum_shift_best"] = (vs[-1][1] - vs[0][1]) if len(vs) >= 2 else None

        def _next_state(nxt):
            """State of the next ladder step: 'pending' (absent, or stopped by the time budget), 'failed', or None."""
            if nxt is None:
                return None
            jr = J.get(nxt)
            if jr is None or jr.get("status") == "pending":
                return "pending"
            return "failed" if jr.get("status") == "failed" else None
        nx2 = f"{r.jid_2d}_2d_opt_ecut{ECUT_LADDER[len(c2s) - 1]:g}" if 0 < len(c2s) <= len(ECUT_LADDER) else None
        nx3 = f"{r.jid_3d}_3d_opt_ecut{ECUT_LADDER[len(c3s) - 1]:g}" if 0 < len(c3s) <= len(ECUT_LADDER) else None
        e_t = row["ecut_top_2d"]
        nxv = (f"{r.jid_2d}_2d_" + (f"opt_vac{VAC_LADDER[len(vs) - 1]:g}" if e_t == ECUT
                                    else f"opt_ecut{e_t:g}_vac{VAC_LADDER[len(vs) - 1]:g}")) \
            if 0 < len(vs) <= len(VAC_LADDER) else None
        n2, n3, nv = _next_state(nx2), _next_state(nx3), _next_state(nxv)
        # a single-point monolayer ladder of a pair that now needs three points is pending as well
        need_more_2d = len(c2s) == 1 and row["npts_2d"] == CONV_POINTS_2D and abs(d + tau) < CUT_MARGIN
        row["cut_pending_2d"] = n2 == "pending" or (need_more_2d and n2 != "failed")
        row["cut_pending_3d"], row["vac_pending"] = n3 == "pending", nv == "pending"
        row["cut_stopped_2d"], row["cut_stopped_3d"], row["vac_stopped"] = n2 == "failed", n3 == "failed", nv == "failed"
        if need_more_2d and row["cut_conv_2d"] is None:
            row["cut_conv_2d"] = False
        sets = [d]
        if g3b is not None:
            sets += [x - g3b for _, x in c2s] + [x - g3b for _, x in vs[1:]]
            if row["qe_vac"] is not None:
                sets.append(row["qe_vac"] - g3b)
        row["delta_settings"] = [x for x in sets if x is not None]
        row["delta_min"] = min(row["delta_settings"]) if row["delta_settings"] else None
        row["delta_max"] = max(row["delta_settings"]) if row["delta_settings"] else None
        row["delta_u"] = sum(x for x in (row["cut_u_2d"], row["cut_u_3d"], row["vac_u"]) if x is not None and x == x)
        # band-edge character at the finest grid that has one: the top monolayer ladder step if it got pp.x,
        # else the production run
        top_pp = J.get(f"{r.jid_2d}_2d_opt_ecut{row['ecut_top_2d']:g}") if row["ecut_top_2d"] and row["ecut_top_2d"] >= PP_FROM else None
        cob = top_pp.get(f"cbm_outside_{NFE_MARGIN:g}A") if top_pp and top_pp.get("status") == "ok" else None
        row["cbm_outside_best"] = cob if cob is not None else row["cbm_outside"]
        row["cbm_outside_best_ecut"] = row["ecut_top_2d"] if cob is not None else ECUT
        row["electron_affinity_best"] = (top_pp.get("electron_affinity") if top_pp and top_pp.get("status") == "ok"
                                         else row["electron_affinity"])
        row["qe_anomalous_60"] = None if d is None else bool(d < -tau)
        row["qe_anomalous"] = None if db0 is None else bool(db0 < -tau)     # at the highest cutoff/vacuum reached
        # every OptB88vdW Delta JARVIS offers for this pair (stored, channel-corrected, OPT-LOPTICS both sides,
        # OPT-LOPTICS monolayer against the stored parent), as in step 04
        jv = [p4.loc[k, c] if k in p4.index else None for c in ("delta_gap", "delta_loptics", "delta_loptics2d_stored3d")]
        jv.append(p3.loc[k, "delta_corr"] if k in p3.index else None)
        jv = [float(v) for v in jv if v is not None and v == v]
        row["jarvis_all_below_tau"] = bool(jv) and all(v < -tau for v in jv)
        row["spin_failed"] = any(J.get(f"{j}_{sd}_{t}", {}).get("status") == "failed"
                                 for j, sd in ((r.jid_2d, "2d"), (r.jid_3d, "3d")) for t in ("pbe_spin", "pbe_spin_m2"))
        # the parent calibration (G03) also with the monolayer at the top of its cutoff ladder and the parent at the
        # top of its ladder (same vacuum as JARVIS, no added vacuum): at 60 Ry the hydroxide monolayers are not converged
        row["qe_2d_top"] = c2s[-1][1] if c2s else None
        q3t = c3s[-1][1] if c3s else None
        off3t = (q3t - s3) if q3t is not None and s3 is not None else None
        row["qe_2d_calibrated_top"] = (row["qe_2d_top"] - off3t) if row["qe_2d_top"] is not None and off3t is not None else None
        row["side_calibrated_top"] = (side_of(row["qe_2d_calibrated_top"], lo, hi, SIDE_TOL)
                                      if row["side_calibrated"] not in ("channels agree", "no channels")
                                      and row["qe_2d_calibrated_top"] is not None else row["side_calibrated"])
        row["classification"] = classify(row, tau)
        rows.append(row)
    QP = pd.DataFrame(rows)
    QP.to_csv(out / "qe_pairs.csv", index=False)

    run.say("")
    for r in QP.itertuples():
        if r.delta_qe is None or r.delta_qe != r.delta_qe:
            run.info("G01", f"{r.formula} ({r.jid_2d}, tier {r.tier}): not computed yet")
            continue
        run.info("G01", f"{r.formula} ({r.jid_2d}, tier {r.tier}, {r.verdict_v4})",
                 observed=f"QE 2D {r.qe_2d:.3f} 3D {r.qe_3d:.3f} Delta_QE(60 Ry) {r.delta_qe:+.3f}; "
                 f"Delta_QE at {r.ecut_top_2d:g}/{r.ecut_top_3d:g} Ry (2D/3D), largest vacuum {r.delta_best:+.3f} "
                 f"+- U {r.delta_u:.3f} ({'below' if r.qe_anomalous else 'not below'} -tau, margin {r.margin_best:.3f}); "
                 f"stored Delta {r.delta_stored:+.3f}")
    done = QP[QP["delta_qe"].notna()]
    off = done["offset_parent"].dropna()
    if len(off):
        run.info("G02", "QE minus JARVIS parent gap (code offset; parents carry no channel defect)",
                 observed=f"median {off.median():+.3f}, range {off.min():+.3f} to {off.max():+.3f} eV, n {len(off)}")
    neg = done[done["tier"] == "D"]
    for r in neg.itertuples():
        run.check("G04", f"negative control {r.formula}: QE gives the same Delta as JARVIS within 2*SIDE_TOL",
                  abs(r.delta_qe - r.delta_stored) <= 2 * SIDE_TOL,
                  observed=f"Delta_QE {r.delta_qe:+.3f}, stored {r.delta_stored:+.3f}", expected=f"|diff| <= {2 * SIDE_TOL}", soft=True)
    if len(neg):
        sp = (neg["qe_2d"] - neg["stored_2d"] - (neg["qe_3d"] - neg["stored_3d"])).abs()
        run.check("G05", "negative controls: QE-JARVIS offset of the monolayer equals that of the parent within SIDE_TOL "
                  "(the parent calibration of G03 is valid)", bool((sp <= SIDE_TOL).all()),
                  observed=f"max |offset 2D - offset 3D| {sp.max():.3f} eV", expected=f"<= {SIDE_TOL}", soft=True)
    for r in done[done["side_calibrated"].isin(["higher channel", "lower channel", "below both", "between", "above both",
                                                "both (channels close)"])].itertuples():
        run.info("G03", f"{r.formula} ({r.jid_2d}) defective DFT-SCF monolayer: parent-calibrated QE gap against the channels",
                 observed=f"60 Ry: QE {r.qe_2d:.3f} - offset {r.offset_parent:+.3f} = {r.qe_2d_calibrated:.3f}: "
                 f"{r.side_calibrated}; top of the ladder ({r.ecut_top_2d:g} Ry): {r.qe_2d_calibrated_top:.3f}: "
                 f"{r.side_calibrated_top}; channels {r.scf_2d_lo:.3f}/{r.scf_2d_hi:.3f}")
    run.info("G06", "defective monolayers, side taken by the calibrated QE gap at 60 Ry", observed=vc(
        done.loc[~done["side_calibrated"].isin(["channels agree", "no channels"]), "side_calibrated"]))
    run.info("G06", "defective monolayers, side taken by the calibrated QE gap at the top of the monolayer ladder",
             observed=vc(done.loc[~done["side_calibrated_top"].isin(["channels agree", "no channels"]), "side_calibrated_top"]))

    for r in done.itertuples():
        run.info("V04", f"{r.formula} ({r.jid_2d}, tier {r.tier}, stage 1: {r.verdict_v4})", observed=r.classification)
    run.info("V05", "classification", observed=vc(done["classification"].str.split(" [", regex=False).str[0]))
    # verdicts, tier by tier
    for r in done.itertuples():
        if r.tier == "A":
            run.info("V01", f"{r.formula} ({r.verdict_v4})", observed=f"Delta_QE at the highest cutoff/vacuum "
                     f"{r.delta_best:+.3f} ({'below' if r.qe_anomalous else 'not below'} -tau); class: {r.classification}")
        elif r.tier == "B":
            run.check("V02", f"{r.formula} ({r.verdict_v4}): the independent code agrees it is not anomalous",
                      r.qe_anomalous is not None and r.qe_anomalous == r.qe_anomalous and not r.qe_anomalous,
                      observed=f"Delta_QE {r.delta_best:+.3f} (60 Ry {r.delta_qe:+.3f}); {r.classification}",
                      expected=f">= -{tau:.3f}", soft=True)
        elif r.tier == "C":
            run.info("V03", f"{r.formula} (not audited by the archive)", observed=f"Delta_QE at the highest cutoff/vacuum "
                     f"{r.delta_best:+.3f} ({'below' if r.qe_anomalous else 'not below'} -tau); class: {r.classification}")

    # monolayer band-edge character
    ME = JB[(JB["status"] == "ok") & (JB["side"] == "2d") & JB.get("electron_affinity", pd.Series(dtype=float)).notna()] \
        if "electron_affinity" in JB else JB.iloc[0:0]
    ME.to_csv(out / "qe_monolayer_edges.csv", index=False)
    col = f"cbm_outside_{NFE_MARGIN:g}A"
    for r in ME.itertuples():
        cbo, vbo = getattr(r, col), getattr(r, f"vbm_outside_{NFE_MARGIN:g}A")
        run.info("N01", f"{r.id}: band-edge character", observed=f"CBM {100 * cbo:.0f}% beyond {NFE_MARGIN:g} A of the "
                 f"outermost nuclei ({'vacuum-localised' if cbo > NFE_FRAC else 'on the layer'}), VBM {100 * vbo:.0f}%; "
                 f"electron affinity {r.electron_affinity:.2f} eV; vacuum {r.vacuum_width:.1f} A")
        run.check("N02", f"{r.id}: vacuum level is flat and the same on both sides (no net dipole)",
                  r.evac_flatness < 0.05 and (r.vacuum_asymmetry != r.vacuum_asymmetry or r.vacuum_asymmetry < 0.05),
                  observed=f"flatness {r.evac_flatness:.3f} eV, asymmetry {r.vacuum_asymmetry:.3f} eV", expected="< 0.05", soft=True)
    if len(done):
        x = done[done["cbm_outside"].notna()]
        if len(x):
            a, b = x[x["qe_anomalous"] == True], x[x["qe_anomalous"] == False]          # noqa: E712
            run.info("N03", f"monolayers whose CBM is vacuum-localised (> {NFE_FRAC:.0%} beyond {NFE_MARGIN:g} A): "
                     "QE-anomalous pairs against the rest, at 60 Ry and at the finest grid with a band-edge analysis",
                     observed=f"60 Ry: {int((a['cbm_outside'] > NFE_FRAC).sum())}/{len(a)} vs "
                     f"{int((b['cbm_outside'] > NFE_FRAC).sum())}/{len(b)}; finest grid: "
                     f"{int((a['cbm_outside_best'] > NFE_FRAC).sum())}/{len(a)} vs {int((b['cbm_outside_best'] > NFE_FRAC).sum())}/{len(b)}")
            for rr in a.itertuples():
                run.info("N03", f"{rr.formula}: CBM share beyond {NFE_MARGIN:g} A, 60 Ry -> {rr.cbm_outside_best_ecut:g} Ry",
                         observed=f"{100 * rr.cbm_outside:.0f}% -> {100 * rr.cbm_outside_best:.0f}%; electron affinity "
                         f"{rr.electron_affinity:.2f} -> {rr.electron_affinity_best:.2f} eV")
    VT = done[done["qe_vac"].notna()]
    VT[["formula", "jid_2d", "qe_2d", "qe_vac", "vacuum_shift", "cbm_outside", "cbm_outside_vac", "electron_affinity",
        "delta_qe"]].to_csv(out / "qe_vacuum_test.csv", index=False)
    for r in VT.itertuples():
        obs = (f"{r.qe_2d:.3f} -> {r.qe_vac:.3f} ({r.vacuum_shift:+.3f} eV); Delta_QE with more vacuum "
               f"{r.qe_vac - r.qe_3d:+.3f}")
        if r.ecut_top_2d == ECUT:
            run.check("N04", f"{r.formula}: monolayer gap unchanged when {VAC_EXTRA:g} A of vacuum is added",
                      abs(r.vacuum_shift) <= SHIFT_TOL, observed=obs, expected=f"|shift| <= {SHIFT_TOL}", soft=True)
        else:
            # 60 Ry is not the converged grid of this monolayer (its ladder went to a higher cutoff), so a vacuum
            # test there does not test the vacuum; N06 is the test, at the top cutoff
            run.info("N04", f"{r.formula}: vacuum test at {ECUT:g} Ry, a grid this monolayer is not converged on (the "
                     f"vacuum test is N06 at {r.ecut_top_2d:g} Ry)", observed=obs)
    # cutoff ladders. Each row: the gap at every cutoff reached; the ladder is converged when its last step moved
    # the gap by at most SHIFT_TOL.
    crow = []
    for r in done.itertuples():
        for side, ser, cv, tl, npt in (("2d", r.cut_series_2d, r.cut_conv_2d, r.cut_u_2d, r.npts_2d),
                                       ("3d", r.cut_series_3d, r.cut_conv_3d, r.cut_u_3d, CONV_POINTS_3D)):
            sl = json.loads(ser)
            if len(sl) < 2:
                continue
            crow.append(dict(formula=r.formula, jid=r.jid_2d if side == "2d" else r.jid_3d, side=side,
                             series=ser, points_required=npt, converged=cv, u=tl, shift_60_to_top=sl[-1][1] - sl[0][1]))
            run.check("N05", f"{r.formula} {side.upper()}: gap converged in the cutoff ladder ({npt} successive cutoffs "
                      "agree)", _true(cv),
                      observed=" -> ".join(f"{e:g} Ry {x:.3f}" for e, x in sl) + f"; u {tl:.3f} eV",
                      expected=f"range of the last {npt} within {SHIFT_TOL} eV", soft=True)
    pd.DataFrame(crow).to_csv(out / "qe_cutoff_test.csv", index=False)
    for r in done[(done["npts_2d"] < CONV_POINTS_2D)].itertuples():
        run.check("N07", f"{r.formula}: monolayer accepted without a third cutoff, because the pair lies further from -tau "
                  "than the largest grid-induced monolayer change measured", r.margin_best > swing,
                  observed=f"margin {r.margin_best:.3f} eV vs {swing:.3f} eV", expected="margin > largest change", soft=True)
    vrow = []
    for r in done.itertuples():
        sl = json.loads(r.vac_series_top)
        if len(sl) < 2 or r.ecut_top_2d == ECUT:
            continue
        vrow.append(dict(formula=r.formula, jid_2d=r.jid_2d, ecut=r.ecut_top_2d, series=r.vac_series_top,
                         converged=r.vac_conv, u=r.vac_u, cbm_outside_top=r.cbm_outside_best,
                         electron_affinity_top=r.electron_affinity_best))
        run.check("N06", f"{r.formula}: monolayer gap converged in vacuum at {r.ecut_top_2d:g} Ry", _true(r.vac_conv),
                  observed=" -> ".join(f"+{v:g} A {x:.3f}" for v, x in sl), expected=f"last step within {SHIFT_TOL} eV",
                  soft=True)
    pd.DataFrame(vrow).to_csv(out / "qe_vacuum_test_top_cutoff.csv", index=False)
    # diagnostic: plane-wave basis or density grid?
    for jid in sorted({j["jid"] for j in J.values() if "_opt_diag_" in j["id"]}):
        g60, g60d = gg(jid, "2d"), gg(jid, "2d", f"opt_diag_e{ECUT:g}_d{DIAG_DUAL}")
        g120d4, g120 = gg(jid, "2d", f"opt_diag_e{DIAG_ECUT:g}_d{DIAG_LOW_DUAL}"), gg(jid, "2d", f"opt_ecut{DIAG_ECUT:g}")
        if None in (g60, g60d, g120d4):
            run.info("D01", f"{jid}: basis/density-grid diagnostic incomplete")
            continue
        run.info("D01", f"{jid} monolayer: what moves the gap, the plane-wave basis or the density grid",
                 observed=f"{ECUT:g}/{ECUT * DUAL:g} Ry {g60:.3f}; {ECUT:g}/{ECUT * DIAG_DUAL:g} (finer density grid only) "
                 f"{g60d:.3f} ({g60d - g60:+.3f}); {DIAG_ECUT:g}/{DIAG_ECUT * DIAG_LOW_DUAL:g} (larger basis only) "
                 f"{g120d4:.3f} ({g120d4 - g60:+.3f})"
                 + (f"; {DIAG_ECUT:g}/{DIAG_ECUT * DUAL:g} (both) {g120:.3f} ({g120 - g60:+.3f})" if g120 is not None else ""))
    SP = done[done["mag_2d"].notna() | done["mag_3d"].notna() | done["dE_m2_2d"].notna() | done["dE_m2_3d"].notna()]
    SP[["formula", "jid_2d", "mag_2d", "mag_3d", "dE_m2_2d", "dE_m2_3d"]].to_csv(out / "qe_spin.csv", index=False)
    for r in SP.itertuples():
        mm = [v for v in (r.mag_2d, r.mag_3d) if v is not None and v == v]
        run.check("M01", f"{r.formula}: PBE M = 0 scf from a symmetry-broken start keeps no local moments", bool(mm) and max(mm) < MAG_TOL,
                  observed=f"absolute magnetisation 2D {r.mag_2d}, 3D {r.mag_3d} mu_B per cell", expected=f"< {MAG_TOL}", soft=True)
        de = [v for v in (r.dE_m2_2d, r.dE_m2_3d) if v is not None and v == v]
        # both members are required
        miss = [s for s, v in (("2D", r.dE_m2_2d), ("3D", r.dE_m2_3d)) if v is None or v != v]
        fmt = lambda v: "no value (M = 2 scf did not converge)" if v is None or v != v else f"{v:.3f} eV"   # noqa: E731
        run.check("M02", f"{r.formula}: PBE M = 2 mu_B state lies above the M = 0 state, monolayer and parent (nspin = 1 "
                  "describes the ground state)", not miss and min(de) > 0,
                  observed=f"E(M=2) - E(M=0): 2D {fmt(r.dE_m2_2d)}, 3D {fmt(r.dE_m2_3d)}", expected="> 0 for both",
                  soft=True)

    # spin-orbit coupling and the C2DB comparison
    srows = []
    for r in done[done["formula"].isin(SOC_FORMULAS)].itertuples():
        pbe, soc = gg(r.jid_2d, "2d", "pbe"), gg(r.jid_2d, "2d", "pbe_soc")
        if J.get(f"{r.jid_2d}_2d_pbe_soc", {}).get("nosym_retry"):
            pn = gg(r.jid_2d, "2d", "pbe_nosym")
            if pn is not None and pbe is not None:
                run.check("C06", f"{r.formula}: PBE gap without crystal symmetry equals the one with it (the SOC run needed "
                          "nosym)", abs(pn - pbe) < 1e-3, observed=f"{pbe:.4f} vs nosym {pn:.4f}", expected="< 1e-3 eV",
                          soft=True)
            pbe = pn
        if pbe is None or soc is None:
            continue
        shift = soc - pbe
        opt_minus_pbe = r.qe_2d - pbe
        c2 = r.c2db_soc_2d
        pred = (c2 - shift + opt_minus_pbe) if c2 is not None and c2 == c2 else None
        srows.append(dict(formula=r.formula, jid_2d=r.jid_2d, qe_pbe=pbe, qe_pbe_soc=soc, soc_shift=shift,
                          qe_opt=r.qe_2d, opt_minus_pbe=opt_minus_pbe, c2db_soc=c2,
                          c2db_without_soc_as_optb88=pred, scf_lo=r.scf_2d_lo, scf_hi=r.scf_2d_hi,
                          side=side_of(pred, r.scf_2d_lo, r.scf_2d_hi, SIDE_TOL) if pred is not None else "no C2DB value"))
        run.info("C04", f"{r.formula} monolayer: spin-orbit shift of the PBE gap (QE, same structure)",
                 observed=f"PBE {pbe:.3f} -> PBE+SOC {soc:.3f} ({shift:+.3f} eV)")
        if pred is not None:
            run.info("C05", f"{r.formula}: C2DB gap with its SOC removed and put on the optB88-vdW scale, against the "
                     "DFT-SCF channels", observed=f"{c2:.3f} - ({shift:+.3f}) + ({opt_minus_pbe:+.3f}) = {pred:.3f} vs "
                     f"{r.scf_2d_lo:.3f}/{r.scf_2d_hi:.3f}: {srows[-1]['side']} (C2DB and JARVIS structures differ)")
    pd.DataFrame(srows).to_csv(out / "qe_soc.csv", index=False)

    # Table 3: every pair and functional as cutoff ladders
    frows = []
    prod = q60[(q60["scan"] == "production") & q60["jid"].notna()]
    for lab, grp in prod.groupby("label"):
        j2 = grp.loc[grp["system"] == "2D", "jid"].dropna().unique()
        j3 = grp.loc[grp["system"] == "3D", "jid"].dropna().unique()
        if len(j2) != 1 or len(j3) != 1:
            continue
        j2, j3 = str(j2[0]), str(j3[0])
        xcs = sorted(set(grp["xc_qe"].dropna()))
        ser = {xc: (cut_series(J, j2, "2d", xc_tag(xc)), cut_series(J, j3, "3d", xc_tag(xc))) for xc in xcs}
        if not all(s2 and s3 for s2, s3 in ser.values()):
            run.info("F00", f"{lab}: not every functional computed on both members yet; no Table 3 row")
            continue
        ref2, ref3 = ser.get(XC_PBE, ([], []))
        d_pbe = (ref2[-1][1] - ref3[-1][1]) if ref2 and ref3 else None
        deltas = {}
        for xc in xcs:
            s2, s3 = ser[xc]
            c2_, u2 = conv_state(s2, CONV_POINTS_2D)
            c3_, u3 = conv_state(s3, CONV_POINTS_3D)
            fn = grp.loc[grp["xc_qe"] == xc, "functional"].iloc[0]
            dl = s2[-1][1] - s3[-1][1]
            ud = (u2 or 0.0) + (u3 or 0.0)
            deltas[fn] = (dl, ud)
            ec2 = max(set(e for e, _ in s2) & set(e for e, _ in ref2), default=None)
            ec3 = max(set(e for e, _ in s3) & set(e for e, _ in ref3), default=None)
            off2 = (dict(s2)[ec2] - dict(ref2)[ec2]) if ec2 is not None else None
            off3 = (dict(s3)[ec3] - dict(ref3)[ec3]) if ec3 is not None else None
            q2 = grp.loc[(grp["xc_qe"] == xc) & (grp["system"] == "2D"), "gap"].max()
            q3 = grp.loc[(grp["xc_qe"] == xc) & (grp["system"] == "3D"), "gap"].max()
            frows.append(dict(label=lab, functional=fn, xc_qe=xc, jid_2d=j2, jid_3d=j3,
                              series_2d=json.dumps([[e, round(x, 4)] for e, x in s2]),
                              series_3d=json.dumps([[e, round(x, 4)] for e, x in s3]),
                              converged_2d=c2_, u_2d=u2, converged_3d=c3_, u_3d=u3,
                              gap_2d_60=s2[0][1], gap_3d_60=s3[0][1],
                              gap_2d_top=s2[-1][1], ecut_2d_top=s2[-1][0], gap_3d_top=s3[-1][1], ecut_3d_top=s3[-1][0],
                              delta_top=dl, u_delta=ud, ecut_common_2d=ec2, offset_2d_vs_pbe=off2,
                              ecut_common_3d=ec3, offset_3d_vs_pbe=off3,
                              ddelta_vs_pbe=(dl - d_pbe) if d_pbe is not None else None,
                              qe60_gap_2d=q2, qe60_gap_3d=q3, qe60_delta_60=(q2 - q3) if q2 == q2 and q3 == q3 else None))
            run.check("F01", f"{lab} {fn}: monolayer gap converged in the cutoff ladder ({CONV_POINTS_2D} successive "
                      "cutoffs agree)", _true(c2_), observed=" -> ".join(f"{e:g} Ry {x:.3f}" for e, x in s2) +
                      (f"; u {u2:.3f} eV" if u2 is not None else ""),
                      expected=f"range of the last {CONV_POINTS_2D} within {SHIFT_TOL} eV", soft=True)
            run.check("F01", f"{lab} {fn}: parent gap converged in the cutoff ladder ({CONV_POINTS_3D} successive "
                      "cutoffs agree)", _true(c3_), observed=" -> ".join(f"{e:g} Ry {x:.3f}" for e, x in s3) +
                      (f"; u {u3:.3f} eV" if u3 is not None else ""),
                      expected=f"range of the last {CONV_POINTS_3D} within {SHIFT_TOL} eV", soft=True)
            run.info("F02", f"{lab} {fn}: Delta at the top of both ladders ({s2[-1][0]:g}/{s3[-1][0]:g} Ry), and "
                     "against PBE (Table 3)",
                     observed=f"Delta {dl:+.3f} +- {ud:.3f}" +
                     (f"; Delta - Delta_PBE {dl - d_pbe:+.3f}" if d_pbe is not None and xc != XC_PBE else "") +
                     (f"; monolayer - PBE {off2:+.3f} at {ec2:g} Ry" if off2 is not None and xc != XC_PBE else "") +
                     (f"; parent - PBE {off3:+.3f} at {ec3:g} Ry" if off3 is not None and xc != XC_PBE else "") +
                     (f"; single 60 Ry run Delta {q2 - q3:+.3f}" if q2 == q2 and q3 == q3 else "; single 60 Ry run not available"))
        sides = {fn: (dl < -tau) for fn, (dl, ud) in deltas.items()}
        decided = {fn: abs(dl + tau) > max(ud, SHIFT_TOL) for fn, (dl, ud) in deltas.items()}
        run.check("F03", f"{lab}: every functional puts the pair on the same side of -tau (functional robustness of "
                  "the sign, C4)", len(set(sides.values())) == 1 and all(decided.values()),
                  observed="; ".join(f"{fn} {deltas[fn][0]:+.3f}" for fn in deltas), expected=f"all below or all above "
                  f"-tau = {-tau:.3f}, each by more than its U", soft=True)
    T3 = pd.DataFrame(frows)
    T3.to_csv(out / "qe_functionals_ladder.csv", index=False)
    if len(T3):
        for fn, g3 in T3[T3.xc_qe != XC_PBE].groupby("functional"):
            run.info("F04", f"{fn}: Delta - Delta_PBE by pair (how much the functional moves the 2D-3D difference)",
                     observed="; ".join(f"{r.label} {r.ddelta_vs_pbe:+.3f}" for r in g3.itertuples()))

    # reproduction of the other 60 Ry numbers (same code, same settings, mesh rule may differ for parents)
    for r in q60[(q60["functional"] == "optB88-vdW") & (q60["scan"] == "production") & (q60["status"] == "ok")].itertuples():
        side = "2d" if r.system == "2D" else "3d"
        mine = gg(r.jid, side)
        if mine is None:
            continue
        kk = J.get(f"{r.jid}_{side}_opt", {}).get("kmesh")
        run.check("R02", f"60 Ry reference {r.label} {r.system} optB88-vdW reproduced", abs(mine - r.gap) <= REF_TOL,
                  observed=f"{mine:.4f} (k {kk}) vs reference {r.gap:.4f} (k {r.kpts})", expected=f"+- {REF_TOL}", soft=True)

    summary = dict(tau=tau, engine=ENGINE, rules=dict(ECUT=ECUT, DUAL=DUAL, KLEN=KLEN, VAC_EXTRA=VAC_EXTRA, ECUT_CHECK=ECUT_CHECK,
                                       ECUT_LADDER=ECUT_LADDER, VAC_LADDER=VAC_LADDER, PP_FROM=PP_FROM, CUT_MARGIN=CUT_MARGIN,
                                       DIAG_DUAL=DIAG_DUAL, DIAG_LOW_DUAL=DIAG_LOW_DUAL,
                                       CONV_POINTS_2D=CONV_POINTS_2D, CONV_POINTS_3D=CONV_POINTS_3D,
                                       NSCF_DIAGS=NSCF_DIAGS, SYM_ABORT_ROUTINES=SYM_ABORT_ROUTINES, GRID_SWING=swing,
                                       SHIFT_TOL=SHIFT_TOL, NFE_MARGIN=NFE_MARGIN, NFE_FRAC=NFE_FRAC, SIDE_TOL=SIDE_TOL,
                                       MAG_TOL=MAG_TOL, REF_TOL=REF_TOL, QE_VERSION=Q.QE_VERSION),
                   pairs_done=int(len(done)), pairs_selected=int(len(SEL)),
                   anomalous_under_qe=done.loc[done["qe_anomalous"] == True, "formula"].tolist(),       # noqa: E712
                   tier_A=done.loc[done.tier == "A", ["formula", "delta_stored", "delta_qe", "delta_best", "delta_u"]].round(3).to_dict("records"),
                   classification=dict(zip(done["formula"] + " " + done["jid_2d"], done["classification"])),
                   jobs=vc(JB["status"]))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    run.value("pairs computed / selected", f"{len(done)} / {len(SEL)}", "qe_pairs.csv")
    run.value("pairs with Delta_QE < -tau at the highest cutoff/vacuum reached (see the class for each)",
              summary["anomalous_under_qe"], "qe_pairs.csv")
    run.say("\nQE PAIRS (eV)")
    cols = ["formula", "tier", "verdict_v4", "classification", "delta_stored", "delta_qe", "delta_best", "delta_u",
            "ecut_top_2d",
            "qe_2d", "qe_3d", "stored_2d", "stored_3d",
            "scf_2d_lo", "scf_2d_hi", "loptics_2d", "qe_2d_calibrated", "side_calibrated", "qe_2d_calibrated_top",
            "side_calibrated_top", "cbm_outside", "cbm_outside_best",
            "electron_affinity",
            "vacuum_shift"]
    run.say(QP[cols].round(3).to_string(index=False))
    run.result = (QP, JB)


if __name__ == "__main__":
    main()
