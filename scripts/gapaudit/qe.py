"""Quantum ESPRESSO engine: installation, launcher, inputs, runs, parsing, real-space analysis.

Design rules
  * QE is installed from conda-forge with the version pinned (QE_VERSION); the build string is logged.
  * The parallel launcher is chosen by a timed trial with MPI tried first. Serial is only a fallback,
    and it is logged.
  * pw.x output is never filtered: on failure the last lines are printed as they are.
  * Eigenvalues, occupations, k-points and electron count are read from the XML data file that pw.x
    writes (prefix.save/data-file-schema.xml), not from screen text.
  * A failed nscf is retried with other diagonalisers before the job is declared failed.
Nothing here holds a physical value; the settings are named rules set in step05_qe_recalculation.py.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np

HA = 27.211386245988      # eV per hartree (CODATA 2018)
RY = HA / 2.0
BOHR = 0.529177210903     # angstrom per bohr (CODATA 2018)

QE_PREFIX = pathlib.Path(os.environ.get("QE_PREFIX", pathlib.Path.home() / "qe"))
QE_VERSION = "7.6"        # conda-forge package version, pinned
MICROMAMBA = os.environ.get("MICROMAMBA_EXE", "/usr/local/bin/micromamba")


def sh(cmd, timeout=None, env=None, cwd=None):
    """Run a shell command in its OWN process group (start_new_session). On a timeout the whole group (the shell,
    mpirun and every pw.x rank) is sent SIGTERM, then SIGKILL after a grace period, and TimeoutExpired is raised, so
    that no orphaned rank competes with the next job."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=cwd,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(p)
        raise
    return p.returncode, (out or "") + (err or "")


def kill_group(p, grace=30):
    """SIGTERM to the process group of p, SIGKILL if anything is left after `grace` seconds; reap p."""
    import signal
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 10)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        try:
            p.communicate(timeout=wait)
            break
        except subprocess.TimeoutExpired:
            continue


def group_alive(pgid):
    """True if any process of the process group pgid still exists."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


# ------------------------------------------------------------------------- install and launcher
def qe_bin(prefix=QE_PREFIX):
    return pathlib.Path(prefix) / "bin"


def pw_version(pw):
    _, out = sh(f'echo "" | "{pw}" 2>&1 | head -5', timeout=120)
    m = re.search(r"Program PWSCF\s+v\.\s*([0-9.]+)", out)
    return m.group(1) if m else None


def install(run, prefix=QE_PREFIX, version=QE_VERSION):
    """Install QE from conda-forge into prefix unless the pinned version is already there.
    Returns the bin directory. Stops the run (gate) if no working pw.x results."""
    pw = qe_bin(prefix) / "pw.x"
    have = pw_version(pw) if pw.is_file() else None
    if have and have.startswith(version):
        run.passed("Q01", "Quantum ESPRESSO already installed in this runtime", observed=f"v{have} at {pw}")
    else:
        t0 = time.time()
        if not pathlib.Path(MICROMAMBA).is_file():
            rc, out = sh(f"curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /usr/local bin/micromamba",
                         timeout=600)
            if rc or not pathlib.Path(MICROMAMBA).is_file():
                run.say(out[-2000:])
                run.fail("Q01", "could not obtain micromamba to install Quantum ESPRESSO", gate=True)
        rc, out = sh(f'{MICROMAMBA} create -y -q -p {prefix} -c conda-forge "qe={version}"', timeout=3600)
        have = pw_version(pw) if pw.is_file() else None
        if not have:
            run.say(out[-3000:])
            run.fail("Q01", f"conda-forge install of qe={version} did not produce a working pw.x", gate=True)
        run.passed("Q01", f"Quantum ESPRESSO installed from conda-forge in {time.time() - t0:.0f} s", observed=f"v{have}")
    _, lst = sh(f"{MICROMAMBA} list -p {prefix} 2>/dev/null | grep -E '^ *(qe|openmpi|libxc|fftw|libopenblas) '")
    run.info("Q02", "build of the packages that set the numbers", observed=" | ".join(" ".join(l.split()[:3]) for l in lst.splitlines()))
    if not have.startswith(version):
        run.fail("Q01", "installed QE version is not the pinned one", observed=have, expected=version, gate=True)
    return qe_bin(prefix)


def base_env(prefix=QE_PREFIX):
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
               PATH=f"{qe_bin(prefix)}:{env.get('PATH', '')}",
               LD_LIBRARY_PATH=f"{pathlib.Path(prefix) / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}")
    return env


def choose_launcher(run, bindir, trial_input_fn, workdir):
    """Timed trial: MPI with every visible core and with half of them (on hyperthreaded machines half is
    often faster); serial only if neither works. Of the MPI launchers that converge the trial job and
    report the expected process count, the fastest is taken."""
    ncpu = os.cpu_count() or 1
    mpirun = shutil.which("mpirun", path=str(bindir)) or str(bindir / "mpirun")
    cands = []
    for n in sorted({ncpu, max(1, ncpu // 2)}, reverse=True):
        if n > 1 and pathlib.Path(mpirun).is_file():
            cands.append((f"mpirun -np {n}", f'"{mpirun}" --allow-run-as-root --oversubscribe -np {n}', n))
    cands.append(("serial", "", 1))
    env = base_env()
    timed = []
    for name, pre, n in cands:
        if timed and n == 1:
            break                      # a working MPI launcher exists; serial is only a fallback
        d = pathlib.Path(workdir) / re.sub(r"\W+", "_", name)
        d.mkdir(parents=True, exist_ok=True)
        fin = d / "trial.in"
        fin.write_text(trial_input_fn(d / "tmp"))
        t0 = time.time()
        try:
            rc, _ = sh(f'{pre} "{bindir / "pw.x"}" -in "{fin}" > "{d / "trial.out"}" 2>&1', timeout=1800, env=env)
        except subprocess.TimeoutExpired:
            run.warn("Q03", f"launcher trial '{name}' timed out")
            continue
        txt = (d / "trial.out").read_text(errors="ignore") if (d / "trial.out").is_file() else ""
        ok = "convergence has been achieved" in txt
        m = (re.search(r"Number of MPI processes:\s+(\d+)", txt) or re.search(r"running on\s+(\d+)\s+processor", txt))
        nproc = int(m.group(1)) if m else 1
        run.info("Q03", f"launcher trial '{name}'", observed=f"{'converged' if ok else 'FAILED'} in {time.time() - t0:.1f} s, "
                 f"pw.x reports {nproc} process(es)")
        if ok and nproc == n:
            timed.append((time.time() - t0, name, pre, n))
            if n == 1:
                break
            continue
        if not ok:
            run.say("    raw tail of the trial output:")
            run.say("\n".join("    " + l for l in txt.splitlines()[-25:]) or "    (no output: pw.x did not start)")
    if not timed:
        run.fail("Q04", "no launcher could run a trial pw.x job", gate=True)
    dt, name, pre, n = min(timed)
    if n == 1 and ncpu > 1:
        run.warn("Q04", "only the serial launcher works; runs will use one core", observed=f"{ncpu} cores visible")
    else:
        run.passed("Q04", "parallel launcher chosen (fastest of the working MPI trials)",
                   observed=f"{name}, {dt:.1f} s ({ncpu} cores visible)")
    return pre, n


# ------------------------------------------------------------------------- pseudopotentials
UPF_BASE = "https://pseudopotentials.quantum-espresso.org/upf_files/"


def is_upf(path):
    try:
        p = pathlib.Path(path)
        return p.stat().st_size > 5000 and ("<UPF" in p.read_text(errors="ignore")[:4000]
                                            or "<PP_HEADER" in p.read_text(errors="ignore")[:20000])
    except OSError:
        return False


def upf_info(path):
    t = pathlib.Path(path).read_text(errors="ignore")[:40000]
    z = re.search(r'z_valence\s*=\s*"\s*([0-9.Ee+-]+)', t)
    fr = re.search(r'relativistic\s*=\s*"\s*(\w+)', t)
    fn = re.search(r'functional\s*=\s*"\s*([^"]+)"', t)
    f = " ".join(fn.group(1).split()) if fn else None
    # QE writes PBE as its four components (exchange SLA + PBX, correlation PW + PBC)
    is_pbe = bool(f) and (f.upper() == "PBE" or set(f.upper().split()) == {"SLA", "PW", "PBX", "PBC"})
    return dict(z_valence=float(z.group(1)) if z else None, relativistic=fr.group(1) if fr else None,
                functional=f, is_pbe=is_pbe)


def pseudo_manifest(path):
    """{file name: {"sha256": ..., "bytes": ..., "source": ...}} of the pseudopotentials used."""
    m = pathlib.Path(path)
    return json.loads(m.read_text()) if m.is_file() else {}


def get_pseudo(name, pseudo_dir, manifest, tries=6):
    """Return (path, how): the local copy in pseudo_dir, or a download from the Quantum ESPRESSO pseudopotential
    library through a .part file. A file whose SHA-256 differs from the manifest is reported as such in 'how'."""
    dest = pathlib.Path(pseudo_dir) / name
    if dest.is_file() and is_upf(dest):
        if name in manifest and sha256(dest) != manifest[name]["sha256"]:
            return dest, "local, DIFFERS from the manifest"
        return dest, "local" + (" (identical to the manifest)" if name in manifest else "")
    dest.parent.mkdir(parents=True, exist_ok=True)
    import requests
    last = None
    for k in range(tries):
        try:
            r = requests.get(UPF_BASE + name, timeout=120)
            r.raise_for_status()
            part = dest.with_suffix(".UPF.part")
            part.write_bytes(r.content)
            if not is_upf(part):
                part.unlink(missing_ok=True)
                raise ValueError("downloaded file is not a UPF")
            part.replace(dest)
            return dest, "downloaded"
        except Exception as e:                                   # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(5 * (k + 1))
    return None, f"download failed ({last})"


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------- structures
def cell_from_jarvis(atoms):
    """(lattice 3x3 in A, fractional coordinates Nx3, element list) from a JARVIS atoms dict."""
    lat = np.array(atoms["lattice_mat"], float)
    xyz = np.array(atoms["coords"], float)
    frac = np.linalg.solve(lat.T, xyz.T).T if atoms.get("cartesian", False) else xyz
    return lat, np.mod(frac, 1.0), list(atoms["elements"])


def perp_spacing(lat, i):
    j, k = (i + 1) % 3, (i + 2) % 3
    return abs(np.linalg.det(lat)) / np.linalg.norm(np.cross(lat[j], lat[k]))


def vacuum_axes(lat, frac, thresh):
    """Per lattice direction: the widest empty slab (A, measured perpendicular to the planes) and
    whether it is at least thresh. Cyclic, so a slab that straddles the boundary is handled."""
    out = []
    for i in range(3):
        f = np.sort(frac[:, i])
        gaps = np.diff(np.concatenate([f, [f[0] + 1.0]]))
        out.append(float(gaps.max()) * perp_spacing(lat, i))
    return out, [g >= thresh for g in out]


def put_vacuum_last(lat, frac, axis):
    """Cyclic permutation of the lattice vectors (keeps handedness) so the vacuum axis is the third."""
    order = {2: [0, 1, 2], 0: [1, 2, 0], 1: [2, 0, 1]}[axis]
    return lat[order], frac[:, order]


def centre_slab(frac, axis=2):
    """Shift along axis so the middle of the widest empty slab sits at the cell boundary; the slab
    is then contiguous and centred near 0.5."""
    f = np.mod(frac.copy(), 1.0)
    s = np.sort(f[:, axis])
    gaps = np.diff(np.concatenate([s, [s[0] + 1.0]]))
    i = int(np.argmax(gaps))
    mid = (s[i] + gaps[i] / 2.0) % 1.0
    f[:, axis] = np.mod(f[:, axis] - mid, 1.0)
    lo, hi = f[:, axis].min(), f[:, axis].max()
    f[:, axis] = f[:, axis] + (0.5 - (lo + hi) / 2.0)
    return f


def add_vacuum(lat, frac, extra, axis=2):
    """Lengthen the vacuum lattice vector so the perpendicular spacing grows by extra (A), keeping
    every interatomic vector unchanged (pure translation of the slab). frac must be centred."""
    d = perp_spacing(lat, axis)
    s = (d + extra) / d
    lat2 = lat.copy()
    lat2[axis] = lat[axis] * s
    f2 = frac.copy()
    f2[:, axis] = 0.5 + (frac[:, axis] - 0.5) / s
    return lat2, f2


def is_hexagonal_plane(lat, i, j, tol=1e-3):
    a, b = np.linalg.norm(lat[i]), np.linalg.norm(lat[j])
    cosg = np.dot(lat[i], lat[j]) / (a * b)
    return abs(a - b) / a < tol and min(abs(cosg - 0.5), abs(cosg + 0.5)) < 0.01


def kmesh(lat, vac_flags, klen):
    """Gamma-centred mesh, named rule: n_i = ceil(klen / |a_i|), rounded UP to a multiple of 6 for the
    two vectors of a hexagonal plane (Gamma, M and K on the mesh) and to an even number otherwise
    (zone-boundary points on the mesh); 1 along a vacuum direction."""
    n = []
    for i in range(3):
        if vac_flags[i]:
            n.append(1)
            continue
        m = max(1, math.ceil(klen / np.linalg.norm(lat[i])))
        others = [j for j in range(3) if j != i and not vac_flags[j]]
        hexa = any(is_hexagonal_plane(lat, i, j) for j in others)
        step = 6 if hexa else 2
        n.append(int(math.ceil(m / step) * step))
    return n


# ------------------------------------------------------------------------- pw.x input
def pw_input(*, calc, lat, frac, elements, species, pseudo_dir, outdir, ecut, dual, kpts, input_dft,
             nbnd=None, nspin=1, smearing=None, start_mag=None, tot_mag=None, soc=False, conv_thr=1e-8, mixing_beta=0.3,
             mixing_mode="plain", diago="david", prefix="j01", maxstep=300, nosym=False):
    """species: dict element -> (mass, upf filename). Returns the input text.
    nosym: crystal symmetry not used (the full k mesh, reduced by time reversal only). The keyword is written only
    when True, so that inputs without it are unchanged."""
    els = [e for e in dict.fromkeys(elements)]
    sysl = [f"  ibrav = 0", f"  nat = {len(elements)}", f"  ntyp = {len(els)}",
            f"  ecutwfc = {float(ecut):.4f}", f"  ecutrho = {float(ecut * dual):.4f}",
            f"  input_dft = '{input_dft}'"]
    if nosym:
        sysl.append("  nosym = .true.")
    if soc:
        sysl += ["  noncolin = .true.", "  lspinorb = .true.", "  occupations = 'fixed'"]
    elif nspin == 2:
        sysl.append("  nspin = 2")
        if tot_mag is not None:          # fixed occupations, total moment constrained (two Fermi levels)
            sysl += ["  occupations = 'fixed'", f"  tot_magnetization = {float(tot_mag):.1f}"]
        else:
            sysl += ["  occupations = 'smearing'", f"  smearing = '{smearing[0]}'", f"  degauss = {smearing[1]:.5f}"]
        for i, e in enumerate(els, 1):   # alternate signs by species, so the start breaks spin symmetry
            m = start_mag[i - 1] if isinstance(start_mag, (list, tuple)) else start_mag * (1 if i % 2 else -1)
            sysl.append(f"  starting_magnetization({i}) = {m:.3f}")
    else:
        sysl += ["  nspin = 1", "  occupations = 'fixed'"]
    if nbnd:
        sysl.append(f"  nbnd = {int(nbnd)}")
    el = [f"  conv_thr = {conv_thr:.1e}", f"  mixing_beta = {mixing_beta}", f"  mixing_mode = '{mixing_mode}'",
          f"  electron_maxstep = {maxstep}", f"  diagonalization = '{diago}'"]
    if calc == "nscf":
        el.append("  diago_full_acc = .true.")
    txt = ["&CONTROL", f"  calculation = '{calc}'", f"  prefix = '{prefix}'", f"  outdir = '{outdir}'",
           f"  pseudo_dir = '{pseudo_dir}'", "  verbosity = 'high'", "  disk_io = 'low'", "/",
           "&SYSTEM", *sysl, "/", "&ELECTRONS", *el, "/", "ATOMIC_SPECIES"]
    for e in els:
        mass, upf = species[e]
        txt.append(f"  {e} {mass:.4f} {upf}")
    txt.append("CELL_PARAMETERS angstrom")
    for v in lat:
        txt.append("  " + " ".join(f"{x:16.10f}" for x in v))
    txt.append("ATOMIC_POSITIONS crystal")
    for e, f in zip(elements, frac):
        txt.append(f"  {e} " + " ".join(f"{x:14.10f}" for x in f))
    txt.append("K_POINTS automatic")
    txt.append("  " + " ".join(str(int(k)) for k in kpts) + " 0 0 0")
    return "\n".join(txt) + "\n"


# ------------------------------------------------------------------------- run and parse
def tail(txt, n=40):
    return "\n".join(txt.splitlines()[-n:])


CRASH_MARK = "\n%%%%%% CRASH file written by pw.x %%%%%%\n"


def run_pw(bindir, launcher, fin, fout, timeout):
    """Run pw.x on fin in the folder of fin. pw.x writes the message of a fatal error (errore) to a file named CRASH
    in its working directory, and often not to its output. The CRASH file is appended to fout after CRASH_MARK, so
    the reason is kept with the job, and then removed so the next call starts clean."""
    t0 = time.time()
    wd = pathlib.Path(fin).parent
    crash = wd / "CRASH"
    crash.unlink(missing_ok=True)
    try:
        rc, _ = sh(f'{launcher} "{bindir / "pw.x"}" -in "{fin}" > "{fout}" 2>&1', timeout=timeout, env=base_env(),
                   cwd=str(wd))
    except subprocess.TimeoutExpired:
        rc = -9
    if crash.is_file():
        with open(fout, "a") as fh:
            fh.write(CRASH_MARK + crash.read_text(errors="ignore"))
        crash.unlink(missing_ok=True)
    txt = pathlib.Path(fout).read_text(errors="ignore") if pathlib.Path(fout).is_file() else ""
    return rc, txt, time.time() - t0


def crash_reason(txt):
    """The routine and message of a pw.x fatal error, from the CRASH text appended by run_pw or from the output
    itself ('Error in routine X (n):' followed by the message line). None if there is none.
    QE 7.6 CRASH format (seen locally on the JVASP-27958 120 Ry abort):  'from sym_rho_init_shell : error #  3'
    followed by the message line 'lone vector'."""
    for pat in (r"from\s+(\S+)\s*:\s*error\s*#\s*(-?\d+)\s*\n\s*(.+)",
                r"Error in routine\s+(\S+)\s*\((-?\d+)\):\s*\n\s*(.+)"):
        m = re.search(pat, txt)
        if m:
            return f"{m.group(1)} (error {m.group(2)}): {m.group(3).strip()}"
    return None


def read_xml(outdir, prefix="j01"):
    """Eigenvalues (eV) [k][band], occupations, k weights, k coordinates, electron count, magnetisation,
    Fermi/HOMO data from prefix.save/data-file-schema.xml."""
    p = pathlib.Path(outdir) / f"{prefix}.save" / "data-file-schema.xml"
    root = ET.parse(p).getroot()
    out = root.find("output")
    bs = out.find("band_structure")
    lsda = (bs.findtext("lsda") or "false").strip() == "true"
    noncolin = (bs.findtext("noncolin") or "false").strip() == "true"
    nelec = float(bs.findtext("nelec"))
    nb = bs.find("nbnd")
    nbnd = int(nb.text) if nb is not None else int(bs.findtext("nbnd_up"))
    eig, occ, w, kc = [], [], [], []
    for ks in bs.findall("ks_energies"):
        kp = ks.find("k_point")
        w.append(float(kp.get("weight")))
        kc.append([float(x) for x in kp.text.split()])
        eig.append([float(x) * HA for x in ks.find("eigenvalues").text.split()])
        occ.append([float(x) for x in ks.find("occupations").text.split()])
    mag = out.find("magnetization")
    res = dict(lsda=lsda, noncolin=noncolin, nelec=nelec, nbnd=nbnd, eig=eig, occ=occ, weights=w, kpts=kc)
    if mag is not None:
        res["mag_total"] = float(mag.findtext("total")) if mag.findtext("total") else None
        res["mag_absolute"] = float(mag.findtext("absolute")) if mag.findtext("absolute") else None
    ho = bs.findtext("highestOccupiedLevel")
    lu = bs.findtext("lowestUnoccupiedLevel")
    res["homo_xml"] = float(ho) * HA if ho else None
    res["lumo_xml"] = float(lu) * HA if lu else None
    en = out.find("total_energy")
    res["etot_ry"] = float(en.findtext("etot")) * 2.0 if en is not None and en.findtext("etot") else None
    return res


def edges(x, n_cb=6):
    """Band edges of a closed-shell run. nocc = nelec/2 (nspin=1) or nelec (noncollinear).
    Returns dict with vbm, cbm (eV), gap, k indices (1-based, pw.x order) and band indices (1-based),
    and the conduction ladder (minima over k of the lowest n_cb empty bands, relative to the VBM)."""
    per = 1 if x["noncolin"] else 2
    if abs(x["nelec"] / per - round(x["nelec"] / per)) > 1e-6:
        return dict(error=f"{x['nelec']} electrons do not fill bands of occupancy {per}: open shell")
    nocc = int(round(x["nelec"] / per))
    E = np.array(x["eig"])                    # nk x nbnd
    if E.shape[1] <= nocc:
        return dict(error=f"no empty band (nbnd {E.shape[1]}, occupied {nocc})")
    kv = int(np.argmax(E[:, nocc - 1]))
    kc = int(np.argmin(E[:, nocc]))
    vbm, cbm = float(E[kv, nocc - 1]), float(E[kc, nocc])
    lad = [float(E[:, nocc + i].min() - vbm) for i in range(min(n_cb, E.shape[1] - nocc))]
    return dict(nocc=nocc, vbm=vbm, cbm=cbm, gap=cbm - vbm, k_vbm=kv + 1, k_cbm=kc + 1, band_vbm=nocc,
                band_cbm=nocc + 1, k_vbm_frac=x["kpts"][kv], k_cbm_frac=x["kpts"][kc], ladder=lad,
                direct=bool(kv == kc))


# ------------------------------------------------------------------------- pp.x and cube files
def pp_cube(bindir, launcher, outdir, workdir, tag, plot_num, kpoint=None, kband=None, prefix="j01", timeout=7200):
    d = pathlib.Path(workdir)
    d.mkdir(parents=True, exist_ok=True)
    extra = ""
    if plot_num == 7:
        extra = f"  kpoint(1) = {kpoint}\n  kband(1) = {kband}\n  lsign = .false.\n"
    fin, fout, cube = d / f"pp_{tag}.in", d / f"pp_{tag}.out", d / f"{tag}.cube"
    fin.write_text(f"&INPUTPP\n  prefix = '{prefix}'\n  outdir = '{outdir}'\n  filplot = '{d / (tag + '.dat')}'\n"
                   f"  plot_num = {plot_num}\n{extra}/\n&PLOT\n  iflag = 3\n  output_format = 6\n"
                   f"  fileout = '{cube}'\n  nfile = 1\n  filepp(1) = '{d / (tag + '.dat')}'\n  weight(1) = 1.0\n/\n")
    try:
        rc, _ = sh(f'{launcher} "{bindir / "pp.x"}" -in "{fin}" > "{fout}" 2>&1', timeout=timeout, env=base_env())
    except subprocess.TimeoutExpired:
        rc = -9
    txt = fout.read_text(errors="ignore") if fout.is_file() else ""
    if not cube.is_file():
        return None, txt
    data = read_cube(cube)
    for f in (cube, d / (tag + ".dat")):
        f.unlink(missing_ok=True)
    return data, txt


def read_cube(path):
    """Gaussian cube -> (values[n1,n2,n3], lattice vectors of the grid cell in bohr)."""
    with open(path) as fh:
        fh.readline(); fh.readline()
        nat = int(fh.readline().split()[0])
        n, vec = [], []
        for _ in range(3):
            p = fh.readline().split()
            n.append(int(p[0]))
            vec.append([float(x) for x in p[1:4]])
        for _ in range(abs(nat)):
            fh.readline()
        vals = np.array(fh.read().split(), float)
    vals = vals[: n[0] * n[1] * n[2]].reshape(n)
    return dict(values=vals, n=n, step_bohr=np.array(vec))


def planar_profile(cube, axis=2):
    """Average over the planes of constant fractional coordinate along axis. Returns (z in A from
    the cell origin, measured perpendicular to the planes, profile)."""
    v = cube["values"]
    other = tuple(i for i in range(3) if i != axis)
    prof = v.mean(axis=other)
    cell = cube["step_bohr"] * np.array(cube["n"])[:, None] * BOHR    # A
    d = perp_spacing(cell, axis)
    z = np.arange(len(prof)) * d / len(prof)
    return z, prof, d


def outside_fraction(z, prof, d, zmin, zmax, margins):
    """Share of a planar-averaged density lying farther than margin (A) from the outermost nuclei."""
    tot = prof.sum()
    out = {}
    for m in margins:
        inside = (z >= zmin - m) & (z <= zmax + m)
        out[m] = float(1.0 - prof[inside].sum() / tot) if tot > 0 else float("nan")
    return out


def vacuum_level(z, pot_ev, d, zmin, zmax, window=1.0):
    """Electrostatic potential (eV) averaged over +-window A around the mid-point of the vacuum, and
    its variation over +-2*window (flatness)."""
    mid = (zmax + (zmin + d)) / 2.0 % d
    dist = np.abs((z - mid + d / 2) % d - d / 2)
    core = pot_ev[dist <= window]
    wide = pot_ev[dist <= 2 * window]
    return float(core.mean()), float(wide.max() - wide.min())


def gz_copy(src, dst):
    dst = pathlib.Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as a, gzip.open(dst, "wb") as b:
        shutil.copyfileobj(a, b)


def jdump(obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    return json.dumps(obj, indent=1, default=conv)
