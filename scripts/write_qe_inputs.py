"""Write the pw.x input of every job in qe_recalculations/results/qe_jobs.csv and verify it.

The inputs are rebuilt from the JARVIS structures (dft_2d and dft_3d, figshare 38521268 and 64391379) and the recorded
settings by the functions that started the calculations. Each job record stores a SHA-256 prefix of its scf input, its job
settings, the SHA-256 of its pseudopotentials and the Quantum ESPRESSO version; the hash is recomputed here and must be
equal. The nscf inputs follow from the scf input, the recorded number of bands and the recorded diagonaliser. Where the
record does not name the diagonaliser of the repeat with more bands (inputs.csv, "not recorded"), that of the first nscf is
written; the diagonaliser does not enter the converged eigenvalues.

    python scripts/write_qe_inputs.py            writes qe_recalculations/inputs/<job>/*.in and inputs.csv
"""
import json
import math
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gapaudit import qe as Q                                            # noqa: E402
from gapaudit import step05_qe_recalculation as S5                      # noqa: E402
from gapaudit.env import Run, project_root                              # noqa: E402
from gapaudit.step01_screening_criterion import read_2d                 # noqa: E402
from gapaudit.step02_structure_match import load_dft3d                  # noqa: E402

MIXING = [dict(mixing_beta=0.3, mixing_mode="plain", diago="david"),
          dict(mixing_beta=0.2, mixing_mode="local-TF", diago="david"),
          dict(mixing_beta=0.1, mixing_mode="local-TF", diago="cg")]


class Structures:
    """The part of the step 05 context that build_structure needs."""

    def __init__(self, structs):
        self.structs = structs


def job_of(r):
    """The job dictionary that step 05 hashed, from one row of qe_jobs.csv."""
    job = dict(id=r.id, jid=r.jid, side=r.side, xc=r.xc, ecut=float(r.ecut), vac_extra=float(r.vac_extra), kind=r.kind,
               pp=bool(r.pp))
    if pd.notna(r.dual):
        job["dual"] = int(r.dual)
    if str(r.nosym) == "True":
        job["nosym"] = True
    if r.kind == "spin":
        job["tot_mag"] = int(r.tot_mag)
    return job


def main(override_root=None):
    proj = project_root(override_root)
    with Run(proj, "qe_inputs", "pw.x inputs") as run:
        run.stage("1. job records, pseudopotential checksums and structures")
        jobs = pd.read_csv(run.read(proj / "qe_recalculations/results/qe_jobs.csv", "I01"))
        sha = {k: v["sha256"] for k, v in json.loads(run.read(proj / S5.PSEUDO_MANIFEST, "I02").read_text()).items()}
        d2 = read_2d(proj)
        d3, _ = load_dft3d(proj, run)
        structs = {**dict(zip(d3["jid"], d3["atoms"])), **dict(zip(d2["jid"], d2["atoms"]))}
        ctx = Structures(structs)

        run.stage("2. inputs")
        rows = []
        for r in jobs.itertuples():
            job = job_of(r)
            st, why = S5.build_structure(ctx, job["jid"], job["side"], job["vac_extra"])
            if st is None:
                run.fail("Q01", f"{job['id']}: {why}", gate=True)
            upf = json.loads(r.upf)
            species = {e: (S5.atomic_mass(e), upf[e]) for e in dict.fromkeys(st["els"])}
            common = dict(lat=st["lat"], frac=st["frac"], elements=st["els"], species=species, pseudo_dir="./pseudo",
                          outdir="./tmp", ecut=job["ecut"], dual=job.get("dual", S5.DUAL), kpts=st["k"], input_dft=job["xc"])
            if job["kind"] == "spin":
                common.update(nspin=2, tot_mag=job["tot_mag"], start_mag=S5.START_MAG)
            if job["kind"] == "soc":
                common.update(soc=True)
            if job.get("nosym"):
                common.update(nosym=True)
            h = S5.job_hash([Q.pw_input(calc="scf", **common),
                             json.dumps({k: job[k] for k in sorted(job) if k != "id"}, default=str),
                             json.dumps({e: sha[upf[e]] for e in species}, sort_keys=True)])
            if pd.notna(r.nosym_retry):
                common.update(nosym=True)          # the run that finished; see the README of qe_recalculations
            ok = r.status == "ok"
            d = proj / "qe_recalculations/inputs" / job["id"]
            d.mkdir(parents=True, exist_ok=True)
            if ok:
                k = int(str(r.scf_attempt).split(":")[0]) - 1
                (d / "scf.in").write_text(Q.pw_input(calc="scf", **common, **MIXING[k]))
            else:
                for k, mx in enumerate(MIXING):
                    (d / f"scf_attempt{k + 1}.in").write_text(Q.pw_input(calc="scf", **common, **mx))
            more = ""
            if ok and job["kind"] != "spin":
                per = 1 if job["kind"] == "soc" else 2
                nocc = int(round(r.nelec / per))
                first = nocc + max(S5.NBND_MIN_EXTRA * (2 if per == 1 else 1), math.ceil(S5.NBND_FRAC * nocc))
                (d / "nscf.in").write_text(Q.pw_input(calc="nscf", nbnd=first, diago=r.nscf_diagonaliser, **common))
                rc = json.loads(r.nscf_recheck) if isinstance(r.nscf_recheck, str) else {}
                if rc:
                    more = rc.get("diagonaliser") or "not recorded"
                    (d / "nscf_more_bands.in").write_text(Q.pw_input(
                        calc="nscf", nbnd=int(rc["nbnd"]), diago=rc.get("diagonaliser") or r.nscf_diagonaliser, **common))
                want = first + max(8, math.ceil(0.25 * first)) if rc else first
                if int(r.nbnd) != want:
                    run.fail("Q02", f"{job['id']}: recorded nbnd {int(r.nbnd)}, expected {want}")
            rows.append(dict(job=job["id"], status=r.status, recorded_hash=r.hash, recomputed_hash=h, match=h == r.hash,
                             nosym_rerun=pd.notna(r.nosym_retry), more_bands_diagonaliser=more))
        T = pd.DataFrame(rows)
        run.check("Q03", "every recomputed hash equals the one stored with the job", bool(T.match.all()),
                  observed=f"{int(T.match.sum())} of {len(T)}", expected=len(T))
        T.to_csv(proj / "qe_recalculations/inputs/inputs.csv", index=False)
        T.to_csv(run.out / "inputs.csv", index=False)
    return run


if __name__ == "__main__":
    sys.exit(0 if main().status == "COMPLETED" else 1)
