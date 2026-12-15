"""Run one or more steps of the analysis.

    python scripts/run.py tables                  steps 06, 07 and 09: every table and figure (minutes)
    python scripts/run.py 01 02                   single steps by number
    python scripts/run.py audit                   steps 01 to 04 (downloads about 4 GB of JARVIS archives)

Results are written to output/<step>/; the archived results in results/, tables/ and figures/ are never overwritten.
"""
import importlib
import sys

STEPS = {"01": "step01_screening_criterion", "02": "step02_structure_match", "03": "step03_channel_audit",
         "04": "step04_cross_run", "05": "step05_qe_recalculation", "06": "step06_tables_figures",
         "07": "step07_ml_figures", "08": "step08_cutoff_check", "09": "step09_si_tables",
         "10": "step10_conformal_rank"}
GROUPS = {"tables": ["06", "07", "09"], "audit": ["01", "02", "03", "04"]}


def main(args):
    chosen = [s for a in args for s in GROUPS.get(a, [a])]
    if not chosen or any(s not in STEPS for s in chosen):
        print(__doc__)
        print("steps: " + ", ".join(f"{k} ({v[7:]})" for k, v in STEPS.items()))
        return 2
    status = {}
    for s in chosen:
        run = importlib.import_module(f"gapaudit.{STEPS[s]}").main()
        status[s] = getattr(run, "status", "STOPPED AT A GATING CHECK")
    print("\n" + "\n".join(f"step {s}: {v}" for s, v in status.items()))
    return 0 if all(v == "COMPLETED" for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
