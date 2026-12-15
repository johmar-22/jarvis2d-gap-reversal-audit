"""Repository root, run folders, provenance, and the PASS / WARN / FAIL log.

Every step runs inside `with Run(proj, tag, label) as run:`. Each check prints one line

    [step 01] PASS  C03  <what was checked> | observed=... expected=... | source=...

and the run ends with a summary block that lists the inputs with their SHA-256, every WARN
and FAIL, and the counts. Results go to output/<step>/ together with run.log and
provenance.json. A run that stops at a gating check writes no result files; run.status says
how it ended.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import pathlib
import platform
import sys
import time
import traceback

REPO = pathlib.Path(__file__).resolve().parents[2]


class RunStopped(RuntimeError):
    """A gating check failed; the run stops without writing results."""


def project_root(override: str | None = None) -> pathlib.Path:
    """The repository root, or the folder given as override."""
    p = pathlib.Path(override) if override else REPO
    if not (p / "data" / "processed").is_dir():
        raise FileNotFoundError(f"{p} is not the root of this repository (data/processed is missing)")
    return p


def cache_dir(proj) -> pathlib.Path:
    """Folder for downloads and parsed records: .cache/ in the repository, or $GAPAUDIT_CACHE."""
    return pathlib.Path(os.environ.get("GAPAUDIT_CACHE", pathlib.Path(proj) / ".cache"))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt(v):
    if v is None:
        return None
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


class Run:
    def __init__(self, proj: pathlib.Path, tag: str, label: str):
        self.id = tag
        self.label = label
        self.proj = proj
        self._out = proj / "output" / self.id
        self.inputs: dict[str, str] = {}
        self.values: list[tuple[str, str, str]] = []
        self.checks: list[dict] = []
        self.lines: list[str] = []
        self.t0 = time.time()
        self.status = "RUNNING"
        self.result = None

    # ---- context management: the summary and log are written however the run ends ----
    def __enter__(self):
        self.say(f"{self.label}  run_id={self.id}")
        self.say(f"started {_dt.datetime.now().isoformat(timespec='seconds')}  project={self.proj}")
        self.say("versions: " + ", ".join(f"{k} {v}" for k, v in self.versions().items()))
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.status = "FAILED CHECKS" if self.n("FAIL") else "COMPLETED"
        elif exc_type is RunStopped:
            self.status = "STOPPED AT A GATING CHECK"
        else:
            self.status = "CRASHED"
            self._record("FAIL", "X99", f"unhandled {exc_type.__name__}: {exc}", None, None, "traceback below")
            for line in traceback.format_exception(exc_type, exc, tb):
                self.say(line.rstrip())
        self._finish()
        # A gating stop is reported in the summary and is not re-raised; check run.status. Crashes are re-raised.
        return exc_type is RunStopped

    # ---- printing ------------------------------------------------------------------
    def say(self, text=""):
        for line in str(text).splitlines() or [""]:
            print(line)
            self.lines.append(line)

    def stage(self, name):
        self.say("")
        self.say(f"---- {name}   (t = {time.time() - self.t0:.1f} s)")

    # ---- checks --------------------------------------------------------------------
    def _record(self, level, code, msg, observed, expected, source):
        rec = dict(level=level, code=code, msg=msg, observed=_fmt(observed),
                   expected=_fmt(expected), source=source)
        self.checks.append(rec)
        tail = []
        if observed is not None:
            tail.append(f"observed={_fmt(observed)}")
        if expected is not None:
            tail.append(f"expected={_fmt(expected)}")
        if source:
            tail.append(f"source={source}")
        self.say(f"[{self.label}] {level:<4}  {code}  {msg}" + (" | " + " ".join(tail) if tail else ""))

    def info(self, code, msg, observed=None, source=""):
        self._record("INFO", code, msg, observed, None, source)

    def passed(self, code, msg, observed=None, expected=None, source=""):
        self._record("PASS", code, msg, observed, expected, source)

    def warn(self, code, msg, observed=None, expected=None, source=""):
        self._record("WARN", code, msg, observed, expected, source)

    def fail(self, code, msg, observed=None, expected=None, source="", gate=False):
        self._record("FAIL", code, msg, observed, expected, source)
        if gate:
            raise RunStopped(f"{code}: {msg}")

    def check(self, code, msg, ok, observed=None, expected=None, source="", gate=False, soft=False):
        """PASS if ok; otherwise WARN when soft, else FAIL (and stop when gate)."""
        if ok:
            self.passed(code, msg, observed, expected, source)
        elif soft:
            self.warn(code, msg, observed, expected, source)
        else:
            self.fail(code, msg, observed, expected, source, gate=gate)
        return bool(ok)

    def n(self, level):
        return sum(c["level"] == level for c in self.checks)

    # ---- inputs, values, outputs ----------------------------------------------------
    @property
    def out(self) -> pathlib.Path:
        self._out.mkdir(parents=True, exist_ok=True)
        return self._out

    def read(self, path: pathlib.Path, code="I00") -> pathlib.Path:
        path = pathlib.Path(path)
        if not path.is_file():
            self.fail(code, f"required input missing: {path}", gate=True)
        h = sha256(path)
        self.inputs[str(path)] = h
        self.info(code, f"input {path.relative_to(self.proj) if self.proj in path.parents else path}",
                  observed=f"sha256 {h[:16]}  {path.stat().st_size} bytes")
        return path

    def value(self, name, val, source):
        self.values.append((name, repr(val), source))
        return val

    @staticmethod
    def versions():
        import importlib.metadata as md
        v = {"python": platform.python_version()}
        for pkg in ("numpy", "pandas", "pyarrow", "scipy", "pymatgen", "jarvis-tools"):
            try:
                v[pkg] = md.version(pkg)
            except md.PackageNotFoundError:
                v[pkg] = "not installed"
        return v

    def _finish(self):
        elapsed = time.time() - self.t0
        self.say("")
        self.say(f"======== SUMMARY {self.id} ========")
        self.say(f"script   : {self.label}")
        self.say(f"status   : {self.status}   ({elapsed:.1f} s)")
        self.say(f"checks   : PASS {self.n('PASS')}   WARN {self.n('WARN')}   FAIL {self.n('FAIL')}   INFO {self.n('INFO')}")
        self.say(f"versions : " + ", ".join(f"{k} {v}" for k, v in self.versions().items()))
        for p, h in self.inputs.items():
            self.say(f"input    : {h[:16]}  {p}")
        for lvl in ("FAIL", "WARN"):
            for c in (c for c in self.checks if c["level"] == lvl):
                self.say(f"{lvl:<8} : {c['code']}  {c['msg']}"
                         + (f" | observed={c['observed']}" if c["observed"] is not None else "")
                         + (f" expected={c['expected']}" if c["expected"] is not None else ""))
        if self.values:
            self.say("values   :")
            for n_, v, s in self.values:
                self.say(f"  {n_:<52} {v:<28} <- {s}")
        if self._out.exists():
            self.say(f"outputs  : {self._out}")
        else:
            self.say("outputs  : none written (results are written only after all gating checks pass)")
        self.say(f"======== END {self.id} ========")
        try:
            (self.out / "run.log").write_text("\n".join(self.lines) + "\n")
            rec = dict(run_id=self.id, script=self.label, status=self.status, versions=self.versions(),
                       inputs_sha256=self.inputs, checks=self.checks,
                       values=[dict(name=a, value=b, source=c) for a, b, c in self.values])
            (self._out / "provenance.json").write_text(json.dumps(rec, indent=2))
            print(f"log written: {self._out / 'run.log'}")
        except Exception as e:                                           # noqa: BLE001
            print(f"could not write the log file: {e}", file=sys.stderr)
