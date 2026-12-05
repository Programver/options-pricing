"""
Thin Python bridge to the C++ pricing engine.

* `ensure_engine()` compiles the binary on demand (and recompiles when any
  C++ source is newer than the binary).
* `run_engine(...)` passes every input on the command line and parses the
  engine's JSON output, so concurrent users never share heston_params.txt.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = ["main.cpp", "PayOff.cpp", "BlackScholes.cpp", "BinomialTree.cpp",
           "HestonMonteCarlo.cpp", "HestonFDM.cpp", "Greeks.cpp"]
HEADERS = ["PayOff.h", "BlackScholes.h", "BinomialTree.h", "HestonMonteCarlo.h", "HestonFDM.h", "Greeks.h"]
BINARY = ROOT / ("pricer.exe" if os.name == "nt" else "pricer")


class EngineError(RuntimeError):
    pass


def _needs_build():
    if not BINARY.exists():
        return True
    built = BINARY.stat().st_mtime
    return any((ROOT / f).stat().st_mtime > built for f in SOURCES + HEADERS)


def ensure_engine(force=False):
    """Compile the engine if needed. Returns the binary path."""
    if not force and not _needs_build():
        return BINARY
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise EngineError(
            "No C++ compiler found. Install g++ (e.g. `apt-get install build-essential`) "
            "or compile the engine manually as described in the README."
        )
    cmd = [compiler, "-std=c++11", "-O2", "-pthread", *SOURCES, "-o", str(BINARY)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise EngineError("Engine compilation failed:\n" + proc.stderr[-4000:])
    return BINARY


def run_engine(*, S0, r, kappa, theta, sigma, rho, v0, strike, T, option_type="put",
               mc_paths=100_000, mc_steps=30, tree_steps=1000,
               ns=100, nv=50, nt=5000, smax_mult=2.0, vmax=1.0,
               greeks=True, timeout=600):
    """Price one contract across every model. Returns the parsed JSON dict."""
    binary = ensure_engine()
    args = {
        "type": option_type, "S0": S0, "r": r, "kappa": kappa, "theta": theta,
        "sigma": sigma, "rho": rho, "v0": v0, "strike": strike, "T": T,
        "mc-paths": int(mc_paths), "mc-steps": int(mc_steps), "tree-steps": int(tree_steps),
        "ns": int(ns), "nv": int(nv), "nt": int(nt), "smax-mult": smax_mult, "vmax": vmax,
    }
    cmd = [str(binary), "--json"]
    for k, v in args.items():
        cmd += [f"--{k}", repr(float(v)) if isinstance(v, float) else str(v)]
    if not greeks:
        cmd.append("--no-greeks")
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise EngineError(f"The engine did not finish within {timeout}s. Reduce the grid or path counts.") from exc
    if proc.returncode != 0:
        raise EngineError((proc.stderr or proc.stdout or "Engine failed").strip())
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise EngineError("Could not parse engine output:\n" + proc.stdout[-2000:]) from exc


def read_params_file(path=ROOT / "heston_params.txt"):
    """Read heston_params.txt -> dict, or None when missing/invalid."""
    try:
        vals = [float(x) for x in Path(path).read_text().split()]
    except (OSError, ValueError):
        return None
    if len(vals) < 7:
        return None
    return dict(zip(("kappa", "theta", "sigma", "rho", "v0", "S0", "r"), vals[:7]))
