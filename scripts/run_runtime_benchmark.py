"""Per-call runtime benchmark for the 4 active wavevector estimators.

For each method in [PCVP, COR, PCA, FlexSIM]:
  for seed in range(N_SEEDS=50):
    generate a noisy 256x256 microtubules SIM stack at dBW=16
    time ``run_baseline(method, stack, meta)`` end-to-end via
    :func:`time.perf_counter` (wall-clock seconds per call)

The timed call is exactly the public dispatcher path each method uses in
the regular noise / resolution sweeps; it includes the per-call pupil-OTF
build, band demodulation, and (where applicable) any internal Lucy /
edge-fade preprocessing.  No JIT warm-up is needed (all four estimators
are pure NumPy / SciPy), but the first iteration's results are kept for
reproducibility.

Stack generation is deliberately done OUTSIDE the timed region (it would
otherwise be ~1-2s per seed) so the bar reflects pure estimator runtime.

Output:
  runs/runtime_benchmark.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack
from baselines import run_baseline


METHODS = ["pcvp", "cor", "pca", "flexsim"]
N_SEEDS = 50
NOISE_DBW = 16.0
H = W = 256
PEAK_NORMALISATION = 255.0

BASE_PARAMS = dict(
    dx=135e-9,
    lambda_ex=525e-9, lambda_em=525e-9,
    NA_illum=0.8, NA_det=0.8,
    eta=0.85,
    n_angles=3, n_phases=3,
    Iph=5000.0, contrast=0.9,
    phantom="microtubules",
    add_poisson=False,
    background=0.0,
)


def wgn(shape, dBW: float, rng: np.random.Generator) -> np.ndarray:
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def main() -> None:
    print(f"[runtime] preparing {N_SEEDS} noisy {H}x{W} stacks at dBW={NOISE_DBW} ...",
          flush=True)
    stacks: List[np.ndarray] = []
    metas:  List[Dict[str, Any]] = []
    t_prep0 = time.perf_counter()
    for seed in range(N_SEEDS):
        p = SimParams(**{**BASE_PARAMS, "H": H, "W": W, "obj_seed": int(seed)})
        stack_clean, meta, *_ = simulate_stack(p)
        peak = float(np.max(np.abs(stack_clean)))
        stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)
        rng = np.random.default_rng(int(seed) * 1000 + int(NOISE_DBW))
        stack_noisy = stack_scaled + wgn(stack_scaled.shape, NOISE_DBW, rng)
        stacks.append(stack_noisy)
        metas.append(meta)
        print(f"\r  prep seed {seed+1:3d}/{N_SEEDS}", end="", flush=True)
    print(f"\n[runtime] prep done in {time.perf_counter() - t_prep0:.1f}s.\n",
          flush=True)

    # Time each method on each pre-prepared stack
    results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in METHODS}
    for m in METHODS:
        print(f"[runtime] timing  {m:10s}  ...", flush=True)
        for seed in range(N_SEEDS):
            t0 = time.perf_counter()
            try:
                _q = run_baseline(m, stacks[seed], metas[seed])
                status = "ok"
                err_msg = None
            except Exception as e:
                status = "error"
                err_msg = str(e)
            dt = time.perf_counter() - t0
            rec = {"seed": int(seed), "elapsed_s": float(dt), "status": status}
            if err_msg is not None:
                rec["error"] = err_msg
            results[m].append(rec)
            print(f"\r  {m:10s}  seed {seed+1:3d}/{N_SEEDS}  {dt:6.3f}s",
                  end="", flush=True)
        times_ok = np.asarray(
            [r["elapsed_s"] for r in results[m] if r["status"] == "ok"],
            dtype=np.float64,
        )
        print(
            f"\n  {m:10s}  N_ok={len(times_ok)}/{N_SEEDS}  "
            f"mean={times_ok.mean():.3f}s  std={times_ok.std():.3f}s  "
            f"median={np.median(times_ok):.3f}s  "
            f"min={times_ok.min():.3f}s  max={times_ok.max():.3f}s",
            flush=True,
        )

    out_payload = {
        "config": {
            "methods":     METHODS,
            "n_seeds":     N_SEEDS,
            "noise_dBW":   NOISE_DBW,
            "H":           H, "W": W,
            "base_params": {k: v for k, v in BASE_PARAMS.items()
                            if not isinstance(v, np.ndarray)},
        },
        "results": results,
    }
    out_path = os.path.join(_ROOT, "runs", "runtime_benchmark.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[runtime] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
