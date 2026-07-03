"""Advanced publication figures for the PCVP paper.

This script produces four figures that go *beyond* the basic noise-sweep /
runtime / resolution-sweep / score-map plots already in the repo:

  1. ``operating-domain``  — 2D ``P(err < 1 px)`` heatmap over the
        (dBW, RE) plane, one subplot per method.  Communicates each
        estimator's "success envelope" at a glance.

  2. ``cdf``               — empirical cumulative-distribution functions
        of per-record q error at a few representative dBW levels.
        Reveals the bimodal "catastrophic failure" tail that boxplots
        obscure.

  3. ``crlb``              — RMSE-vs-dBW with the Rife-Boorstyn
        sinusoid-frequency CRLB drawn as a reference floor.  Shows
        PCVP approaching the information-theoretic bound while PCA /
        COR / FlexSIM hit failure cliffs.

  4. ``psnr``              — reconstruction PSNR vs dBW at fixed RE.
        Bridges from "q accuracy" to "image quality the user cares
        about" via CORA-Recon on each method's q_est.

Figures 1 and 4 require *new* sweeps (cached to JSON; pass ``--force``
to recompute).  Figures 2 and 3 reuse the existing
``runs/noise_sweep_128_dbw10-50.json``.

Usage
-----

    python scripts/plot_advanced_figures.py operating-domain
    python scripts/plot_advanced_figures.py cdf
    python scripts/plot_advanced_figures.py crlb
    python scripts/plot_advanced_figures.py psnr
    python scripts/plot_advanced_figures.py --all

    # Re-run a sweep that's already cached:
    python scripts/plot_advanced_figures.py operating-domain --force

    # Quick / paper-final pass:
    python scripts/plot_advanced_figures.py operating-domain --seeds 3 --quick
    python scripts/plot_advanced_figures.py operating-domain --seeds 10 --full

Caches live in ``runs/advanced/`` and figures in ``figures/``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack
from vpsim.cora_recon import cora_reconstruct
from baselines import run_baseline


# ============================================================================
# *** EDIT BELOW *** — Style / paths / sweep ranges
# ============================================================================

DEFAULT_NOISE_JSON = os.path.join(_ROOT, "runs", "noise_sweep_128_dbw10-50.json")
ADV_CACHE_DIR      = os.path.join(_ROOT, "runs", "advanced")
OUT_DIR            = os.path.join(_ROOT, "figures")

# Methods to compare (PCVP is highlighted as "ours")
METHODS = ["pcvp", "pca", "cor", "flexsim"]

METHOD_LABEL = {
    "pcvp":    "PCVP (ours)",
    "pca":     "PCA-SIM",
    "cor":     "COR",
    "flexsim": "FlexSIM",
}
METHOD_COLOR = {
    "pcvp":    "#d62728",
    "pca":     "#1f77b4",
    "cor":     "#2ca02c",
    "flexsim": "#7f7f7f",
}

# Sweep ranges -------------------------------------------------------------
DBW_LIST_OPDOMAIN = [10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50]
RE_LIST_OPDOMAIN  = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
DBW_LIST_PSNR     = [16, 20, 24, 28, 32, 36, 40, 44]
RE_PSNR           = 1.6                    # fixed RE for the PSNR sweep

# CDF panel breakpoints — which dBW levels to plot CDFs for
CDF_DBW_PANELS    = [20, 30, 40]

# Image / phantom parameters --------------------------------------------------
SIZE_SWEEP        = 128         # H = W for sweep figures (fast)
SIZE_PSNR         = 128         # the PSNR sweep also uses 128 for speed
PEAK_NORM         = 255.0

BASE_PARAMS = dict(
    dx=135e-9,
    lambda_ex=525e-9, lambda_em=525e-9,
    NA_illum=0.8, NA_det=0.8,
    n_angles=3, n_phases=3,
    Iph=5000.0, contrast=0.9,
    phantom="microtubules",
    add_poisson=False,
    background=0.0,
)

# Plot styling --------------------------------------------------------------
_RC = {
    "font.family":       "DejaVu Sans",
    "font.size":         13,
    "font.weight":       "bold",
    "axes.labelsize":    14,
    "axes.labelweight":  "bold",
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "legend.fontsize":   12,
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "lines.linewidth":   1.6,
    "axes.linewidth":    1.2,
    "axes.edgecolor":    "#000000",
    "axes.spines.top":   True,
    "axes.spines.right": True,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "figure.dpi":        120,
}
EDGE_COLOR = "#000000"

# Success threshold for the operating-domain heatmap
SUCCESS_THRESH_PX = 1.0

# ============================================================================
# *** EDIT ABOVE ***
# ============================================================================


def _setup_rc() -> None:
    plt.rcParams.update(_RC)


def _save_png(fig, name: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, name + ".png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"  wrote {out}")


def _wgn(shape, dBW: float, rng: np.random.Generator) -> np.ndarray:
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def _simulate_one(H: int, W: int, dBW: float, re: float, seed: int
                  ) -> Tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    """Return ``(stack_noisy, meta, q_true (3,2), obj_hw)``."""
    eta = float(re) - 1.0
    p = SimParams(**{**BASE_PARAMS, "H": H, "W": W,
                     "obj_seed": int(seed), "eta": eta})
    stack_clean, meta, _, _, _, _, _, obj = simulate_stack(p)
    peak = float(np.max(np.abs(stack_clean)))
    stack_scaled = stack_clean * (PEAK_NORM / max(peak, 1e-30))
    rng = np.random.default_rng(int(seed) * 1000 + int(dBW))
    stack_noisy = stack_scaled + _wgn(stack_scaled.shape, dBW, rng)

    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    dx = float(meta["dx"]); Hm = int(meta["H"]); Wm = int(meta["W"])
    q_true = np.stack([k * np.sin(th) * Hm * dx, k * np.cos(th) * Wm * dx],
                      axis=-1)
    return stack_noisy, meta, q_true, obj


# ----------------------------------------------------------------------------
# Figure 1 — operating-domain heatmap
# ----------------------------------------------------------------------------

def compute_operating_domain(seeds: int, force: bool = False) -> Dict[str, Any]:
    cache = os.path.join(ADV_CACHE_DIR, "operating_domain.json")
    if (not force) and os.path.exists(cache):
        with open(cache) as f:
            d = json.load(f)
        if int(d["config"]["seeds"]) >= int(seeds):
            print(f"[opdom] using cached  {cache}  (n_seeds_cached="
                  f"{d['config']['seeds']})")
            return d

    print(f"[opdom] sweeping  dBW={DBW_LIST_OPDOMAIN}  RE={RE_LIST_OPDOMAIN}  "
          f"methods={METHODS}  seeds=0..{seeds-1}  H=W={SIZE_SWEEP}")
    success = {m: np.zeros((len(DBW_LIST_OPDOMAIN), len(RE_LIST_OPDOMAIN)),
                           dtype=np.float64)
               for m in METHODS}
    t0 = time.time()
    n_calls = 0
    total = (len(DBW_LIST_OPDOMAIN) * len(RE_LIST_OPDOMAIN)
             * len(METHODS) * seeds)
    for i, dbw in enumerate(DBW_LIST_OPDOMAIN):
        for j, re in enumerate(RE_LIST_OPDOMAIN):
            n_ok = {m: 0 for m in METHODS}
            for seed in range(seeds):
                stack, meta, q_true, _ = _simulate_one(
                    SIZE_SWEEP, SIZE_SWEEP, float(dbw), float(re), seed)
                for m in METHODS:
                    n_calls += 1
                    try:
                        q_est = np.asarray(
                            run_baseline(m, stack, meta), dtype=np.float64)
                        per_dir = np.linalg.norm(q_est - q_true, axis=-1)
                        if np.all(per_dir < SUCCESS_THRESH_PX):
                            n_ok[m] += 1
                    except Exception:
                        pass
                    elapsed = time.time() - t0
                    eta_s = elapsed * (total - n_calls) / max(n_calls, 1)
                    print(f"\r  dBW={dbw:3d} RE={re:.1f}  seed={seed:2d}  "
                          f"{m:8s}  ({n_calls}/{total}  ETA {eta_s:6.0f}s)",
                          end="", flush=True)
            for m in METHODS:
                success[m][i, j] = float(n_ok[m]) / float(seeds)
    print()
    out = {
        "config": {
            "methods":  METHODS,
            "dbw_list": list(DBW_LIST_OPDOMAIN),
            "re_list":  list(RE_LIST_OPDOMAIN),
            "seeds":    int(seeds),
            "H":        SIZE_SWEEP,
            "W":        SIZE_SWEEP,
            "thresh_px": float(SUCCESS_THRESH_PX),
            "elapsed_s": float(time.time() - t0),
        },
        "success": {m: success[m].tolist() for m in METHODS},
    }
    os.makedirs(ADV_CACHE_DIR, exist_ok=True)
    with open(cache, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[opdom] wrote {cache}  ({out['config']['elapsed_s']:.1f}s)")
    return out


def plot_operating_domain(d: Dict[str, Any]) -> None:
    cfg = d["config"]
    dbws = cfg["dbw_list"]; res = cfg["re_list"]
    methods = cfg["methods"]

    _setup_rc()
    fig, axes = plt.subplots(1, len(methods),
                             figsize=(4.0 * len(methods), 4.5),
                             sharey=True, sharex=True)
    if len(methods) == 1:
        axes = [axes]
    # Custom red→white→green to encode "0% red ↔ 100% green"
    cmap = LinearSegmentedColormap.from_list(
        "red_white_green",
        ["#a50026", "#f7f7f7", "#1a9641"], N=256)
    im_handle = None
    for ax, m in zip(axes, methods):
        M = np.asarray(d["success"][m], dtype=np.float64)
        im = ax.imshow(
            M, origin="lower",
            extent=(min(res) - 0.05, max(res) + 0.05,
                    min(dbws) - 2,    max(dbws) + 2),
            cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto",
            interpolation="nearest",
        )
        im_handle = im
        ax.set_xlabel("RE  (eta + 1)")
        ax.set_title(METHOD_LABEL.get(m, m), loc="left")
        ax.set_xticks(res); ax.set_yticks(dbws)
        ax.tick_params(direction="in", top=True, right=True,
                       width=1.2, length=4)
    axes[0].set_ylabel("Gaussian noise  [dBW]")
    if im_handle is not None:
        cbar = fig.colorbar(im_handle, ax=axes, fraction=0.03, pad=0.02,
                            shrink=0.9)
        cbar.set_label(f"P( err < {SUCCESS_THRESH_PX:.0f} px )")
    fig.suptitle(
        f"Operating envelope: success rate over (dBW × RE)   |   "
        f"{cfg['H']}×{cfg['W']} microtubules   |   n = {cfg['seeds']} seeds",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_png(fig, "adv_operating_domain")


# ----------------------------------------------------------------------------
# Figure 2 — CDF of q error
# ----------------------------------------------------------------------------

def plot_cdf(noise_json: str = DEFAULT_NOISE_JSON) -> None:
    if not os.path.exists(noise_json):
        raise SystemExit(f"missing {noise_json} — run scripts/run_noise_sweep.py first")
    with open(noise_json) as f:
        payload = json.load(f)

    # Group: (method, dBW) -> list of err_mean_pix (one per seed × 3 dirs collapsed already)
    from collections import defaultdict
    by_md: Dict[Tuple[str, float], List[float]] = defaultdict(list)
    for r in payload["records"]:
        v = r.get("err_mean_pix", None)
        if v is None or not np.isfinite(v):
            continue
        by_md[(r["method"], float(r["dBW"]))].append(float(v))

    panels_dbw = [d for d in CDF_DBW_PANELS
                  if any((m, d) in by_md for m in METHODS)]
    if not panels_dbw:
        raise SystemExit(f"no records at the panel dBW levels {CDF_DBW_PANELS}")

    _setup_rc()
    fig, axes = plt.subplots(1, len(panels_dbw),
                             figsize=(4.6 * len(panels_dbw), 4.5),
                             sharey=True)
    if len(panels_dbw) == 1:
        axes = [axes]
    for ax, dbw in zip(axes, panels_dbw):
        for m in METHODS:
            vals = sorted(by_md.get((m, float(dbw)), []))
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            arr = np.clip(arr, 1e-4, None)
            ys = np.linspace(1.0 / len(arr), 1.0, len(arr))
            ax.step(arr, ys, where="post",
                    color=METHOD_COLOR[m], label=METHOD_LABEL[m])
        ax.set_xscale("log")
        ax.set_xlabel("q error  [pixels]")
        ax.set_title(f"dBW = {int(dbw)}", loc="left")
        ax.axvline(1.0, color="0.5", linewidth=0.8, linestyle="--", zorder=0)
        ax.grid(True, which="both", alpha=0.25, linestyle=":")
    axes[0].set_ylabel("Empirical CDF")
    axes[0].legend(loc="lower right", framealpha=0.95)
    fig.suptitle(f"q-error CDF at representative noise levels", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_png(fig, "adv_cdf")


# ----------------------------------------------------------------------------
# Figure 3 — CRLB comparison
# ----------------------------------------------------------------------------

def rife_boorstyn_crlb_q_px(
    A: float, sigma: float, N: int, M: int = 9,
) -> float:
    """Rife-Boorstyn CRLB on the **frequency of a sinusoid** in additive
    white Gaussian noise, expressed in pixel units of the centered-FFT.

    For a 1D sinusoid of amplitude ``A`` and noise standard deviation
    ``sigma``, observed over ``N`` samples,

        Var(f_hat) >=  6 · sigma^2 / ( A^2 · (2π)^2 · N · (N^2 - 1) )

    For our 2D × M-frame SIM measurement we extend by N^2 and M (number
    of frames contributing to each q estimate).  This is an
    information-theoretic *lower bound* — no estimator can do better
    than this on the SIM forward model with white Gaussian noise.

    Reference: Rife & Boorstyn, "Single-tone parameter estimation from
    discrete-time observations", IEEE TIT 20(5):591-598, 1974.
    """
    A2     = float(A) ** 2
    s2     = float(sigma) ** 2
    pre    = 6.0 * s2 / max(A2 * (2.0 * np.pi) ** 2, 1e-30)
    factor = float(N) ** 2 * (float(N) ** 2 - 1) * float(M)
    var_q  = pre / max(factor, 1e-30)
    return float(np.sqrt(max(var_q, 0.0)))


def plot_crlb(noise_json: str = DEFAULT_NOISE_JSON) -> None:
    if not os.path.exists(noise_json):
        raise SystemExit(f"missing {noise_json}")
    with open(noise_json) as f:
        payload = json.load(f)

    # Empirical RMSE per (method, dBW)
    from collections import defaultdict
    by_md: Dict[Tuple[str, float], List[float]] = defaultdict(list)
    for r in payload["records"]:
        v = r.get("err_mean_pix", None)
        if v is None or not np.isfinite(v):
            continue
        by_md[(r["method"], float(r["dBW"]))].append(float(v))

    dbws = sorted({d for _, d in by_md.keys()})

    # CRLB: need a representative A_eff (sinusoid amplitude after OTF + contrast)
    # and N, M.  Approximate A_eff = RMS of a noiseless stack (one seed at
    # the same imaging params), and assume "M frames" = 3 phases × 3 dirs = 9.
    H = int(payload.get("config", {}).get("H", 128))
    W = int(payload.get("config", {}).get("W", H))
    stack_clean, _, _, _ = _simulate_one(H, W, dBW=0.0, re=1.85, seed=0)
    # un-do the noise we added: regenerate clean stack to peak-normalised scale
    p = SimParams(**{**BASE_PARAMS, "H": H, "W": W, "obj_seed": 0, "eta": 0.85})
    sc, *_ = simulate_stack(p)
    sc = sc * (PEAK_NORM / float(np.max(np.abs(sc))))
    A_eff = float(np.sqrt(np.mean(sc ** 2)))
    M = 9
    print(f"[crlb] A_eff (RMS of clean stack) = {A_eff:.2f}  on {H}x{W}, M={M}")
    crlb_curve = []
    for dbw in dbws:
        sigma = 10.0 ** (float(dbw) / 20.0)
        crlb_curve.append(rife_boorstyn_crlb_q_px(A_eff, sigma, H, M))

    _setup_rc()
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for m in METHODS:
        ys = [float(np.sqrt(np.mean(np.square(by_md.get((m, d), [np.nan])))))
              for d in dbws]
        ax.plot(dbws, ys, "o-", color=METHOD_COLOR[m],
                label=METHOD_LABEL[m], markeredgecolor=EDGE_COLOR,
                markeredgewidth=0.6)
    ax.plot(dbws, crlb_curve, "--", color="black",
            linewidth=2.0, label="Rife-Boorstyn CRLB")
    ax.set_yscale("log"); ax.set_xlabel("Gaussian noise  [dBW]")
    ax.set_ylabel("Empirical RMSE  [pixels]")
    ax.grid(True, which="both", alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.set_title(f"q-RMSE vs CRLB   |   {H}x{W} microtubules", loc="left")
    fig.tight_layout()
    _save_png(fig, "adv_crlb")


# ----------------------------------------------------------------------------
# Figure 4 — Reconstruction PSNR vs dBW
# ----------------------------------------------------------------------------

def _psnr_recon_vs_obj(recon_2hw: np.ndarray, obj_hw: np.ndarray) -> float:
    """Block-average recon back to H×W then compute PSNR after [0,1]
    rescale of both."""
    h2, w2 = recon_2hw.shape
    h, w   = obj_hw.shape
    if (h2, w2) != (2 * h, 2 * w):
        raise ValueError("recon shape must be 2× obj shape")
    recon_hw = recon_2hw.reshape(h, 2, w, 2).mean(axis=(1, 3))
    def _norm(x):
        lo, hi = float(x.min()), float(x.max())
        return (x - lo) / max(hi - lo, 1e-30)
    g = _norm(obj_hw); r = _norm(recon_hw)
    mse = float(np.mean((r - g) ** 2))
    if mse < 1e-30:
        return 100.0
    return 20.0 * float(np.log10(1.0 / np.sqrt(mse)))


def compute_psnr_sweep(seeds: int, force: bool = False) -> Dict[str, Any]:
    cache = os.path.join(ADV_CACHE_DIR, "psnr_sweep.json")
    if (not force) and os.path.exists(cache):
        with open(cache) as f:
            d = json.load(f)
        if int(d["config"]["seeds"]) >= int(seeds):
            print(f"[psnr ] using cached  {cache}  (n_seeds_cached="
                  f"{d['config']['seeds']})")
            return d

    print(f"[psnr ] sweeping  dBW={DBW_LIST_PSNR}  RE={RE_PSNR}  "
          f"methods={METHODS}  seeds=0..{seeds-1}  H=W={SIZE_PSNR}")
    psnrs = {m: np.full((len(DBW_LIST_PSNR), seeds), np.nan,
                        dtype=np.float64) for m in METHODS}
    t0 = time.time()
    total = len(DBW_LIST_PSNR) * len(METHODS) * seeds
    n = 0
    for i, dbw in enumerate(DBW_LIST_PSNR):
        for seed in range(seeds):
            stack, meta, q_true, obj = _simulate_one(
                SIZE_PSNR, SIZE_PSNR, float(dbw), float(RE_PSNR), seed)
            for m in METHODS:
                n += 1
                try:
                    q_est = np.asarray(
                        run_baseline(m, stack, meta), dtype=np.float64)
                    recon = cora_reconstruct(stack, meta, q_est)
                    psnrs[m][i, seed] = _psnr_recon_vs_obj(recon, obj)
                except Exception:
                    pass
                elapsed = time.time() - t0
                eta_s = elapsed * (total - n) / max(n, 1)
                print(f"\r  dBW={dbw:3d} seed={seed:2d}  {m:8s}  "
                      f"({n}/{total}  ETA {eta_s:6.0f}s)",
                      end="", flush=True)
    print()
    out = {
        "config": {
            "methods":  METHODS,
            "dbw_list": list(DBW_LIST_PSNR),
            "re":       float(RE_PSNR),
            "seeds":    int(seeds),
            "H":        SIZE_PSNR,
            "W":        SIZE_PSNR,
            "elapsed_s": float(time.time() - t0),
        },
        "psnrs": {m: psnrs[m].tolist() for m in METHODS},
    }
    os.makedirs(ADV_CACHE_DIR, exist_ok=True)
    with open(cache, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[psnr ] wrote {cache}  ({out['config']['elapsed_s']:.1f}s)")
    return out


def plot_psnr(d: Dict[str, Any]) -> None:
    cfg = d["config"]; dbws = cfg["dbw_list"]; methods = cfg["methods"]
    _setup_rc()
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for m in methods:
        arr = np.asarray(d["psnrs"][m], dtype=np.float64)
        mean = np.nanmean(arr, axis=1)
        std  = np.nanstd(arr,  axis=1)
        ax.errorbar(dbws, mean, yerr=std, fmt="o-",
                    color=METHOD_COLOR[m], label=METHOD_LABEL[m],
                    linewidth=1.6, markeredgecolor=EDGE_COLOR,
                    markeredgewidth=0.6, capsize=4)
    ax.set_xlabel("Gaussian noise  [dBW]")
    ax.set_ylabel("Reconstruction PSNR  [dB]")
    ax.grid(True, which="both", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.set_title(
        f"CORA-Recon PSNR vs noise   |   RE = {cfg['re']:.1f}, "
        f"{cfg['H']}×{cfg['W']}   |   n = {cfg['seeds']} seeds",
        loc="left",
    )
    fig.tight_layout()
    _save_png(fig, "adv_psnr")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "kind", nargs="?",
        choices=["operating-domain", "cdf", "crlb", "psnr"],
        help="Which figure to produce.  Use --all to do every figure.",
    )
    ap.add_argument("--all", action="store_true",
                    help="Run all four figures.")
    ap.add_argument("--seeds", type=int, default=5,
                    help="Seeds per (method, dBW, RE) cell for the "
                         "operating-domain and PSNR sweeps.  Default 5.")
    ap.add_argument("--force", action="store_true",
                    help="Force recomputing cached sweeps.")
    args = ap.parse_args()

    if (not args.all) and (not args.kind):
        ap.error("provide a 'kind' or --all")

    kinds = ([args.kind] if not args.all
             else ["operating-domain", "cdf", "crlb", "psnr"])

    for k in kinds:
        print(f"=== {k} ===")
        if k == "operating-domain":
            d = compute_operating_domain(seeds=args.seeds, force=args.force)
            plot_operating_domain(d)
        elif k == "cdf":
            plot_cdf()
        elif k == "crlb":
            plot_crlb()
        elif k == "psnr":
            d = compute_psnr_sweep(seeds=args.seeds, force=args.force)
            plot_psnr(d)


if __name__ == "__main__":
    main()
