from __future__ import annotations
import numpy as np

__all__ = [
    "robust_std",
    "snr_percentile",
]


def robust_std(x: np.ndarray) -> float:
    """Robust standard deviation via MAD.

    Uses 1.4826 * median(|x - median(x)|). Ignores NaNs.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 0.0
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return float(1.4826 * mad)


def snr_percentile(
    img: np.ndarray,
    signal_pct: float = 95.0,
    background_pct: float = 50.0,
    eps: float = 1e-12,
) -> float:
    """Compute a robust SNR estimate from a single image.

    Heuristic, data-driven estimate intended for microscopy images with bright
    sparse structures on a darker background:

    - Signal region: pixels above the ``signal_pct`` percentile.
    - Background/noise region: pixels below the ``background_pct`` percentile.
    - SNR = (mean(signal) - mean(background)) / robust_std(background).

    NaNs/Infs are ignored. If regions are too small, falls back to the full
    image statistics to remain stable.
    """
    arr = np.asarray(img, dtype=float)
    # Flatten and mask invalids
    x = arr.ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")

    try:
        hi = np.nanpercentile(x, signal_pct)
        lo = np.nanpercentile(x, background_pct)
    except Exception:
        # Degenerate distribution
        mu = float(np.nanmean(x))
        sd = float(np.nanstd(x))
        return (mu / (sd + eps)) if sd > 0 else float("nan")

    sig = x[x >= hi]
    bg = x[x <= lo]

    # If too few samples, relax thresholds
    if sig.size < max(16, x.size // 500):
        sig = x[x >= np.nanpercentile(x, 90.0)]
    if bg.size < max(16, x.size // 500):
        bg = x[x <= np.nanpercentile(x, 60.0)]

    if sig.size == 0 or bg.size == 0:
        # Fallback to global stats
        mu = float(np.nanmean(x))
        sd = float(np.nanstd(x))
        return (mu / (sd + eps)) if sd > 0 else float("nan")

    mu_s = float(np.nanmean(sig))
    mu_b = float(np.nanmean(bg))
    sd_b = robust_std(bg)
    return float((mu_s - mu_b) / (sd_b + eps))

