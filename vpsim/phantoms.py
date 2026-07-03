from __future__ import annotations
import numpy as np
from typing import Optional, Tuple
from .fft_utils import make_space_grid

def phantom_star(H: int, W: int, dx: float,
                 n_spokes: int = 64,
                 r_outer: Optional[float] = None,
                 r_inner: float = 0.0,
                 soft_edge_px: float = 1.0) -> np.ndarray:
    """
    Siemens star intensity phantom in [0,1].
    Spatial frequency increases ~ 1/r toward center (good for resolution demos).
    """
    X, Y = make_space_grid(H, W, dx)
    R = np.sqrt(X**2 + Y**2)
    TH = np.arctan2(Y, X)

    if r_outer is None:
        r_outer = 0.45 * min(H, W) * dx  # default ring size within FOV

    ring = (R >= r_inner) & (R <= r_outer)

    # Continuous angular stripes: 0.5 * (1 + cos(n*theta)) in ring
    patt = 0.5 * (1.0 + np.cos(n_spokes * TH))

    obj = np.zeros((H, W), dtype=np.float32)
    obj[ring] = patt[ring].astype(np.float32)

    m = obj.max()
    if m > 0:
        obj /= m
    return obj


def _gaussian_kernel(sigma_px: float) -> np.ndarray:
    """Return a normalized 2D Gaussian kernel with radius ~3*sigma."""
    radius = int(np.ceil(3.0 * max(0.5, sigma_px)))
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    K = np.exp(-(xx**2 + yy**2) / (2.0 * sigma_px**2))
    s = K.sum()
    if s > 0:
        K /= s
    return K

def _stamp(img: np.ndarray, kernel: np.ndarray, cy: float, cx: float) -> None:
    """Add kernel centered near (cy, cx) (in pixels). Nearest-pixel placement (fast)."""
    H, W = img.shape
    ky, kx = kernel.shape
    ry, rx = ky // 2, kx // 2
    iy = int(np.round(cy))
    ix = int(np.round(cx))
    y0, y1 = iy - ry, iy + ry + 1
    x0, x1 = ix - rx, ix + rx + 1
    # bounds
    sy0 = max(0, -y0); y0 = max(0, y0)
    sx0 = max(0, -x0); x0 = max(0, x0)
    sy1 = ky - max(0, y1 - H); y1 = min(H, y1)
    sx1 = kx - max(0, x1 - W); x1 = min(W, x1)
    if y0 < y1 and x0 < x1:
        img[y0:y1, x0:x1] += kernel[sy0:sy1, sx0:sx1]

def phantom_microtubules(H: int, W: int, dx: float,
                         n_filaments: int = 60,
                         length_um: float = 5.0,
                         length_jitter_um: float = 2.0,
                         width_nm: float = 70.0,
                         persistence_rad: float = 0.15,
                         step_px: float = 0.5,
                         seed: int = 0) -> np.ndarray:
    """
    Generate a synthetic microtubule network as fluorescent filaments.
    Each filament is a persistent random walk (worm-like chain) rasterized by Gaussian stamping.

    - H, W: image size (pixels)
    - dx: pixel size [m]
    - length_*: in micrometers
    - width_nm: approximate fluorescent width mapped to Gaussian sigma [nm]
    - persistence_rad: per-step turning std (smaller => straighter)
    - step_px: sampling step along centerline [pixels]
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W), dtype=np.float32)

    sigma_px = (max(1e-9, width_nm * 1e-9) / dx) / 2.355 if width_nm > 0 else 0.6
    # FWHM ~ 2.355*sigma; if width_nm is an FWHM-like number, map to sigma.
    sigma_px = max(0.4, float(sigma_px))
    K = _gaussian_kernel(sigma_px)

    # margin to keep kernels inside
    margin = int(np.ceil(3.0 * sigma_px)) + 2

    for _ in range(int(n_filaments)):
        # length in pixels
        L_um = max(0.2, rng.normal(length_um, length_jitter_um))
        L_px = int(max(2, np.round((L_um * 1e-6) / dx / max(1e-6, step_px))))

        # starting point and direction
        y = rng.integers(margin, H - margin)
        x = rng.integers(margin, W - margin)
        theta = rng.uniform(0, 2*np.pi)

        for _step in range(L_px):
            # stamp Gaussian at current position
            _stamp(img, K, y, x)

            # update position
            y += step_px * np.sin(theta)
            x += step_px * np.cos(theta)

            # reflect from borders
            if y < margin:
                y = margin; theta = -theta
            if y > H - margin - 1:
                y = H - margin - 1; theta = -theta
            if x < margin:
                x = margin; theta = np.pi - theta
            if x > W - margin - 1:
                x = W - margin - 1; theta = np.pi - theta

            # update direction (persistent random walk)
            theta += rng.normal(0.0, persistence_rad)

    # normalize to [0,1]
    m = img.max()
    if m > 0:
        img /= m
    return img
