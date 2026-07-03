"""Physics-constrained variable projection for three-orientation, three-phase SIM."""

from pathlib import Path
from typing import NamedTuple

import numpy as np


class Estimate(NamedTuple):
    q_dy_dx: np.ndarray  # (3, 2), signed Fourier pixels, row then column
    phi_rad: np.ndarray  # (3,), relative to the first pixel, modulo 2*pi
    modulation: np.ndarray  # (3,), effective modulation in the overlap


def circular_otf(n, pixel_size, na, wavelength):
    """Centered detection OTF. Use the same length unit for both distances."""
    if not all(np.isfinite(x) and x > 0 for x in (pixel_size, na, wavelength)):
        raise ValueError("Pixel size, detection NA and emission wavelength must be positive.")
    f = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size))
    pupil = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2) <= na / wavelength
    psf = abs(np.fft.ifft2(np.fft.ifftshift(pupil))) ** 2
    psf /= psf.sum() + 1e-12
    otf = np.fft.fftshift(np.fft.fft2(psf))
    return otf / (otf[n // 2, n // 2].real + 1e-12)


_OFFSETS = np.array(
    [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], dtype=float
)
_EPS = 1e-12


def _quadratic_fit(step):
    y, x = (_OFFSETS * step).T
    return np.linalg.pinv(np.column_stack((y * y, x * x, y * x, y, x, np.ones_like(y))))


class PCVP:
    """Prepare one calibration and reuse it for independent SIM stacks.

    otf is a centered, normalized detection OTF. q_expected is the nominal
    pattern frequency in cycles per field of view. q_band is the search
    half-width in Fourier pixels. Use top_k=3 to refine three distinct peaks.
    """

    def __init__(
        self,
        otf,
        q_expected,
        *,
        q_band=20,
        top_k=1,
        gpu=False,
        mixed=False,
        subtract_background=False,
    ):
        h = np.asarray(otf, dtype=np.complex128)
        if h.ndim != 2 or h.shape[0] != h.shape[1] or len(h) % 2 or len(h) < 64:
            raise ValueError("The OTF must be square, even and at least 64 pixels wide.")
        if not np.isfinite(h).all() or not np.any(h):
            raise ValueError("The OTF must be finite and nonzero.")
        if not np.allclose(h, np.roll(h[::-1, ::-1], (1, 1), (0, 1)).conj()):
            raise ValueError("The OTF must have Hermitian symmetry.")
        if not (0 < q_expected < np.inf and 0 < q_band < np.inf):
            raise ValueError("q_expected and q_band must be positive and finite.")
        if top_k not in (1, 3) or (mixed and not gpu):
            raise ValueError("Use top_k=1 or 3. Mixed precision requires gpu=True.")
        n = self.n = len(h)
        self.k, self.qref = int(top_k), float(q_expected)
        self.mixed = mixed
        self.subtract_background = subtract_background
        xp = np
        if gpu:
            import cupy as xp

            self._init_cuda(xp)
        self.xp = xp

        # The conjugate first orders give equal coherences for real frames.
        # Store the zero and positive orders and fit the latter explicitly.
        phase = np.arange(3) * (2 * np.pi / 3)
        mix = np.column_stack((np.ones(3), np.exp(1j * phase), np.exp(-1j * phase)))
        self.mix = xp.asarray(np.linalg.pinv(mix)[:2, :, None, None])
        self.axis = xp.arange(n)
        self.ramp = self.axis * (-2j * np.pi / n)
        self.fits = [(s, _quadratic_fit(s)) for s in (1.0, 0.5, 0.25)]

        # Mask and weight in centered coordinates. FFTs below use native order.
        axis = np.arange(n) - n // 2
        radius = np.hypot(axis[:, None], axis[None, :])
        mask = abs(h) > 0.05 * abs(h).max()
        base = mask & (radius >= 0.10 * radius[mask].max()) & (radius <= 0.49 * n)
        count = np.fft.ifft2(np.fft.fft2(base).conj() * np.fft.fft2(mask)).real
        overlap = np.rint(np.fft.fftshift(count))
        legal = (overlap >= max(64, round(0.2 * base.sum()))) & (radius <= 0.49 * n)
        legal &= (radius >= max(1.0, self.qref - q_band)) & (radius <= self.qref + q_band)
        if not legal.any():
            raise ValueError("No shift has sufficient overlap within the search annulus.")
        self.legal = xp.asarray(legal)
        denom = abs(h) ** 2 + 0.01 * abs(h).max() ** 2
        self.gain = xp.asarray(np.fft.ifftshift(mask * h.conj() / denom))
        self.w = xp.asarray(np.fft.ifftshift(base * (abs(h) ** 2 / denom)))
        self.fw = xp.fft.fft2(self.w).conj()
        self.fmask = xp.fft.fft2(xp.asarray(np.fft.ifftshift(mask.astype(float))))
        self.w_local = self.w.astype(xp.float32) if mixed else self.w

    def _peaks(self, u, v):
        """Evaluate squared coherence at integer shifts by FFT correlation."""
        xp = self.xp
        fft, ifft = xp.fft.fft2, xp.fft.ifft2
        uv = ifft(fft(self.w * u).conj() * fft(v))
        uu = ifft(fft(self.w * abs(u) ** 2).conj() * self.fmask).real
        vv = ifft(self.fw * fft(abs(v) ** 2)).real
        score = abs(uv) ** 2 / ((xp.maximum(0, uu) + _EPS) * (xp.maximum(0, vv) + _EPS))
        for axis in (-2, -1):
            score = xp.roll(score, -1, axis) + 2 * score + xp.roll(score, 1, axis)
        score = xp.where(self.legal, xp.fft.fftshift(score, axes=(-2, -1)), -xp.inf)
        peaks = []
        for i in range(self.k):
            idx = score.reshape(3, -1).argmax(axis=1)
            peaks.append(idx)
            if i + 1 < self.k:
                dy = self.axis[None, :, None] - (idx // self.n)[:, None, None]
                dx = self.axis[None, None, :] - (idx % self.n)[:, None, None]
                score = xp.where(dy * dy + dx * dx <= 25, -xp.inf, score)
        pos = xp.stack(peaks, axis=1).ravel()
        if xp is not np:
            pos = pos.get()
        return np.column_stack(np.unravel_index(pos, (self.n, self.n))) - self.n // 2

    def _init_cuda(self, cp):
        source = Path(__file__).with_name("refine.cu").read_text(encoding="utf-8")

        def kernels(dtype):
            code = f"typedef {dtype} Real; typedef {dtype}2 Vec;\n" + source
            return cp.RawKernel(code, "shift_all"), cp.RawKernel(code, "project")

        self.full = kernels("double")
        self.local = kernels("float") if self.mixed else self.full

    def _gpu_sums(self, qs, spatial, u, readout):
        cp = self.xp
        shift, project = self.full if readout else self.local
        w = self.w if readout else self.w_local
        n, batch = self.n, qs.shape[0] * qs.shape[1]
        copies = np.int32(batch // 3)
        ramp = cp.exp(cp.asarray(qs)[..., None] * self.ramp).astype(u.dtype, copy=False)
        shifted = cp.empty((batch, n, n), u.dtype)
        shift(
            ((n * n + 255) // 256, batch), (256,), (spatial, ramp, shifted, np.int32(n), copies)
        )
        v = cp.fft.fft2(shifted)
        blocks = (n * n + 1023) // 1024
        partial = cp.empty((5, batch, blocks * 8), cp.float64)
        project((blocks, batch), (256,), (u, v, w, partial, np.int32(n * n), copies))
        return partial.sum(axis=-1).get().reshape(5, *qs.shape[:2])

    def _cpu_sums(self, qs, spatial, u):
        """Weighted energies and cross term after each fractional shift."""
        sums = np.empty((5, *qs.shape[:2]))
        for i, candidates in enumerate(qs):
            angle = i // (len(qs) // 3)
            a = u[angle]
            for j, q in enumerate(candidates):
                ry, rx = np.exp(q[:, None] * self.ramp)
                v = np.fft.fft2(spatial[angle] * (ry[:, None] * rx[None, :]))
                valid = (self.w > 0) & (a != 0) & (v != 0)
                w = self.w * valid
                cross = np.sum(w * a.conj() * v)
                sums[:, i, j] = (
                    np.sum(w * abs(a) ** 2),
                    np.sum(w * abs(v) ** 2),
                    cross.real,
                    cross.imag,
                    valid.sum(),
                )
        return sums

    def _fit(self, qs, spatial, u, readout=False):
        if self.xp is np:
            uu, vv, re, im, count = self._cpu_sums(qs, spatial, u)
        else:
            uu, vv, re, im, count = self._gpu_sums(qs, spatial, u, readout)
        uv = re + 1j * im
        alpha = uv / (uu + _EPS)
        score = 2 * abs(uv) ** 2 / ((uu + _EPS) * (vv + _EPS))
        return np.where((count >= 64) & (uu > _EPS), score, -1e18), alpha

    def estimate(self, stack):
        """Process nine real frames ordered by orientation, then phase."""
        xp, n = self.xp, self.n
        x = np.asarray(stack)
        if x.shape not in ((9, n, n), (3, 3, n, n)) or x.dtype.kind not in "iuf":
            raise ValueError("Expected a real (9, n, n) or (3, 3, n, n) stack.")
        if x.dtype.kind == "f" and not np.isfinite(x).all():
            raise ValueError("Frames must be finite.")
        frames = xp.asarray(x.reshape(3, 3, n, n))
        if self.subtract_background:
            if xp is not np and x.dtype == np.uint16:
                # Interpolate the first percentile from the camera histogram.
                rank = (x.size - 1) * 0.01
                counts = xp.cumsum(xp.bincount(frames.ravel(), minlength=65536))
                lo = (counts > int(rank)).argmax()
                hi = (counts > int(rank) + 1).argmax()
                floor = lo + (hi - lo) * (rank - int(rank))
            else:
                floor = float(np.percentile(x, 1))
            frames = xp.maximum(frames - floor, 0.0)
        bands = xp.fft.fft2((frames[:, None] * self.mix).sum(axis=2))
        u_full = bands[:, 0] * self.gain
        v = bands[:, 1] * self.gain
        seeds = self._peaks(u_full, v).astype(float)
        spatial_full = xp.fft.ifft2(v)
        u = u_full.astype(xp.complex64) if self.mixed else u_full
        spatial = spatial_full.astype(xp.complex64) if self.mixed else spatial_full

        # Fit a concave quadratic to each 3 x 3 neighborhood. If the last
        # fit is unreliable or inferior to a sampled point, use the seed.
        q, best = seeds.copy(), seeds.copy()
        rows = np.arange(len(q))
        best_score = np.full(len(q), -np.inf)
        for h, fit in self.fits:
            grid = q[:, None, :] + h * _OFFSETS
            scores, coeffs = self._fit(grid, spatial, u)
            if h == 1:
                seed_score, seed_alpha = scores[:, 0], coeffs[:, 0]
            j = scores.argmax(axis=1)
            update = scores[rows, j] > best_score
            best[update] = grid[rows, j][update]
            best_score[update] = scores[rows, j][update]
            a, b, c, d, e, _ = fit @ scores.T
            eig = np.hypot(a - b, c)
            hi, lo = a + b + eig, a + b - eig
            ok = (hi < -1e-8) & (abs(lo) < 1e8 * abs(hi))
            det = np.where(ok, 4 * a * b - c * c, 1.0)
            step = np.column_stack((c * e - 2 * b * d, c * d - 2 * a * e)) / det[:, None]
            step *= (0.75 * h / np.maximum(0.75 * h, np.linalg.norm(step, axis=1)))[:, None]
            q = np.where(ok[:, None], q + step, best)
        score, alpha = self._fit(q[:, None, :], spatial, u)
        take = ok & (score[:, 0] >= best_score)
        q = np.where(take[:, None], q, seeds)
        alpha = np.where(take, alpha[:, 0], seed_alpha)
        score = np.where(take, score[:, 0], seed_score)
        score -= 0.5 * ((np.linalg.norm(q, axis=1) - self.qref) / 10.0) ** 2
        win = score.reshape(3, self.k).argmax(axis=1) + np.arange(3) * self.k
        q, alpha = q[win], alpha[win]
        if self.mixed:
            _, coeffs = self._fit(q[:, None, :], spatial_full, u_full, readout=True)
            alpha = coeffs[:, 0]
        if np.any(score[win] <= -1e18) or not np.isfinite(alpha).all():
            raise ValueError("Insufficient signal in the overlap.")
        return Estimate(q, np.angle(alpha) % (2 * np.pi), 2 * abs(alpha))
