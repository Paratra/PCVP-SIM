from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple
import math

import numpy as np


ArrayLike = np.ndarray


@dataclass
class OtfProvider:
    na: float
    lambda_nm: float
    cutoff: float
    img_size: int
    cycles_per_micron: float
    sample_lateral: int
    estimate_a_value: float
    max_band: int
    att_strength: float
    att_fwhm: float
    use_attenuation: int
    vals: np.ndarray
    vals_att: np.ndarray
    vals_only_att: np.ndarray
    otf: np.ndarray
    otf_att: np.ndarray
    only_att: np.ndarray


@dataclass
class MatlabParam:
    img_size: int
    microns_per_pixel: float
    cycles_per_micron: float
    na: float
    lambda_nm: float
    cutoff: float
    sample_lateral: int
    nr_bands: int
    nr_dirs: int
    nr_phases: int
    pha_off: float
    fac: np.ndarray
    att_strength: float
    att_fwhm: float
    otf_provider: OtfProvider


@dataclass
class DirectionEstimate:
    px: float
    py: float
    pha_off: float
    k0: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "px": float(self.px),
            "py": float(self.py),
            "pha_off": float(self.pha_off),
            "k0": float(self.k0),
        }


@dataclass
class PeakFit:
    kx: float
    ky: float
    res_phase: float
    res_mag: float


def fft2d(im: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(im))


def ifft2d(spec: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.ifftshift(spec))


def val_ideal_otf(dist: np.ndarray) -> np.ndarray:
    out = np.zeros_like(dist, dtype=np.float64)
    mask = (dist >= 0.0) & (dist <= 1.0)
    if np.any(mask):
        t = np.arccos(dist[mask])
        out[mask] = (1.0 / np.pi) * (2.0 * t - np.sin(2.0 * t))
    return out


def val_attenuation(dist: np.ndarray, strength: float, fwhm: float) -> np.ndarray:
    return 1.0 - strength * np.exp(-(dist**2) / ((0.5 * fwhm) ** 2))


def val_attenuation_notch(dist: np.ndarray, fwhm: float) -> np.ndarray:
    return 1.0 - np.exp(-(dist**4) / (2.0 * (fwhm**4)))


def _build_otf_vals(
    sample_lateral: int,
    cycles_per_micron: float,
    estimate_a_value: float,
    att_strength: float,
    att_fwhm: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    vals = np.zeros(sample_lateral, dtype=np.float64)
    vals_att = np.zeros(sample_lateral, dtype=np.float64)
    vals_only_att = np.zeros(sample_lateral, dtype=np.float64)
    for i in range(sample_lateral):
        v = abs(i) / sample_lateral
        vals[i] = val_ideal_otf(np.array([v], dtype=np.float64))[0] * (estimate_a_value**v)
    for i in range(sample_lateral):
        dist = abs(i) * cycles_per_micron
        vals_only_att[i] = val_attenuation(np.array([dist], dtype=np.float64), att_strength, att_fwhm)[0]
        vals_att[i] = vals[i] * vals_only_att[i]
    return vals, vals_att, vals_only_att


def get_otf_val(otf: OtfProvider, band: int, cycl: np.ndarray, att: int = 0) -> np.ndarray:
    pos = cycl / otf.cycles_per_micron
    cpos = pos + 1.0
    lpos = np.floor(cpos).astype(np.int64)
    hpos = np.ceil(cpos).astype(np.int64)
    frac = cpos - lpos

    vals = otf.vals_att if att == 1 else otf.vals
    lidx = np.clip(lpos - 1, 0, otf.sample_lateral - 1)
    hidx = np.clip(hpos - 1, 0, otf.sample_lateral - 1)
    out = vals[lidx] * (1.0 - frac) + vals[hidx] * frac
    out[np.ceil(cpos) > otf.sample_lateral] = 0.0
    return out


def otf_to_vector(
    vec: np.ndarray,
    otf: OtfProvider,
    band: int,
    kx: float,
    ky: float,
    use_att: int = 0,
    write: int = 1,
) -> np.ndarray:
    h, w = vec.shape
    cnt_y = h / 2.0 + 1.0
    cnt_x = w / 2.0 + 1.0
    x = np.arange(1, w + 1, dtype=np.float64)[None, :]
    y = np.arange(1, h + 1, dtype=np.float64)[:, None]
    rad = np.hypot(y - (ky + cnt_y), x - (kx + cnt_x))
    cycl = rad * otf.cycles_per_micron
    outside = cycl > otf.cutoff
    cycl = cycl.copy()
    cycl[outside] = 0.0
    val = get_otf_val(otf, band=band, cycl=cycl, att=use_att)
    out = val if write == 1 else (vec * val)
    out = np.asarray(out).copy()
    out[outside] = 0.0
    return out


def write_otf_vector(vec: np.ndarray, otf: OtfProvider, band: int, kx: float, ky: float) -> np.ndarray:
    return otf_to_vector(vec, otf, band=band, kx=kx, ky=ky, use_att=0, write=1)


def getotf_att(img_size: int, cycles_per_micron: float, att_fwhm: float, kx: float = 0.0, ky: float = 0.0) -> np.ndarray:
    h = img_size
    w = img_size
    cnt_y = h / 2.0 + 1.0
    cnt_x = w / 2.0 + 1.0
    x = np.arange(1, w + 1, dtype=np.float64)[None, :]
    y = np.arange(1, h + 1, dtype=np.float64)[:, None]
    rad = np.hypot(y - (ky + cnt_y), x - (kx + cnt_x))
    cycl = rad * cycles_per_micron
    return val_attenuation_notch(cycl, att_fwhm)


def sim_otf_provider(
    img_size: int,
    cycles_per_micron: float,
    na: float,
    lambda_nm: float,
    estimate_a_value: float = 1.0,
    att_strength: float = 0.0,
    att_fwhm: float = 1.0,
) -> OtfProvider:
    cutoff = 1000.0 / (0.5 * lambda_nm / na)
    sample_lateral = int(math.ceil(cutoff / cycles_per_micron) + 1)
    vals, vals_att, vals_only_att = _build_otf_vals(
        sample_lateral=sample_lateral,
        cycles_per_micron=cycles_per_micron,
        estimate_a_value=estimate_a_value,
        att_strength=att_strength,
        att_fwhm=att_fwhm,
    )
    otf = write_otf_vector(
        np.zeros((img_size, img_size), dtype=np.float64),
        otf=OtfProvider(
            na=na,
            lambda_nm=lambda_nm,
            cutoff=cutoff,
            img_size=img_size,
            cycles_per_micron=cycles_per_micron,
            sample_lateral=sample_lateral,
            estimate_a_value=estimate_a_value,
            max_band=2,
            att_strength=att_strength,
            att_fwhm=att_fwhm,
            use_attenuation=1,
            vals=vals,
            vals_att=vals_att,
            vals_only_att=vals_only_att,
            otf=np.zeros((img_size, img_size), dtype=np.float64),
            otf_att=np.zeros((img_size, img_size), dtype=np.float64),
            only_att=np.zeros((img_size, img_size), dtype=np.float64),
        ),
        band=1,
        kx=0.0,
        ky=0.0,
    )
    only_att = get_only_att(
        img_size=img_size,
        cycles_per_micron=cycles_per_micron,
        att_strength=att_strength,
        att_fwhm=att_fwhm,
    )
    otf_att = otf * only_att
    return OtfProvider(
        na=na,
        lambda_nm=lambda_nm,
        cutoff=cutoff,
        img_size=img_size,
        cycles_per_micron=cycles_per_micron,
        sample_lateral=sample_lateral,
        estimate_a_value=estimate_a_value,
        max_band=2,
        att_strength=att_strength,
        att_fwhm=att_fwhm,
        use_attenuation=1,
        vals=vals,
        vals_att=vals_att,
        vals_only_att=vals_only_att,
        otf=otf,
        otf_att=otf_att,
        only_att=only_att,
    )


def get_only_att(
    img_size: int,
    cycles_per_micron: float,
    att_strength: float,
    att_fwhm: float,
    kx: float = 0.0,
    ky: float = 0.0,
) -> np.ndarray:
    h = img_size
    w = img_size
    cnt_y = h / 2.0 + 1.0
    cnt_x = w / 2.0 + 1.0
    x = np.arange(1, w + 1, dtype=np.float64)[None, :]
    y = np.arange(1, h + 1, dtype=np.float64)[:, None]
    rad = np.hypot(y - (ky + cnt_y), x - (kx + cnt_x))
    cycl = rad * cycles_per_micron
    return val_attenuation(cycl, att_strength, att_fwhm)


def build_matlab_param(
    img_size: int,
    microns_per_pixel: float,
    na: float,
    lambda_um: float,
    nr_dirs: int = 3,
    nr_phases: int = 3,
) -> MatlabParam:
    cycles_per_micron = 1.0 / (img_size * microns_per_pixel)
    lambda_nm = lambda_um * 1000.0
    cutoff = 1000.0 / (0.5 * lambda_nm / na)
    sample_lateral = int(math.ceil(cutoff / cycles_per_micron) + 1)
    otf_provider = sim_otf_provider(
        img_size=img_size,
        cycles_per_micron=cycles_per_micron,
        na=na,
        lambda_nm=lambda_nm,
        estimate_a_value=1.0,
        att_strength=0.0,
        att_fwhm=1.0,
    )
    return MatlabParam(
        img_size=img_size,
        microns_per_pixel=microns_per_pixel,
        cycles_per_micron=cycles_per_micron,
        na=na,
        lambda_nm=lambda_nm,
        cutoff=cutoff,
        sample_lateral=sample_lateral,
        nr_bands=2,
        nr_dirs=nr_dirs,
        nr_phases=nr_phases,
        pha_off=0.0,
        fac=np.ones(2, dtype=np.float64),
        att_strength=0.0,
        att_fwhm=1.0,
        otf_provider=otf_provider,
    )


def fade_border_cos(img: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return img.copy()
    out = img.astype(np.float64, copy=True)
    h, w = out.shape
    px = int(min(px, h // 2, w // 2))
    if px <= 0:
        return out
    fac = np.pi / (2.0 * px)
    win = np.sin(np.arange(px, dtype=np.float64) * fac) ** 2

    out[:px, :] *= win[:, None]
    out[h - px :, :] *= win[::-1][:, None]
    out[:, :px] *= win[None, :]
    out[:, w - px :] *= win[::-1][None, :]
    return out


def edge_filter_stack(images: np.ndarray, px_if_large: int = 10) -> np.ndarray:
    stack = np.asarray(images, dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError(f"Expected stack shape (N,H,W), got {stack.shape}.")
    h = stack.shape[1]
    px = int(px_if_large) if h > 256 else 0
    out = np.empty_like(stack, dtype=np.float64)
    for i in range(stack.shape[0]):
        out[i] = fade_border_cos(stack[i], px=px)
    return out


def psf_from_otf(otf: np.ndarray) -> np.ndarray:
    psf = np.abs(ifft2d(np.asarray(otf, dtype=np.complex128)))
    s = float(np.sum(psf))
    if s <= 0.0:
        raise ValueError("PSF sum must be positive.")
    return np.asarray(psf / s, dtype=np.float64)


def _rl_deconvolve2d(image: np.ndarray, psf: np.ndarray, iterations: int = 5, eps: float = 1e-12) -> np.ndarray:
    img = np.clip(np.asarray(image, dtype=np.float64), 0.0, None)
    if int(iterations) <= 0:
        return img

    psf = np.asarray(psf, dtype=np.float64)
    psf_sum = float(np.sum(psf))
    if psf_sum <= 0.0:
        raise ValueError("PSF sum must be positive for RL deconvolution.")
    psf = psf / psf_sum
    psf_flip = psf[::-1, ::-1]

    h, w = img.shape
    psf_fft = np.fft.fft2(psf, s=(h, w))
    psf_flip_fft = np.fft.fft2(psf_flip, s=(h, w))

    est = np.maximum(img.copy(), eps)
    for _ in range(int(iterations)):
        conv_est = np.real(np.fft.ifft2(np.fft.fft2(est) * psf_fft))
        rel = img / (conv_est + eps)
        corr = np.real(np.fft.ifft2(np.fft.fft2(rel) * psf_flip_fft))
        est *= corr
        est = np.clip(est, 0.0, None)
    return est


def rl_deconvolve_stack(images: np.ndarray, psf: np.ndarray, iterations: int = 5) -> np.ndarray:
    stack = np.asarray(images, dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError(f"Expected stack shape (N,H,W), got {stack.shape}.")
    out = np.empty_like(stack, dtype=np.float64)
    for i in range(stack.shape[0]):
        out[i] = _rl_deconvolve2d(stack[i], psf=psf, iterations=int(iterations))
    return out


def separate_bands(i_raw_fft: np.ndarray, pha_off: float, bands: int, fac: Sequence[float]) -> np.ndarray:
    n_comp = 2 * bands - 1
    phases = np.array([(2.0 * np.pi * p) / n_comp + pha_off for p in range(n_comp)], dtype=np.float64)
    fac = np.asarray(fac, dtype=np.float64).copy()
    if fac.size < bands:
        raise ValueError(f"fac must have at least {bands} elements.")
    for i in range(1, bands):
        fac[i] *= 0.5

    comp: List[int] = [0]
    for i in range(1, bands):
        comp.extend([i, -i])
    comp_arr = np.array(comp, dtype=np.float64)

    compfac: List[float] = [float(fac[0])]
    for i in range(1, bands):
        compfac.extend([float(fac[i]), float(fac[i])])
    compfac_arr = np.array(compfac, dtype=np.float64)

    w = np.exp(1j * np.outer(phases, comp_arr))
    w *= compfac_arr[None, :]
    pinv_w_t = np.linalg.pinv(w).T
    # (H,W,P) x (P,C) -> (H,W,C)
    out = np.tensordot(i_raw_fft, pinv_w_t, axes=([2], [0]))
    return np.asarray(out, dtype=np.complex128)


def place_freq(freq: np.ndarray) -> np.ndarray:
    h, w = freq.shape
    out = np.zeros((2 * h, 2 * w), dtype=freq.dtype)
    out[h // 2 : h // 2 + h, w // 2 : w // 2 + w] = freq
    return out


def fourier_shift(spatial: np.ndarray, kx: float, ky: float) -> np.ndarray:
    h, w = spatial.shape
    x = np.arange(w, dtype=np.float64)[None, :] / float(w)
    y = np.arange(h, dtype=np.float64)[:, None] / float(h)
    return spatial * np.exp(2j * np.pi * (ky * y + kx * x))


def nfourier_shift(freq: np.ndarray, kx: float, ky: float) -> np.ndarray:
    spatial = ifft2d(freq)
    shifted = fourier_shift(spatial, kx=kx, ky=ky)
    return fft2d(shifted)


def common_region(
    band0: np.ndarray,
    band1: np.ndarray,
    bn0: int,
    bn1: int,
    otf: OtfProvider,
    kx: float,
    ky: float,
    dist: float,
    weight_limit: float,
    divide_by_otf: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    b0 = np.asarray(band0).copy()
    b1 = np.asarray(band1).copy()

    h, w = b0.shape
    cnt_y = h / 2.0 + 1.0
    cnt_x = w / 2.0 + 1.0
    x = np.arange(1, w + 1, dtype=np.float64)[None, :]
    y = np.arange(1, h + 1, dtype=np.float64)[:, None]

    weight0 = write_otf_vector(np.zeros_like(b0, dtype=np.float64), otf, bn0, 0.0, 0.0)
    weight1 = write_otf_vector(np.zeros_like(b0, dtype=np.float64), otf, bn1, 0.0, 0.0)
    wt0 = write_otf_vector(np.zeros_like(b0, dtype=np.float64), otf, bn0, kx, ky)
    wt1 = write_otf_vector(np.zeros_like(b0, dtype=np.float64), otf, bn1, -kx, -ky)

    rad = np.hypot(y - cnt_y, x - cnt_x)
    max_k = math.hypot(kx, ky)
    if max_k <= 1e-12:
        ratio = np.full_like(rad, np.inf, dtype=np.float64)
    else:
        ratio = rad / max_k

    mask1 = (np.abs(weight0) < weight_limit) | (np.abs(wt0) < weight_limit)
    mask2 = (np.abs(weight1) < weight_limit) | (np.abs(wt1) < weight_limit)
    b0[mask1] = 0.0
    b1[mask2] = 0.0

    weight0 = weight0.copy()
    weight1 = weight1.copy()
    weight0[weight0 == 0] = 1.0
    weight1[weight1 == 0] = 1.0
    if divide_by_otf:
        b0 = b0 / weight0
        b1 = b1 / weight1

    mask = (ratio < dist) | (ratio > (1.0 - dist))
    b0[mask] = 0.0

    shift_y = -int(round(ky))
    shift_x = -int(round(kx))
    mask0 = np.roll(mask, shift=(shift_y, shift_x), axis=(0, 1))
    b1[mask0] = 0.0
    return b0, b1


def fit_peak(
    band0: np.ndarray,
    band1: np.ndarray,
    bn0: int,
    bn1: int,
    otf: OtfProvider,
    kx: float,
    ky: float,
    weight_limit: float,
    search: float,
) -> PeakFit:
    res_phase = 0.0
    res_mag = 0.0
    cur_kx = float(kx)
    cur_ky = float(ky)
    cur_search = float(search)

    for _ in range(3):
        b0, b1 = common_region(
            band0=band0,
            band1=band1,
            bn0=bn0,
            bn1=bn1,
            otf=otf,
            kx=cur_kx,
            ky=cur_ky,
            dist=0.15,
            weight_limit=weight_limit,
            divide_by_otf=True,
        )
        b0_sp = ifft2d(b0)
        b1_sp = ifft2d(b1)
        scal = 1.0 / (np.sum(np.real(b0_sp) ** 2 + np.imag(b0_sp) ** 2) + 1e-12)

        cmax = -np.inf
        best_kx = cur_kx
        best_ky = cur_ky
        for yi in range(10):
            for xi in range(10):
                xpos = cur_kx + ((xi - 4.5) / 4.5) * cur_search
                ypos = cur_ky + ((yi - 4.5) / 4.5) * cur_search
                b1s = fourier_shift(b1_sp, kx=xpos, ky=ypos)
                corr = np.sum(b1s * np.conj(b0_sp)) * scal
                a = abs(corr)
                if a > cmax:
                    cmax = a
                    best_kx = xpos
                    best_ky = ypos
                    res_phase = float(np.angle(corr))
                    res_mag = float(abs(corr))

        cur_kx = best_kx
        cur_ky = best_ky
        cur_search /= 3.0

    return PeakFit(kx=cur_kx, ky=cur_ky, res_phase=res_phase, res_mag=res_mag)


def get_peak(
    band0: np.ndarray,
    band1: np.ndarray,
    bn0: int,
    bn1: int,
    otf: OtfProvider,
    kx: float,
    ky: float,
    weight_limit: float,
) -> complex:
    b0, b1 = common_region(
        band0=band0,
        band1=band1,
        bn0=bn0,
        bn1=bn1,
        otf=otf,
        kx=kx,
        ky=ky,
        dist=0.15,
        weight_limit=weight_limit,
        divide_by_otf=True,
    )
    b0_sp = ifft2d(b0)
    b1_sp = ifft2d(b1)
    b1s = fourier_shift(b1_sp, kx=kx, ky=ky) * np.conj(b0_sp)
    scal = 1.0 / (np.sum(np.real(b0_sp) ** 2 + np.imag(b0_sp) ** 2) + 1e-12)
    return np.sum(b1s) * scal


def _center_0based(n: int) -> float:
    return n / 2.0


def _prepare_notch_filter(param: MatlabParam) -> np.ndarray:
    n = param.img_size
    c = _center_0based(n)
    y = np.arange(n, dtype=np.float64)[:, None]
    x = np.arange(n, dtype=np.float64)[None, :]
    r = np.hypot(y - c, x - c)
    mask_2na = (r <= (param.cutoff / param.cycles_per_micron + 1.0)).astype(np.float64)
    notch0 = getotf_att(n, param.cycles_per_micron, 0.5 * param.cutoff, 0.0, 0.0)
    return notch0 * mask_2na


def _find_peak_xy(img: np.ndarray) -> Tuple[int, int]:
    y, x = np.unravel_index(int(np.argmax(np.abs(img))), img.shape)
    return int(y), int(x)


def _ii_raw_fft(ii_raw: np.ndarray) -> np.ndarray:
    n, h, w = ii_raw.shape
    out = np.zeros((h, w, n), dtype=np.complex128)
    for i in range(n):
        out[:, :, i] = fft2d(ii_raw[i])
    return out


def estimate_pca(
    ii_raw: np.ndarray,
    ii_raw_fft: np.ndarray,
    param: MatlabParam,
    notch_filter: np.ndarray,
    filter_size: int = 11,
    mask_size: int = 3,
) -> List[DirectionEstimate]:
    n_pixel = param.img_size
    c = _center_0based(n_pixel)
    out: List[DirectionEstimate] = []

    for angle in range(param.nr_dirs):
        spectrum = separate_bands(
            ii_raw_fft[:, :, angle * param.nr_phases : (angle + 1) * param.nr_phases],
            pha_off=0.0,
            bands=param.nr_bands,
            fac=np.array([1.0, 1.0], dtype=np.float64),
        )
        temp = spectrum[:, :, 1] * notch_filter
        y_pos, x_pos = _find_peak_xy(temp)
        old_kx = float(x_pos - c)
        old_ky = float(y_pos - c)

        roi_src = nfourier_shift(place_freq(spectrum[:, :, 1]), -old_kx, -old_ky)
        mask = np.ones_like(roi_src, dtype=bool)
        cy = n_pixel
        cx = n_pixel
        mask[cy - mask_size : cy + mask_size + 1, cx - mask_size : cx + mask_size + 1] = False
        roi_src[mask] = 0.0
        roi = roi_src[cy - filter_size : cy + filter_size + 1, cx - filter_size : cx + filter_size + 1]

        size_roi = 2 * filter_size + 1
        phase_roi = np.exp(1j * np.angle(ifft2d(roi)))
        u, s, vh = np.linalg.svd(phase_roi, full_matrices=True)
        v = vh.conj().T
        ss = np.zeros((size_roi, size_roi), dtype=np.complex128)
        ss[0, 0] = s[0]

        unv = np.unwrap(np.angle(v[:, 0]))
        fit = np.polyfit(np.arange(1, size_roi), unv[1:], 1)
        dx = -fit[0] * size_roi / (2.0 * np.pi)
        v[:, 0] = np.exp(1j * np.polyval(fit, np.arange(1, size_roi + 1)))

        unu = np.unwrap(np.angle(u[:, 0]))
        fit = np.polyfit(np.arange(1, size_roi), unu[1:], 1)
        dy = fit[0] * size_roi / (2.0 * np.pi)
        u[:, 0] = np.exp(1j * np.polyval(fit, np.arange(1, size_roi + 1)))

        old_kx += float(dx)
        old_ky += float(dy)
        new_phase_roi = u @ ss @ v.conj().T
        pha_off = -float(np.angle(new_phase_roi[filter_size, filter_size]))
        k0 = float(math.hypot(old_kx, old_ky))
        out.append(DirectionEstimate(px=old_kx, py=old_ky, pha_off=pha_off, k0=k0))

    return out


def estimate_cor(
    ii_raw: np.ndarray,
    ii_raw_fft: np.ndarray,
    param: MatlabParam,
    notch_filter: np.ndarray,
) -> List[DirectionEstimate]:
    n_pixel = param.img_size
    c = _center_0based(n_pixel)
    out: List[DirectionEstimate] = []

    for angle in range(param.nr_dirs):
        spectrum = separate_bands(
            ii_raw_fft[:, :, angle * param.nr_phases : (angle + 1) * param.nr_phases],
            pha_off=param.pha_off,
            bands=param.nr_bands,
            fac=param.fac,
        )
        temp = spectrum[:, :, 1] * notch_filter
        y_pos, x_pos = _find_peak_xy(temp)
        kx = float(x_pos - c)
        ky = float(y_pos - c)

        b0 = spectrum[:, :, 0]
        b1 = spectrum[:, :, 1]
        b0n = b0 / (np.max(np.abs(b0)) + 1e-12)
        b1n = b1 / (np.max(np.abs(b1)) + 1e-12)
        peak = fit_peak(
            band0=b0n,
            band1=b1n,
            bn0=1,
            bn1=2,
            otf=param.otf_provider,
            kx=-kx,
            ky=-ky,
            weight_limit=0.15,
            search=2.5,
        )
        p1 = get_peak(
            band0=spectrum[:, :, 0],
            band1=spectrum[:, :, 1],
            bn0=1,
            bn1=2,
            otf=param.otf_provider,
            kx=peak.kx,
            ky=peak.ky,
            weight_limit=0.15,
        )

        px = -peak.kx
        py = -peak.ky
        pha_off = -float(np.angle(p1))
        k0 = float(math.hypot(px, py))
        out.append(DirectionEstimate(px=px, py=py, pha_off=pha_off, k0=k0))

    # MATLAB para_estimation_COR.m:44-47 rebuilds the OTF provider after the
    # COR estimation finishes, with ``a=1, attStrength=0.9, attFWHM=1.0`` so
    # that downstream reconstruction uses a denoising OTF rather than the
    # estimation-time one. Replicate the side-effect on ``param.otf_provider``.
    param.att_strength = 0.9
    param.att_fwhm = 1.0
    param.otf_provider = sim_otf_provider(
        img_size=param.img_size,
        cycles_per_micron=param.cycles_per_micron,
        na=param.na,
        lambda_nm=param.lambda_nm,
        estimate_a_value=1.0,
        att_strength=0.9,
        att_fwhm=1.0,
    )
    return out


def estimate_pop(
    ii_raw: np.ndarray,
    ii_raw_fft: np.ndarray,
    param: MatlabParam,
    notch_filter: np.ndarray,
) -> List[DirectionEstimate]:
    n_pixel = param.img_size
    c = _center_0based(n_pixel)
    out: List[DirectionEstimate] = []

    for angle in range(param.nr_dirs):
        spectrum = separate_bands(
            ii_raw_fft[:, :, angle * param.nr_phases : (angle + 1) * param.nr_phases],
            pha_off=param.pha_off,
            bands=param.nr_bands,
            fac=param.fac,
        )
        temp = spectrum[:, :, 1] * notch_filter
        y_pos, x_pos = _find_peak_xy(temp)
        kx = float(x_pos - c)
        ky = float(y_pos - c)

        pop_temp = spectrum[:, :, 2] * notch_filter
        pop_y, pop_x = _find_peak_xy(pop_temp)
        tempfft = ii_raw_fft[:, :, angle * param.nr_phases]
        pha_off = float(np.angle(tempfft[pop_y, pop_x]))
        k0 = float(math.hypot(kx, ky))
        out.append(DirectionEstimate(px=kx, py=ky, pha_off=pha_off, k0=k0))

    return out


def estimate_acr(
    ii_raw: np.ndarray,
    ii_raw_fft: np.ndarray,
    param: MatlabParam,
    notch_filter: np.ndarray,
) -> List[DirectionEstimate]:
    n_pixel = param.img_size
    c = _center_0based(n_pixel)
    out: List[DirectionEstimate] = []

    for angle in range(param.nr_dirs):
        spectrum = separate_bands(
            ii_raw_fft[:, :, angle * param.nr_phases : (angle + 1) * param.nr_phases],
            pha_off=param.pha_off,
            bands=param.nr_bands,
            fac=param.fac,
        )
        temp = spectrum[:, :, 1] * notch_filter
        y_pos, x_pos = _find_peak_xy(temp)
        kx = float(x_pos - c)
        ky = float(y_pos - c)

        tempfft = ii_raw_fft[:, :, angle * param.nr_phases]
        acr_temp = otf_to_vector(
            vec=tempfft,
            otf=param.otf_provider,
            band=1,
            kx=0.0,
            ky=0.0,
            use_att=1,
            write=0,
        )
        acr_temp2 = nfourier_shift(acr_temp, kx=kx, ky=ky)
        acr_cor = acr_temp * np.conj(acr_temp2)
        pha_off = -float(np.angle(np.sum(acr_cor)))
        k0 = float(math.hypot(kx, ky))
        # MATLAB para_estimation_ACR.m:24 writes the per-direction phase back
        # into `param.phaOff`, which is then consumed by `separate_bands` on
        # the next orientation. Mirror that side-effect so directions 2 and 3
        # use the same seed phases as the MATLAB run.
        param.pha_off = pha_off
        out.append(DirectionEstimate(px=kx, py=ky, pha_off=pha_off, k0=k0))

    return out


def estimate_irt(
    ii_raw: np.ndarray,
    ii_raw_fft: np.ndarray,
    param: MatlabParam,
    notch_filter: np.ndarray,
) -> List[DirectionEstimate]:
    n_pixel = param.img_size
    c = _center_0based(n_pixel)
    out: List[DirectionEstimate] = []

    for angle in range(param.nr_dirs):
        spectrum = separate_bands(
            ii_raw_fft[:, :, angle * param.nr_phases : (angle + 1) * param.nr_phases],
            pha_off=param.pha_off,
            bands=param.nr_bands,
            fac=param.fac,
        )
        temp = spectrum[:, :, 1] * notch_filter
        y_pos, x_pos = _find_peak_xy(temp)
        kx = float(x_pos - c)
        ky = float(y_pos - c)

        pop_temp = spectrum[:, :, 2] * notch_filter
        pop_y, pop_x = _find_peak_xy(pop_temp)
        frames = ii_raw[angle * param.nr_phases : (angle + 1) * param.nr_phases]
        dcr = (
            frames[0]
            + frames[1] * np.exp(-1j * (2.0 * np.pi / 3.0))
            + frames[2] * np.exp(1j * (2.0 * np.pi / 3.0))
        )
        dck = fft2d(dcr)
        pha_off = float(np.angle(dck[pop_y, pop_x]))
        k0 = float(math.hypot(kx, ky))
        out.append(DirectionEstimate(px=kx, py=ky, pha_off=pha_off, k0=k0))

    return out


ESTIMATORS = {
    "pca": estimate_pca,
    "cor": estimate_cor,
    "pop": estimate_pop,
    "acr": estimate_acr,
    "irt": estimate_irt,
}


def run_parameter_estimators(
    ii_raw: np.ndarray,
    param: MatlabParam,
    methods: Iterable[str],
    filter_size: int = 11,
    mask_size: int = 3,
    preprocess: bool = True,
    deconv_iters: int = 5,
    edge_fade_px: int = 10,
) -> Dict[str, List[DirectionEstimate]]:
    """Run one or more PCASIM-style estimators against an input SIM stack.

    MATLAB ``simulation.m:58-63`` preprocesses every frame with
    ``Temp = importImages(Iraw)`` (cosine edge fade) then
    ``IIraw = deconvlucy(Temp, PSF, 5)`` (5 Richardson-Lucy iterations)
    *before* taking the FFT that feeds every method. Set ``preprocess=True``
    (the default) to reproduce that pipeline; pass ``preprocess=False`` when
    you want the unmodified raw FFT (useful for sanity checks against older
    Python results).
    """
    ii_raw = np.asarray(ii_raw, dtype=np.float64)
    if ii_raw.ndim != 3:
        raise ValueError(f"Expected ii_raw shape (N,H,W), got {ii_raw.shape}.")
    if ii_raw.shape[0] != param.nr_dirs * param.nr_phases:
        raise ValueError(
            f"Expected {param.nr_dirs * param.nr_phases} frames, got {ii_raw.shape[0]}."
        )

    if preprocess:
        # MATLAB simulation.m:58
        ii_raw = edge_filter_stack(ii_raw, px_if_large=int(edge_fade_px))
        # MATLAB simulation.m:59 — deconvlucy with PSF = ifft2(OtfProvider.otf).
        psf = psf_from_otf(np.asarray(param.otf_provider.otf, dtype=np.complex128))
        ii_raw = rl_deconvolve_stack(ii_raw, psf=psf, iterations=int(deconv_iters))

    ii_raw_fft = _ii_raw_fft(ii_raw)
    notch = _prepare_notch_filter(param)
    out: Dict[str, List[DirectionEstimate]] = {}
    for method in methods:
        key = method.lower().strip()
        if key not in ESTIMATORS:
            raise ValueError(f"Unsupported method '{method}'. Options: {sorted(ESTIMATORS.keys())}")
        fn = ESTIMATORS[key]
        if key == "pca":
            out[key] = fn(ii_raw=ii_raw, ii_raw_fft=ii_raw_fft, param=param, notch_filter=notch, filter_size=filter_size, mask_size=mask_size)
        else:
            out[key] = fn(ii_raw=ii_raw, ii_raw_fft=ii_raw_fft, param=param, notch_filter=notch)
    return out


def estimates_to_q_dy_dx(estimates: Sequence[DirectionEstimate]) -> np.ndarray:
    q = np.zeros((len(estimates), 2), dtype=np.float64)
    for i, e in enumerate(estimates):
        q[i, 0] = float(e.py)
        q[i, 1] = float(e.px)
    return q
