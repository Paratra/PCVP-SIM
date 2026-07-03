
from __future__ import annotations
from pathlib import Path
import json, datetime
import numpy as np
from typing import Any, Dict, Sequence
import matplotlib.pyplot as plt
# import numpy as np
from matplotlib import cm


def make_run_dir(outdir: str | Path, prefix: str = "sim") -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for i in range(1000):
        suffix = f"_{i:03d}" if i else ""
        rundir = outdir / f"{prefix}_{ts}{suffix}"
        try:
            rundir.mkdir(parents=True, exist_ok=False)
            return rundir
        except FileExistsError:
            continue
    raise RuntimeError(f"Failed to create unique run dir in {outdir}")

def init_logger(rundir: Path):
    logpath = rundir / "run.log"
    def log(msg: str):
        with open(logpath, "a", encoding="utf-8") as f:
            f.write(msg.rstrip()+"\n")
    return log

def save_tiff_stack(path: Path, stack: np.ndarray):
    """Save (N,H,W) stack as a uint16 TIFF (clipped)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(stack)
    arr = np.clip(arr, 0, np.iinfo(np.uint16).max).astype(np.uint16)
    try:
        from tifffile import imsave
        imsave(str(path), arr)
    except Exception:
        # Fallback with PIL (saves first frame only if older PIL): so try multipage
        from PIL import Image
        imgs = [Image.fromarray(arr[i]) for i in range(arr.shape[0])]
        imgs[0].save(str(path), save_all=True, append_images=imgs[1:])

def save_json(path: Path, data: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def save_png(path: Path, img: np.ndarray, cmap: str = "gray", log: bool = False, title: str | None = None):
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(4,4), dpi=150)
    show = img
    if log:
        show = np.log10(np.abs(show)+1e-3)
        cmap = "magma"
    plt.imshow(show, cmap=cmap)
    if title:
        plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()

def save_first_frame_png(rundir: Path, stack: np.ndarray):
    from .io_utils import save_png
    save_png(rundir / "frame0.png", stack[0], cmap="gray", title="frame 0")

# def save_pupil_psf_otf(rundir, pupil, psf, otf):
#     from .io_utils import save_png
#     save_png(rundir / "pupil_amp.png", np.abs(pupil), cmap="magma", title="pupil |P|")
#     save_png(rundir / "pupil_phase.png", np.angle(pupil), cmap="magma", title="pupil phase")
#     save_png(rundir / "psf.png", psf/psf.max(), cmap="magma", title="PSF (norm)")
#     save_png(rundir / "otf.png", np.abs(otf), cmap="magma", title="OTF |.|")
#     save_png(rundir / "otf_log.png", np.abs(otf), cmap="magma", log=True, title="OTF |.| (log)")

def save_pupil_psf_otf(rundir, pupil, psf, otf, phase_map=None, mask=None):
    def _save_tiff(path: Path, arr: np.ndarray):
        try:
            import tifffile as tiff
            tiff.imwrite(str(path), np.asarray(arr, dtype=np.float32))
        except Exception:
            pass


    # |P|
    pupil_amp = np.abs(pupil)
    save_png(rundir / "pupil_amp.png", pupil_amp, cmap="magma", title="pupil |P|")
    _save_tiff(rundir / "pupil_amp.tif", pupil_amp)

    # phase (mask + fixed color range to [-pi, pi])
    if phase_map is not None and mask is not None:
        ph = phase_map.copy()
        ph[~mask] = np.nan
        cmap = cm.get_cmap('magma').copy()
        cmap.set_bad(alpha=0.0)  # transparent
        path = rundir / "pupil_phase.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(4,4), dpi=150)
        plt.imshow(ph, cmap=cmap, vmin=-np.pi, vmax=np.pi)
        plt.title("pupil phase"); plt.axis('off'); plt.tight_layout()
        plt.savefig(path, bbox_inches='tight'); plt.close()
        _save_tiff(rundir / "pupil_phase.tif", ph)

    # PSF / OTF
    psf_norm = (psf / (psf.max() + 1e-12))
    otf_amp = np.abs(otf)
    otf_log = np.log10(otf_amp + 1e-3)
    save_png(rundir / "psf.png", psf_norm, cmap="magma", title="PSF (norm)")
    _save_tiff(rundir / "psf.tif", psf_norm)
    save_png(rundir / "otf.png", otf_amp, cmap="magma", title="OTF |.|")
    _save_tiff(rundir / "otf.tif", otf_amp)
    save_png(rundir / "otf_log.png", otf_amp, cmap="magma", log=True, title="OTF |.| (log)")
    _save_tiff(rundir / "otf_log.tif", otf_log)
