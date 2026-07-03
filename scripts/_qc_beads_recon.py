"""QC montage for Beads_Data reconstructions: widefield vs SR + merged OTF."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "Beads_Data"
OUT  = PROJECT_ROOT / "result"

# Match each reconstruction dir to its source raw file by power tag.
def power_tag(name: str) -> str:
    n = name.lower()
    for tok in n.replace("_", " ").replace("-", " ").split():
        if tok.endswith("mw") and tok[:-2].isdigit():
            return tok
    return "?"

raw_by_power = {power_tag(p.stem): p for p in DATA.glob("*.tif")}

dirs = sorted([p for p in OUT.iterdir()
               if p.is_dir() and not p.name.startswith("_")
               and power_tag(p.name) != "?"],
              key=lambda p: int(power_tag(p.name)[:-2]))

n = len(dirs)
fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
if n == 1: axes = axes[None, :]

for r, d in enumerate(dirs):
    pw = power_tag(d.name)
    raw = tifffile.imread(str(raw_by_power[pw]))
    wf = raw.astype(np.float64).mean(0)  # widefield = mean of 9 frames
    sr = tifffile.imread(str(d / "SR_image.tif"))
    otf = tifffile.imread(str(d / "merged_SR_OTF.tif"))
    spec = tifffile.imread(str(d / "SR_spectrum_premIFFT_mag.tif"))

    ax = axes[r, 0]
    vmin, vmax = np.percentile(wf, [1, 99.5])
    ax.imshow(wf, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(f"{pw}  Widefield (mean of 9)")
    ax.axis("off")

    ax = axes[r, 1]
    vmin, vmax = np.percentile(sr, [1, 99.7])
    ax.imshow(sr, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(f"{pw}  SR image  (p1-p99.7)")
    ax.axis("off")

    ax = axes[r, 2]
    ax.imshow(np.log1p(otf), cmap="magma")
    ax.set_title(f"{pw}  Merged SR-OTF (log)")
    ax.axis("off")

    ax = axes[r, 3]
    ax.imshow(np.log1p(spec), cmap="viridis")
    ax.set_title(f"{pw}  |SR spec pre-iFFT| (log)")
    ax.axis("off")

fig.tight_layout()
out_png = OUT / "_qc_montage.png"
fig.savefig(out_png, dpi=110)
print("wrote", out_png)
