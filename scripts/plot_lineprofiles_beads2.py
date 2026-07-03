"""Plot line-profile figures (WF vs SR) for result/20260604/beads_2/csvs/.

Each CSV (100mw/50mw/10mw) has 3 columns: Distance (um), wf, sr.
Style: Nature/NPG palette, thick lines + thick full box frame, large fonts,
~10.12:3.61 aspect. Each column is min-max normalised to [0,1] before plotting
(the wf and sr raw ranges differ by ~50x). X axis in nm (um*1000).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_DIR = Path(__file__).resolve().parent.parent / "result" / "20260604" / "beads_2" / "csvs"
FILES = ["100mw.csv", "50mw.csv", "10mw.csv"]

# Sober Nature palette (ggsci JAMA) — chosen to match a deep orange-yellow SR
# image and avoid the over-saturated red/cyan.
SR_COLOR = "#DF8F44"   # warm orange (SR) — echoes the orange-yellow image
WF_COLOR = "#374E55"   # dark slate-blue (WF)

LW = 2.8
SPINE_LW = 2.4
LABEL_FS = 24
TICK_FS = 21
LEGEND_FS = 21

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False


def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    return (x - lo) / (hi - lo + 1e-12)


def plot_one(csv_path: Path) -> Path:
    # latin-1 avoids the micro-sign encoding hiccup in the header; we read by
    # column position so the exact header text doesn't matter.
    df = pd.read_csv(csv_path, encoding="latin-1")
    dist_nm = df.iloc[:, 0].to_numpy(dtype=float) * 1000.0   # um -> nm
    wf = minmax(df.iloc[:, 1].to_numpy(dtype=float))
    sr = minmax(df.iloc[:, 2].to_numpy(dtype=float))

    fig, ax = plt.subplots(figsize=(10.12, 3.61))
    ax.plot(dist_nm, wf, color=WF_COLOR, lw=LW, label="WF", solid_capstyle="round")
    ax.plot(dist_nm, sr, color=SR_COLOR, lw=LW, label="SR", solid_capstyle="round")

    # full thick box frame
    for sp in ax.spines.values():
        sp.set_linewidth(SPINE_LW)
        sp.set_color("black")
    ax.tick_params(axis="both", which="both", width=2.0, length=6,
                   labelsize=TICK_FS, direction="out", top=False, right=False)

    ax.set_xlabel("Distance (nm)", fontsize=LABEL_FS)
    ax.set_ylabel("Intensity (a.u.)", fontsize=LABEL_FS)
    ax.set_xlim(float(dist_nm.min()), float(dist_nm.max()))
    ax.set_ylim(-0.03, 1.06)

    leg = ax.legend(fontsize=LEGEND_FS, frameon=False, loc="upper right",
                    handlelength=1.6, borderaxespad=0.4)
    for line in leg.get_lines():
        line.set_linewidth(LW)

    fig.tight_layout()
    out = csv_path.with_name(csv_path.stem + "_lineprofile.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")
    return out


def main() -> None:
    for f in FILES:
        plot_one(CSV_DIR / f)


if __name__ == "__main__":
    main()
