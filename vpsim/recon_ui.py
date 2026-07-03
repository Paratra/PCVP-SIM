"""Interactive matplotlib ROI / q-picking UI.

Carved out of the legacy ``recon.py`` so that the heavy ``matplotlib`` imports
are not paid by every script that only needs the demodulation primitives.

Function bodies are unchanged from the original ``recon.py`` — this is a pure
move.
"""
from __future__ import annotations
from typing import Dict, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
from matplotlib.patches import Rectangle


def _amp_image(F: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    A = np.log(np.abs(F).astype(np.float64) + eps)
    vmin, vmax = np.percentile(A, 1), np.percentile(A, 99)
    vmax = A.max() if vmax <= vmin else vmax
    vmin = A.min() if vmax <= vmin else vmin
    A = (A - vmin) / (vmax - vmin + 1e-12)
    return np.clip(A, 0.0, 1.0)

def _draw_center_cross(ax, H: int, W: int, color: str = 'y'):
    cy, cx = H // 2, W // 2
    ax.plot([cx-8, cx+8], [cy, cy], color, lw=1)
    ax.plot([cx, cx], [cy-8, cy+8], color, lw=1)

class _ROISelector:
    def __init__(self, img_disp: np.ndarray, title: str):
        self.img_disp = img_disp
        self.title = title
        self.roi: Optional[Tuple[int,int,int,int]] = None
        self.accepted = False
        self.fig, self.ax = plt.subplots(1,1,figsize=(6,6))
        self.ax.imshow(self.img_disp, cmap='gray', origin='upper')
        H, W = self.img_disp.shape
        _draw_center_cross(self.ax, H, W)
        self.ax.set_title(self.title); self.ax.set_axis_off()
        self.selector = RectangleSelector(
            self.ax, self.on_select, useblit=True, button=[1],
            minspanx=2, minspany=2, spancoords='pixels', interactive=True
        )
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

    def on_select(self, eclick, erelease):
        y0, x0 = int(round(eclick.ydata)), int(round(eclick.xdata))
        y1, x1 = int(round(erelease.ydata)), int(round(erelease.xdata))
        y0, y1 = sorted((y0, y1)); x0, x1 = sorted((x0, x1))
        self.roi = (y0, y1+1, x0, x1+1)

    def on_key(self, event):
        if event.key == 'enter':
            self.accepted = True; plt.close(self.fig)
        elif event.key in ('c','C'):
            self.roi = None; self.ax.set_title(self.title+"  [ROI cleared]"); self.fig.canvas.draw_idle()
        elif event.key in ('q','Q'):
            self.accepted = False; self.roi = None; plt.close(self.fig)

    def show(self) -> Optional[Tuple[int,int,int,int]]:
        self.fig.suptitle("Drag ROI then press Enter. 'c' to clear, 'q' to abort.", fontsize=9)
        plt.tight_layout(); plt.show(block=True)
        return self.roi if self.accepted else None

def _two_pass_peak(amp: np.ndarray, roi: Tuple[int,int,int,int], refine_halfwin: Optional[int] = None) -> Tuple[Tuple[int,int], Tuple[int,int]]:
    H, W = amp.shape
    y0,y1,x0,x1 = roi
    y0 = max(0, min(H-1, y0)); y1 = max(y0+1, min(H, y1))
    x0 = max(0, min(W-1, x0)); x1 = max(x0+1, min(W, x1))
    crop = amp[y0:y1, x0:x1]
    iy, ix = np.unravel_index(int(np.argmax(crop)), crop.shape)
    y_coarse, x_coarse = y0 + iy, x0 + ix
    if refine_halfwin is None:
        refine_halfwin = max(8, int(round(0.04 * min(H, W))))
    ry0 = max(0, y_coarse - refine_halfwin); ry1 = min(H, y_coarse + refine_halfwin + 1)
    rx0 = max(0, x_coarse - refine_halfwin); rx1 = min(W, x_coarse + refine_halfwin + 1)
    rcrop = amp[ry0:ry1, rx0:rx1]
    riy, rix = np.unravel_index(int(np.argmax(rcrop)), rcrop.shape)
    y_ref, x_ref = ry0 + riy, rx0 + rix
    return (int(y_coarse), int(x_coarse)), (int(y_ref), int(x_ref))

class _RefinePreview:
    def __init__(self, amp_disp: np.ndarray, roi: Tuple[int,int,int,int], coarse: Tuple[int,int], refined: Tuple[int,int], title: str, zoom_halfwin: Optional[int] = None):
        self.amp_disp = amp_disp; self.roi = roi; self.coarse = coarse; self.refined = refined; self.title = title
        self.accepted = False; self.reselect = False
        H, W = amp_disp.shape; yc, xc = self.coarse
        if zoom_halfwin is None:
            zoom_halfwin = max(16, int(round(0.08 * min(H, W))))
        self.zoom_hw = zoom_halfwin
        self.fig, (self.axL, self.axR) = plt.subplots(1,2,figsize=(10,5))
        # full view
        self.axL.imshow(self.amp_disp, cmap='gray', origin='upper')
        cy, cx = H//2, W//2
        self.axL.plot([cx-8,cx+8],[cy,cy],'y',lw=1); self.axL.plot([cx,cx],[cy-8,cy+8],'y',lw=1)
        y0,y1,x0,x1 = roi
        from matplotlib.patches import Rectangle
        rect = Rectangle((x0,y0), x1-x0, y1-y0, fill=False, edgecolor='y', lw=1.2)
        self.axL.add_patch(rect)
        self.axL.plot([xc],[yc],'r+',ms=12,mew=2,label='coarse'); yr,xr = self.refined
        self.axL.plot([xr],[yr],'c+',ms=12,mew=2,label='refined'); self.axL.legend(loc='lower right', fontsize=8)
        self.axL.set_title(self.title+" (full)"); self.axL.set_axis_off()
        # zoom
        z = self.zoom_hw; y0z,y1z = max(0,yc-z), min(H,yc+z+1); x0z,x1z = max(0,xc-z), min(W,xc+z+1)
        self.axR.imshow(self.amp_disp[y0z:y1z, x0z:x1z], cmap='gray', origin='upper')
        yr,xr = self.refined
        if (y0z <= yr < y1z) and (x0z <= xr < x1z):
            self.axR.plot([xr-x0z],[yr-y0z],'c+',ms=12,mew=2)
        self.axR.set_title(self.title+" (zoom)"); self.axR.set_axis_off()
        self.fig.suptitle("Enter: accept   |   'c': reselect ROI   |   'q': abort", fontsize=10)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        plt.tight_layout()
    def on_key(self, event):
        if event.key == 'enter':
            self.accepted = True; plt.close(self.fig)
        elif event.key in ('c','C'):
            self.reselect = True; plt.close(self.fig)
        elif event.key in ('q','Q'):
            self.accepted = False; self.reselect = False; plt.close(self.fig)
    def show(self) -> Tuple[bool,bool]:
        plt.show(block=True); return self.accepted, self.reselect

def _pick_peak_ui_two_pass(F: np.ndarray, band_label: str, theta_idx: int) -> Tuple[int,int]:
    amp = np.abs(F).astype(np.float64); disp = _amp_image(F)
    while True:
        sel = _ROISelector(disp, title=f"theta={theta_idx}  {band_label}  (draw ROI, Enter)")
        roi = sel.show()
        if roi is None:
            raise KeyboardInterrupt(f"Aborted ROI selection for theta={theta_idx}, {band_label}.")
        (y_coarse, x_coarse), (y_ref, x_ref) = _two_pass_peak(amp, roi)
        preview = _RefinePreview(disp, roi, (y_coarse, x_coarse), (y_ref, x_ref), title=f"theta={theta_idx}  {band_label}")
        accepted, reselect = preview.show()
        if accepted:
            print(f"[theta {theta_idx}] {band_label} coarse=(y,x)=({y_coarse},{x_coarse}), refined=(y,x)=({y_ref},{x_ref})")
            return y_ref, x_ref
        if reselect:
            continue
        raise KeyboardInterrupt(f"Aborted during preview for theta={theta_idx}, {band_label}.")

def ui_estimate_q_from_bands(bands: Dict[Tuple[int,int], np.ndarray]) -> np.ndarray:
    q = np.zeros((3,2), dtype=np.float64)
    for theta in range(3):
        Fp = bands[(theta,+1)]; Fm = bands[(theta,-1)]
        H, W = Fp.shape; cy, cx = H//2, W//2
        yp,xp = _pick_peak_ui_two_pass(Fp, band_label="|B+|", theta_idx=theta)
        ym,xm = _pick_peak_ui_two_pass(Fm, band_label="|B-|", theta_idx=theta)
        v_plus  = np.array([yp - cy, xp - cx], dtype=np.float64)   # ~ -q
        v_minus = np.array([ym - cy, xm - cx], dtype=np.float64)   # ~ +q
        q[theta] = 0.5 * (-v_plus + v_minus)
        print(f"[theta {theta}] estimated q (dy,dx) = {q[theta]}")
    return q
