# PCVP-SIM

Physics-constrained variable projection estimates the illumination wave vector, initial phase and effective modulation for each orientation in 2D structured illumination microscopy.

Install NumPy with `python -m pip install numpy`. Run this example from the repository folder.

```python
import numpy as np
from pcvp import PCVP, circular_otf

with np.load("example.npz") as data:
    frames = data["frames"]
    q_true = data["q_true"]

n = frames.shape[-1]
otf = circular_otf(n, pixel_size=135, na=0.8, wavelength=525)  # nm
q_expected = 0.95 * (2 * 0.8 / 525) * 135 * n
model = PCVP(otf, q_expected)
result = model.estimate(frames)

print(result.q_dy_dx, result.phi_rad, result.modulation)
print(np.linalg.norm(result.q_dy_dx - q_true, axis=1))
```

The example contains one simulated stack of nine 256 × 256 frames. The three wave vector errors should be about 0.165, 0.347 and 0.040 Fourier pixels. Only the error calculation uses the true vectors.

For your own data, group the frames by orientation with phase steps of 0°, 120° and 240° in each group. Supply a centered detection OTF and the expected pattern frequency in cycles per field of view. Reuse the model for stacks with the same calibration.

`q_dy_dx` gives row and column components in Fourier pixels. `phi_rad` is the phase at the first pixel in radians. `modulation` is the effective modulation in the frequency overlap.

For an NVIDIA GPU with CuPy installed, use `PCVP(otf, q_expected, gpu=True)`. Set `mixed=True` to use single precision for local refinement.
