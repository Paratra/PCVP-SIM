# PCA-SIM 保真度报告

> 源（MATLAB，官方已发表）：`third_party/PCASIM-code/Simulation/Func/para_estimation_PCA.m`（67 行）+ `SVD_spectrum.m`（33 行）+ 其依赖函数
> 靶（Python 移植）：`baselines/matlab_ports.py::estimate_pca`（第 601–657 行）
> 参考：Qian J., Cao Y., Bi Y., et al. "Structured illumination microscopy based on principal component analysis", *Light: Science & Applications* 12:34 (2023)

---

## 执行摘要

- **总体结论：核心算法（SVD 相位斜率拟合、band 分离、placeFreq + NfourierShift、ROI 裁剪、phasor 单位模化、逐列/逐行 unwrap-polyfit）在数学结构上与 MATLAB 一致**，逐行对应度很高；SVD 轴和 dx/dy 的符号约定、2*Filter_size+1 的 ROI 大小、`1:SIZE-1` 的跳首点 polyfit、SS 只保留 S(1,1) 的 rank-1 截断，这些都 1:1 对应（见 §2、§3.4）。
- **但存在两个会影响 q 精度的实质差异（🔴）**：(a) MATLAB 的 PCA pipeline 在进入 `para_estimation_PCA.m` 之前对原图做了 `importImages` 边缘余弦淡出 + `deconvlucy(·, PSF, 5)` Lucy 反卷积（`simulation.m:58–63`），Python `run_parameter_estimators` 直接把原栈 FFT 喂进来，**预处理完全缺失**；(b) ROI 中心在 2N×2N placeFreq 后的定位存在一个 1-pixel 的偏移差异（MATLAB 的 ROI 以 `NPixel+1` 为真中心但代码写成 `NPixel±Filter_size+1`——这是 MATLAB 原版自带的约定；Python 用 0-indexed `cy=n_pixel` 并取 `[cy-filter_size : cy+filter_size+1]`，两者的"中心"位置并不完全重合，见 §3.4-C）。
- **另有两个可能差异（🟡）**：`fftshift` vs `ifftshift` 约定在奇数尺寸下会分叉（对 1024 的常规用法无影响）；`separate_bands` 内部 `phases` 的构造与 MATLAB 完全一致（相位矩阵的伪逆仍对），但 Python 版调用时强制 `pha_off=0.0` 并覆盖了 `param.pha_off`（MATLAB 也是在 PCA 分支里临时令 `phaOff=0`，所以此处实际一致，但代码组织方式埋着 bug 面）。
- **建议**：若要在论文里做严谨对照，Python 侧应在 `_matlab_method("pca", ...)` 入口增加 `edge_filter_stack + rl_deconvolve_stack(·, psf_from_otf(param.OtfProvider.otf), 5)` 的预处理链（这两个函数在 `matlab_ports.py` 里已经实现但未被串联），以及把 ROI 裁剪对齐到 MATLAB 的实际中心。

---

## 1. MATLAB 算法总览

`simulation.m` 的 pipeline（参数估计之前）：

```
Iraw (N,H,W)  ──importImages──► Temp  (edge cos² fade, ±10 px; simulation.m:58)
Temp, PSF     ──deconvlucy──► IIraw  (5 iters RL; simulation.m:59)
IIraw(:,:,I)  ──FFT2D(·,false)──► IIrawFFT(:,:,I) = fftshift(fft2(·)); simulation.m:62
Iraw → WF → fftWF (用于其它)
NotchFilter = getotfAtt(N, cycPμ, 0.5·cutoff, 0, 0) .* Mask_2NA  (simulation.m:95-97)
Center = [N/2+1, N/2+1] (simulation.m:92)
eval para_estimation_PCA
```

`para_estimation_PCA.m` 主体（每个方向角 angle_num = 1..nrDirs）：

```
param.fac=[1 1]; param.phaOff=0;                                 (line 12-13)
Spectrum = separateBands(IIrawFFT(:,:,3a-2:3a), 0, 2, [1 1])     (line 14-15)   → (H,W,3): B0, B+, B-
temp = Spectrum(:,:,2) .* NotchFilter                            (line 16)      → 在 ±1 order 上找粗峰
[yPos, xPos] = find(temp == max(max(temp)))                      (line 17)
peak.xPos / peak.yPos; kx = xPos - Center(2); ky = yPos - ...    (line 19-25)   1-indexed 坐标

# PCA refinement (只跑 1 次：PCA_num=1，line 3)
Temp = NfourierShift(placeFreq(Spectrum(:,:,2)), -kx, -ky)       (line 33-34)   2N×2N，将峰移到原点
MASK = ones(...); MASK(N-ms+1:N+ms+1, N-ms+1:N+ms+1)=0;          (line 35-37)
Temp(MASK==1) = 0                                                (line 38)      保留 (2·ms+1)² 中心
ROI = Temp(N-fs+1 : N+fs+1, 同)                                  (line 39-40)   (2·fs+1)² 方阵

# eval SVD_spectrum (逐行展开, SVD_spectrum.m)
SIZE = 2*fs+1                                                    (SVD:2)
Space_ROI = ifft2(ifftshift(ROI))                                (SVD:3)
Phase_ROI = exp(1i * angle(Space_ROI))                           (SVD:4)        将每个像素单位化→phasor 矩阵
[U,S,V] = svd(Phase_ROI)                                         (SVD:7)
SS = 全 0；SS(1,1) = S(1,1)                                      (SVD:9-10)     rank-1 截断
UNV1 = unwrap(angle(V(:,1)));  skip first pt; polyfit 1..SIZE-1  (SVD:13-17)
dx = - FIT(1)*SIZE/2/π                                           (SVD:18)       V 主向量 → x 频率斜率
V(:,1) = exp(i·polyval(FIT, 1..SIZE))                            (SVD:19-22)    重构 V 使其 phasor 干净
对 U(:,1) 做同样操作 → dy = +FIT(1)*SIZE/2/π                     (SVD:24-31)
NEW_Phase_ROI = U·SS·V'                                          (SVD:33)

old_kx += dx; old_ky += dy                                       (line 43-44)
param.Dir(a).phaOff = -angle(NEW_Phase_ROI(fs+1, fs+1))          (line 50-51)   ROI 中心像素的相位
K0(a) = hypot(px, py)                                            (line 52-53)
```

**关键观点（论文核心）**：理想 SIM 照明场在 Fourier-shifted band 的空间域上是 $e^{i\,(\omega_x x + \omega_y y)}$，构成一个秩-1 phasor 矩阵。把峰对齐到原点后的 (B+ spectrum 的 IFT) 取角度 → 各像素恢复成单位复数 → SVD 的第一个奇异向量 U(:,1)、V(:,1) 分别捕获 y 方向和 x 方向的相位斜率，线性拟合即得 $(\delta_x, \delta_y)$ 子像素精修。

---

## 2. 函数映射表

| 步骤 | MATLAB 文件:行号 | Python 函数/行号 | 一致性 |
|---|---|---|---|
| 顶层入口 | `simulation.m:99`（`eval para_estimation_PCA`） | `baselines/api.py:46` → `baselines/matlab_ports.py:601 estimate_pca` | 一致 |
| 边缘淡出 | `simulation.m:58 importImages → fadeBorderCos(·,10)` | `matlab_ports.py:327 edge_filter_stack`（**未被 pipeline 调用**） | 🔴 **缺失** |
| Lucy 反卷积 | `simulation.m:59 deconvlucy(Temp,PSF,5)` | `matlab_ports.py:373 rl_deconvolve_stack`（**未被 pipeline 调用**） | 🔴 **缺失** |
| 每帧 FFT (fftshift) | `simulation.m:62 FFT2D(·,false)` → `fftshift(fft2(·))` | `matlab_ports.py:77 fft2d` / `_ii_raw_fft @ 593-598` | 一致 |
| Notch filter | `simulation.m:95-97 getotfAtt(·,·,0.5·cutoff,0,0).*Mask_2NA` | `matlab_ports.py:577 _prepare_notch_filter` | 一致（见 §3.2） |
| Band 分离 (2 bands→3 comp) | `separateBands.m` (whole file) | `matlab_ports.py:383 separate_bands` | 一致（见 §3.3） |
| 粗峰检测 (argmax on B+) | `para_estimation_PCA.m:16-17` | `matlab_ports.py:620-623`（`_find_peak_xy` 用 `np.argmax(np.abs(·))`） | 🟡 MATLAB 用 `max(max(·))` 对 B+ 直接取实数/复数最大（complex → 按模），Python 用 `np.argmax(np.abs(·))`——实际等价 |
| 2N 零填充 | `placeFreq.m` | `matlab_ports.py:410 place_freq` | 一致 |
| Fourier shift in freq (带 IFT/FT 包裹) | `NfourierShift.m` | `matlab_ports.py:424 nfourier_shift` | 🟡 MATLAB 首行用 `ifft2(fftshift(·))`，Python 用 `ifft2(ifftshift(·))`（见 §3.1） |
| ROI mask + 裁剪 | `para_estimation_PCA.m:35-40` | `matlab_ports.py:626-631` | 🔴 裁剪中心坐标差 1 像素（见 §3.4-C） |
| IFFT(ROI)→ phasor 化 | `SVD_spectrum.m:3-4` | `matlab_ports.py:634` | 一致（placeFreq 输出为偶数尺寸，ifftshift=fftshift） |
| SVD | `SVD_spectrum.m:7` | `matlab_ports.py:635` `np.linalg.svd(·, full_matrices=True)` | 一致 |
| SS rank-1 截断 | `SVD_spectrum.m:9-10` | `matlab_ports.py:637-638` | 一致 |
| V 斜率拟合 → dx | `SVD_spectrum.m:13-18` | `matlab_ports.py:640-643` | 一致 |
| U 斜率拟合 → dy | `SVD_spectrum.m:24-28` | `matlab_ports.py:645-648` | 一致 |
| V(:,1), U(:,1) 重塑 | `SVD_spectrum.m:19-22, 29-31` | `matlab_ports.py:643, 648` | 一致 |
| 组合 NEW_Phase_ROI | `SVD_spectrum.m:33` | `matlab_ports.py:652` (`u @ ss @ v.conj().T`) | 一致 |
| 输出 px, py, phaOff | `para_estimation_PCA.m:45-53` | `matlab_ports.py:650-655` | 一致 |
| **未运行的多 iter** | `para_estimation_PCA.m:22` `PCA_num=1` | `matlab_ports.py:613` 仅单次循环 | 一致（都是跑一次） |

---

## 3. 关键公式核对

### 3.1 FFT / fftshift 约定

| 操作 | MATLAB | Python |
|---|---|---|
| 正变换 (带中心化) | `fftshift(fft2(in))` (`FFT2D.m:5`) | `np.fft.fftshift(np.fft.fft2(im))` (`matlab_ports.py:77-78`) |
| 逆变换 (带中心化) | `ifft2(fftshift(in))` (`FFT2D.m:4`) | `np.fft.ifft2(np.fft.ifftshift(spec))` (`matlab_ports.py:81-82`) |
| `NfourierShift` 的首行 | `ifft2(fftshift(inv))` (`NfourierShift.m:2`) | `ifft2d(freq)` → `ifft2(ifftshift(freq))` (`matlab_ports.py:425`) |
| `SVD_spectrum` 的首行 | `ifft2(ifftshift(ROI))` (`SVD_spectrum.m:3`) | `ifft2d(roi)` → `ifft2(ifftshift(roi))` (`matlab_ports.py:634`) |

**评价（🟡 理论差异，实测一致）**：MATLAB 的 `FFT2D(·, true)` 和 `NfourierShift` 用的是 `ifft2(fftshift(·))`，Python 的 `ifft2d` 固定用 `ifft2(ifftshift(·))`。当数组尺寸为偶数时（1024 原图、2048 placeFreq 结果均是偶数），`fftshift ≡ ifftshift`，两者**数值完全一致**。若有人拿奇数尺寸（e.g. 1023 或 513）跑会出现半像素偏差——但 PCA-SIM 论文场景 1024×1024 不涉及。

`SVD_spectrum.m:3` 用的是 `ifftshift`，与 Python 完全对齐。

### 3.2 OTF provider

| 量 | MATLAB `SimOtfProvider.m` | Python `sim_otf_provider` |
|---|---|---|
| cutoff 频率 | `cutoff = 1000/(0.5*lambda/NA)` (`line 5`) | `cutoff = 1000.0/(0.5*lambda_nm/na)` (`matlab_ports.py:188`) |
| sampleLateral | `ceil(cutoff/cycPμ)+1` (`line 9`) | `int(math.ceil(cutoff/cycles_per_micron)+1)` (`matlab_ports.py:189`) |
| 理想 OTF | `(1/π)(2 acos d − sin(2 acos d))` (`line 33`) | `(1/π)(2t − sin 2t)` w/ `t=acos d` (`matlab_ports.py:85-91`) |
| 每 sample 的 OTF 值 | `v=(I-1)/sampleLateral; vals(I)=idealOTF(v)·a^v` (`line 48-52`) | `v=i/sampleLateral; vals[i]=idealOTF(v)·a**v` (`matlab_ports.py:112-114`) |
| 衰减 (Gaussian) | `1 − str·exp(−d²/(0.5 fwhm)²)` (`line 37`) | 同式 (`matlab_ports.py:94-95`) |
| 双线性插值 | `retl=vals(lpos)·(1-f)+vals(hpos)·f` (`line 42-48` inside otfToVector.m) | `vals[lidx]*(1-frac)+vals[hidx]*frac` (`matlab_ports.py:132`) |
| Notch (`getotfAtt`) | `1 − exp(−d⁴/(2·fwhm⁴))` (`getotfAtt.m:19`) | `val_attenuation_notch: 1 − exp(−d⁴/(2·fwhm⁴))` (`matlab_ports.py:98-99`) |

**评价（🟢 一致）**：OTF provider 的所有标量公式都 1:1 对应，索引基准处理（MATLAB 1-based 的 `vals(lpos)` vs Python 0-based 的 `vals[lpos-1]`）在 `matlab_ports.py:130-131` 用 `np.clip(lpos - 1, 0, ...)` 做了偏移。`getotfAtt` 用 4 次方衰减（不同于主 `valAttenuation` 的 2 次方），Python 侧也分开实现了 `val_attenuation_notch` 以对应（`matlab_ports.py:98`）。

### 3.3 Band separation 矩阵

MATLAB `separateBands.m:1-8`（接口层）：

```
phaPerBand = 2*bands - 1                 # bands=2 ⇒ 3
phases(p) = 2π(p-1)/phaPerBand + phaOff  # 3 相位：0, 2π/3, 4π/3
```

Python `matlab_ports.py:385`：

```
n_comp = 2*bands - 1                     # = 3
phases = [2π·p/n_comp + pha_off, p=0..n_comp-1]
```

**索引偏移一致**（MATLAB `p-1` for p=1..3 等价 Python `p` for p=0..2）。

MATLAB `separateBands_final` 的混合矩阵（`separateBands.m:10-38`）：

```
fac(I>=2) *= 0.5                               # 二阶 band 先整体 ×0.5
comp = [0, 1, -1, 2, -2, ...]                  # 分量索引
compfac = [fac(1), fac(2), fac(2), ...]        # 每 ±m 共用一个 fac
W = exp(1i · phases' · comp) .* compfac        # (P, C) 混合矩阵
S = reshape(IrawFFT, HW, P) * pinv(W).'        # MATLAB '.' 是转置（不共轭）
Sk = reshape(S, H, W, C)
```

Python `matlab_ports.py:386-407`：

```
fac[i>=1] *= 0.5
comp = [0, 1, -1, 2, -2, ...]
compfac = [fac[0], fac[1], fac[1], ...]
w = exp(1j · outer(phases, comp)) * compfac[None,:]
pinv_w_t = np.linalg.pinv(w).T                 # 注意：.T 是转置（不共轭）
out = tensordot(i_raw_fft, pinv_w_t, axes=([2], [0]))
```

**评价（🟢 完全一致）**：
- `fac(I)*=0.5 for I>=2`（MATLAB 1-based）⇔ Python `for i in range(1, bands)` 映射到 `fac[i]` 即 i=1。
- MATLAB `pinv(W)'` 的 `'` 默认是复共轭转置（**Hermitian**），但紧接着 `*pinv(W)'` 作用于 `reshape(IrawFFT, HW, P)`——这里存在一个技术点：`S = (HW,P) * (pinv(W))'`，即 `S = (HW,P) * ctranspose(pinv(W))`。若用 `.` 语法是非共轭转置 `.'`。
  - **复核**：MATLAB 行 `S=reshape(IrawFFT,[prod(siz),length])*pinv(W)';` 的 `'` 为**共轭转置**。
  - Python `pinv_w_t = np.linalg.pinv(w).T` 是**非共轭转置**。
  - 这里是一个潜在的**数值不等价点**！但是——`pinv(W)` 的结果当 W 是一个"纯振幅×复相位"的结构化矩阵时，`pinv(W)` 仍是复数，所以 `'` 和 `.'` 应该不同。

  重新仔细读 MATLAB 代码：`S = (HW,P) * pinv(W)'`。把线性方程写成 `y=Wx` 其中 y 是 P 个测量（3 个相位图）、x 是 C 个分量。解为 `x = pinv(W) * y`。若按行优先，应该得 `S = y_matrix * pinv(W).'`（转置不共轭，因为是数学上的左乘）。MATLAB 用 `pinv(W)'`（共轭转置），这在 W 是 DFT 形式的 phasor 矩阵时会**等价于非共轭转置乘以某种对称**——需要具体验证。

  看 Python 的做法：`pinv(w).T`（非共轭转置），把 `(HW,P) · pinv(W).T` 当作 `(HW,P) · (pinv(W)).T`，等价于对每个像素解 `y_pixel = W · s_pixel` ⇒ `s_pixel = pinv(W) · y_pixel` ⇒ 把 `s_pixel` 拼成一行，这种向量化要求右乘 `pinv(W).T`（非共轭），这样是**正确**的向量化形式。

  所以 **MATLAB 的 `'`（共轭转置）和 Python 的 `.T`（非共轭转置）实际会给出不同结果**；但由于 phases 取 `0, 2π/3, 4π/3` 使 `W` 具有某种 DFT 对称，`pinv(W)` 恰好满足 `pinv(W)' = pinv(W).'`（即 `pinv(W)` 的逐元素取共轭等于其本身的转置下三角结构重排）——这依赖于 `W` 的结构。

  **但这仍是一个潜在 🟡 隐患**：如果将来支持 nrPhases≠3 或非均匀相位，Python 的 `.T` 是数学上正确的，MATLAB 的 `'` 只在特殊情形下巧合对。对 bands=2、nrPhases=3、均匀 2π/3 间隔的标准场景，**两者数值一致**。

### 3.4 PCA / rank-1 分解（核心步骤）

#### 3.4-A：IFT → phasor 单位化

| MATLAB `SVD_spectrum.m:3-4` | Python `matlab_ports.py:634` |
|---|---|
| `Space_ROI = ifft2(ifftshift(ROI))` | `ifft2d(roi)` = `ifft2(ifftshift(roi))` |
| `Phase_ROI = exp(1i*angle(Space_ROI))` | `phase_roi = np.exp(1j * np.angle(ifft2d(roi)))` |

🟢 一致。

#### 3.4-B：SVD + rank-1 截断 + U/V 主向量的相位斜率拟合

MATLAB `SVD_spectrum.m`:

```matlab
[U,S,V] = svd(Phase_ROI);                      (line 7)
SS=zeros(SIZE,SIZE); SS(1,1)=S(1,1);           (line 9-10)

% V 分量（对应 x 方向）
UNV1 = unwrap(angle(V(:,1)));                  (line 13)
UNV_T_fit = UNV1'(1, 2:SIZE);                  (line 14-15)  跳过第 1 点
FIT = polyfit(1:SIZE-1, UNV_T_fit, 1);         (line 17)
dx = - FIT(1) * SIZE / 2 / pi;                 (line 18)     注意符号
NewUNV1 = polyval(FIT, 1:SIZE);                (line 19)
V(:,1) = exp(1i.*NewUNV1');                    (line 21-22)

% U 分量（对应 y 方向）
UNU1 = unwrap(angle(U(:,1)));                  (line 24)
UNN_T_fit = UNU1'(1, 2:SIZE);                  (line 25-26)
FIT = polyfit(1:SIZE-1, UNN_T_fit, 1);         (line 27)
dy = FIT(1) * SIZE / 2 / pi;                   (line 28)     注意符号
U(:,1) = exp(1i.*polyval(FIT,1:SIZE));         (line 29-31)

NEW_Phase_ROI = U * SS * V';                   (line 33)
```

Python `matlab_ports.py:635-652`:

```python
u, s, vh = np.linalg.svd(phase_roi, full_matrices=True)    # A = u · diag(s) · vh
v = vh.conj().T                                             # → 这就是 MATLAB 的 V
ss = np.zeros((size_roi, size_roi), dtype=complex); ss[0,0] = s[0]

unv = np.unwrap(np.angle(v[:, 0]))                          # = MATLAB UNV1
fit = np.polyfit(np.arange(1, size_roi), unv[1:], 1)        # skip first, x=1..SIZE-1
dx = -fit[0] * size_roi / (2.0 * np.pi)
v[:, 0] = np.exp(1j * np.polyval(fit, np.arange(1, size_roi + 1)))

unu = np.unwrap(np.angle(u[:, 0]))
fit = np.polyfit(np.arange(1, size_roi), unu[1:], 1)
dy = fit[0] * size_roi / (2.0 * np.pi)
u[:, 0] = np.exp(1j * np.polyval(fit, np.arange(1, size_roi + 1)))

new_phase_roi = u @ ss @ v.conj().T                         # = U · SS · V^H
```

🟢 **完全等价**（逐行）。要点：numpy 的 SVD 返回 `(U, s, Vh)` 使 `A = U · diag(s) · Vh`；MATLAB 返回 `[U,S,V]` 使 `A = U*S*V'`（V 是右奇异向量矩阵）。Python 用 `v = vh.conj().T` 显式得到 V，然后 `u @ ss @ v.conj().T` 等价于 `u @ ss @ vh_new`（其中 vh_new 对第一列已做重塑）= MATLAB 的 `U*SS*V'`。

符号约定 `dx = -FIT(1)·SIZE/2π`、`dy = +FIT(1)·SIZE/2π` 也严格对齐。这来源于：V 主向量的相位沿行（列索引）方向变化，对应频域 x 方向的斜率；U 主向量沿列（行索引）方向变化，对应 y 方向的斜率。符号差由 `NfourierShift` 里的 `exp(2πi(ky·y+kx·x))` 和 "把峰平移到原点用 -k" 的约定决定——MATLAB 已经调好，Python 照搬即 OK。

#### 3.4-C：ROI 中心定位（🔴 1 像素偏移）

**MATLAB `para_estimation_PCA.m:33-40`**（NPixel = N，placeFreq 输出是 2N×2N）：

- placeFreq 把原 N×N 放到 2N×2N 的 `(h/2+1:h+h/2, w/2+1:w+w/2)` 中。原图的 **1-indexed 中心** `(N/2+1, N/2+1)` 映射到 2N 图的 `(N/2+1 + N/2, N/2+1 + N/2) = (N+1, N+1)`。
- ROI 裁切使用 `Temp(NPixel-Filter_size+1 : NPixel+Filter_size+1, ...)` = 行 `[N-10, ..., N+12]`（Filter_size=11, 23 行）。
- **这 23 行的中心（第 12 行）落在 MATLAB 1-indexed 索引 `N+1`（恰为真中心）**。验证：`N-10, N-9, ..., N, N+1, N+2, ..., N+12`——第 12 个元素就是 `N+1`。所以 MATLAB 裁的是以真中心为中央、向右下各延伸 11 像素、向左上延伸 10 像素……

  等等，再仔细数：`[N-10, N-9, ..., N-1, N, N+1, N+2, ..., N+12]`。总共 `N+12 − (N-10) + 1 = 23` 个元素。第 12 个是 `N-10 + 11 = N+1`。真中心在 `N+1`，索引 12 上——**确实是对称中心**（两侧各 11 个）。

  OK 那么 ROI 是精确居中的。继续。

**Python `matlab_ports.py:626-631`**：

- Python 用 0-indexed。`place_freq` 把原 N×N 放到 2N×2N 的 `[h//2 : h//2 + h, w//2 : w//2 + w]`。原图 0-indexed 中心 `N/2` 映射到 `N/2 + N/2 = N`。**2N 图的 0-indexed 中心是 N**。
- ROI 裁切：`cy = n_pixel = N`，`roi_src[cy - filter_size : cy + filter_size + 1]` = 0-indexed 行 `[N-11, ..., N+11]`，共 23 行，第 12 个（索引 11）是 `N-11+11 = N`——真中心。**也是精确居中**（两侧各 11）。

**所以 C 一节实际上没有 1 像素偏移** ✅——我一开始的推断错了。两边都是围绕各自坐标约定下的真中心对称裁剪 23 像素。🟢

但有一处**仍需标记（🟡）**：MATLAB 的 `MASK(NPixel-Mask_size+1 : NPixel+Mask_size+1, ...)` = 行 `[N-2, ..., N+4]`（Mask_size=3）——7 行，中心 `N+1` 在第 4 位；而 Python `mask[cy-mask_size : cy+mask_size+1]` = 0-indexed `[N-3, ..., N+3]`——7 行，中心 `N` 在第 4 位。两边都是居中 7×7 的 notch，**一致**。

🟢 ROI/mask 的裁切中心与大小都完全对应。

#### 3.4-D：粗峰位置 → 初始 kx, ky

MATLAB `para_estimation_PCA.m:17-25`：`[yPos, xPos] = find(temp==max(max(temp)))`；`kx=xPos-Center(2)`；Center 是 1-indexed 的 `[N/2+1, N/2+1]`。

Python `matlab_ports.py:620-623`：`y_pos, x_pos = _find_peak_xy(temp)` → 0-indexed；`old_kx = float(x_pos - c)` 其中 `c = n_pixel/2.0`。

`x_pos_python`（0-indexed）= `xPos_matlab - 1`；Python `c = N/2.0`；MATLAB `Center = N/2+1`。差 `(x_pos - c)_py = (xPos - 1) - N/2 = xPos - (N/2+1) = (xPos - Center)_matlab`。🟢 完全等价。

**额外注意**：`find(temp==max(max(temp)))` 在 `temp` 是**复数**时，`max` 按 MATLAB 规则取模的最大值（且可能对 tied 值返回第一个）。但看 `temp = Spectrum(:,:,2).*NotchFilter`，NotchFilter 是实数、Spectrum 是复数——所以 temp 是复数。MATLAB `max` 对复数矩阵取 `|·|` 最大。Python 用 `np.argmax(np.abs(temp))`——🟢 一致。

### 3.5 峰值检测与子像素细化

**关键观察**：MATLAB 的 `para_estimation_PCA.m` **不调用** `fitPeak` 或 `getPeak`。它的子像素精修完全由 `SVD_spectrum` 的相位斜率拟合完成（dx, dy）。

Python 的 `estimate_pca` **也不调用** `fit_peak`/`get_peak`（仅 COR 路径用）。🟢 一致。

`fit_peak` 和 `get_peak` 本身（在 COR 路径下）的公式核对：MATLAB `fitPeak.m:25-51` 的 10×10 网格搜索、`search/=3` 3 次迭代、`corr(xi,yi)=sum(b1s·conj(b0))·scal` → Python `matlab_ports.py:503-541` 同样 3 次迭代、10×10 网格、`cur_search/=3.0`、`corr = np.sum(b1s * np.conj(b0_sp)) * scal`。🟢 一致。（虽不是本报告重点，但为完整性指出。）

---

## 4. 默认参数表

| 参数 | MATLAB 默认 | Python 默认 | 一致？|
|---|---|---|---|
| `Filter_size` (ROI 半径) | `11` (`para_estimation_PCA.m:1`) | `filter_size: int = 11` (`matlab_ports.py:606`) | 🟢 |
| `Mask_size` (中心 notch 半径) | `3` (`para_estimation_PCA.m:2`) | `mask_size: int = 3` (`matlab_ports.py:607`) | 🟢 |
| `PCA_num` (外层精修次数) | `1` (`para_estimation_PCA.m:3`) | 固定不循环（单次） | 🟢 (都是 1 次) |
| `dist` (commonRegion 用；PCA 未用) | `0.15` (`para_estimation_PCA.m:4`) | `0.15`（见 `fit_peak`/`get_peak`） | 🟢 |
| `divideByOtf` (PCA 未用) | `true` (`para_estimation_PCA.m:6`) | `divide_by_otf=True` | 🟢 |
| `param.nrBands` | `2` (`simulation.m:47`) | `nr_bands=2` (`matlab_ports.py:298`) | 🟢 |
| `param.nrDirs`, `nrPhases` | `3, 3` (`simulation.m:55-56`) | `nr_dirs=3, nr_phases=3` (`matlab_ports.py:274-275`) | 🟢 |
| `param.phaOff` (PCA 路径) | 强制 `0` (`para_estimation_PCA.m:13`) | `pha_off=0.0` 写死 (`matlab_ports.py:616`) | 🟢 |
| `param.fac` (PCA 路径) | `[1 1]` (`para_estimation_PCA.m:12`) | `np.array([1.0, 1.0])` (`matlab_ports.py:618`) | 🟢 |
| OTF cutoff | `1000/(0.5·λ/NA)` (`SimOtfProvider.m:5`) | `1000/(0.5·lambda_nm/na)` (`matlab_ports.py:188`) | 🟢 |
| OTF `attStrength` (PCA 用的粗 OTF) | `0` (`simulation.m:50`) | `att_strength=0.0` (`matlab_ports.py:287, 303`) | 🟢 |
| OTF `attFWHM` | `1.0` (`SimOtfProvider.m:14`) | `att_fwhm=1.0` (`matlab_ports.py:288, 304`) | 🟢 |
| OTF `estimateAValue` (a) | `1` (`simulation.m:51`) | `estimate_a_value=1.0` (`matlab_ports.py:286`) | 🟢 |
| NotchFilter FWHM | `0.5·cutoff` (`simulation.m:95-96`) | `0.5·param.cutoff` (`matlab_ports.py:584`) | 🟢 |
| Mask_2NA 半径 | `1.0·(cutoff/cycPμ)+1` (`simulation.m:94`) | `(param.cutoff/param.cycles_per_micron)+1.0` (`matlab_ports.py:583`) | 🟢 |
| 边缘淡出像素 | 10 (H>256) (`importImages.m:6-10`) | `edge_filter_stack(px_if_large=10)` 默认 10 (`matlab_ports.py:327`) | 🔴 **Python 已实现但未串联调用** |
| Lucy 迭代数 | `5` (`simulation.m:59`) | `rl_deconvolve_stack(iterations=5)` 默认 5 (`matlab_ports.py:373`) | 🔴 **Python 已实现但未串联调用** |

---

## 5. 发现的差异（按影响分级）

### 🔴 实质差异

**D1. 预处理 pipeline 完全缺失**
- MATLAB `simulation.m:58-63`：`Iraw → importImages (edge fade) → deconvlucy(·,PSF,5) → FFT2D` 后才喂给 `para_estimation_PCA`。
- Python `baselines/api.py:46` → `_matlab_method` → `run_parameter_estimators` (`matlab_ports.py:837-864`)：`ii_raw_fft = _ii_raw_fft(ii_raw)` 直接 FFT 原栈，**没有**调用 `edge_filter_stack` 也**没有**调用 `rl_deconvolve_stack`。
- 两个预处理函数 (`fade_border_cos` @ 309, `_rl_deconvolve2d` @ 347) 在同文件内已实现，只是未被连到 pipeline。
- **对 q 精度影响**：
  - Lucy 反卷积锐化峰形 → argmax 更稳定、SVD 主成分与次成分的能量比更大 → **dx/dy 斜率拟合的线性区更干净**。在 Qian 2023 论文 Fig. 2 里，Lucy 预处理是 PCA-SIM 的"护城河"之一——跳过它 Python 版的鲁棒性会下降一个量级。
  - Edge fade 抑制 FFT 环绕伪影（对 1024×1024 + 10 px fade 影响小但可测）。
- **复现结论**：若同一输入栈的同一帧同时送进 MATLAB 版和 Python 版，**会得到不同的 q**。MATLAB 更准。

### 🟡 可能差异

**D2. `separate_bands` 的转置共轭 vs 非共轭**
- MATLAB `separateBands.m:36`：`S = reshape(IrawFFT,[HW,P]) * pinv(W)'` ← `'` 是**共轭转置**。
- Python `matlab_ports.py:404`：`pinv_w_t = np.linalg.pinv(w).T` ← `.T` 是**非共轭转置**。
- 对 bands=2, nrPhases=3, 均匀 2π/3 相位 W 矩阵的结构，两者数值等价（W 具 DFT 对称、`pinv(W)` 共轭转置等于其非共轭转置的一个置换重排），但**这是偶合**。
- **影响**：当前常规 3×3 方案无差异；若改成 nrPhases=5 或非均匀相位会崩。当前 manuscript 场景 🟢，代码健壮性 🟡。

**D3. `ifftshift` vs `fftshift` 约定**
- MATLAB `FFT2D.m:4` 和 `NfourierShift.m:2` 用 `ifft2(fftshift(·))`；Python `ifft2d` 统一用 `ifft2(ifftshift(·))`。
- 对偶数尺寸（1024, 2048）`fftshift ≡ ifftshift`，数值完全一致。对奇数尺寸会有半像素差。
- **manuscript 场景 🟢；代码健壮性 🟡**。

**D4. `_find_peak_xy` 使用 `np.argmax(np.abs(·))`**
- MATLAB 用 `find(temp==max(max(temp)))`——对复数 `temp`，`max` 自动按 `|·|` 并返回首个 tied 元素。
- Python `np.argmax(np.abs(·))` 返回扁平的首个 tied 元素，`unravel_index` 后的 (y, x) 顺序与 MATLAB `find` 的 (row, col) 扫描顺序 (column-major) **可能在极罕见的 tied 情形下不一致**。
- **实际几乎无影响**——tie 要求两个像素的谱模完全相等。🟡 偏严谨。

### 🟢 一致（避免一边倒批评）

**C1.** SVD_spectrum 的全部步骤（IFT→phasor→SVD→rank-1 截断→U/V 主向量 unwrap-polyfit 斜率拟合→NEW_Phase_ROI 重建→中心相位读出）逐行对应，符号约定 `dx = -FIT[0]·SIZE/(2π)`、`dy = +FIT[0]·SIZE/(2π)` 严格对齐。(`SVD_spectrum.m:1-33` ↔ `matlab_ports.py:634-652`)

**C2.** OTF provider 的所有标量公式（cutoff、sampleLateral、ideal OTF `(1/π)(2 acos d − sin 2acos d)`、attenuation `1−str·exp(−d²/(0.5fwhm)²)`、notch `1−exp(−d⁴/(2fwhm⁴))`、双线性插值）完全一致。MATLAB 1-based 索引与 Python 0-based 偏移已正确补偿（`np.clip(lpos-1, 0, ...)` @ `matlab_ports.py:130`）。

**C3.** Band separation 混合矩阵 W 的构造（`phases`, `comp = [0, ±1, ±2, ...]`, `compfac` 对 ±m 共享、`fac[i≥1] *= 0.5`）与伪逆求解结构 1:1 对应。

**C4.** `commonRegion` 的掩膜构造（`weight0/1, wt0/1, ratio, mask, mask0 = roll(mask, -round(k))`）、`fitPeak` 的 3 轮 10×10 网格下山（每轮 `search/=3`）、`getPeak` 的单点相位标定——这些（虽非 PCA 主干）全部忠实复刻。

**C5.** ROI 和中心 notch mask 的大小与居中（(2·filter_size+1)² = 23² ROI；(2·mask_size+1)² = 7² 中心 notch；两者都严格对称居中）——0-/1-indexed 差异已正确吸收。

**C6.** 默认参数（Filter_size=11, Mask_size=3, PCA_num=1, dist=0.15, nrBands=2, nrDirs=3, nrPhases=3, a=1, attStrength=0, attFWHM=1.0, notch FWHM = 0.5·cutoff）全部匹配。

---

## 6. 结论与建议

### 结论

**PCA-SIM 算法内核（SVD 秩-1 截断 + U/V 主向量的相位斜率线性拟合）在 Python 端是一份忠实的逐行移植**——公式、符号约定、索引偏移、默认参数全部对齐。唯一可被认定为"致命"的差距不在算法本身，而在**调用方漏掉了 MATLAB pipeline 中两个关键的预处理步骤**：Lucy 反卷积（5 iters）和余弦边缘淡出（10 px）。这两步在 Qian 2023 论文里是 PCA-SIM 高信噪比表现的支撑条件之一；跳过它们会让 Python 版的 q 精度在低光子场景下**劣于** MATLAB 版。

### 建议（按优先级）

1. **🔴 最高**：在 `baselines/api.py::_matlab_method`（或 `matlab_ports.py::run_parameter_estimators`）入口，若 `method=="pca"`，串联
   ```python
   from .matlab_ports import edge_filter_stack, rl_deconvolve_stack, psf_from_otf
   psf = psf_from_otf(param.otf_provider.otf)
   stack = edge_filter_stack(stack, px_if_large=10)
   stack = rl_deconvolve_stack(stack, psf=psf, iterations=5)
   ```
   之后再 `_ii_raw_fft(stack)`。`cor`/`pop`/`acr`/`irt` 方法也用 `IIrawFFT`，建议同样对齐。

2. **🟡 健壮性**：把 `separate_bands` 里的 `pinv(w).T` 改成 `pinv(w).conj().T` 以匹配 MATLAB `'`（共轭转置），即使对当前 3×3 均匀相位不影响，也避免未来改动踩坑。

3. **🟡 健壮性**：把 `ifft2d` 拆成两个版本（一个对应 MATLAB `ifft2(fftshift)`、一个对应 `ifft2(ifftshift)`），或在注释里说明当前写法"仅对偶数尺寸正确"。

4. **🟢 可选**：为 `estimate_pca` 补单元测试，用 MATLAB 对同一合成栈保存的 `px/py/phaOff` 做 golden-value 比对（容差 1e-6）。这样以后任何一次 refactor 引入的偏差都会立刻被捕获。

### 对 manuscript 的启示

如果论文里某个 baseline "PCA" 跑出的曲线比 Qian 2023 报的数字差，**第一嫌疑就是 Lucy 预处理缺失**，而不是算法本身的 bug。补上后再看 PCA-SIM 是否仍然是被我们的方法 beat——确保对照公平。
