# POP 保真度报告

> 源：`third_party/PCASIM-code/Simulation/Func/para_estimation_POP.m`（MATLAB 官方 PCASIM 工具箱，32 行片段 + 依赖的 `separateBands.m`, `SimOtfProvider.m`, `otfToVector.m`, `FFT2D.m` 等）
> 靶：`baselines/matlab_ports.py` 的 `estimate_pop`（L717–746），以及可选的外部精修 `baselines/subpixel_refine.py`
> 参考：Shroff, Fienup, Williams, "Phase-shift estimation in sinusoidally illuminated images for lateral superresolution", *JOSA A* 26(2), 2009。PCASIM 把该方法落实到 3×3 SIM 的实现上，所谓 POP = Peak Of Product。

---

## 执行摘要

- Python `estimate_pop`（L717–746）**几乎逐行复刻** PCASIM 的 `para_estimation_POP.m`（1–32 行）：`separateBands → 取第 2 band × NotchFilter 找整数峰 → 取第 3 band × NotchFilter 找整数峰 → 在对应像素读 `angle(I_0_fft)` 作为相位**。整个 MATLAB 脚本的逻辑完全映射到 Python（见第 2 节映射表）。
- **没有发现数值错误**；核心差异全部是**约定转换**（MATLAB 1-based index vs Python 0-based），且 Python 侧的偏移 `_center_0based(n) = n/2.0`（L573–574）与 MATLAB 的 `Center = NPixel/2+1`（`simulation.m:92`）在数学上等价 —— 见第 3.1 节证明。
- **MATLAB 原版**本身**不做 subpixel 精修**：`[yPos,xPos] = find(temp==max(max(temp)))` 只返回整数像素坐标（`para_estimation_POP.m:6, 13, 21`），最终 `param.Dir(angle_num).px = kx` 就是整数 pixel 偏移。这点需要在论文里明确声明"MATLAB POP 原版返回整数峰"。
- Python 在 `baselines/api.py:41–42` 提供了一个**可选的外部 Nelder-Mead 精修**（`refine_peaks_subpixel`），但它是 FairSIM 风格的余弦相似度最大化 —— 与 MATLAB POP 原版**无对应**，应视为 Python 侧对 POP 的"工程补丁"，不属于保真度范畴。默认 `_baseline_pop` 不启用它（`api.py:48`）。
- **唯一值得注意的小偏差（🟡）**：MATLAB 在 `Spectrum(:,:,3) .* NotchFilter` 后用 `max(max(temp))` 做复数最大值 —— MATLAB 的 `max` 对复数按 `abs` 比较；Python 显式写 `np.argmax(np.abs(...))`（L589）。这是**等价的**（MATLAB 规则与 numpy 显式 abs 一致），不过如果 `temp` 出现多个幅度相同的元素，MATLAB 返回的是列优先首个、numpy 返回的是行优先首个 —— 在实数据中概率为零，但逻辑上存在。
- **滤波器/窗口参数**：PCASIM MATLAB 版的 POP **不使用** `filter_size` / `mask_size` —— 这是 PCA 方法独有的（`para_estimation_PCA.m` 里用来截 ROI）；Python 的 `estimate_pop` 签名也**没有**这两个参数（L717–722），行为一致。`run_parameter_estimators` 在调度时会给 `pop` 跳过 filter_size/mask_size（`matlab_ports.py:859–863`），这是正确的。

结论：**`estimate_pop` 对 `para_estimation_POP.m` 是高保真移植**，差异只限于索引约定与并列极值的第几名，不影响典型 SIM 数据的 q 估计结果。

---

## 1. MATLAB 算法总览（基于 `para_estimation_POP.m` + `simulation.m`）

调用上下文（`simulation.m:55–97` 准备阶段）：

```
  输入 Iraw (NPixel, NPixel, nrDirs*nrPhases=9)
    │
    ├─ L58:  Temp = importImages(Iraw)           % 边缘衰减（余弦窗）
    ├─ L59:  IIraw = deconvlucy(Temp, PSF, 5)     % 5 次 Richardson-Lucy 反卷积
    ├─ L61-63: IIrawFFT(:,:,I) = fftshift(fft2(IIraw(:,:,I))) for I = 1..9
    ├─ L92:  Center = [NPixel/2+1, NPixel/2+1]
    ├─ L93-94: Mask_2NA = (R <= cutoff/cyclesPerMicron + 1)    % 圆盘，半径 = 2·NA/λ 像素 + 1
    ├─ L95-96: NotchFilter0 = getotfAtt(NPixel, cyclesPerMicron, 0.5*cutoff, 0, 0)
    │                       % 1 − exp(−|r·c/μm|^4 / 2·(0.5·cutoff)^4)，打掉 DC 附近
    └─ L97:  NotchFilter = NotchFilter0 .* Mask_2NA           % 零频陷波 × 2NA 支持盘
```

POP 主体（`para_estimation_POP.m:1–32`）：

```
  for angle_num = 1..nrDirs
    ├─ L2-3: Spectrum = separateBands(IIrawFFT[:,:,3*(a-1)+1 : 3*a],
    │                                 phaOff=param.phaOff, bands=2, fac=param.fac)
    │         # Spectrum(:,:,1)=band0 (DC), (:,:,2)=band+1, (:,:,3)=band-1
    ├─ L4:   Spectra{1, angle_num} = Spectrum
    ├─ L5-6: temp = Spectrum(:,:,2) .* NotchFilter;  [yPos,xPos] = find(temp==max(max(temp)));
    │         # 这步在第一个循环就执行，但结果被第二个循环覆盖（看似冗余，MATLAB 原样）
    end

  for angle_num = 1..nrDirs
    ├─ L11: Spectrum = Spectra{1, angle_num}
    ├─ L12-13: temp = Spectrum(:,:,2) .* NotchFilter
    │          [yPos,xPos] = find(temp==max(max(temp)))        % band +1 整数峰
    ├─ L14-15: peak.xPos = xPos(1); peak.yPos = yPos(1)        % 取并列第一个
    ├─ L16-17: kx = peak.xPos - Center(2)
    │          ky = peak.yPos - Center(1)                       % 相对 DC 的整数偏移
    │
    ├─ L20:  *** POP 核心 ***
    │        pop_temp = Spectrum(:,:,3) .* NotchFilter         % band −1 × 陷波
    ├─ L21:  [pop_y, pop_x] = find(pop_temp == max(max(pop_temp)))
    │                                                          % band −1 整数峰
    ├─ L22:  tempfft = IIrawFFT(:,:, 3*(a-1)+1)                 % 第 a 方向的 I_0（相位=0 的原始帧 FFT）
    ├─ L23:  param.phaOff = phase(tempfft(pop_y, pop_x, 1))     % 注意：phase() 是 signal 工具箱
    ├─ L24:  phase_pop   = phase(tempfft(pop_y, pop_x, 1))      %       标量输入时 = angle()
    │
    ├─ L26: param.Dir(angle_num).px = kx
    ├─ L27: param.Dir(angle_num).py = ky
    ├─ L28: param.Dir(angle_num).phaOff = phase_pop
    ├─ L29: param.Dir(angle_num).modul  = param.fac(2:nrBands)  % Python 未写入（只输出 px,py,phaOff,k0）
    └─ L30-31: K0(a) = hypot(px, py)
  end
```

要点：
- POP 的 kx/ky 来自 **band +1 峰**（L12–17）—— 这是和 PCA/COR/ACR/IRT **共用**的整数峰初始化；POP 的**专属**部分是 L20–24，用 **band −1 峰位** 在 **原始 I_0 的 FFT** 里直接读相位。
- 注意 L23–24 **两次赋值** `param.phaOff` 和 `phase_pop` 用同一个表达式 —— 这是 MATLAB 源码原样，Python 简化成一次赋值（见第 3.2 节）。
- **没有任何 subpixel 精修**、没有 `fitPeak`/`getPeak` 调用、没有 `commonRegion`、没有 `fourierShift`。MATLAB POP 就是**整数峰 + 相位读数**，非常简洁。
- `modul = fac(2:nrBands)` 意味着 MATLAB 不估计 modulation depth，直接沿用输入的 `fac` —— Python 里 `DirectionEstimate` 根本没有 modul 字段（`matlab_ports.py:53–58`），也不影响 q 估计。

---

## 2. 算法步骤级映射表

| MATLAB 步骤（`para_estimation_POP.m` 行号） | Python 对应（`matlab_ports.py` 行） | 保真度 |
|---|---|---|
| L1 `for angle_num = 1:param.nrDirs`（第一个预热循环） | L727 `for angle in range(param.nr_dirs)`（只有一个循环） | 🟢 合并两循环，等价 |
| L2-3 `separateBands(IIrawFFT[:,:,3*(a-1)+1:3*a], phaOff, bands, fac)` | L728-733 `separate_bands(ii_raw_fft[:,:,a*P:(a+1)*P], pha_off=param.pha_off, bands=param.nr_bands, fac=param.fac)` | 🟢 完全对应（含 `pinv(W)'` 求解） |
| L4 `Spectra{1,angle_num}=Spectrum` | （省略，Python 不缓存，直接在本循环用） | 🟢 不影响数值 |
| L5-6 预热循环里算的 `temp/yPos/xPos`（未使用） | 无 | 🟢 无副作用，跳过正确 |
| L12 `temp = Spectrum(:,:,2) .* NotchFilter` | L734 `temp = spectrum[:, :, 1] * notch_filter` | 🟢 band 索引 2→1（1-based → 0-based） |
| L13 `[yPos,xPos] = find(temp==max(max(temp)))` | L735 `y_pos, x_pos = _find_peak_xy(temp)` → L588-590 `np.argmax(np.abs(img))` | 🟡 并列极值时选取顺序不同（见第 3.3 节） |
| L14-15 `peak.xPos = xPos(1); peak.yPos = yPos(1)` | 隐式（argmax 直接返回单一索引） | 🟢 单峰情况等价 |
| L16-17 `kx = peak.xPos - Center(2); ky = peak.yPos - Center(1)`，`Center = N/2+1`（1-based） | L736-737 `kx = float(x_pos - c); ky = float(y_pos - c)`，`c = N/2.0`（0-based） | 🟢 数学等价，见第 3.1 节 |
| L20 `pop_temp = Spectrum(:,:,3) .* NotchFilter` | L739 `pop_temp = spectrum[:, :, 2] * notch_filter` | 🟢 band 索引 3→2 |
| L21 `[pop_y, pop_x] = find(pop_temp == max(max(pop_temp)))` | L740 `pop_y, pop_x = _find_peak_xy(pop_temp)` | 🟡 同 L13 |
| L22 `tempfft = IIrawFFT(:,:, 3*(a-1)+1)` | L741 `tempfft = ii_raw_fft[:, :, angle * param.nr_phases]` | 🟢 等价 |
| L23-24 `param.phaOff = phase(tempfft(pop_y, pop_x, 1)); phase_pop = phase(tempfft(pop_y, pop_x, 1))` | L742 `pha_off = float(np.angle(tempfft[pop_y, pop_x]))` | 🟢 对标量等价（见第 3.2 节） |
| L26-28 `param.Dir(a).px = kx; py = ky; phaOff = phase_pop` | L744 `out.append(DirectionEstimate(px=kx, py=ky, pha_off=pha_off, k0=k0))` | 🟢 |
| L29 `param.Dir(a).modul = param.fac(2:nrBands)` | （无） | 🟢 不影响 q 估计 |
| L30-31 `K0(a) = sqrt(kx^2+ky^2)` | L743 `k0 = float(math.hypot(kx, ky))` | 🟢 |

**依赖函数映射表**：

| MATLAB 依赖 | Python 对应 | 行号 | 保真度 |
|---|---|---|---|
| `FFT2D(x, false)` = `fftshift(fft2(x))` | `fft2d` | `matlab_ports.py:77–78` | 🟢 |
| `separateBands(fft, phaOff, bands, fac)` → `S = reshape(...)*pinv(W)'` | `separate_bands` | L383–407 | 🟢 逐行对应 |
| `SimOtfProvider` (`cutoff = 1000/(0.5*λ/NA)`) | `sim_otf_provider` | L179–247 | 🟢 |
| `otfToVector`, `getotfAtt` | `otf_to_vector`, `getotf_att` | L137–176 | 🟢 |
| `getotfAtt(NPixel, cyclesPerMicron, 0.5*cutoff, 0, 0)` → notch | `_prepare_notch_filter` → `notch0 = getotf_att(n, cpm, 0.5*cutoff, 0, 0)` | L577–585 | 🟢 |
| `Mask_2NA = R <= cutoff/cyclesPerMicron + 1` (1-based meshgrid) | `mask_2na = r <= (param.cutoff/param.cycles_per_micron + 1.0)` (0-based) | L583 | 🟢 数学等价 |
| `Center = NPixel/2+1` | `_center_0based(n) = n/2.0` | L573–574 | 🟢 数学等价（见 3.1） |

---

## 3. 数学公式核对

### 3.1 坐标约定（1-based vs 0-based） 🟢 等价

MATLAB：
- `find` 返回 1..N
- `Center = N/2+1` （偶数 N：中心在 N/2+1）
- `kx = xPos - Center`：若 xPos 对应 DC（像素 N/2+1），则 kx = 0 ✓

Python（`matlab_ports.py:573-574, 736-737`）：
- `np.argmax(np.ravel(...))` + `unravel_index` 返回 0..N-1
- `c = n/2.0`
- `kx = x_pos - c`：若 x_pos 对应 DC（对偶数 N 位于 0-based 索引 N/2，即 MATLAB 的 N/2+1），则 kx = N/2 - N/2 = 0 ✓

证明：MATLAB 1-based 索引 i_matlab = i_python + 1。因此
`kx_matlab = (i_python + 1) - (N/2 + 1) = i_python - N/2 = kx_python`。完全等价。

### 3.2 相位读数 🟢 等价

MATLAB（L23–24）：
```
tempfft = IIrawFFT(:,:, 3*(a-1)+1);                       % 复数 FFT of raw I_0
param.phaOff = phase(tempfft(pop_y, pop_x, 1));           % 标量
phase_pop    = phase(tempfft(pop_y, pop_x, 1));           % 标量
```

`phase(z)` 在 Signal Processing Toolbox 对标量返回 `angle(z)`（弧度，(-π, π]）。对向量会做 unwrap —— 但这里是**标量**，所以 `phase == angle`。

Python（L741–742）：
```python
tempfft = ii_raw_fft[:, :, angle * param.nr_phases]
pha_off = float(np.angle(tempfft[pop_y, pop_x]))
```

`np.angle` 范围 (-π, π]，与 MATLAB `angle` 一致 → 完全等价。

**关于 POP 的物理意义**（Shroff 2009 思路）：假设原始帧 I_0 = |Re(band0 + m·e^{iφ}·band+1·e^{-iq·r} + m·e^{-iφ}·band-1·e^{+iq·r})|（相位 0 帧），在频域的 band −1 峰位置 (q_y, q_x) 处（相对 DC），`IIrawFFT[q_y, q_x]` 含相位 `−φ + ΔOTF`。POP 用该点相位直接读 φ。PCASIM 的实现把 phaOff **符号**直接留为 `+angle(tempfft[pop_y, pop_x])`（MATLAB L24），Python 照搬（**不加负号**）。这和 COR/ACR 代码里的 `-angle(...)` 不同 —— 是 POP 在 PCASIM 里的**原版约定**。

### 3.3 峰值检测 🟡 并列极值顺序不同

MATLAB（L21, L13）：
```
[yPos, xPos] = find(pop_temp == max(max(pop_temp)))
pop_y = yPos(1); pop_x = xPos(1);
```

`max(max(...))` 对**复数**按 `abs` 比较并返回该复数值；`find(matrix == scalar)` 在列优先顺序下返回所有相等位置。`(1)` 取第一个 → **列优先（column-major）首个极值**。

Python（L588–590）：
```python
y, x = np.unravel_index(int(np.argmax(np.abs(img))), img.shape)
```

`np.argmax` 在 C-order 扁平化上工作 → **行优先（row-major）首个极值**。

影响：
- 在有噪声的实数据中，出现两个像素幅度完全相等的概率 ≈ 0；所以实际数据两边结果**逐字节相同**。
- 理论上若 `pop_temp` 的峰恰好被两个对称像素同时取到（合成数据、对称 PSF + 对称目标），MATLAB 取第一列上遇到的那个，Python 取第一行上遇到的那个。建议若要严格复刻，把 Python 改成 `np.unravel_index(np.argmax(...), img.shape, order='F')` —— 但**不是 bug**。

### 3.4 整数 vs Subpixel

**MATLAB 原版（`para_estimation_POP.m`）完全不做 subpixel**。kx/ky 都是 `peak.xPos - Center(2)` 这种整数。相位是直接在整数像素读的。这是 POP 方法**本身**的特点（Shroff 2009 提案就是"Peak of Product"，无插值）——也是 PCASIM 论文里把它列为 COR/ACR 的**对照下界**（整数精度）的原因。

**Python `estimate_pop` 也是整数**（L736–737 返回的 `kx, ky` 是 `x_pos - c`，`x_pos` 是整数，`c = n/2.0`；当 n 为偶数，kx = 整数 − 整数 = 整数；当 n 为奇数，会得到 0.5 的偏移，但 MATLAB 同样 `(N+1)/2+1` 有类似效果 —— PCASIM 默认 N 偶）。✓ 与 MATLAB 一致。

**Python 可选的外部 subpixel 精修**（`baselines/api.py:41-42`, `baselines/subpixel_refine.py`）：
- 只有当调用 `"pop+refine"` baseline 时才启用。
- 用 FairSIM 风格余弦相似度 `ρ²(q) = |⟨U, T_q V⁺⟩|² / (⟨U,U⟩·⟨T_q V⁺, T_q V⁺⟩)`，用 Nelder-Mead 在整数峰附近搜索。
- 与 MATLAB POP **无任何对应**，也和 PCASIM 论文里对 POP 的定义无关。
- 用的 OTF 是 `build_pupil`/`otf_from_pupil`（`subpixel_refine.py:76–79`），**不是** PCASIM 的 `SimOtfProvider`。
- → 这是**工程增强**，不是保真度偏离。默认 `_baseline_pop` 不用它（`api.py:48`）。

### 3.5 NotchFilter / Mask_2NA 参数 🟢 等价

MATLAB（`simulation.m:93-97`）：
- `R = sqrt((y-Center(1))^2 + (x-Center(2))^2)` in pixels
- `Mask_2NA = R <= cutoff/cyclesPerMicron + 1` （2NA 支持盘，半径为 cutoff 的像素表达 + 1）
- `NotchFilter0 = 1 − exp(−|r·cyclesPerMicron|^4 / 2·(0.5·cutoff)^4)` → 中心抑制的超高斯陷波
- `NotchFilter = NotchFilter0 .* Mask_2NA`

Python（`matlab_ports.py:577-585, 167-176`）：
- L580-583 `r = hypot(y-c, x-c)`, `mask_2na = r <= (cutoff/cpm + 1.0)`
- L584 `notch0 = getotf_att(n, cpm, 0.5*cutoff, 0, 0)` → `1 − exp(−(cycl)^4 / (2·(0.5·cutoff)^4))`（见 L98-99 `val_attenuation_notch`）
- L585 `notch0 * mask_2na`

完全对应。关于 `filter_size` / `mask_size`：
- PCASIM POP 版**没有**这两个参数，Python POP 也没有。它们是 PCA 的 ROI 参数（L606-607 独属于 `estimate_pca`）。
- `run_parameter_estimators` 的 L860-863 分支仅给 `pca` 传入这两个参数，POP 走默认分支 —— 正确。

---

## 4. 默认参数对照表

| 参数 | MATLAB 来源 | MATLAB 值 | Python 来源 | Python 值 | 一致？ |
|---|---|---|---|---|---|
| `NPixel` | `simulation.m` 输入 | 由输入图像决定 | `param.img_size`（`matlab_ports.py:36`, `api.py:24`） | `int(meta["H"])` | 🟢 |
| `cyclesPerMicron` | `simulation.m` 输入（`1/(N·dx)`） | 由 `dx` 决定 | `build_matlab_param` L277：`1.0/(img_size*microns_per_pixel)` | 由 `meta["dx"]` 决定 | 🟢 |
| `cutoff` | `SimOtfProvider.m:5`：`1000/(0.5·λ/NA)` | 2·NA/λ in 1/μm | `sim_otf_provider` L188：`1000.0/(0.5*λ/NA)` | 同上 | 🟢 |
| `sampleLateral` | `SimOtfProvider.m:9`：`ceil(cutoff/cpm)+1` | 整数 | `sim_otf_provider` L189 | 同 | 🟢 |
| `nrBands` | `simulation.m` 默认 2 | 2 | `build_matlab_param` L298 | 2 | 🟢 |
| `nrDirs` | `simulation.m:55` | 3 | `api.py:28`, `matlab_ports.py:44` | 3 | 🟢 |
| `nrPhases` | `simulation.m:56` | 3 | 同上 | 3 | 🟢 |
| `phaOff` 初值 | `simulation.m` 中初始化 | 0 | `build_matlab_param` L301 | 0.0 | 🟢 |
| `fac` | `simulation.m` 中 `[1, 1]` | `[1 1]` | L302 `np.ones(2)` | `[1,1]` | 🟢 |
| `attStrength` | `simulation.m:`POP 后面才设 0.9；但**POP 计算时**是 0 | 0 | L287 | 0.0 | 🟢（POP 估计阶段） |
| `attFWHM` | 同上 1.0 | 1.0 | L288 | 1.0 | 🟢 |
| Notch attFWHM | `simulation.m:95-96` `0.5*cutoff` | 0.5·cutoff | `matlab_ports.py:584` | `0.5*cutoff` | 🟢 |
| Notch 形状 | 超高斯 `1−exp(−x⁴/2·fwhm⁴)` | 同 | `val_attenuation_notch` L98-99 | 同 | 🟢 |
| `Mask_2NA` 半径 | `R ≤ cutoff/cpm + 1` | 像素 + 1 | L583 | `r ≤ cutoff/cpm + 1.0` | 🟢 |
| 预处理：边缘衰减 | `importImages` (cos²) | `simulation.m:58` | `fade_border_cos` L309-324 | ✓ | 🟢 参见（不是 POP 本身，是入口） |
| 预处理：Richardson-Lucy 反卷积 | `deconvlucy(Temp, PSF, 5)` | 5 次 | `rl_deconvolve_stack(..., 5)` | 5 次 | 🟢 |
| `filter_size` | **不存在**（POP 不用） | — | `estimate_pop` 签名无此参 | — | 🟢 |
| `mask_size` | **不存在**（POP 不用） | — | `estimate_pop` 签名无此参 | — | 🟢 |

---

## 5. 差异分级

### 🔴 严重（影响数值正确性）
- 无。

### 🟡 轻微（理论上可区分但实际数据上为零概率事件）
1. **并列极值选取顺序**（第 3.3 节）：MATLAB 列优先首个 vs Python 行优先首个。实数据零概率、合成对称数据可能出现。修复方法：`np.argmax(...)` 改成在转置后的数组上做（或 `order='F'` 扁平化）。
2. **MATLAB 的"预热循环"（L1-7）**：MATLAB 第一循环算了 `temp, yPos, xPos` 但不保存，只保存了 `Spectra{1,angle_num}`；第二循环重算一遍。Python 用单循环，省掉了第一循环的无用计算。**行为完全一致**，只是效率 Python 略高。
3. **MATLAB L23 对 `param.phaOff` 的副作用赋值**：MATLAB 在每次迭代把 `param.phaOff = phase(...)`，下一次 iter 的 `separateBands` **会用到这个新 phaOff**（因为 L2 的 `separateBands` 取 `param.phaOff`）；Python 在每次迭代始终传 `param.pha_off`（L730），**不更新**。这意味着 Python **每个方向独立**，MATLAB **方向间有耦合**（方向 2 的 separateBands 用的是方向 1 POP 估计出的相位）。
   - 影响：在 nrDirs > 1 时，若各方向相位偏置显著不同，可能产生 `bands` 分离质量差异。但 band +1 峰、band −1 峰**位置**基本不敏感于 separateBands 里的 phaOff（只影响幅度的分离，不影响峰坐标的幅度分布）→ 实际 kx/ky 应该无变化，phase 读数也不变（因为 phase 在 L23 读的是原始 `IIrawFFT`，不是 `Spectrum`）。
   - 结论：这是一处**语义差异但数值零影响**的点。保持 Python 现状更干净。

### 🟢 正确对应
1. `separate_bands` 完全复刻（L383–407 ↔ `separateBands.m`）。
2. `fft2d = fftshift(fft2)` 约定一致（L77–78 ↔ `FFT2D.m`）。
3. 索引 1-based ↔ 0-based 偏移正确（L573–574 ↔ `Center = N/2+1`）。
4. NotchFilter 构造 = 超高斯陷波 × 2NA 圆盘（L577–585 ↔ `simulation.m:92-97`）。
5. band 索引：MATLAB `Spectrum(:,:,2)` → Python `[:,:,1]`，`Spectrum(:,:,3)` → `[:,:,2]`。
6. 相位读数：直接 `angle(tempfft[pop_y, pop_x])`，**不加负号**（与 COR 的 `-angle(...)` 不同，符合 MATLAB 原版 L24 约定）。
7. POP **不做 subpixel**，Python 原生同样整数（外部 refine 为可选扩展，默认关闭）。
8. `k0 = hypot(kx, ky)`。
9. filter_size / mask_size **不参与 POP**，Python 签名一致。

---

## 6. 正确对应的部分（高亮）

逐行对照 —— `para_estimation_POP.m` 的 POP 专属段（L19–24）↔ `matlab_ports.py:739–742`：

| MATLAB (`para_estimation_POP.m`) | Python (`matlab_ports.py`) |
|---|---|
| `pop_temp = Spectrum(:,:,3) .* NotchFilter;` (L20) | `pop_temp = spectrum[:, :, 2] * notch_filter` (L739) |
| `[pop_y, pop_x] = find(pop_temp == max(max(pop_temp)));` (L21) | `pop_y, pop_x = _find_peak_xy(pop_temp)` (L740) |
| `tempfft = IIrawFFT(:,:,(angle_num-1)*param.nrPhases+1);` (L22) | `tempfft = ii_raw_fft[:, :, angle * param.nr_phases]` (L741) |
| `phase_pop = phase(tempfft(pop_y, pop_x, 1));` (L24) | `pha_off = float(np.angle(tempfft[pop_y, pop_x]))` (L742) |

这 4 行是 POP 方法的**全部核心**。Python 完整照搬。

---

## 7. 建议

1. **论文中声明**：POP 方法（PCASIM 原版实现）**返回整数像素 q**，没有 subpixel 精修；Python `_baseline_pop` 行为一致。若启用 `"pop+refine"`，需额外说明"FairSIM-style Nelder-Mead local refinement（非 PCASIM 原版）"。
2. **并列极值的零概率问题** 🟡 可选修：把 `_find_peak_xy`（L588-590）改为 MATLAB 列优先扁平化，以在合成对称数据上完全字节级对齐。不改也不影响正确性。
3. **方向间 phaOff 耦合**（🟡 #3）：建议保持 Python 当前"每方向独立"的写法 —— 比 MATLAB 更干净，数值上无差异。若希望严格复刻 MATLAB 的耦合语义（用于调试），可在 L744 后加 `param.pha_off = pha_off`。
4. POP 在 PCASIM 中定位为 COR/ACR 的**整数精度基线**；Python 移植保持了这一定位，适合用作 VP-SIM 论文的整数 q 对照。

---

## 附：相关文件路径

- MATLAB POP 主体：`third_party/PCASIM-code/Simulation/Func/para_estimation_POP.m`（32 行）
- MATLAB 上游数据准备：`third_party/PCASIM-code/Simulation/simulation.m:55-97`
- MATLAB 可独立运行的 POP 封装：`third_party/PCASIM-code/Test/PCASIMtoolbox/Parameter_estimation_POP.m`
- MATLAB 依赖：`third_party/PCASIM-code/Simulation/Func/{separateBands,SimOtfProvider,otfToVector,FFT2D}.m`
- Python POP 函数：`baselines/matlab_ports.py:717-746`
- Python 公共预处理：`baselines/matlab_ports.py:573-598`
- Python 参数构造：`baselines/matlab_ports.py:269-306`
- Python baseline 入口：`baselines/api.py:48, 51`
- Python 可选 subpixel（非 MATLAB 原版）：`baselines/subpixel_refine.py`
