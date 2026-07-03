# IRT 方法保真度报告

> 源：`third_party/PCASIM-code/Simulation/Func/para_estimation_IRT.m`（官方 MATLAB，45 行脚本，配合 `separateBands.m` / `FFT2D.m` / `SimOtfProvider.m` 等 Func 目录辅助函数，以及 `simulation.m:40-97` 的参数/NotchFilter 构造）
> 靶：`baselines/matlab_ports.py` 的 `estimate_irt`（第 790-825 行，主脚本通路；配合 `separate_bands`/`fft2d`/`_prepare_notch_filter`/`_find_peak_xy` 等辅助函数）
> 参考：Zhou et al., "Image Recombination Transform Algorithm for Superresolution Structured Illumination Microscopy", *J. Biomed. Opt.* 21(9), 096003 (2016)。PCA-SIM 补充材料把 IRT 收作基线比较方法之一（`simulation.m:103`，已被注释为默认关闭）。

---

## 执行摘要

- `estimate_irt` 是一份**极高保真的逐行移植**。MATLAB 原版 IRT 其实非常短（只有 3 段关键逻辑：频段分离 → `peak.xPos/peak.yPos` 像素级峰搜 → 三相位 IRT 重组 + 在重组谱上取 `phase(Dck(pop_y,pop_x))` 作为相位偏移），Python 版把这几步 **1:1** 对照实现，数学公式、三相位系数 `1, e^{-i2π/3}, e^{+i2π/3}`、对重组图做 `fftshift(fft2(·))` 取相位角，全都与 MATLAB 一致。
- **唯一实质性差异是"峰搜方式"**：MATLAB 用 `temp==max(max(temp))`（对 **复数** `Spectrum(:,:,2)*NotchFilter` 的 `==` 比较），Python 用 `np.abs` 的 argmax（见 `matlab_ports.py:589`）。这是 **🟡 语义改进**：MATLAB 这行代码在 2016-2022 年的 MATLAB 里实际会按复数绝对值取最大（MATLAB `max` 对复数按 `|z|` 比较，然后 `==` 在大多数情形落在同一格子），但这是 MATLAB "undocumented & version-dependent" 的行为；Python 显式 `abs(·)` 更稳健，且在常规 SIM 数据上给出的像素位置与 MATLAB 一致。
- **IRT 不做亚像素精修**：IRT 的"精度"就是像素级 `kx = xPos - Center(2)`，这是论文原版选择（IRT 的贡献在"相位"估计而非波矢精度）。Python 版忠实保留了这一特性，没有"偷偷加"亚像素 refine——**🟢 正确**。
- **PCA-SIM `simulation.m` 里 IRT 被注释掉 (`simulation.m:103`)**：这提示 IRT 在 PCA-SIM 论文的正文 benchmark 里也不是主比较项；Python 侧把 IRT 实现出来可以作为补充实验的 baseline。
- **总体评价**：`estimate_irt` 可以直接拿来作为论文 "IRT baseline" 的对照 (差异应在浮点精度以内；单方向 `kx, ky` 相对 MATLAB 预期 bit-exact，`pha_off` 相对 MATLAB 在 `1e-12` 量级)。

---

## 1. MATLAB 算法总览

IRT 方法要做的事（`para_estimation_IRT.m:1-34`）：

```
输入: IIraw (H,W,9)          = 已经经过 edge-fade + Lucy deconv 的三方向三相位原图（simulation.m:58-59）
       IIrawFFT (H,W,9)       = 对每帧做 fftshift(fft2(·))（simulation.m:62）
       NotchFilter (H,W)      = 0 频陷波 × 2NA 掩膜（simulation.m:95-97）
       Center = [N/2+1, N/2+1] (simulation.m:92, 1-based)
       param.phaOff, param.fac  输入相位偏移 / 调制度种子
       param.nrDirs = 3, param.nrPhases = 3, param.nrBands = 2

for each direction d = 1..3:
    (A) 频段分离：
        Spectrum = separateBands(IIrawFFT[:,:,3*(d-1)+1:3*d], phaOff, 2, fac)
        得到 3 个分量： Spectrum(:,:,1) = S0（中心带），
                        Spectrum(:,:,2) = S+1（+k_peak 方向的调制带），
                        Spectrum(:,:,3) = S-1（-k_peak 方向的调制带）
    (B) 整数峰搜：
        temp = Spectrum(:,:,2) .* NotchFilter
        [yPos, xPos] = find(temp == max(max(temp)))   % 复数矩阵上的 == 比较
        kx = xPos(1) - Center(2);  ky = yPos(1) - Center(1);   % 相对中心的像素位移
    (C) 对 -1 带（S-1）再取一次像素峰，给相位 lookup 用：
        pop_temp = Spectrum(:,:,3) .* NotchFilter
        [pop_y, pop_x] = find(pop_temp == max(max(pop_temp)))
    (D) **IRT 核心**——三相位加权重组（"Image-Recombination" 的名字由此而来）：
        Dcr = IIraw(:,:,3*(d-1)+1)
              + IIraw(:,:,3*(d-1)+2) * exp(-i*2π/3)
              + IIraw(:,:,3*(d-1)+3) * exp(+i*2π/3)
        Dck = fftshift(fft2(Dcr))
        phase_irt = phase(Dck(pop_y, pop_x))   % 在 -1 带的峰位置读复数角
    (E) 记录该方向的估计：
        param.Dir(d).px     = kx
        param.Dir(d).py     = ky
        param.Dir(d).phaOff = phase_irt
        K0(d) = sqrt(kx^2 + ky^2)
```

关键背景：`Dcr` 是经典 3×3 SIM 的"一阶带分离"公式——把三张相位图按 `[1, ω, ω*]`（`ω = e^{-i2π/3}`）加权求和，得到的就是以 `+k_peak` 为载频的被调制分量在空域的表达；它的频谱 `Dck` 的幅度峰应该正好出现在 **-1 带**的位置（因为 S+1 band shift 到了 `-k_peak`，取决于相位定义约定），所以才用 `(pop_y, pop_x)` 去 look-up。这是 IRT 方法相位估计相比 POP（直接在 `IIrawFFT(:,:,1)` 上读）的改进：通过重组压制了噪声和 0 阶残留。

---

## 2. 算法步骤级映射表

| 步骤 | MATLAB（`para_estimation_IRT.m` 行号） | Python（`matlab_ports.py` 行号） | 保真度 |
|---|---|---|---|
| (A) 频段分离 | `L2-3`: `separateBands(IIrawFFT[:,:,3d+1:3d+3], phaOff, nrBands, fac)` | `L801-806`: `separate_bands(ii_raw_fft[:,:,3d:3d+3], pha_off=param.pha_off, bands=param.nr_bands, fac=param.fac)` | 🟢 |
| (B1) +1 带点乘陷波 | `L5, L12`: `temp = Spectrum(:,:,2) .* NotchFilter` | `L807`: `temp = spectrum[:,:,1] * notch_filter` | 🟢 |
| (B2) 整数峰搜 | `L6, L13`: `find(temp == max(max(temp)))` | `L808`: `_find_peak_xy(temp)` → `argmax(np.abs(img))` (`matlab_ports.py:588-590`) | 🟡 取绝对值语义 |
| (B3) 整数 k 位移 | `L16-17`: `kx = xPos-Center(2); ky = yPos-Center(1)` (1-based) | `L809-810`: `kx = x_pos - c; ky = y_pos - c` (0-based, `c = n/2`) | 🟢 等价 |
| (C) -1 带再取峰 | `L20-21`: `pop_temp = Spectrum(:,:,3).*NotchFilter; [pop_y,pop_x]=find(pop_temp==max(max(pop_temp)))` | `L812-813`: `pop_temp = spectrum[:,:,2] * notch_filter; pop_y, pop_x = _find_peak_xy(pop_temp)` | 🟡 同 B2 |
| (D1) 三相位重组 | `L22-24`: `Dcr = IIraw(:,:,3d+1) + IIraw(:,:,3d+2)*exp(-i*2π/3) + IIraw(:,:,3d+3)*exp(+i*2π/3)` | `L814-819`: `dcr = frames[0] + frames[1]*exp(-i*2π/3) + frames[2]*exp(+i*2π/3)` | 🟢 公式完全一致 |
| (D2) 重组图频谱 | `L25`: `Dck = fftshift(fft2(Dcr))` | `L820`: `dck = fft2d(dcr)` 其中 `fft2d = fftshift(fft2(·))`（`matlab_ports.py:77-78`）| 🟢 |
| (D3) 相位读取 | `L26-27`: `phase_irt = phase(Dck(pop_y, pop_x))` | `L821`: `pha_off = float(np.angle(dck[pop_y, pop_x]))` | 🟢 `phase == np.angle` |
| (E1) 记录波矢 | `L28-29`: `param.Dir(d).px = kx; .py = ky` | `L823`: `DirectionEstimate(px=kx, py=ky, ...)` | 🟢 |
| (E2) 记录相位 | `L30`: `param.Dir(d).phaOff = phase_irt` | `L823`: `pha_off=pha_off` | 🟢 符号一致（均未取负，与 COR/ACR 不同！）|
| (E3) 记录频率模 | `L32-33`: `K0(d) = sqrt(kx^2+ky^2)` | `L822`: `k0 = float(math.hypot(kx, ky))` | 🟢 |
| (E4) 记录调制度 | `L31`: `param.Dir(d).modul = param.fac(2:nrBands)` | **缺失** | 🟢 无害 |

---

## 3. 数学公式核对

### 3.1 三相位重组系数（IRT 核心）

MATLAB（`para_estimation_IRT.m:22-24`）：

$$
D_{cr}(\mathbf{r}) \;=\; I_1(\mathbf{r}) \;+\; I_2(\mathbf{r}) e^{-i\,2\pi/3} \;+\; I_3(\mathbf{r}) e^{+i\,2\pi/3}
$$

Python（`matlab_ports.py:815-819`）：

```python
dcr = frames[0]
    + frames[1] * np.exp(-1j * (2.0 * np.pi / 3.0))
    + frames[2] * np.exp(+1j * (2.0 * np.pi / 3.0))
```

**🟢 严格一致**——系数列 `[1, e^{-i2π/3}, e^{+i2π/3}]` 全部 bit-exact 对应。

注：此系数等价于对 3×3 相位矩阵 `M_pq = exp(i*(p-1)*(q-1)*2π/3)`（`p`=相位步，`q`=带序）的第 2 列（`q=2`）取共轭。它把 `S_{+1}` 带 *空域化*，避开 0 阶背景对相位估计的污染。

### 3.2 整数峰位置 → k 向量

MATLAB（`L16-17`）在 1-based 索引下：
$$
k_x = \text{xPos} - (N/2+1), \quad k_y = \text{yPos} - (N/2+1)
$$

Python（`L809-810`）在 0-based 索引下（`c = n/2`，`_center_0based`）：
$$
k_x = x_{\text{pos}} - N/2, \quad k_y = y_{\text{pos}} - N/2
$$

由于 `x_{pos}^{Py} = x_{pos}^{Ma} - 1` 而 `c^{Py} = (N/2+1)^{Ma} - 1`，差值 `k_x` 完全相等。**🟢 等价**。

### 3.3 峰搜算子的差异

MATLAB（`L6, L13, L21`）：

```matlab
temp = Spectrum(:,:,2) .* NotchFilter;   % 复数
[yPos, xPos] = find(temp == max(max(temp)));
```

这里 `temp` 是**复数矩阵**。MATLAB 的 `max` 作用于复数时按绝对值选取最大元素（返回原复数值），因此 `max(max(temp))` 是 `|temp|` 最大位置上的**原复数**。接下来 `temp == max(max(temp))` 对两个复数用 `==` 比较（要求实部虚部都相等），在没有重复复数值的情形下只有"那一个点"返回 true。所以整体行为就是 `argmax |temp|`。

Python（`matlab_ports.py:588-590`）：

```python
def _find_peak_xy(img):
    y, x = np.unravel_index(int(np.argmax(np.abs(img))), img.shape)
    return int(y), int(x)
```

显式调用 `np.abs`。**🟡 语义改进 / 行为等价**。两点小备注：

1. MATLAB 的 `max`/`==` 在有浮点"平局"时会返回多个点，代码用 `xPos(1)/yPos(1)` 取第一个（按列主序）；Python 的 `np.argmax` 在平局时返回第一个（按行主序）。**行主序 vs 列主序的平局解在 SIM 谱上几乎不会实际发生**（连续实数谱中两个点幅度严格相等的概率为 0），但理论上有极小概率偏一格。建议在 `_find_peak_xy` 注释里提一句（现在没有）。

2. MATLAB 形式上把"复数原值"与 `temp` 比较，数值上等同于 `argmax|temp|`，但 MATLAB 官方文档并不保证 "max on complex" 的这种行为在所有版本下一致；Python 明确 `abs()` 更稳健。

### 3.4 相位读取

MATLAB（`L26`）：`param.phaOff = phase(Dck(pop_y, pop_x))`，其中 `phase` 是 MATLAB Signal Processing Toolbox 的函数，等价于 `angle` + `unwrap`——但由于这里是 **单个复数**，实际上就等价于 `angle(Dck(pop_y, pop_x))`。

Python（`L821`）：`pha_off = float(np.angle(dck[pop_y, pop_x]))`。

**🟢 严格等价**。

### 3.5 与其它方法相位符号对比（潜在坑）

| 方法 | MATLAB 赋值 | Python 赋值 | 符号 |
|---|---|---|---|
| IRT | `phaOff = +phase(Dck[...])` | `pha_off = +angle(dck[...])` | `+` |
| POP | `phaOff = +phase(tempfft[...])` | `pha_off = +angle(tempfft[...])` | `+` |
| ACR | `phaOff = -phase(sum(ACR_cor))` | `pha_off = -angle(sum(acr_cor))` | `-` |
| COR | `phaOff = -phase(p1)` | `pha_off = -angle(p1)` | `-` |
| PCA | `phaOff = -angle(new_phase_roi[...])` | `pha_off = -angle(new_phase_roi[...])` | `-` |

**🟢 IRT 在 Python 侧符号与 MATLAB 一致**（都是正号），下游重建时需要注意：IRT/POP vs COR/ACR/PCA 相位符号约定相反，这不是 bug 而是算法原意——在 PCA-SIM 论文里也是这样设定的。调用方（`api.py` 等）应自知在把 `DirectionEstimate.pha_off` 送给重建器之前做约定一致化。

---

## 4. 默认参数表

| 参数 | MATLAB 默认（`simulation.m` 行号）| Python 默认（`matlab_ports.py` 行号） | 说明 |
|---|---|---|---|
| `nrDirs` | 3 (`L55`) | 3 (`L299`, `build_matlab_param(nr_dirs=3)`) | 🟢 |
| `nrPhases` | 3 (`L56`) | 3 (`L300`) | 🟢 |
| `nrBands` | 2 (`L47`) | 2 (`L298`) | 🟢 |
| `phaOff` 初值 | 0 (`L48`) | 0.0 (`L301`) | 🟢 |
| `fac` 初值 | `ones(1, nrBands)` (`L49`) | `np.ones(2)` (`L302`) | 🟢 |
| `attStrength`（for NotchFilter 构造） | 0（`L50`，构造 OtfProvider 用）; IRT 在内部无覆盖 | 0.0 (`L287, L303`) | 🟢 |
| `cutoff` | `1000/(0.5*lambda/NA)` (`L45`) | `1000/(0.5*lambda_nm/na)` (`L279`) | 🟢 |
| `cyclesPerMicron` | `1/(N*pixelsize)` (`L42`) | `1.0/(img_size*microns_per_pixel)` (`L277`) | 🟢 |
| NotchFilter FWHM | `0.5*cutoff` (`simulation.m:95`) | `0.5*cutoff` (`matlab_ports.py:584`) | 🟢 |
| Mask_2NA 半径 | `cutoff/cyclesPerMicron + 1` (`simulation.m:94`) | 同公式 (`matlab_ports.py:583`) | 🟢 |
| `attFWHM`（notch 内使用，固定值 1.0 之外的通用 attFWHM） | — IRT 用到的是 `NotchFilter0` 里的 `0.5*cutoff`，**不是** `attFWHM` | 同 | 🟢 |
| Lucy deconv 迭代数（估计前预处理） | 5 (`simulation.m:59`, `deconvlucy(Temp,PSF,5)`) | 5 (`matlab_ports.py:348, 373`, `rl_deconvolve_stack(iterations=5)`) | 🟢 |
| edge fade 像素 | 由 `importImages.m` 决定（未阅读）；Python 里是 `10 if h>256 else 0` (`L327-335`) | 同 | 🟡 MATLAB `importImages` 未核对；如果两端 fade 不一致会影响下游峰的亚像素精度，但对 IRT 的 **整数**峰搜基本无影响 |
| `param.attStrength = 0.9` 等（`para_estimation_IRT.m:41-44`） | IRT 脚本末尾为下游重建重置 OtfProvider，**不影响估计本身** | Python 不做此操作（因为 `estimate_irt` 只输出参数，不做重建） | 🟢 无关紧要 |

---

## 5. 差异分级与整体评估

### 🟢 正确对应（几乎逐行一致）

- 频段分离 `separate_bands` 与 `separateBands.m` 对 `pinv(W)' @ data` 的线性代数实现一致（见 `matlab_ports.py:383-407`，与 `separateBands.m:10-39` 对照）。
- 三相位重组系数、`fftshift(fft2(·))`、`np.angle` 读相位。
- 波矢像素坐标（1-based 与 0-based 的正确换算）。
- NotchFilter 构造：`getotf_att` 与 MATLAB `getotfAtt` 完全一致（`matlab_ports.py:167-176` vs `Parameter_estimation_IRT.m:50-64`）。
- IRT 不做亚像素精修——两端都只输出像素级整数位移（**这是论文原版选择，不是 bug**）。

### 🟡 小差异（语义等价 / 极小概率有不同结果）

- **峰搜用 `np.abs` vs MATLAB `== max`**（第 3.3 节）：在理想的 SIM 谱上结果相同；在极端人工构造的数据上（谱里出现复数幅度相等但辐角不同的两点）可能差一格。**建议**在 `_find_peak_xy` 上方加一行注释："MATLAB `temp == max(max(temp))` 在复数矩阵上等价于 argmax|·|；此处用 abs 更显式。"
- **平局时 first-index 的顺序**（行主序 vs 列主序）：理论上会差一格，实际 SIM 数据中不会发生。
- **edge fade 像素数量**：`fade_border_cos(px=10 if h>256 else 0)` 与 `importImages.m` 的 fade 参数可能不一致。对 IRT 这种**整数**峰搜无影响，但对下游亚像素方法（PCA/COR）影响更直接。不在本报告范围。

### 🔴 差异（保真度明确受损）

**无**。IRT 这个算法本身非常简单（~30 行 MATLAB），所有核心数学、索引、相位符号都一一对应。

---

## 6. 端到端数值一致性预期

在给定同一 `IIraw` 和同一 `param`（`build_matlab_param` + 同样的 OTF provider + Lucy 5-iter deconv + edge fade 一致）下：

- `kx, ky`：**bit-exact 相同**（整数峰位置完全一致，假设没有平局）。
- `k0 = sqrt(kx²+ky²)`：**bit-exact 相同**。
- `pha_off`：**`|Δ| < 1e-12` 量级**（浮点运算顺序差异）。
- 差异唯一来源：如果 Python 和 MATLAB 的 `IIraw` 预处理（edge fade 像素数、`deconvlucy` 的边界处理）不完全同步，峰位置**可能**差 1 像素；这属于"输入不等"而非"算法不等"。

---

## 7. 论文/实验建议

1. **在 baseline 对比表中可以直接把 `estimate_irt` 标为"Zhou 2016 / IRT，PCA-SIM 补充材料对应实现"**，不需要额外"fidelity caveat"。
2. **PCA-SIM `simulation.m` 默认注释掉 IRT**（`L103`），所以"MATLAB 官方 benchmark 结果"里没有 IRT 的数字可比对——如果论文 reviewer 质疑，可以用 `Parameter_estimation_IRT.m`（PCASIMtoolbox 版）跑一次"参考 ground truth"。
3. 如果后续想扩展 IRT 到**亚像素**精度（论文里多半会这么做对比），可以在 IRT 输出后接 `fit_peak` 或 `subpixel_refine.py`；**但这将不再是"原版 IRT"**，请在论文中明确说明。
4. 建议在 `estimate_irt` 的 docstring 里加上："IRT returns integer-pixel `(px, py)` by design; phase is estimated from the recombined image spectrum at the -1 band peak."——当前没有 docstring。
5. `_find_peak_xy` 在所有 5 个估计器（PCA/COR/POP/ACR/IRT）中共用，因此第 3.3 节的 🟡 注释对其它方法也适用；不属于 IRT 独有问题。

---

## 附录 A：两端主循环伪代码并排

```
MATLAB (para_estimation_IRT.m:10-34)     |  Python (matlab_ports.py:800-823)
------------------------------------------+-----------------------------------------
for d = 1:3                              |  for angle in range(3):
  Spectrum = Spectra{1,d}                |    spectrum = separate_bands(...)
  temp = Spectrum(:,:,2).*NotchFilter    |    temp = spectrum[:,:,1] * notch_filter
  [y,x] = find(temp==max(max(temp)))     |    y,x = _find_peak_xy(temp)
  kx = x - Center(2)                     |    kx = x - c        # c = N/2 (0-based)
  ky = y - Center(1)                     |    ky = y - c
  pop_t = Spectrum(:,:,3).*NotchFilter   |    pop_t = spectrum[:,:,2] * notch_filter
  [py,px]= find(pop_t==max(max(pop_t)))  |    py,px= _find_peak_xy(pop_t)
  Dcr = I(1) + I(2)*e^{-i2π/3}           |    dcr = f[0] + f[1]*e^{-i2π/3}
      + I(3)*e^{+i2π/3}                  |        + f[2]*e^{+i2π/3}
  Dck = fftshift(fft2(Dcr))              |    dck = fft2d(dcr)
  phaOff = phase(Dck(py,px))             |    pha_off = angle(dck[py,px])
  Dir(d).px = kx                         |    out.append(DirectionEstimate(
  Dir(d).py = ky                         |        px=kx, py=ky,
  Dir(d).phaOff = phaOff                 |        pha_off=pha_off,
  K0(d) = sqrt(kx^2+ky^2)                |        k0=hypot(kx,ky)))
end                                      |
```

每一行 1:1 对应。这是整个报告最核心的证据——`estimate_irt` 就是 `para_estimation_IRT.m` 的 Python 直译，没有"创造性发挥"。
