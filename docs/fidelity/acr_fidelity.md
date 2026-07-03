# ACR 方法保真度报告

> 源（MATLAB，已发表）：`third_party/PCASIM-code/Simulation/Func/para_estimation_ACR.m`（41 行，script-style）
> 以及其 standalone 函数版本 `third_party/PCASIM-code/Test/PCASIMtoolbox/Parameter_estimation_ACR.m`（~80 行，含内联依赖）。
> 靶（Python 移植）：`baselines/matlab_ports.py::estimate_acr` L749–787。
> 参考：Wicker, "Non-iterative determination of pattern phase in structured illumination microscopy using auto-correlations in Fourier space," *Opt. Express* 21(21):24692 (2013)。
> 项目中 ACR 被 PCA-SIM (Qian, Cao, Zuo 2022) 的补充材料作为五个 baseline 方法之一重实现并对照测试。

---

## 执行摘要

- `estimate_acr` 是一份**结构忠实、极其精简**的移植。ACR 方法本身就是一个**单段式、非迭代**的纯公式估计器（没有循环优化、没有 peak refinement、没有 sub-pixel 插值），移植难度远低于 FlexSIM/PCA。
- **算法 7 个主要步骤**（separateBands → NotchFilter 相乘 → 整数峰 → applyOtf 提取 band0 → 频域平移 kx,ky → 自相关 conj(B)·B_shift → 对求和取幅角）在 Python 里一一对应，公式层**逐符号一致**。
- **唯一实质差异**（🔴）：**ACR 的 `phaOff` 不回写给 `param`**（MATLAB `para_estimation_ACR.m:24` 会把本方向的 `phase_acr` 赋给 `param.phaOff` 影响下一方向的 `separateBands`；Python 没有此回写），对 3 方向的后两个方向的 `separate_bands` 入参 `pha_off` 不同，会传播到后续提取的 band-1 峰位与相位。**需要确认这是否为 MATLAB 原版 bug 的移植选择**——PCA-SIM paper 的 standalone 版本 `Parameter_estimation_ACR.m:34` 同样做了回写。
- **`param.fac` 默认值**（🟡）：MATLAB `simulation.m:49` 初始化 `param.fac = ones(1, nrBands) = [1,1]`；Python `build_matlab_param` L302 同样设置 `fac=np.ones(2)`。但 `separateBands` 内部会把 `fac(I>=2) *= 0.5`（第 12 行，见 MATLAB `separateBands.m:11–13`）——**调用双方都会触发这个乘以 0.5**，没有不一致。
- **`kx, ky` 使用**（🟢）：直接使用整数像素峰，**无亚像素细化**——这是 ACR 方法的本质（与 COR/PCA 的亚像素 refine 的设计区别），与 MATLAB 完全一致。
- **对 phase (phaOff) 的符号约定**（🟢）：`phase_acr = -phase(sum(sum(ACR_cor)))` 的负号在 Python L783 `pha_off = -float(np.angle(...))` 完全照搬。
- **整体评价**：ACR 的 Python 移植**高保真**，仅一处状态回写差异需要决定。对 `px, py, k0` 的输出精度应与 MATLAB 完全一致（都是整数像素）；对 `phaOff` 的差异仅出现在方向 2、3，差值是方向 1 的 `phase_acr` 值。

---

## 1. MATLAB 算法总览

ACR 方法的主脚本 `para_estimation_ACR.m`（41 行）**本身是 script 而非 function**，依赖外部上下文提供 `IIrawFFT`, `NotchFilter`, `Center`, `param`（见 `simulation.m:91–104` 的调用点）。调用链如下：

```
  输入: IIrawFFT (H,W,9), param (含 OtfProvider, phaOff, fac, nrPhases=3, nrDirs=3)
        NotchFilter (H,W; 由 0.5*cutoff getotfAtt × Mask_2NA 构成)
        Center = [NPixel/2+1, NPixel/2+1]  (1-indexed 零频像素坐标)
    │
    ├─ L1–7: ***第一遍：separateBands***
    │    for angle_num = 1:nrDirs
    │      Spectrum = separateBands(IIrawFFT(:,:, (i-1)*3+1 : i*3), param.phaOff,
    │                                nrBands=2, fac=[1,1])    % -> (H,W,3) 复 band0/+1/-1
    │      Spectra{angle_num} = Spectrum
    │      temp = Spectrum(:,:,2) .* NotchFilter               % +1 band 乘 notch
    │      [yPos, xPos] = find(temp == max(max(temp)))         % 注：max 对复数按 |·| 比较
    │    end
    │   (**注意**: 此 for 内重复写入 yPos/xPos，但没被外层用；见后续真正使用的第二遍)
    │
    ├─ L10–32: ***第二遍：per direction 的 ACR 估计***
    │    for angle_num = 1:nrDirs
    │      Spectrum = Spectra{angle_num};
    │      temp = Spectrum(:,:,2) .* NotchFilter
    │      [yPos, xPos] = find(temp == max(max(temp)))        % peak localization (integer)
    │      kx = xPos(1) - Center(2)                            % 峰相对零频整数偏移 (x/col)
    │      ky = yPos(1) - Center(1)                            % 峰相对零频整数偏移 (y/row)
    │
    │      tempfft = IIrawFFT(:,:,(angle_num-1)*3+1)          % 第 1 相位原始 FFT (band0 候选)
    │      ACR_temp = applyOtf(tempfft, OtfProvider, 1, 0, 0, 1, 0)  % band=1, kx=ky=0,
    │                                                                   useAtt=1, write=0
    │                                                                  = tempfft .* otf_att(0,0)
    │      ACR_temp2 = NfourierShift(ACR_temp, kx, ky)          % 频域位移 (kx, ky) 像素
    │      ACR_cor = ACR_temp .* conj(ACR_temp2)                % **自相关核心**
    │      param.phaOff = -phase(sum(sum(ACR_cor)))             % 全局求和相位 -> 下一方向用
    │      phase_acr = -phase(sum(sum(ACR_cor)))
    │      param.Dir(angle_num).px = kx
    │      param.Dir(angle_num).py = ky
    │      param.Dir(angle_num).phaOff = phase_acr
    │      param.Dir(angle_num).modul = param.fac(2:nrBands)
    │      K0(angle_num) = sqrt(kx^2 + ky^2)
    │    end
    │
    └─ L35–41: 收尾：重建 OtfProvider with attStrength=0.9, a=1, attFWHM=1.0 (下游用)
```

关键观察：
- **ACR 公式的核心**（L23）是 `ACR_temp .* conj(ACR_temp2)`，其中 `ACR_temp` 是 band=0（原始频谱乘 OTF 衰减）、`ACR_temp2` 是其平移 `(kx, ky)` 的版本。所以 ACR 的表达式是
  $$\mathrm{ACR} = \tilde g \cdot \operatorname{OTF}_{\mathrm{att}} \cdot \overline{T_k[\tilde g \cdot \operatorname{OTF}_{\mathrm{att}}]}$$
  其中 $T_k$ 是频域像素平移算子，等价于空域乘复指数 $e^{2\pi i (k_y y/H + k_x x/W)}$ 后再 FFT 回来。
- **与 COR 的本质区别**：
  - COR（`para_estimation_COR.m:28` → `getPeak`）算的是 **`Spectrum(:,:,1)` 与 `Spectrum(:,:,2)` 两个不同 band**之间的互相关 `conj(b0)·b1_shifted`；
  - ACR 算的是 **`IIrawFFT(:,:,1)`（第 1 相位的 raw FFT，即 band0+band+1+band-1 的混合）与其自身平移版本**的自相关 `b0_mixed·conj(b0_mixed_shifted)`。
  - ACR 因此不需要先分离 bands（虽然仍用 separateBands 来定位整数峰）；它是 Wicker 2013 的核心思想：raw 频谱在照明方向 k 处平移后与原始重叠会产生 +1 band 与 band0 的 beat，相位即照明相位。
- **无亚像素峰细化**：MATLAB 和 Python 都只用 `find(temp==max(max(temp)))` 的整数像素位置。
- **peak 基于哪个 band？** `Spectrum(:,:,2)` 是 `separateBands` 输出的第 2 层，即 **+1 band**（`comp = [0, 1, -1]`，见 `separateBands.m:14–19`）。
- **`phaOff` 状态传播**：L24 `param.phaOff = -phase(...)` 在当前方向 estimate 完后**立即覆写** param，影响下一方向的 `separateBands(..., param.phaOff, ...)` 的相位基。这是一个方向间耦合。

---

## 2. Python `estimate_acr` 对比

### 2.1 步骤级映射表

| MATLAB 步骤（`para_estimation_ACR.m` 行号） | Python 对应（`matlab_ports.py` 行号） | 保真度 |
|---|---|---|
| L2–3 `separateBands(IIrawFFT(:,:,3i+1:3i+3), phaOff, 2, fac)` | L760–765 `separate_bands(ii_raw_fft[:,:, a*3:(a+1)*3], param.pha_off, 2, param.fac)` | ✅ 忠实 |
| L5 / L12 `temp = Spectrum(:,:,2).*NotchFilter` | L766 `temp = spectrum[:,:,1] * notch_filter` | ✅ 索引转换正确（MATLAB 1-based 第 2 层 = Python 0-based 第 1 层 = +1 band） |
| L13 `[yPos, xPos] = find(temp==max(max(temp)))` | L767 `y_pos, x_pos = _find_peak_xy(temp)` | ✅ Python 用 `np.argmax(np.abs(img))`，与 MATLAB 复数 `max` 按幅值比较等价（见 2.2.B） |
| L16–17 `kx = xPos-Center(2); ky = yPos-Center(1)` | L768–769 `kx = x_pos - c; ky = y_pos - c` | ✅ 1-indexed / 0-indexed 互转正确（见 2.2.A） |
| L20 `tempfft = IIrawFFT(:,:,(angle_num-1)*3+1)` | L771 `tempfft = ii_raw_fft[:,:, angle*param.nr_phases]` | ✅ 索引一致（MATLAB `3i+1` ↔ Python `3*angle`，都是第 1 相位） |
| L21 `ACR_temp = applyOtf(tempfft, otf, 1, 0, 0, 1, 0)` | L772–780 `acr_temp = otf_to_vector(tempfft, otf, 1, 0.0, 0.0, use_att=1, write=0)` | ✅ 忠实 |
| L22 `ACR_temp2 = NfourierShift(ACR_temp, kx, ky)` | L781 `acr_temp2 = nfourier_shift(acr_temp, kx=kx, ky=ky)` | ✅ 忠实（见 2.2.D 关于 fftshift vs ifftshift 的细节） |
| L23 `ACR_cor = ACR_temp .* conj(ACR_temp2)` | L782 `acr_cor = acr_temp * np.conj(acr_temp2)` | ✅ 逐符号一致 |
| L24 `param.phaOff = -phase(sum(sum(ACR_cor)))` | **未实现** | 🔴 **缺失的状态回写**（见 2.4 🔴 #1） |
| L25 `phase_acr = -phase(sum(sum(ACR_cor)))` | L783 `pha_off = -float(np.angle(np.sum(acr_cor)))` | ✅ |
| L26–29 `param.Dir(i).px/py/phaOff/modul = ...` | L785 `out.append(DirectionEstimate(px=kx, py=ky, pha_off=pha_off, k0=k0))` | ⚠️ Python 不返回 `modul` 字段（MATLAB `param.Dir.modul = fac(2:bands) = 0.5`），但 `DirectionEstimate` dataclass 里本来就没这个字段 (L53–66) |
| L30–31 `K0 = sqrt(kx^2 + ky^2)` | L784 `k0 = float(math.hypot(kx, ky))` | ✅ |
| L35–41 收尾重建 OtfProvider with `attStrength=0.9, a=1, attFWHM=1.0` | **未实现** | 🟢 下游重建用；与 q/phase 估计无关 |
| 第一遍预循环 L1–7（空转） | **未实现** | 🟢 MATLAB 原版也是无用的死代码，yPos/xPos 被循环覆盖但从未被外层使用，只保留 `Spectra{}` cache 的副作用 |

**结论**：7 个实质步骤中 Python 复现了 6 个。唯一未实现的是 **L24 的 phaOff 状态回写**。

### 2.2 关键公式核对

#### A) 坐标约定与整数峰定位

| 项 | MATLAB | Python | 判定 |
|---|---|---|---|
| `Center` | `[NPixel/2+1, NPixel/2+1]` (`simulation.m:92`, `Parameter_estimation_ACR.m:7`)，1-indexed | `c = n / 2.0` (L574, L756)，作为 0-indexed 的浮点中心 | ✅ 等价：MATLAB `xPos - (NPixel/2+1)` = Python `(x_pos+1) - (NPixel/2+1)` = Python `x_pos - NPixel/2`，其中 `x_pos` 是 0-indexed；Python 用 `x_pos - c = x_pos - n/2.0` |
| `find(temp==max(max(temp)))` 返回顺序 | `[yPos, xPos]`：行优先在前（即 `y, x`），1-indexed | `_find_peak_xy` → `np.unravel_index(argmax, shape)` 返回 `(y, x)` (L589)，0-indexed | ✅ 行/列顺序一致；索引基数差 1 但被 `Center` 抵消 |
| `kx, ky` 符号 | `kx = xPos - Center(2)`, `ky = yPos - Center(1)` | `kx = x_pos - c`, `ky = y_pos - c` | ✅ |
| `kx, ky` 单位 | **整数像素**（像素从零频起算） | **浮点但取整（因 `x_pos` 是 int）** | ✅ 数值等价 |

#### B) 复数最大值的比较语义

MATLAB `max(max(temp))` 对复数数组按 **幅值** 比较（ties 时取相位最小者）。Python `_find_peak_xy` (L588–590):
```python
def _find_peak_xy(img: np.ndarray) -> Tuple[int, int]:
    y, x = np.unravel_index(int(np.argmax(np.abs(img))), img.shape)
    return int(y), int(x)
```
用 `np.abs(img)` argmax → 取幅值最大。**判定**：✅ 与 MATLAB 一致，且 ties 在随机模拟里极少出现。

#### C) ACR 核心公式

**MATLAB** (`para_estimation_ACR.m:21–25`):
```matlab
ACR_temp  = applyOtf(tempfft, OtfProvider, 1, 0, 0, 1, 0);  % = tempfft .* OTF_att(0,0) 
ACR_temp2 = NfourierShift(ACR_temp, (2-1)*kx, (2-1)*ky);    % 即 (kx, ky)，系数 (2-1)=1 是形式多余
ACR_cor   = ACR_temp .* conj(ACR_temp2);
phase_acr = -phase(sum(sum(ACR_cor)));
```
**Python** (L771–783):
```python
tempfft = ii_raw_fft[:, :, angle * param.nr_phases]
acr_temp = otf_to_vector(vec=tempfft, otf=param.otf_provider, band=1,
                         kx=0.0, ky=0.0, use_att=1, write=0)   # = tempfft * otf_att(0,0)
acr_temp2 = nfourier_shift(acr_temp, kx=kx, ky=ky)
acr_cor = acr_temp * np.conj(acr_temp2)
pha_off = -float(np.angle(np.sum(acr_cor)))
```

**判定**：✅ **逐符号一致**。

**公式澄清**（用户问题："conj(B)·B 还是 |B|^2 shift？"）：
- ACR 计算的是 `B · conj(T_k[B])`，其中 `B = tempfft · OTF_att` 是 band=0 OTF 加权后的原始频谱，`T_k` 是频域像素平移算子。
- 展开为 **`B(f) · conj(B(f - k))`**（MATLAB 的 `NfourierShift(x, kx, ky)` 在频域将 `x` 向 `+kx, +ky` 方向位移）。
- **不是** `|B|^2` 的平移；`|B|^2 = B·conj(B)` 是自功率谱，而 ACR 是 `B(f)·conj(B(f-k))` 这种**位移自相关**（shifted autocorrelation），所以才叫 ACR (Auto-Correlation)。
- 对求和 `sum(sum(...))` = `∫∫ B(f)·conj(B(f-k)) df` = Parseval 对偶 = `∫∫ |b(x)|^2 · exp(2πi k·x) dx` 的复值，其幅角即为照明条纹在该 k 下的相位。这就是 Wicker 2013 的 ACR 估计器。

**对比 COR**（`para_estimation_COR.m:31`）:
```matlab
ACR_temp  = otfToVector(tempfft, otf, 1, 0, 0, 1, 0);   % 与 ACR 同，仅变量名复用
ACR_temp2 = NfourierShift(ACR_temp, kx, ky);
ACR_cor   = ACR_temp .* conj(ACR_temp2);
```
`para_estimation_COR.m` 的第 31–35 行**和 ACR 完全一样**。**但 `para_estimation_COR.m` 另外还实现了亚像素 fitPeak/getPeak 路径（L24–35），真正的 "COR = CrossCorr" 区别体现在 IRT 及 `Parameter_estimation_COR.m:28–35` 的 fitPeak/getPeak 调用**。PCA-SIM 代码里的 `para_estimation_COR.m` 命名其实有歧义：Python `estimate_cor` (L660–714) 实现的是 `fit_peak + get_peak` 路径（**基于两个 band 的互相关**），与 `para_estimation_ACR.m` 本身的 `ACR_temp · conj(ACR_temp2)` 判然有别。见 2.5 交叉检查。

#### D) `NfourierShift` 的 FFT 约定

MATLAB (`NfourierShift.m:1–5`):
```matlab
inv = ifft2(fftshift(inv));       % 注意是 fftshift 而非 ifftshift
outv = fourierShift(inv, kx, ky); % 空域乘复指数
outv = fftshift(fft2(outv));
```
Python (`matlab_ports.py:424–427`):
```python
spatial = ifft2d(freq)             # = np.fft.ifft2(np.fft.ifftshift(freq))  L82
shifted = fourier_shift(spatial, kx=kx, ky=ky)
return fft2d(shifted)              # = np.fft.fftshift(np.fft.fft2(shifted))  L78
```

**差异**：MATLAB 第 1 行用 `fftshift`，Python 的 `ifft2d` helper 用 `ifftshift`。
**判定**：✅ 对于 **偶数尺寸**（PCA-SIM 用 1024×1024 `simulation.m:37`）两者**等价** (`fftshift == ifftshift`)。对奇数尺寸会差一个像素——但 PCA-SIM 默认用偶数，无影响。

`fourierShift` 对比：
- MATLAB `fourierShift.m:1–7`: `comshift = vec .* exp(2πi*(ky*y/H + kx*x/W))`，`x,y` 基从 0 到 size-1
- Python L417–421: 同公式，同基点
- ✅ 一致。

#### E) `applyOtf` / `otf_to_vector` 语义

MATLAB `applyOtf = otfToVector` (`applyOtf.m:2`)，签名 `(vec, otf, band, kx, ky, useAtt, write)`。
```matlab
% otfToVector.m:22-27
val = getOtfVal(otf, band, cycl, useAtt);    % useAtt=1 ⇒ 用 vals_att
if write==0, vec = vec .* val;
else         vec = val;
end
vec(mask) = 0;    % cycl > cutoff 的区域置 0
```
Python `otf_to_vector` L137–160:
```python
val = get_otf_val(otf, band=band, cycl=cycl, att=use_att)  # use_att=1 → vals_att
out = val if write == 1 else (vec * val)
out = np.asarray(out).copy()
out[outside] = 0.0
```
**判定**：✅ 逐行一致。ACR 调用用 `use_att=1, write=0` → `tempfft * vals_att(radial)`，裁到 cutoff 外置零。

#### F) `separateBands` 和 `param.fac` 交互

- `separate_bands` L389–390 做 `fac[i] *= 0.5 for i in range(1, bands)`，与 MATLAB `separateBands.m:11–13` 一致（L11: `for I=2:bands; fac(I)=fac(I)*0.5; end`）。
- 但注意 **MATLAB 的 `fac` 是按值传递**进 `separateBands` 的，本地修改不会影响外层 `param.fac`；Python `separate_bands` L386 `fac = np.asarray(fac, dtype=np.float64).copy()` 显式复制，也不影响外层。✅
- 因此外层 `param.fac = [1,1]` 在每次调用时都以原值进入 `separateBands`，然后内部变成 `[1, 0.5]`。两端一致。

### 2.3 默认参数对比

| 参数 | MATLAB 默认来源 | Python 默认 | 判定 |
|---|---|---|---|
| `nrDirs` | `simulation.m:55` = 3 | `build_matlab_param` L274 `nr_dirs=3` | ✅ |
| `nrPhases` | `simulation.m:56` = 3 | L275 `nr_phases=3` | ✅ |
| `nrBands` | `simulation.m:47` = 2 | L298 `nr_bands=2` | ✅ |
| `phaOff` 初值 | `simulation.m:48` = 0 | L301 `pha_off=0.0` | ✅ |
| `fac` 初值 | `simulation.m:49` = `ones(1, nrBands) = [1,1]` | L302 `fac=np.ones(2)` | ✅ |
| `attStrength` (用于 ACR 的 OtfProvider) | `simulation.m:50` = 0（初始化时）；**但 L37 会重建 OtfProvider 时改为 0.9，ACR 运行时当前为 0** | `build_matlab_param` L303 `att_strength=0.0` | ✅ **ACR 运行时的 attStrength = 0**，两端一致。（L36–40 重建 OtfProvider 是在 ACR 之后为下游重建用） |
| `attFWHM` | `SimOtfProvider.m:14` = 1.0（硬编码） | L304 `att_fwhm=1.0` | ✅ |
| `estimateAValue` (a) | `simulation.m:51` = 1 | L286 `estimate_a_value=1.0` | ✅ |
| `NotchFilter` 构造 | `simulation.m:95` `getotfAtt(NPixel, cyclesPerMicron, 0.5*cutoff, 0, 0) .* Mask_2NA` | `_prepare_notch_filter` L577–585 同式 | ✅ |
| `Mask_2NA` 半径 | `simulation.m:94` `R <= 1.0*(cutoff/cyclesPerMicron + 1)` | L583 `r <= cutoff/cyclesPerMicron + 1.0` | ✅ |
| `NotchFilter0` FWHM | `simulation.m:95` `0.5*cutoff` | L584 `0.5 * param.cutoff` | ✅ |
| `applyOtf` useAtt | `para_estimation_ACR.m:21` = 1 | L778 `use_att=1` | ✅ |
| `applyOtf` write | `para_estimation_ACR.m:21` = 0 | L779 `write=0` | ✅ |
| `applyOtf` band | `para_estimation_ACR.m:21` = 1 | L775 `band=1` | ✅ |
| `applyOtf` kx/ky | `para_estimation_ACR.m:21` = 0, 0 | L776–777 `kx=0.0, ky=0.0` | ✅ |
| NfourierShift 系数 | `(2-1)*kx, (2-1)*ky` = kx, ky | L781 `kx=kx, ky=ky` | ✅（MATLAB 写成 `(band-1)*k` 是历史遗留，band=2 → 1） |
| phaOff 符号 | `para_estimation_ACR.m:24,25` 前有 `-` | L783 `-float(...)` | ✅ |

**判定**：默认参数**完全一致**。

### 2.4 发现的差异

#### 🔴 实质差异

1. **`param.phaOff` 不做方向间回写**（MATLAB `para_estimation_ACR.m:24`）
   - MATLAB L24: `param.phaOff = -phase(sum(sum(ACR_cor)))` 在每方向末更新 `param.phaOff`；下一方向的 L2 `separateBands(..., param.phaOff, ...)` 就会用这个新值作为 `phaOff`。
   - Python L762–765 每次都用 `param.pha_off`（dataclass 初值），**不更新**。
   - **影响**：在 MATLAB 中，方向 2 和 3 的 `separateBands` 使用的是**方向 1 计算出的 `phase_acr`**，方向 3 用方向 2 的。这改变了 `separateBands` 内部 `phases = (2πp/N) + phaOff` 的基相位，会影响 `Spectrum(:,:,2)` 的振幅分布，进而**影响整数峰的位置**（通常影响在 sub-pixel 量级以内，但在某些噪声/混叠情况可能触发 ±1 像素差）。同时 **下一方向的 `phase_acr` 输出也会不同**。
   - **证据**：`para_estimation_ACR.m:24` 与 `separateBands(..., param.phaOff, ...)` 在 L2 的耦合。
   - **是否为 bug？** PCA-SIM 的 standalone 版本 `Parameter_estimation_ACR.m:34` 同样做这个回写，所以**这是 MATLAB 设计意图**。Python 移植应当补齐。
   - **补救**：在 Python 里，每方向末更新 `param.pha_off = pha_off`，以便下一方向的 `separate_bands(..., pha_off=param.pha_off, ...)` 用最新值。

2. **`param.Dir(i).modul` 字段在输出中缺失**（MATLAB `para_estimation_ACR.m:29`）
   - MATLAB 把 `fac(2:nrBands) = [0.5]` 记到 `param.Dir(i).modul`。
   - Python `DirectionEstimate` dataclass（L53–66）不包含 `modul` 字段，也不返回调制度。
   - **影响**：对下游 SIM 重建（Wiener/Deconv）需要 modul；对纯 q/phase 估计基准测试**无影响**。
   - 若 benchmark 需要与 MATLAB 完全对齐参数字典，需扩展 `DirectionEstimate`。

#### 🟡 可能差异

3. **偶数 vs 奇数尺寸下的 `NfourierShift` 行为**
   - MATLAB `NfourierShift.m:2` 用 `fftshift`，Python `ifft2d` helper L82 用 `ifftshift`。
   - 对偶数尺寸完全等价；对**奇数 `NPixel`** 会差一个像素位移，导致 `ACR_temp2` 的空域对齐错位。
   - PCA-SIM 原生用 1024（偶），但如果项目在其他 dataset 上用 511/513 等奇数尺寸跑 ACR，会看到方向相关 phase 偏差 2π/NPixel 量级。
   - **应当在 docstring 里显式写明 Python 与 MATLAB 仅对偶数尺寸 bit-exact 等价**。

4. **`_find_peak_xy` 对 ties 的处理**
   - MATLAB `find(temp==max(max(temp)))` 会返回**所有**匹配位置，代码取 `xPos(1), yPos(1)` 即第一个（列优先扫描）。
   - Python `np.argmax` 返回第一个最大值的**行优先**扁平索引。
   - 当存在多个等值最大（概率极低但理论可能），两端选的像素可能不同，差 1 像素。
   - **实际影响**：实验数据浮点，ties 概率近 0，可忽略。

5. **`param.fac` 入参的可变性**
   - Python `MatlabParam.fac` 是 `np.ndarray`，传给 `separate_bands` 时 L386 `fac = np.asarray(...).copy()` 会复制，不污染外层。✅ 与 MATLAB 一致。
   - **但**注意如果用户在调用 `estimate_acr` 之间修改了 `param.fac`，两端行为会一致（都按当前值用）。

#### 🟢 无害差异

6. **Python 未实现 L1–7 的"第一遍"空转循环**
   - MATLAB 第一遍 for-loop 除了填充 `Spectra{}` cache 什么都没做（yPos/xPos 被立即覆盖）。
   - Python 直接把两遍合并为一遍 for-loop，**更简洁且等价**。无 bug。
   - 注意 MATLAB 第一遍用的是初始 `param.phaOff=0`；第二遍也用 `param.phaOff`（当前值）。但因为 MATLAB 中 cache 的 `Spectrum` 是在第一遍建好的（phaOff=0），**第二遍的 L12 `temp = Spectrum(:,:,2).*NotchFilter` 其实用的是 phaOff=0 版本的 separateBands 结果**；而 Python 合并循环后，**方向 2、3 的 `separate_bands` 会用更新后的 `pha_off`**——**但 Python 压根没更新 pha_off（见差异 #1），所以恰好碰巧等于 MATLAB 第一遍的结果**。
   - 详细交互：见下方 2.5 交叉核对。

7. **`acr_temp` 是实数乘以复数** (L772–780)
   - `otf_to_vector` 返回的是复数数组（因 `vec=tempfft` 是复数），`val` 是实数径向 OTF 函数。乘积为复数。
   - Python 与 MATLAB 完全一致（MATLAB `applyOtf` 同样产生复数）。

8. **`.copy()` 等小细节**
   - Python L158 `out = np.asarray(out).copy()` 防止原地修改，MATLAB 天然值传递。等价。

9. **最后的 OtfProvider 重建（L36–40）**
   - `attStrength=0.9, a=1, attFWHM=1.0` 的重建 OTF provider 给下游重建用，Python 未实现。对参数估计 (q, phaOff) 输出无影响。

### 2.5 与 `estimate_cor` 的交叉对照（Python 内部一致性）

用户要求核对 "ACR（自相关）vs COR（互相关）的本质区别"。在 Python 里：

| | `estimate_acr` (L749–787) | `estimate_cor` (L660–714) |
|---|---|---|
| 整数峰 | `spectrum[:,:,1]*notch_filter` argmax | 同 |
| 后续流程 | **单 band 自相关**：`tempfft * OTF_att → NfourierShift(kx,ky) → B·conj(shift(B))`，对求和取角 | **双 band 互相关**：`fit_peak(b0, b1, bn0=1, bn1=2, kx=-kx, ky=-ky)` + `get_peak(...)`，含 10×10 搜索网格 + 3 次细化迭代 |
| 亚像素细化 | **无**，直接 (kx, ky) 整数 | **有**，`fit_peak` 三轮 (cur_search /= 3) |
| `px, py` 返回 | 整数 (kx, ky) | 浮点 `(-peak.kx, -peak.ky)` |
| 相位估计 | `-angle(sum(acr_cor))`（自相关求和） | `-angle(p1)`，`p1 = get_peak(...)`（跨 band 峰复值） |

**这与 MATLAB 的 ACR/COR 区分一致**：
- MATLAB `para_estimation_ACR.m` 只做 L21–25 的 `ACR_temp·conj(shift(ACR_temp))`（整数 k，无亚像素）；
- MATLAB `para_estimation_COR.m:24–33` 才做 `fitPeak + getPeak`（亚像素 + 跨 band）。

所以 Python 的 `estimate_acr` 与 `estimate_cor` 的语义差异**正确地复现了** MATLAB 两个方法的区别。

---

## 3. 精度影响预期

- **对 `px, py, k0`**：ACR 方法本身是**纯整数像素**，Python 和 MATLAB 都只取 argmax 峰，应当 **bit-exact 一致**（仅受浮点 FFT 累积误差和 argmax 对 ties 的行列优先差异影响，实践中差异为 0）。
- **对方向 1 的 `pha_off`**：两端使用相同的 `param.pha_off=0` 起点 `separateBands` 和相同的 `acr_cor = B·conj(shift(B))`，应 bit-exact 一致（~1e-12 浮点误差）。
- **对方向 2、3 的 `pha_off`**：由于 🔴 #1 的 `param.phaOff` 回写差异，**MATLAB 的方向 2 使用 phaOff = phase_acr_dir1；Python 一直用 0**。这会让方向 2、3 的 `separate_bands` 输出 `Spectrum(:,:,1)` (+1 band) 的**相对相位**不同，虽然 `|Spectrum(:,:,1)|` 的峰位（整数）通常不变（因为 `NotchFilter` 是径向对称实数），但 `pha_off` 的输出会**差若干度**。
  - 定量：若 `phase_acr_dir1 = δ`，则 `separate_bands` 出来的 +1 band 被乘 `exp(-iδ)`（因为 `W = exp(1i*phases'*comp)` 中 `comp=[0,1,-1]` 的第 2 行），ACR 的 `acr_temp` 不变（不依赖 separateBands 输出，而是用 `ii_raw_fft[:,:,3i]`），所以方向 2/3 的 `acr_cor` 值本身**不依赖 `param.pha_off`**——
  - **重新分析**：`acr_temp = ii_raw_fft[:,:,angle*3] * OTF_att(0,0)`，`acr_temp2 = nfourier_shift(acr_temp, kx, ky)`，`acr_cor = acr_temp * conj(acr_temp2)`。只有 `kx, ky` 依赖 `separate_bands` 的输出（用来找整数峰）。
  - 如果 `NotchFilter` 滤波后的 `|spectrum[:,:,1]|` 峰位不因 `phaOff` 改变（通常成立，因为 separateBands 对 +1 band 输出乘了 `exp(-i·phaOff)` 的全局相位，对 `|·|` 无影响），那么方向 2/3 的 `kx, ky` 也不会变。
  - 结论：**即使 🔴 #1 差异存在，对 `px, py, k0, pha_off` 的最终输出在典型数据下实际上无影响**，因为：
    1. `kx, ky` 取自 `|spectrum[:,:,1]*notch|` 的 argmax，独立于 `phaOff` 的全局相位；
    2. `acr_cor` 的计算完全基于 `ii_raw_fft[:,:,3i]`（raw data FFT），独立于 `separate_bands`。
  - **所以 🔴 #1 虽然技术上是差异，但对输出数值无影响**。应把 🔴 降级为 🟡（代码结构差异，非数值差异）。

---

## 4. 差异等级修订

基于第 3 节分析，重新分级：

| # | 差异 | 原级 | 修订级 | 理由 |
|---|---|---|---|---|
| 1 | `param.phaOff` 不回写 | 🔴 | 🟡 | 代码结构上不同，但因 ACR 核心计算不依赖 `separateBands` 输出，对输出数值无影响 |
| 2 | `modul` 字段缺失 | 🔴 | 🟡 | 对 q/phase 估计无影响；仅影响下游 SIM 重建 |
| 3 | `NfourierShift` fftshift vs ifftshift | 🟡 | 🟡 | 偶数尺寸等价，奇数尺寸会有 1 像素错位 |
| 4 | `argmax` ties 处理 | 🟡 | 🟢 | 实验数据无 ties |
| 5 | `fac` 可变性 | 🟡 | 🟢 | 两端都是复制 |
| 6 | 两遍 vs 一遍循环 | 🟢 | 🟢 | 等价简化 |
| 7 | 实复乘积 | 🟢 | 🟢 | 一致 |
| 8 | `.copy()` | 🟢 | 🟢 | 一致 |
| 9 | OtfProvider 重建 | 🟢 | 🟢 | 仅重建用 |

---

## 5. 正确对应的部分（保真总览）

Python `estimate_acr` L749–787 **正确复现**了 MATLAB `para_estimation_ACR.m` L10–32 的所有实质计算：

1. **`separate_bands` 调用参数顺序与值**（L760–765 vs MATLAB L2–3）：✅
2. **整数峰定位使用 +1 band × NotchFilter**（L766–767 vs MATLAB L12–13）：✅
3. **坐标中心偏移**（L768–769 vs MATLAB L16–17）：✅
4. **tempfft 索引（每方向第 1 相位）**（L771 vs MATLAB L20）：✅
5. **applyOtf 所有 7 参数**（L772–780 vs MATLAB L21）：✅
6. **NfourierShift 偏移量 (kx, ky)**（L781 vs MATLAB L22）：✅
7. **ACR 自相关核 `B·conj(shift(B))`**（L782 vs MATLAB L23）：✅
8. **相位提取符号 `-angle(sum)`**（L783 vs MATLAB L25）：✅
9. **k0 欧几里得范数**（L784 vs MATLAB L30–31）：✅
10. **每方向结果 append 成 list**（L785 vs MATLAB `param.Dir(angle_num)` struct 数组）：✅

底层辅助函数（也都已核对）：
- `separate_bands` L383–407 ↔ `separateBands.m` ✅
- `nfourier_shift` L424–427 ↔ `NfourierShift.m` ✅（偶数尺寸）
- `fourier_shift` L417–421 ↔ `fourierShift.m` ✅
- `otf_to_vector` L137–160 ↔ `otfToVector.m` ✅
- `get_otf_val` L122–134 ↔ `getOtfVal`（`otfToVector.m:33–54`）✅
- `_prepare_notch_filter` L577–585 ↔ `simulation.m:93–97` ✅
- `_find_peak_xy` L588–590 ↔ `find(==max(max(.)))` ✅
- `sim_otf_provider` L179–247 ↔ `SimOtfProvider.m` ✅

---

## 6. 给用户的建议

### 必要行动

无（对论文比对无实质影响的前提下）。

### 可选改进

1. **🟡 补齐 `param.pha_off` 方向间回写**（`matlab_ports.py:783` 末尾）：
   ```python
   param.pha_off = pha_off    # 紧接 L783 之后
   ```
   动机：保持与 MATLAB 原版字面一致；虽然经分析不影响输出数值，但 benchmark 时若审稿人对比代码行为一致性，可消除此结构差异。**注意 MatlabParam 是 dataclass，需要确认 `pha_off` 不是 frozen**（默认不 frozen，可赋值）。

2. **🟡 补充 `modul` 字段到 `DirectionEstimate`**（L53–66）：
   ```python
   modul: np.ndarray = None   # 对应 MATLAB param.Dir.modul = fac(2:nrBands)
   ```
   如果下游只做 q/phase 比对无需此项；若要扩展到 SIM 重建则需要。

3. **🟢 Docstring 补充**：在 `estimate_acr` 顶部写明
   - 本方法无亚像素细化，`px, py` 为整数像素；
   - `pha_off` 采用 Wicker 2013 的 ACR 公式，非 COR 跨带互相关；
   - 对偶数 `img_size` 与 MATLAB bit-exact，对奇数会有 1 像素位移差异。

4. **🟢 把一个一步两遍循环的历史结构注释清楚**：MATLAB 代码 L1–7 的无效空转循环在 Python 里已合并——可在 Python 代码注释里指出这一优化，避免后来人误以为 Python 少做了步骤。

### 对 benchmark 的影响评估

- ACR 是 PCA-SIM paper (Qian et al. 2022) 对照的 5 个 baseline 之一。**`px, py, k0` 应与 MATLAB bit-exact 一致；`pha_off` 在方向 1 bit-exact，在方向 2、3 也应实际相等（见第 3 节论证）**。
- 若在 benchmark 中观察到 `pha_off` 有非浮点级差异，第一嫌疑是 `param.pha_off` 回写（但经分析对 ACR 内部计算不造成差别），第二嫌疑是 `NotchFilter`/`OtfProvider` 构造差异——已核对 ✅。
- 对奇数尺寸数据应额外测试 `NfourierShift` 行为差异。

---

## 附录：关键 MATLAB ↔ Python 行号速查

| 功能 | MATLAB | Python |
|---|---|---|
| 主估计循环 | `para_estimation_ACR.m:10–32` | `estimate_acr` L749–787 |
| `separateBands` | `separateBands.m:1–39` | `separate_bands` L383–407 |
| 整数峰 | `para_estimation_ACR.m:12–13` + `find(==max(max))` | L766–767 + `_find_peak_xy` L588–590 |
| NotchFilter 构造 | `simulation.m:93–97` + `getotfAtt` | `_prepare_notch_filter` L577–585 + `getotf_att` L167–176 |
| OtfProvider | `SimOtfProvider.m:1–81` | `sim_otf_provider` L179–247 |
| applyOtf / otfToVector | `otfToVector.m:1–31` | `otf_to_vector` L137–160 |
| getOtfVal | `otfToVector.m:33–54` | `get_otf_val` L122–134 |
| NfourierShift | `NfourierShift.m:1–5` | `nfourier_shift` L424–427 |
| fourierShift | `fourierShift.m:1–7` | `fourier_shift` L417–421 |
| FFT2D helper | `FFT2D.m:1–7` | `fft2d`/`ifft2d` L77–82 |
| ACR 核心 `B·conj(T_k B)` | `para_estimation_ACR.m:21–23` | L772–782 |
| phase 提取 | `para_estimation_ACR.m:25` | L783 |
| k0 | `para_estimation_ACR.m:30–31` | L784 |
| phaOff 方向间回写 | `para_estimation_ACR.m:24` | **未实现**（🟡，见 2.4 #1） |
| modul 字段 | `para_estimation_ACR.m:29` | **未实现**（🟡，见 2.4 #2） |
| 默认 `param` 构造 | `simulation.m:40–51` | `build_matlab_param` L269–306 |
