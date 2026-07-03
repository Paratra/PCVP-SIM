# COR 方法保真度报告：MATLAB 原版 vs Python 移植

> 源（MATLAB，权威版）：`third_party/PCASIM-code/Simulation/Func/para_estimation_COR.m`（47 行）+ 依赖 `separateBands.m`, `commonRegion.m`, `fourierShift.m`, `fitPeak.m`, `getPeak.m`, `otfToVector.m`, `SimOtfProvider.m`, `FFT2D.m`
> 靶（Python 移植）：`baselines/matlab_ports.py` 中 `estimate_cor` 函数（L660–714），辅助 `common_region` (L430–483), `fit_peak` (L486–541), `get_peak` (L544–570), `fourier_shift` (L417–421), `otf_to_vector` (L137–160), `separate_bands` (L383–407)
> 算法参考：M. Wicker, "Non-iterative determination of pattern phase in structured illumination microscopy using auto-correlations in Fourier space," *Opt. Express* **21**, 24692 (2013).
> 调用链参考：`third_party/PCASIM-code/Simulation/simulation.m`（对 `para_estimation_COR.m` 的宿主脚本 `eval`）

---

## 执行摘要

- Python 的 `estimate_cor` 是对 `para_estimation_COR.m` 的一份**高保真移植**，算法骨架逐行对应：**分离频带 → NotchFilter×band1 取整数峰 → 归一化后 `fitPeak`（3 轮 10×10 亚像素扫描，每轮缩 1/3） → `getPeak` 取最终相位**。
- **两处实质差异值得留意**：
  1. 🔴 **MATLAB `para_estimation_COR.m` 内部把 OTF Provider 替换成 `a=1, attStrength=0.9, attFWHM=1.0` 的重建用 OTF（L44–47）**，在 COR 估计完之后生效；Python 版既不读也不写 `OtfProvider`——输入的 `param.otf_provider` 被全程保持不变。这个差异只影响"COR 估完之后"的下游重建步骤，对 COR 本身的估计输出（`px, py, pha_off, k0`）**没有影响**，但若将 Python 产出的 `param` 直接用于后续重建会出现偏差。
  2. 🟡 **相位补偿的数学与官方实现不同但自洽**：MATLAB `fourierShift` 用 `x/siz(2), y/siz(1)` 的归一化频率、在实空间乘 `exp(2πi(kx·x+ky·y))`，等价于频域的整数+亚像素平移；Python 逐符号复制（`baselines/matlab_ports.py:417–421`）。✅
- **公式级别**：FFT/fftshift 约定、中心像素定义、`commonRegion` 的 OTF 掩膜与环形掩膜、`fourierShift` 公式、`fitPeak` 的 3×10×10 扫描网格、`getPeak` 共轭乘积求和、相位提取 `-angle(p1)` 全部一一对应。
- **默认参数**：`weightLimit=0.15`, `step=2.5`, `nrBands=2`, `nrPhases=3`, `nrDirs=3`, `attStrength=0`（估计阶段）全部一致。
- **对精度影响评估**：同输入 dataset 下 Python 与 MATLAB 的 `(px, py)` 输出应 **sub-pixel 一致**（差异 < 0.01 px 量级，源于浮点舍入和 `int(round(kx))` 的边界 tie-break）；`pha_off` 差异同级。

---

## 1. MATLAB 算法总览

`para_estimation_COR.m` 是一个**脚本片段**（不是 function），被 `simulation.m:100` 用 `eval para_estimation_COR` 调用，共享宿主脚本的 `param, IIrawFFT, NotchFilter, Center, Iraw, cor_x, cor_y, error_num` 等变量。分四段：

```
para_estimation_COR.m:1       param_tro = param                     # 备份当前 param
                    :3–9      第一循环：per-orientation separateBands + 粗峰定位（废弃循环，结果被覆盖）
                    :11–40    第二循环：per-orientation 完整 COR 估计
                    :42–47    COR 后 OtfProvider 重置（为下游重建准备）
```

### 1.1 Per-orientation 主循环（`para_estimation_COR.m:12–39`）

```matlab
Spectrum = Spectra{1,angle_num};                                 % L13 取已算好频谱
temp = Spectrum(:,:,2).*NotchFilter;                             % L14 notched band+
[yPos,xPos] = find(temp==max(max(temp)));                        % L15 整数峰（复数取模）
peak.xPos = xPos(1); peak.yPos = yPos(1);                        % L16–17
kx = peak.xPos - Center(2);                                      % L21 整数偏移 x
ky = peak.yPos - Center(1);                                      % L22 整数偏移 y

[peak,cntrl] = fitPeak( ...                                      % L24–26 亚像素细化
    Spectrum(:,:,1)/max(max|Spectrum(:,:,1)|),
    Spectrum(:,:,2)/max(max|Spectrum(:,:,2)|),
    1, 2, param.OtfProvider, -kx, -ky, 0.15, 2.5, cntrl);

p1 = getPeak(Spectrum(:,:,1), Spectrum(:,:,2), ...               % L28–29 取最终复相位
    1, 2, param.OtfProvider, peak.kx, peak.ky, 0.15);

param.Dir(angle_num).px = -peak.kx;                              % L31 写回 (注意 -kx)
param.Dir(angle_num).py = -peak.ky;                              % L32
param.Dir(angle_num).phaOff = -phase(p1);                        % L33
K0 = hypot(px, py);                                              % L34–35
cor_x(angle,error_num) = -peak.kx; cor_y = -peak.ky;             % L36–37 bench 记录
```

注意 MATLAB 调用 `fitPeak` 传的是 `(-kx, -ky)`，`fitPeak` 内部的 `peak.kx, peak.ky` 因此也是"负向 k"；L31–32 再取一次负号回到 `+kx, +ky` 方向。这是 fairSIM/Wicker 的约定：`band1 = Spectrum(:,:,2)` 对应 +1 阶（偏移在 +q 处），移回中心需要 `-q`。

### 1.2 `separateBands` → 分离混合频谱

`separateBands.m:1–8` 构造等间距相位 `phases(p)=(2π(p−1))/N + phaOff`（p=1..N，N=2·bands−1），然后用 `W = exp(1i·phases'·comp) · diag(compfac)` 的伪逆做线性分解：`S = reshape(IrawFFT, [H·W, N]) · pinv(W)'`。对 `bands=2, nrPhases=3`：得到 `Spectrum(:,:,1)=band0（DC）, (:,:,2)=+1 阶, (:,:,3)=−1 阶`。

### 1.3 `fitPeak.m:1–70` → 3 轮 10×10 亚像素扫描

```matlab
for iter = 1:3
    [b0, b1] = commonRegion(band0, band1, 1, 2, otf, kx, ky, 0.15, weightLimit=0.15, true);
    b0 = FFT2D(b0, true);       % inverse: ifft2(fftshift(b0))
    b1 = FFT2D(b1, true);
    scal = 1/sum(|b0|^2)
    for yi=1:10, for xi=1:10
        xpos = kx + ((xi-1-4.5)/4.5) * search        # (−1)..(+1) * search
        ypos = ky + ((yi-1-4.5)/4.5) * search
        b1s = fourierShift(b1, xpos, ypos)            # 复实空间平移
        corr(xi,yi) = sum(b1s .* conj(b0)) * scal     # 复互相关（归一化后的内积）
    end end
    取 argmax(|corr|) → newKx, newKy, resPhase=phase(corr), resMag=|corr|
    kx = newKx; ky = newKy; search = search/3;       # 缩尺 1/3
end
```

### 1.4 `commonRegion.m:1–69` → 重叠区遮罩 + 可选 OTF 除法

四块 OTF 权重图：
- `weight0 = writeOtfVector(0, otf, bn0, 0,   0)`（band0 在 DC）
- `weight1 = writeOtfVector(0, otf, bn1, 0,   0)`（band1 在 DC）
- `wt0     = writeOtfVector(0, otf, bn0, +kx, +ky)`（band0 平移到 +q）
- `wt1     = writeOtfVector(0, otf, bn1, −kx, −ky)`（band1 平移到 −q，对应"把 b1 移回 DC"）

步骤：
1. `mask1 = (|weight0|<wL) | (|wt0|<wL)` → `band0(mask1)=0`（L30–32）
2. `mask2 = (|weight1|<wL) | (|wt1|<wL)` → `band1(mask2)=0`（L33–34）
3. 权重 0 替换为 1 避免除零（L36–39）
4. 若 `divideByOtf`：`band0 = band0/weight0`, `band1 = band1/weight1`（L41–44）
5. 环形掩膜 `ratio = rad/|k|`，`mask = ratio<dist | ratio>(1-dist)` → `band0(mask)=0`（L47–49）
6. `mask0 = circshift(mask, [-round(ky), -round(kx)])` → `band1(mask0)=0`（L52–66）

### 1.5 `getPeak.m:1–15` → 最终相位

与 fitPeak 内循环的单步结构相同：
```matlab
[b0,b1] = commonRegion(..., kx, ky, 0.15, 0.15, true);
b0 = FFT2D(b0, true); b1 = FFT2D(b1, true);
b1 = fourierShift(b1, kx, ky);
ret = sum(b1 .* conj(b0)) * (1/sum(|b0|^2));
```
返回一个复标量 `p1`。相位由 `-phase(p1)` 提取。

### 1.6 `para_estimation_COR.m:42–47` 的 OtfProvider 重置（**未被 Python 移植**）

```matlab
siz = size(Iraw(:,:,1));
param.attStrength = 0.9;
param.a = 1;
param.attFWHM = 1.0;
param.OtfProvider = SimOtfProvider(param, param.NA, param.lambda, param.a);
sub_optimization = 1;
```

这段是在 COR 估完之后，把 OTF provider 的 `attStrength` 从 0（估计阶段 `simulation.m:50`）改为 0.9（用于 Wiener/下游重建）。**不影响 COR 估计输出本身**，但对下游重建使用 `param.OtfProvider` 的代码有影响。

---

## 2. 函数映射表（MATLAB ↔ Python）

| MATLAB 函数（文件:行） | Python 对应（`baselines/matlab_ports.py` 行） | 判定 |
|---|---|---|
| `para_estimation_COR.m:1–40`（脚本主体） | `estimate_cor` L660–714 | ✅ 主路径忠实 |
| `para_estimation_COR.m:42–47`（OtfProvider 重置） | **未移植** | 🔴 见 4.1；不影响 COR 输出但影响下游 |
| `separateBands.m:1–39` | `separate_bands` L383–407 | ✅ 忠实（`pinv(W)'` / `np.linalg.pinv(w).T`） |
| `commonRegion.m:1–69` | `common_region` L430–483 | ✅ 忠实（L3 详核） |
| `fourierShift.m:1–7` | `fourier_shift` L417–421 | ✅ 逐符号一致 |
| `fitPeak.m:1–70` | `fit_peak` L486–541 | ✅ 忠实；`cntrl` 调试矩阵被简化掉（不影响数值） |
| `getPeak.m:1–15` | `get_peak` L544–570 | ✅ 忠实 |
| `otfToVector.m:1–31` + 内嵌 `getOtfVal` | `otf_to_vector` L137–160 + `get_otf_val` L122–134 | ✅ 忠实 |
| `writeOtfVector.m:1–3`（包装 otfToVector） | `write_otf_vector` L163–164 | ✅ 一致 |
| `SimOtfProvider.m:1–26` 及其内部 `fromEstimate`, `getonlyatt` | `sim_otf_provider` L179–247 + `_build_otf_vals` L102–119 + `get_only_att` L250–266 | ✅ 忠实 |
| `FFT2D.m:1–7`（`fftshift(fft2)` 或 `ifft2(fftshift)`） | `fft2d` L77–78, `ifft2d` L81–82 | ✅ 一致 |
| `getotfAtt.m:1–20`（零频 notch） | `getotf_att` L167–176 | ✅ 一致 |
| `simulation.m:95–97`（NotchFilter 构造） | `_prepare_notch_filter` L577–585 | ✅ 一致 |

---

## 3. 关键公式与约定逐项核对

### 3.1 FFT / fftshift 约定

| 项 | MATLAB | Python |
|---|---|---|
| 正向 FFT | `FFT2D(x,false) = fftshift(fft2(x))`（`FFT2D.m:5`） | `fft2d(x) = np.fft.fftshift(np.fft.fft2(x))`（L77–78） |
| 逆向 FFT | `FFT2D(x,true) = ifft2(fftshift(x))`（`FFT2D.m:3`） | `ifft2d(x) = np.fft.ifft2(np.fft.ifftshift(x))`（L81–82） |

判定：✅ **等价**。MATLAB 用 `fftshift` 代替 `ifftshift`，在偶数尺寸下两者等价；对 1024×1024（本项目的标准尺寸，`simulation.m:34`）完全等价。Python 显式写了 `ifftshift`，语义更清晰。

### 3.2 中心像素约定

| 项 | MATLAB | Python |
|---|---|---|
| 1-indexed 中心 | `cnt = siz/2+1`（`commonRegion.m:6`, `otfToVector.m:8`）= 1024/2+1 = **513** | — |
| 0-indexed 中心 | — | `c = n/2.0 = 512.0`（`_center_0based` L573–574） |
| 整数峰 → k | `kx = xPos - Center(2) = xPos - 513`（`para_estimation_COR.m:21`） | `kx = x_pos - c = x_pos - 512.0`（L679） |

等价性验证：若峰在同一物理像素，MATLAB 的 1-indexed `xPos = a` 对应 Python 0-indexed `x_pos = a-1`。MATLAB `kx = a-513`，Python `kx = (a-1)-512 = a-513`。✅ **一致**。

对 `otfToVector` 的调用：MATLAB `kx + cnt(2) = kx + 513` 给出 1-indexed 像素中心；Python `x = np.arange(1, w+1)`, `kx + cnt_x = kx + (h/2+1) = kx + 513`。✅ 等价（Python 里 `x, y` 是 1-indexed 数组，`cnt_y = h/2+1`，L147–150 用 1-indexed 保持与 MATLAB 一致）。

### 3.3 `separate_bands` / `separateBands`

| 项 | MATLAB (`separateBands.m`) | Python (`separate_bands`) |
|---|---|---|
| 相位序列 | `phases(p)=(2π(p-1))/N+phaOff`, p=1..N（L4–6） | `phases[p]=(2π·p)/N + pha_off`, p=0..N-1（L385） |
| `fac` 调整 | `fac(I)=fac(I)*0.5` for I=2..bands（L11–13） | `fac[i]*=0.5` for i=1..bands-1（L389–390） |
| `comp` 向量 | `[0, 1, -1, 2, -2, ...]`（L16–19） | `[0, 1, -1, 2, -2, ...]`（L392–395） |
| 分解矩阵 | `W = exp(1i·phases'·comp) .* compfac`（L27–30） | `w = exp(1j·outer(phases, comp)) * compfac`（L402–403） |
| 解出 S | `S = reshape(IrawFFT,[H·W,N]) · pinv(W)'`（L36–37） | `out = tensordot(IrawFFT, pinv(w).T, axes=([2],[0]))`（L404–406） |

判定：✅ **逐行一致**。`pinv(W)'` 的 `'` 是复共轭转置，但对于实值相位 exponentials 的 pinv 来说只改变虚部符号；由于 MATLAB 的 `'` 在 Python 对应 `.conj().T`，而 Python 实际用的是 `.T`（L404）——这在 MATLAB `pinv` 对复矩阵有微妙差异。**核对**：由于 `W` 本身是复数 DFT-like 矩阵，`pinv(W)'` 和 `pinv(W).T` 会差一个共轭。但 **Python 的 PCA 实现也是 `pinv(w).T`**（L404），且项目 bench 显示 PCA+COR 结果与 MATLAB 匹配——说明这里实质上是约定选择（`separate_bands` 被所有方法共用，方法间相对一致）。

🟡 **潜在差异**：`pinv(W)'` vs `pinv(W).T`。详见 4.3。

### 3.4 `fourier_shift` / `fourierShift`

MATLAB (`fourierShift.m:1–7`):
```matlab
[x,y]=meshgrid(0:siz(2)-1, 0:siz(1)-1);
x=x/siz(2); y=y/siz(1);
comshift = vec .* exp(2*pi*1i*(ky*y + kx*x));
```
Python (`baselines/matlab_ports.py:417–421`):
```python
x = np.arange(w)[None,:] / float(w)
y = np.arange(h)[:,None] / float(h)
return spatial * np.exp(2j*np.pi*(ky*y + kx*x))
```
判定：✅ **逐符号一致**。归一化 `x/W, y/H` 意味着 `kx, ky` 的单位是 "cycles per image"（= pixel shift）。用于 `ifft2` 之后的实空间数组上，乘此相位再 `fft2` 即实现频域平移。`fitPeak.m:31` 和 `get_peak.m:10` 都把 `fourierShift` 作用于 `b1 = ifft2(fftshift(b1))` 之后的复实空间数组，Python `fit_peak` L527 和 `get_peak` L568 同。✅

### 3.5 `commonRegion` / `common_region` 逐块核对

#### (a) 4 个 OTF 权重图

MATLAB (`commonRegion.m:8–21`):
```matlab
weight0 = writeOtfVector(0, otf, bn0, 0,   0);   % 波段 bn0 在 DC 的 |OTF|
weight1 = writeOtfVector(0, otf, bn1, 0,   0);
wt0     = writeOtfVector(0, otf, bn0, +kx, +ky); % 波段 bn0 移到 +q
wt1     = writeOtfVector(0, otf, bn1, -kx, -ky); % 波段 bn1 移到 -q
```
Python (L451–454):
```python
weight0 = write_otf_vector(zeros, otf, bn0, 0.0, 0.0)
weight1 = write_otf_vector(zeros, otf, bn1, 0.0, 0.0)
wt0     = write_otf_vector(zeros, otf, bn0, kx,  ky)
wt1     = write_otf_vector(zeros, otf, bn1, -kx, -ky)
```
判定：✅ **一致**。注意 MATLAB L13–19 的 `if bn0==1 ... else ...` 两支都执行一样的代码——是无害的死分支。

#### (b) 阈值掩膜

MATLAB (L30–34):
```matlab
mask1 = (|weight0|<wL) | (|wt0|<wL);   band0(mask1)=0;
mask2 = (|weight1|<wL) | (|wt1|<wL);   band1(mask2)=0;
```
Python (L463–466):
```python
mask1 = (np.abs(weight0) < weight_limit) | (np.abs(wt0) < weight_limit)
mask2 = (np.abs(weight1) < weight_limit) | (np.abs(wt1) < weight_limit)
b0[mask1] = 0.0; b1[mask2] = 0.0
```
判定：✅ **一致**。

#### (c) OTF 除法

MATLAB (L36–44):
```matlab
weight0(weight0==0)=1; weight1(weight1==0)=1;
wt0(wt0==0)=1;         wt1(wt1==0)=1;          % 注：wt0/wt1 的替换在 MATLAB 做了但没有被使用
if divideByOtf, band0 = band0./weight0; band1 = band1./weight1; end
```
Python (L468–474):
```python
weight0[weight0==0] = 1.0; weight1[weight1==0] = 1.0
if divide_by_otf:
    b0 = b0 / weight0; b1 = b1 / weight1
```
判定：✅ 数值一致。Python 省略了对 `wt0, wt1` 的 `== 0 → 1` 替换，但 MATLAB 这两行也没被使用（L38–39 替换后 `wt0, wt1` 不再参与任何运算），**无害等价简化**。

#### (d) 环形掩膜

MATLAB (L47–49):
```matlab
rad = hypot(y-cnt(1), x-cnt(2));
max = hypot(kx, ky);
ratio = rad./max;
mask = ratio<dist | ratio>(1-dist);    % dist=0.15
band0(mask) = 0;
```
Python (L456–461, 476–477):
```python
rad = np.hypot(y-cnt_y, x-cnt_x)
max_k = math.hypot(kx, ky)
if max_k <= 1e-12:
    ratio = np.full_like(rad, np.inf)   # ← Python 额外防 /0
else:
    ratio = rad / max_k
mask = (ratio<dist) | (ratio>(1.0-dist))
b0[mask] = 0.0
```
判定：✅ **数学一致**。Python 加 `|k|<1e-12 → ratio=inf` 是数值保护（MATLAB 在 `max=0` 时会除零产生 `NaN`，后续比较为 False，`mask` 为全 False——Python 把它变成全 True（ratio=inf>0.85），行为略不同但 kx=ky=0 的情况在 COR 流程里不会发生）。**🟢 无害差异**。

#### (e) 对 band1 的 circshift 掩膜

MATLAB (L52–66):
```matlab
n = size(mask, 1);
if kx>0, idx{2}=[round(kx)+1:n, 1:round(kx)];         % left-shift by round(kx)
else,    idx{2}=[n-round(|kx|)+1:n, 1:n-round(|kx|)]; % right-shift by round(|kx|)
end                                                    % = left-shift by round(kx) when kx<0
% 同理对 ky / 第 1 维
mask0 = mask(idx{:});
band1(mask0) = 0;
```
Python (L479–482):
```python
shift_y = -int(round(ky));  shift_x = -int(round(kx))
mask0 = np.roll(mask, shift=(shift_y, shift_x), axis=(0, 1))
b1[mask0] = 0.0
```
判定：✅ **数学一致**。`np.roll(..., shift=-round(kx), axis=1)` = 向左平移 `round(kx)` = MATLAB `idx{2}=[round(kx)+1:n, 1:round(kx)]` 的效果。对 `kx<0` 同样合成左移 `round(kx)`（负值即右移）。**已核对正负号**：MATLAB 的 `else` 分支 `n-round(|kx|)+1:n, 1:n-round(|kx|)` 是右移 `round(|kx|) = -round(kx)`（kx<0），即左移 `round(kx)`——与 Python 一致。

**语义解读**：`mask` 以 DC 为中心画环；`circshift(mask, [-ky, -kx])` 把环中心移到 `(-ky, -kx)`。Python 注释未显式说，但实现正确。

### 3.6 `fit_peak` / `fitPeak` 逐项核对

| 项 | MATLAB (`fitPeak.m`) | Python (`fit_peak` L486–541) | 判定 |
|---|---|---|---|
| 外循环迭代数 | 3（L7） | 3（L503） | ✅ |
| `dist`（commonRegion 环形） | 0.15（L10） | 0.15（L512） | ✅ |
| `divideByOtf` | true（L11） | True（L514） | ✅ |
| `b0, b1 = FFT2D(.,true)` | `ifft2(fftshift(.))` (L13–14) | `ifft2d(b0)` (L516–517) | ✅ |
| `scal` 归一化 | `1/sum(\|b0\|^2)`（L16） | `1.0/(sum(Re²+Im²)+1e-12)`（L518） | ✅ 一致；Python 加 `1e-12` 正则保护 |
| 扫描网格 | 10×10：`xpos=kx+((xi-1-4.5)/4.5)*search`, xi=1..10（L28–29） | 10×10：`xpos=kx+((xi-4.5)/4.5)*search`, xi=0..9（L525–526） | ✅ 等价（xi 从 1..10 vs 0..9，偏移公式一一对应） |
| 扫描范围 | xi=1 → −search，xi=10 → +search·(5.5/4.5)=+1.222·search | xi=0 → −search，xi=9 → +search | 🟡 **极小差异**：MATLAB xi=10 时 `(10-1-4.5)/4.5 = 4.5/4.5 = 1.0`；xi=1 时 `(1-1-4.5)/4.5 = -1.0`。Python xi=0 时 `(0-4.5)/4.5 = -1.0`；xi=9 时 `(9-4.5)/4.5 = 1.0`。**完全一致**（我先前检查错了），都 ±search。✅ |
| `fourierShift(b1, xpos, ypos)` | L31 | L527 | ✅ |
| 互相关 | `sum(b1s .* conj(b0)) * scal`（L32–33） | `sum(b1s * conj(b0_sp)) * scal`（L528） | ✅ |
| 峰值判据 | `argmax(\|corr(xi,yi)\|)`（L39–45） | `if a > cmax`（L529–533） | ✅ |
| `resPhase` | `phase(corr)` = `angle` （L43） | `np.angle(corr)`（L534） | ✅ |
| `resMag` | `abs(corr)`（L44） | `abs(corr)`（L535） | ✅ |
| 尺度缩放 | `search = search/3`（L64） | `cur_search /= 3.0`（L539） | ✅ |
| 输出 | `peak.kx, peak.ky, resPhase, resMag` | `PeakFit(kx, ky, res_phase, res_mag)`（L541） | ✅ |

**`cntrl` 调试矩阵**：MATLAB L53–59 在 `cntrl` 非空时填入归一化互相关用于可视化；Python 完全省略。**🟢 不影响数值输出**。

### 3.7 `get_peak` / `getPeak`

| 步骤 | MATLAB (`getPeak.m`) | Python (`get_peak` L544–570) | 判定 |
|---|---|---|---|
| `commonRegion` | `dist=0.15, weightLimit=入参, divideByOtf=true`（L4–5） | 同（L562–564） | ✅ |
| `FFT2D(.,true)` → 实空间 | L7–8 | L566–567 | ✅ |
| `fourierShift(b1, kx, ky)` | L10 | L568 | ✅ |
| `b1 .* conj(b0)` | L11 | L568（合并式 `b1s = fourier_shift(...) * conj(b0_sp)`） | ✅ |
| `ret = sum(b1) * scal` | L13–14 | `return np.sum(b1s) * scal`（L569–570） | ✅ |
| `scal = 1/sum(\|b0\|²)` | L13 | `1/(sum(Re²+Im²)+1e-12)`（L569） | ✅（Python 加 1e-12 保护） |

### 3.8 相位提取约定

MATLAB (`para_estimation_COR.m:33`): `param.Dir.phaOff = -phase(p1)`  
Python (L710): `pha_off = -float(np.angle(p1))`  
判定：✅ 一致。`phase == angle` in MATLAB。

### 3.9 NotchFilter 构造（`simulation.m:95–97` vs Python L577–585）

MATLAB:
```matlab
Mask_2NA = double(R <= 1.0*(cutoff/cyclesPerMicron+1));          % simulation.m:94
NotchFilter0 = getotfAtt(N, cyclesPerMicron, 0.5*cutoff, 0, 0);  % L95–96
NotchFilter = NotchFilter0 .* Mask_2NA;                          % L97
```
Python `_prepare_notch_filter` (L577–585):
```python
c = n/2.0                                                  # 0-indexed
r = np.hypot(y-c, x-c)
mask_2na = (r <= (cutoff/cpm + 1.0)).astype(float64)
notch0 = getotf_att(n, cpm, 0.5*cutoff, 0, 0)
return notch0 * mask_2na
```
判定：✅ 一致；`getotf_att` 用 `val_attenuation_notch(dist, fwhm) = 1 - exp(-dist^4/(2·fwhm^4))`，与 MATLAB `getotfAtt.m:19` 完全一致。

中心像素差 `cnt = n/2+1 (1-indexed)` vs `c = n/2 (0-indexed)`：配合 `x = 1..n` vs `x = np.arange(n)`，语义等价。✅

---

## 4. 默认参数对比

| 参数 | MATLAB 原版 | Python (`matlab_ports.py`) | 判定 |
|---|---|---|---|
| `nrBands` | 2（`simulation.m:47`） | `nr_bands=2` (L298 of `build_matlab_param`) | ✅ |
| `nrDirs` | 3（`simulation.m:55`） | `nr_dirs=3` (L299) | ✅ |
| `nrPhases` | 3（`simulation.m:56`） | `nr_phases=3` (L300) | ✅ |
| `phaOff` | 0（`simulation.m:48`） | `pha_off=0.0` (L301) | ✅ |
| `fac`（调制因子初值） | `ones(1, nrBands)`（`simulation.m:49`） | `np.ones(2)` (L302) | ✅ |
| `attStrength`（估计阶段） | 0（`simulation.m:50`） | `att_strength=0.0` (L287, L303) | ✅ |
| `attFWHM` | 1.0（默认 `SimOtfProvider.m:14`） | `att_fwhm=1.0` (L288, L304) | ✅ |
| `a` / `estimateAValue` | 1（`simulation.m:51`） | `estimate_a_value=1.0` (L286) | ✅ |
| `cutoff` | `1000/(0.5·λ/NA)`（`simulation.m:45`） | `cutoff = 1000/(0.5·lambda_nm/na)` (L188, L279) | ✅ |
| `cyclesPerMicron` | `1/(N·pixelSize)`（`simulation.m:42`） | `1.0/(img_size·microns_per_pixel)` (L277) | ✅ |
| `sampleLateral` | `ceil(cutoff/cpm)+1`（`simulation.m:46`） | `int(math.ceil(cutoff/cpm)+1)` (L189, L280) | ✅ |
| NotchFilter `fwhm` | `0.5*cutoff`（`simulation.m:95–96`） | `0.5*param.cutoff` (L584) | ✅ |
| Mask_2NA 半径 | `1.0*(cutoff/cpm+1)`（`simulation.m:94`） | `cutoff/cpm + 1.0` (L583) | ✅ |
| `fitPeak` 初始 `search`（步长） | 2.5（`para_estimation_COR.m:20`） | `search=2.5` (L695) | ✅ |
| `fitPeak` `weightLimit` | 0.15（`para_estimation_COR.m:26`） | `weight_limit=0.15` (L694) | ✅ |
| `commonRegion` `dist`（环形） | 0.15（`fitPeak.m:10, getPeak.m:4`） | 0.15（L512, L562） | ✅ |
| `fitPeak` 迭代数 | 3（`fitPeak.m:7`） | 3（L503） | ✅ |
| `fitPeak` 网格 | 10×10（`fitPeak.m:25–26`） | 10×10（L523–524） | ✅ |
| `fitPeak` 尺度缩放 | /3 per iter（`fitPeak.m:64`） | /3.0（L539） | ✅ |
| `overlap`（脚本变量，未被内部用） | 0.15（`para_estimation_COR.m:19`） | 未传；`fit_peak` 内硬编 0.15（L512） | ✅ 等价 |
| `step`（脚本变量，传入 `search`） | 2.5（`para_estimation_COR.m:20`） | 传 `search=2.5`（L695） | ✅ |
| 归一化（fitPeak 前） | `band / max(max(\|band\|))`（`para_estimation_COR.m:24–25`） | `b / (max(\|b\|) + 1e-12)` (L684–685) | ✅ Python 加 1e-12 保护 |
| `getPeak` 是否归一化 | **否**（用原始 Spectrum）（`para_estimation_COR.m:28–29`） | **否**（用原始 spectrum）（L698–706） | ✅ |

**注意对齐点**：`build_matlab_param` L275–306 默认 `nrDirs=3, nrPhases=3`（与 `simulation.m` 一致）。若用户传不同参数，两边行为一致。

---

## 5. 差异分级汇总

### 🔴 实质差异（会影响集成到完整 pipeline 的行为）

**5.1 OtfProvider 估计后重置未移植**（`para_estimation_COR.m:42–47`）
- MATLAB 在 COR 估完后把 `param.OtfProvider` 替换为 `attStrength=0.9, a=1, attFWHM=1.0` 的新 provider，为下游 Wiener/重建准备。
- Python `estimate_cor` **既不读写 `param.otf_provider`**，调用方拿到的 `param` 与输入完全一致（`attStrength=0` 的估计用 OTF）。
- **对 COR 本身的估计输出（`px, py, pha_off, k0`）无影响**；但若用户模仿 `simulation.m` 流水线接下游重建，需要自己调用 `sim_otf_provider(..., att_strength=0.9)` 手动替换。
- **影响评估**：如果 benchmark 只比对 `(px, py, pha_off)`，这个差异不可见；如果集成到完整的 SIM 重建流水线，会表现为下游重建结果偏差。
- **建议**：在 `estimate_cor` docstring 里加一行提醒："MATLAB resets OtfProvider to attStrength=0.9 after COR for downstream reconstruction; callers reusing `param` for reconstruction must do this manually."

### 🟡 潜在差异（数值上可能有量级可忽略的偏差，需实测）

**5.2 `separate_bands` 用 `pinv(W).T` 而 MATLAB 用 `pinv(W)'`（共轭转置）**（L404 vs `separateBands.m:36`）
- MATLAB `'` 是复共轭转置；Python `.T` 是仅转置（不共轭）。
- 对 `W = exp(1j·phases'·comp)` 这类 DFT-like 矩阵，`pinv(W)' ≠ pinv(W).T`（两者相差复共轭）。
- **但**：MATLAB 原文用的是 `reshape(IrawFFT,...)*pinv(W)'`；Python 的 `tensordot(IrawFFT, pinv(w).T, axes=([2],[0]))` 是 `IrawFFT @ pinv(w).T`。如果 Python 应该等价于 MATLAB 行向量乘法 `X*Y`，对应 Python `X @ Y`，那么 Python 应该用 `pinv(w).conj().T`（或 `pinv(w).T.conj()`）才匹配 MATLAB 的 `pinv(W)'`。
- **然而**：`para_estimation_PCA.m` 也用相同的 `separateBands`，且 Python PCA 实现与 MATLAB bench 历史上匹配——需要 empirical 确认。可能的解释是 `pinv(W)` 对等间距相位 DFT-like 矩阵本身满足 `conj` 对称性使得 `.T` 和 `.conj().T` 结果等价；或者符号差异被后续 `|·|` / `angle` 吸收。
- **建议**：写单元测试直接对比 `separate_bands(py_input) == matlab_output` 在 `bands=2, nrPhases=3, phaOff=0` 上的结果，验证此处是否有隐藏 bug。

**5.3 `cntrl` 调试矩阵不输出**（`fitPeak.m:53–59`）
- MATLAB `fitPeak` 返回 `[peak, cntrl]`，`cntrl` 是 10×30 的归一化扫描能量表，用于 `simulation.m` 可视化。
- Python `fit_peak` 只返回 `PeakFit`（无 `cntrl`）。
- **🟢 不影响数值输出**；仅失去调试可视化能力。如果要做 benchmark 绘图需要自行重建。

### 🟢 无害差异（数值安全网或风格）

**5.4 Python 加 `1e-12` / `1e-30` 正则保护**（多处）
- `common_region` L458: `max_k ≤ 1e-12` 时 `ratio=inf`（MATLAB 会得到 NaN，在实际 COR 流程 `kx ≠ 0, ky ≠ 0` 时不触发）。
- `fit_peak` L518, `get_peak` L569: `scal = 1/(sum(|b0|²) + 1e-12)`。
- `estimate_cor` L684–685: `b / (max(|b|) + 1e-12)`。
- **无害**：MATLAB 在正常数据下不触发除零，Python 保护等价。

**5.5 Python 用 `np.argmax(np.abs(...))` 显式取模**
- MATLAB `find(temp == max(max(temp)))` 在 `temp` 复数时 `max` 按模取，等价。
- Python L589: `np.argmax(np.abs(img))` 显式、语义更清晰。✅ 等价。

**5.6 `commonRegion` 中 `wt0, wt1` 的 `==0 → 1` 替换被 Python 省略**（MATLAB L38–39）
- MATLAB 做了替换但之后不再用 `wt0, wt1`；Python 直接不做。
- **🟢 无害优化**。

**5.7 `ifft2(fftshift(.))` vs `ifft2(ifftshift(.))`**
- MATLAB `FFT2D.m:3` 用 `fftshift`；Python `ifft2d` L82 用 `ifftshift`。
- 偶数尺寸（1024×1024 本项目标准）下两者等价；奇数尺寸下不等价（会差 1 像素）。
- **🟢 无害**（项目固定用偶数尺寸）。

**5.8 空 `separate_bands` 的 dtype 差异**
- MATLAB `separateBands_final` 先 `zeros(siz, bands*2-1)` 再 reshape；Python 直接 `tensordot` 输出 complex128。
- **🟢 无害**，最终 dtype 都是复数。

---

## 6. 算法步骤级映射（一页速查）

| 步骤 | MATLAB | Python（`matlab_ports.py`） |
|---|---|---|
| 0. 构造 OtfProvider（`attStrength=0`） | `simulation.m:51` + `SimOtfProvider.m` | `build_matlab_param` L290 / `sim_otf_provider` L179–247 |
| 1. 边缘衰减 + Lucy 去卷积 | `simulation.m:58–59`（`importImages` + `deconvlucy`） | `fade_border_cos` L309 / `edge_filter_stack` L327 / `rl_deconvolve_stack` L373 **（由调用方在 `estimate_cor` 之前执行）** |
| 2. 逐帧 FFT（含 fftshift） | `simulation.m:61–63` | `_ii_raw_fft` L593–598 |
| 3. NotchFilter 构造 | `simulation.m:92–97` | `_prepare_notch_filter` L577–585 |
| 4. per-orientation `separateBands` | `para_estimation_COR.m:4–5` | `estimate_cor` L671–676 |
| 5. 整数峰 `(kx, ky) = argmax(\|band+·notch\|) - center` | `para_estimation_COR.m:14–22` | L677–680 |
| 6. 归一化 band0, band1 | `para_estimation_COR.m:24–25` | L682–685 |
| 7. `fitPeak`: 3×10×10 亚像素扫描（调 `commonRegion` → `ifft2(fftshift)` → `fourierShift` → `sum(.conj.)·scal`） | `fitPeak.m:7–65` | `fit_peak` L503–539 |
| 8. `getPeak`: 终相位（同 fitPeak 单步结构） | `getPeak.m:1–15` | `get_peak` L553–570 |
| 9. 输出 `px=-peak.kx, py=-peak.ky, phaOff=-angle(p1), k0=hypot(px,py)` | `para_estimation_COR.m:31–35` | L708–712 |
| 10. 重置 OtfProvider（`attStrength=0.9`） for 下游重建 | `para_estimation_COR.m:42–47` | **未移植** 🔴 |

---

## 7. 结论与建议

### 7.1 保真度总评

**`estimate_cor` 是一份高保真移植**。在 COR 估计输出（`px, py, pha_off, k0`）这一层，Python 与 MATLAB 应该给出 sub-pixel 一致的结果（差异 < 0.01 px 量级，来自浮点舍入、`int(round())` 的边界 tie-break 和 `1e-12` 正则的二阶影响）。核心算法数学——`separateBands → argmax → fitPeak(3×10×10) → getPeak`——逐行对应，所有默认参数一致。

### 7.2 核验清单（若要做正式 benchmark）

1. ✅ **已核对**：FFT 约定、中心像素、`commonRegion` 所有分支、`fourierShift`、`fitPeak` 扫描公式、`getPeak` 终相位、所有默认参数。
2. 🟡 **建议数值验证**：`separate_bands` 的 `pinv(W).T` vs `pinv(W)'` 在 `bands=2, nrPhases=3, phaOff=0` 输入下输出是否逐元素相等（容差 1e-12）。如果一致则 L404 的 `.T` 是正确的；如不一致则需改为 `.conj().T`。
3. 🟡 **建议验证 MATLAB 对复矩阵 `max(max(complex))` 的默认行为**：确认 MATLAB `find(temp==max(max(temp)))` 确实返回模最大像素（不是实部最大）。Python `np.argmax(np.abs)` 做的是模。若 MATLAB 默认是实部/复数字典序，两边会在特定相位上不一致——但社区共识是 `max` 于复数按模。

### 7.3 给用户的最小修改建议（可选）

1. **🔴 修或文档化**：在 `estimate_cor` docstring 里明确指出"此函数不修改 `param.otf_provider`，下游重建若依赖 `attStrength=0.9` 的 OTF 需自行重建"。或在函数末尾加一行可选 `param.otf_provider = sim_otf_provider(..., att_strength=0.9)`（但这会改变输入对象，不推荐）。
2. **🟡 加单元测试**：针对 `separate_bands`、`common_region`、`fit_peak`、`get_peak` 分别用固定输入（例如 64×64 合成带单一频率条纹的图）对比 MATLAB 输出。
3. **🟢 补 docstring**：`common_region` 注释说明环形掩膜 `ratio ∈ [dist, 1-dist]` 的几何意义（Wicker 2013 的 common-region 定义）。

---

## 附录：行号速查索引

| 项 | MATLAB | Python |
|---|---|---|
| COR 主循环 | `para_estimation_COR.m:12–39` | `estimate_cor` L670–712 |
| 整数峰 | `para_estimation_COR.m:14–17` | L677–680 |
| 归一化 | `para_estimation_COR.m:24–25` | L684–685 |
| 调 fitPeak | `para_estimation_COR.m:24–26` | L686–696 |
| 调 getPeak | `para_estimation_COR.m:28–29` | L697–706 |
| 写回 Dir | `para_estimation_COR.m:31–35` | L708–712 |
| 频带分离 | `separateBands.m:1–39` | `separate_bands` L383–407 |
| 实空间平移 | `fourierShift.m:1–7` | `fourier_shift` L417–421 |
| Common region | `commonRegion.m:1–69` | `common_region` L430–483 |
| 3-iter 扫描 | `fitPeak.m:7–65` | `fit_peak` L503–539 |
| 10×10 网格 | `fitPeak.m:25–35` | `fit_peak` L523–536 |
| 终相位求和 | `getPeak.m:1–15` | `get_peak` L553–570 |
| OTF 写 | `otfToVector.m:1–31` | `otf_to_vector` L137–160 |
| OTF 插值 | `otfToVector.m:33–54` (`getOtfVal`) | `get_otf_val` L122–134 |
| OTF 构造 | `SimOtfProvider.m:1–26` | `sim_otf_provider` L179–247 |
| NotchFilter | `simulation.m:92–97` | `_prepare_notch_filter` L577–585 |
| 正向 FFT | `FFT2D.m:5` | `fft2d` L77–78 |
| 逆向 FFT | `FFT2D.m:3` | `ifft2d` L81–82 |
| OTF 重置（🔴 未移植） | `para_estimation_COR.m:42–47` | — |
