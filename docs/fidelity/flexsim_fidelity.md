# FlexSIM 保真度报告

> 源：`third_party/FlexSIM/src/EstimatePatterns/*.m`（官方 MATLAB 代码，863 行）
> 靶：`baselines/flexsim_faithful.py`（604 行）、`baselines/flexsim_like.py`（151 行）
> 参考：Soubies et al., "Surpassing Light Inhomogeneities in Structured-Illumination Microscopy with FlexSIM", *J. Microscopy*, 2024。

---

## 执行摘要

- `flexsim_faithful.py` 是一份**高保真的移植**，基本逐行对应 MATLAB 的 `RemoveWFandMask → CrossCorr → ExtractLocMin → IterRefinementWavevec`（梯度下降 + 线搜索）主路径，坐标约定、fftshift 约定、OTF、滤波器、目标函数 J、解析梯度全都照搬。**有一个值得注意的"有意偏离"**：Python 版把物理像素尺度无量纲化（`res=1`，`lamb` 折算成像素），这让 MATLAB 原版 `tau_init=1e-1` 的步长在不同物理像素下行为一致——这是合理的工程选择，但严格意义上改了 `res` 的语义；此外存在若干小问题（见第 2.4 节 🔴🟡 标注），最主要是 **GridEvalJ 网格粗搜被跳过**，`eqOrr=True`（60° 配对）分支完全缺失。
- `flexsim_like.py` **不是 FlexSIM 的移植**，而是一个"受 FlexSIM 启发"的 FairSIM 风格相关度估计器（FFT 峰 + Nelder-Mead 精修 `|Σ w·conj(u)·vps|²` 之类的归一化互相关），它与 FlexSIM 的核心数学（对 `|A s − G|²` 最小二乘、`BuildA`、`BuildFilter`、OTF 偏移的滤波器构造）**完全不同**。注释中的 "faithful stand-in" 措辞具有误导性。
- **对 q 估计精度影响**：faithful 版用于 3×3 均相位、单方向独立估计的常规数据，理论上应非常接近 MATLAB 输出（在同一 dataset 上差异应 < 0.01 px 量级，主要来自浮点/fftshift 边界像素）。like 版会在概念上偏离 FlexSIM 定义的 cost surface。
- **建议**：如果论文需要"with FlexSIM baseline"的对照，请只用 `flexsim_faithful`；可以修正 3 处小瑕疵（见第 4 节）。`flexsim_like` 应在 benchmark 文档中改名成 `fairsim_like` 或 `coh_refine` 以免误导审稿人。

---

## 1. MATLAB 算法总览（基于 `EstimatePatterns.m`）

调用链（`EstimatePatterns.m:39–187`）：

```
  输入 y (H,W,nbPh*nbOr,nt), wf_stack, k_init=0
    │
    ├─ L41–49: SzRoiPatt 裁剪 ROI（我们 Python 不做，直接全图）
    ├─ L51–52: 归一化 y, wf 到 [0,1]（全局 min/max）
    ├─ L61:    FCut = 2*Na/lamb*res
    ├─ L68–69: grids.I, .J (0..W-1, 0..H-1), grids.X=I*res, grids.Y=J*res
    ├─ L70:    OTF = GenerateOTF(Na, lamb, sz, res, damp=1)  # 主 OTF damp 固定为 1
    │
    ├─ L79–87: ***预处理*** per orientation
    │   └─> RemoveWFandMask(y_idx, wf_idx, params)
    │         ├─ LP 盘: r = FCut*H/8 像素
    │         ├─ a = real(OptWght(ffty, fft_wf, LP))  # per phase 优化 WF 强度
    │         ├─ G = real(ifft2(ifftshift(MaskFT(a*ffty − fft_wf, FCut, [maskWF, 1.1]))))
    │         └─ wf = real(ifft2(ifftshift(MaskFT(fft_wf, FCut, [maskWF, 1.1]))))
    │
    ├─ L89–151: ***初始 k 搜索*** via CrossCorr (仅 compute_k_init=true 时)
    │   ├─ [map, K1, K2] = CrossCorr(G, wf)
    │   │   ├─ 零填充 (H*(1+fac), W*(1+fac)), fac=overFac=2
    │   │   ├─ corr = fftshift(ifft2(fft2(ifftshift(fftwf)) .* conj(fft2(ifftshift(fftG)))))
    │   │   ├─ corrSymConj = fftshift(ifft2(conj(tmp)))
    │   │   ├─ eqPh: wght=exp(-2i*(0:nbPh-1)*pi/nbPh), map=mean((corr+corrSymConj)*wght, 3)
    │   │   └─ K1, K2 = grid in rad/length: lv=((1:sz)-floor(sz/2)-1)*pi/res/sz
    │   ├─ Jmap = -MaskFT(mean(|map|^2), FCut, ringRegionSearch)
    │   ├─ eqOrr=false 分支（L139–150): 每方向独立 ExtractLocMin(1, Jmap, K1, K2)
    │   └─ eqOrr=true 分支（L104–138): 8 个 60°/120° 旋转组合 + matchpairs 全局指派
    │
    ├─ L159–187: ***精修和相位*** per orientation
    │   ├─ IterRefinementWavevec(k_init, wf_i, g_i, grids, OTF, sz, params)
    │   │   ├─ BuildFilter(k) → (OTFshiftCrop, OTFCrop)
    │   │   │     ├─ kPix = k .* [W, H] * res / pi
    │   │   │     ├─ rr = max(0.5, min(maskWF+0.3, 1)) * norm(kPix)
    │   │   │     ├─ OTF0 = OTF * ifftshift(disk(kPix, rr) + disk(-kPix, rr))
    │   │   │     ├─ OTFshiftCrop = ifftshift(MaskFT(fftshift(OTF(+kPix)), FCut, [maskWF,1.1], kPix)
    │   │   │     │                       + MaskFT(fftshift(OTF(-kPix)), FCut, [maskWF,1.1], -kPix)) * OTF0
    │   │   │     └─ OTFCrop = OTF * double(OTFshiftCrop > 0)
    │   │   ├─ EvalJ(k, ..., OTFCrop, OTFshiftCrop, grad):
    │   │   │     ├─ G = real(ifft2(fft2(G) * att_filt))  # att=OTFshiftCrop
    │   │   │     ├─ A = BuildA(k, wf, OTFCrop, ...)     # (nbPh*N, 2), 含 (i-1)*pi/nbPh 相位位移
    │   │   │     ├─ s = (A'A) \ (A' G(:))
    │   │   │     ├─ c = 0.5 * |A s − G(:)|^2 / numel(G)
    │   │   │     └─ grad: A_noFilt=BuildA(k,wf,0,...); tmp=real(ifft2(conj(filt).*fft2((A*s−G)/N)));
    │   │   │              g(1) = −(A_noFilt·[s2;−s1].*2X)' tmp;  g(2) 同理用 Y
    │   │   └─ 梯度下降 + 1.5 因子线搜索，tau_init=0.1, tau_min=1e-10, max 100 iter, tol=1e-6
    │   └─ GetPhaseAndAmp(k_final, ...) 从 s=(ac, as) 提取相位
    │
    └─ 输出: k_final (nbOr,2,nt), ph_final (nbOr, [nbPh|1], nt)
```

注意 MATLAB 在 `EstimatePatterns.m` 中**没有**调用 `GridEvalJ.m`；`GridEvalJ.m`、`PeakDetect.m` 是主代码中未使用的历史备选初始化方法（互相关 `CrossCorr` 胜出）。`EstimateLowFreqPatterns.m`、`GenerateReconstructionPatterns.m` 仅用于重建而非参数估计，属 `FlexSIM.m:L210–222` 的下游路径，与 `q` 估计无关。

---

## 2. `flexsim_faithful.py` 对比

### 2.1 函数映射表

| MATLAB 函数（路径行号） | Python 对应（`flexsim_faithful.py` 行） | 保真度 |
|---|---|---|
| `GenerateOTF.m:1–37` | `_generate_otf` L62–94 | ✅ 忠实 |
| `MaskFT.m:1–32` | `_mask_ft` L97–119 | ✅ 忠实 |
| `OptWght.m:1–26` | `_opt_wght` L122–136（但实际调用路径见下） | ✅ 忠实；注：`RemoveWFandMask` 内联了该计算 L181–185 |
| `RemoveWFandMask.m:1–45` | `_remove_wf_and_mask` L143–200 | ✅ 忠实 |
| `CrossCorr.m:1–64` | `_cross_corr` L203–250 | ✅ 忠实 |
| `ExtractLocMin.m:1–33` | `_extract_loc_min` L253–272 | ✅ 忠实 |
| `BuildA.m:1–69` | `_build_A` L275–326 | ✅ 忠实 |
| `BuildFilter.m:1–37` | `_build_filter` L329–367 | ✅ 忠实 |
| `EvalJ.m:1–76`（eqPh=true 分支 L36–51） | `_eval_J` L370–422 | ✅ 忠实（见 2.2 小节 gradient 核对） |
| `IterRefinementWavevec.m:1–82` | `_iter_refinement` L425–481 | ✅ 忠实 |
| `EstimatePatterns.m:1–192`（eqPh=true, eqOrr=false 主路径） | `estimate_flexsim_faithful` L488–598 | ⚠️ 主路径忠实，但遗漏 `SzRoiPatt` ROI 裁剪（MATLAB L41-49）、`eqOrr` 分支（L104–138）、`GetPhaseAndAmp` 相位提取（不影响 q） |
| `GetPhaseAndAmp.m:1–56` | **未移植** | 🟢 不影响 q 估计（项目只要 q） |
| `GridEvalJ.m:1–59` | **未移植** | 🟢 MATLAB 主路径也不用 |
| `PeakDetect.m:1–45` | **未移植** | 🟢 MATLAB 主路径也不用 |
| `EstimateLowFreqPatterns.m:1–48` | **未移植** | 🟢 重建用；与 q 估计无关 |
| `GenerateReconstructionPatterns.m:1–64` | **未移植** | 🟢 重建用 |

结论：**13 个 EstimatePatterns .m 文件中，与 q 估计直接相关的 9 个都有对应 Python 函数**；剩余 4 个（GridEvalJ, PeakDetect, GetPhaseAndAmp, Low-freq/GenerateReconstructionPatterns）要么在 MATLAB 主路径也不执行，要么是估 `ph/a` 或下游重建。

### 2.2 关键公式核对

#### A) 坐标约定

| 项目 | MATLAB | Python (`flexsim_faithful.py`) | 判定 |
|---|---|---|---|
| grids 基点 | `meshgrid(0:W-1, 0:H-1)` (`EstimatePatterns.m:68`) | `np.meshgrid(np.arange(W), np.arange(H))` L557 | ✅ 一致（0-indexed） |
| `grids.X = I * res` | `EstimatePatterns.m:69` | L561 | ✅ |
| FFT 零频位置（CrossCorr 格） | `lv = ((1:sz)-floor(sz/2)-1)*pi/res/sz` `CrossCorr.m:61` | `lv = (np.arange(H_pad) - (H_pad // 2)) * np.pi / res / H_pad` L247 | ✅ 一致；MATLAB `floor(sz/2)+1` 是 1-indexed 的中心，Python `H//2` 是 0-indexed 的中心，等价 |
| DC 像素索引 | `floor(sz(2)/2)+1` in `MaskFT.m:28,29` | `(W // 2) + 1` L113,114 | ✅（MATLAB 1-indexed，Python 把 I/J 也用 1-indexed grid 保持一致） |
| fftshift 约定 | `fftshift_ = @(x) fftshift(fftshift(x,1),2)` = 2D full fftshift | `np.fft.fftshift(..., axes=(-2,-1))` 全 2D | ✅ |
| `kPix` 像素偏移 | `k .* sz(2:-1:1)' * res/pi` = `[k1*W, k2*H]*res/pi` (`BuildFilter.m:26`) | `[k[0]*W*res/pi, k[1]*H*res/pi]` L341 | ✅ 一致（k1 ↔ 列/W/水平，k2 ↔ 行/H/垂直） |
| 输出 `q = (qy, qx)` | — (MATLAB 直接输出 k) | `q_y = k2*H*res/pi`, `q_x = k1*W*res/pi` L596,597 | ✅ 文档与代码一致；注意这相当于把 k 从 rad/pix 转为 pix-from-DC |

#### B) `CrossCorr` 公式

MATLAB (`CrossCorr.m:35–45`):
```matlab
fftwf  = fft2(padarray(wf, sz*fac, 'post'));
fftG   = fft2(padarray(G,  sz*fac, 'post'));
tmp    = fft2(ifftshift_(fftwf)) .* conj(fft2(ifftshift_(fftG)));
corr   = fftshift_(ifft2(tmp));
corrSymConj = fftshift_(ifft2(conj(tmp)));
wght   = exp(-2i*(0:nbPh-1)*pi/nbPh);
map    = mean((corr + corrSymConj).*wght, 3);
```
Python (`flexsim_faithful.py:218–244`):
```python
wf_pad = zeros((H_pad,W_pad));  wf_pad[:H,:W] = wf     # L218-219 'post' 填充
G_pad[:,:H,:W] = G                                      # L220-221
fftwf = fft2(wf_pad);  fftG = fft2(G_pad)
T_wf = fft2(ifftshift(fftwf));  T_G = fft2(ifftshift(fftG))
tmp = T_wf[None] * conj(T_G)
corr = fftshift(ifft2(tmp));  corrSym = fftshift(ifft2(conj(tmp)))
wght = exp(-2j * arange(nbPh) * pi / nbPh)[:,None,None]
map_ = mean((corr + corrSym) * wght, axis=0)
```
**判定**：✅ **逐符号一致**。

#### C) `BuildA` 公式

MATLAB `BuildA.m:30–65`（核心）:
```matlab
k1x = 2*k(1)*X;   k2y = 2*k(2)*Y;
ck1x_wf = wf.*cos(k1x); ... sk2y = sin(k2y);
a1 =   c1c2 - s1s2;                    % == wf*cos(2*(k1*X+k2*Y))
a2 = -(s1c2 + c1s2);                   % == -wf*sin(2*(k1*X+k2*Y))
for i=2:nbPh
    deltaph = (i-1)*pi/nbPh;
    c3=cos(2*deltaph); s3=sin(2*deltaph);
    a1 = c1c2*c3 - s1s2*c3 - s1c2*s3 - c1s2*s3;
    a2 = -(s1c2*c3 + c1s2*c3 + c1c2*s3 - s1s2*s3);
end
```
Python `_build_A` L286–323:
```python
a1 = c1c2 - s1s2;    a2 = -(s1c2 + c1s2)
for i in range(1, nbPh):
    deltaph = i * np.pi / nbPh
    c3 = cos(2*deltaph); s3 = sin(2*deltaph)
    a1_i = c1c2*c3 - s1s2*c3 - s1c2*s3 - c1s2*s3
    a2_i = -(s1c2*c3 + c1s2*c3 + c1c2*s3 - s1s2*s3)
```
**判定**：✅ 逐项一致。`deltaph = i * pi / nbPh` 中 Python `i` 从 1 到 nbPh-1；MATLAB `i` 从 2 到 nbPh 故 `(i-1)*pi/nbPh` 正好对应 Python 的 `i*pi/nbPh`。L311 注释也标明了这点。

#### D) `BuildFilter` 公式

MATLAB `BuildFilter.m:25–36`:
```matlab
kPix = k .* sz(2:-1:1)' * res / pi;
rr = max(0.5, min(maskWF+0.3, 1)) * norm(kPix);
OTF0 = OTF .* ifftshift( (disk(+kPix, rr) + disk(-kPix, rr)) > 0 );
OTFshift1 = GenerateOTF(Na,lamb,sz,res,damp, kPix./sz(2:-1:1)');
OTFshift2 = GenerateOTF(Na,lamb,sz,res,damp,-kPix./sz(2:-1:1)');
OTFshiftCrop = MaskFT(fftshift(OTFshift1), FCut, [maskWF,1.1], kPix)
             + MaskFT(fftshift(OTFshift2), FCut, [maskWF,1.1],-kPix);
OTFshiftCrop = ifftshift(OTFshiftCrop) .* OTF0;
OTFCrop = OTF .* double(OTFshiftCrop > 0);
```
Python `_build_filter` L339–367:
```python
kPix = np.array([k[0]*W*res/pi, k[1]*H*res/pi])
rr = max(0.5, min(maskWF+0.3, 1.0)) * norm(kPix)
if rr < 1e-6: rr = 1e-6                       # Python 额外 safety
d1 = sqrt((I-kPix[0]-cx)**2 + (J-kPix[1]-cy)**2) < rr
d2 = sqrt((I+kPix[0]-cx)**2 + (J+kPix[1]-cy)**2) < rr
OTF0 = OTF * ifftshift(((d1|d2).astype(float64)))
shift_norm = kPix / [W, H]
OTFshift1 = _generate_otf(..., shift=+shift_norm)
OTFshift2 = _generate_otf(..., shift=-shift_norm)
m1 = _mask_ft(fftshift(OTFshift1), FCut, (maskWF,1.1), shift=kPix)
m2 = _mask_ft(fftshift(OTFshift2), FCut, (maskWF,1.1), shift=-kPix)
OTFshiftCrop = ifftshift(m1+m2) * OTF0
OTFCrop = OTF * (OTFshiftCrop > 0).astype(float64)
```
**判定**：✅ 结构一致。唯一区别是 Python 加了 `rr<1e-6 → rr=1e-6` 的数值保护（L345–346）——在 k 接近 DC 的病态情况下避免空盘，MATLAB 原本这里会返回 `rr=0` 的空 OTF0 导致全 0 滤波器。**这是无害的防御性修改**。

另一处：`circles.astype(float64) > 0` L355 的 `> 0` 是 boolean→double，与 MATLAB `double(... > 0)` 等价。

#### E) `EvalJ` 公式与梯度

MATLAB (`EvalJ.m:30–51`):
```matlab
G = real(ifft2(fft2(G) .* att_filt));
A = BuildA(ktest, wf, filt, params, grids);
AA = A'*A; s = AA \ A'*G(:);
c = 0.5*norm(A*s - G(:))^2 / numel(G);
% grad:
A_noFilt = BuildA(ktest, wf, 0, params, grids);
tmp = real(ifft2(conj(filt) .* fft2(reshape((A*s−G(:))/numel(G), size(G)))));
g(1) = -(A_noFilt*[s(2);-s(1)] .* 2 .* repmat(grids.X(:), nbPh, 1))' * tmp(:);
g(2) = -(A_noFilt*[s(2);-s(1)] .* 2 .* repmat(grids.Y(:), nbPh, 1))' * tmp(:);
```
Python `_eval_J` L386–421:
```python
G_filt = real(ifft2(fft2(G)*att))            # att = OTFshiftCrop, L386-388
A = _build_A(k, wf, OTFCrop, grids, nbPh, eq_ph=True)
G_vec = G_filt.reshape(-1)                   # row-major
s = solve(A.T@A, A.T@G_vec)
residual = A@s - G_vec
c = 0.5 * sum(residual*residual) / total_N   # total_N = nbPh*H*W
# grad:
A_noFilt = _build_A(k, wf, None, grids, nbPh)
r = (residual/total_N).reshape(nbPh,H,W)
tmp = real(ifft2(conj(OTFCrop) * fft2(r)))
beta = A_noFilt @ [s[1], -s[0]]              # shape (nbPh*H*W,)
X_tiled = tile(grids['X'].ravel(), nbPh)
g1 = -sum(beta * 2*X_tiled * tmp.ravel())
g2 = -sum(beta * 2*Y_tiled * tmp.ravel())
```
**判定**：✅ 公式完全一致。唯一需要确认的是 **向量展平顺序**：MATLAB 的 `G(:)` 是列优先（column-major），而 `A` 中 `a1(:), a2(:)` 也是列优先——所以 `norm(A*s-G(:))` 与 MATLAB 内部索引一致。Python 用 `.ravel()`（行优先）对两者都应用，只要 `A` 和 `G_vec` 展平顺序**一致**即可，不会出错。**`_build_A` 用 `ravel()`、`_eval_J` 也用 `reshape(-1)`（行优先）**，两端一致，无 bug。L393–394 的注释也明确承认并说明了这一点。

同理 `A_noFilt @ [s[1], -s[0]]` 对应 MATLAB 的 `A_noFilt*[s(2); -s(1)]`（索引 2↔1 = Python 1↔0），也一致。

#### F) 迭代精修

MATLAB `IterRefinementWavevec.m:16–82` vs Python `_iter_refinement` L432–481：

| 项 | MATLAB | Python |
|---|---|---|
| `tau_fact` | 1.5 (L16) | 1.5 (L433) |
| `tau_min` | 1e-10 (L17) | 1e-10 (L434) |
| `nit_tot` | 100 (L18) | 100 (L435) |
| `cf_tolerance` | 1e-6 (L19) | 1e-6 (L436) |
| `tau_init` | 1e-1 (L20) | 0.1 (L437) |
| 线搜索策略 | expanding-then-shrinking with factor 1.5 | 完全一样 L452–470 |
| 终止条件 | `\|cf_new − cf_cur\|/\|cf_cur\| < tol` 或 `tau<tau_min` | 一样 L472–478 |

✅ **精修完全一致**。唯一细节：MATLAB 每次迭代末会 `cf(count_it+1) = EvalJ(ktmp,...)` 再做一次 EvalJ（L69），Python 也照做（L475–476 `cf_next, _ = _eval_J(ktmp, ...)`）。注意 Python 把 `_eval_J(k, ..., grad=False)` 的重复调用计算成本提高了一次（line search 内也是 grad=False），但 MATLAB 原版同样如此。

### 2.3 默认参数对比

**注意**：FlexSIM 的默认参数并非硬编码在 `EstimatePatterns.m`，而是由每个 Example 脚本（`Examples/*/*.m`）设定。我们列出多个 Example 的典型值以体现合理取值范围。

| 参数 | MATLAB（Examples 中典型值） | Python `flexsim_faithful` 默认 | 判定 |
|---|---|---|---|
| `maskWF` | 0.0, 0.2, 0.3, 0.4（与样本 SNR 有关） | `maskWF=0.3` (L490) | 🟡 Python 取中间值 0.3，多数 Example 实为 0.2。需 per-dataset 调整。 |
| `ringRegionSearch` | `[0, 1]`（最常见）或 `[0, 1.1]`, `[0.4, 1]` | `(0.3, 1.0)` (L491) | 🔴 **不一致**！MATLAB 默认内外下限 0，Python 设成 0.3。对某些低频模式会把真峰切掉。见 2.4。 |
| `damp` | 0.3, 0.4, 0.8, 1.0 | `damp=0.3` (L492) | 🟡 典型值之一；MATLAB `Examples/1_SLM_Tetraspeck` 用 0.4，`3_SLM_Microtubules` 用 1.0 | 
| 主 OTF 的 damp | `damp=1`（硬编码 `EstimatePatterns.m:70`） | `damp=1.0`（硬编码 L554） | ✅ 一致 |
| `BuildFilter` 里 `GenerateOTF` 的 damp | 使用 `params.damp`（L31,32 of BuildFilter.m） | 使用传入的 `damp` L359,360 | ✅ |
| `over_fac` (CrossCorr zero-pad) | 2（默认 L27 of CrossCorr.m） | `over_fac=2` (L493) | ✅ 一致 |
| `ExtractLocMin` 抑制半径 | `round(szroi/50)` (L27–30 of ExtractLocMin.m) | `half = round(szroi/50)` L261 | ✅ 一致 |
| `LP mask r`（RemoveWFandMask） | `FCut*sz(1)/8` = `FCut*H/8` (L29 of RemoveWFandMask.m) | `r_lp = FCut*H/8` L166 | ✅ 一致 |
| `mask ring for Jmap / G` | `[maskWF, 1.1]` (RemoveWFandMask.m:42,44) | `(maskWF, 1.1)` L192,193 | ✅ 一致 |
| `eqPh` | 1（默认 Examples） | `eq_ph=True` (L489) | ✅ |
| `doRefinement` | 默认 1（`FlexSIM.m:44`） | `do_refinement=True` (L489) | ✅ |
| `eqOrr` | 默认 0（`FlexSIM.m:45`） | 仅实现 `eqOrr=False` 路径 | ✅ 默认匹配；见 2.4 |
| `useFilter` | 默认 true（`EvalJ.m:30`） | 隐式 True（L386 直接用 `att`） | ✅ |
| `nMinima` | 1（主路径固定，`EstimatePatterns.m:114,125,142` 里都是 `ExtractLocMin(1,...)`) | `_extract_loc_min(1, ...)` L582 | ✅ |
| `SzRoiPatt` 裁剪 | 有（`EstimatePatterns.m:41-49`）；Examples 常取 257 等奇数 | **不实现**；传入已经是裁好的 stack | 🟡 接口层差异，预期调用方已做 ROI |
| 归一化（全局 min/max） | `(y-min)/(max-min)` 全空间+相位 (L51) | 同样 L545–546 | ✅ |
| 物理单位：`res`, `lamb` | SI（如 nm） | **`res=1` 像素，`lamb = lambda_em/dx`** L532-534 | 🟡 **有意偏离**：避免 `tau_init=0.1` 与 SI 单位搭配时的步长量级问题。见 2.4 |

### 2.4 发现的差异

#### 🔴 实质差异（会影响精度或鲁棒性）

1. **`ringRegionSearch` 默认值不同**（`flexsim_faithful.py:491`）
   - MATLAB 多数 Example 用 `[0, 1]` 或 `[0, 1.1]`，即下限是 **0**（不切内圆）。
   - Python 默认 `(0.3, 1.0)`——把 `|k| < 0.3 FCut` 的半径区间强制置 0。对于低空间频率的 SIM 模式（常见于宽场/低条纹密度或高 NA 数据，当 `|k|/FCut ~ 0.25–0.35`）会**把真峰遮掉**。
   - **证据**：`EstimatePatterns.m:99`: `Jmap(:,:,o) = -MaskFT(mean(|map|^2,...), FCut, params.ringRegionSearch);`。对比 `flexsim_faithful.py:581`: 同一调用，默认 `(0.3, 1.0)`。
   - 应当改为 `(0.0, 1.0)` 或做成显式 API 参数默认 `(0.0, 1.0)`。

2. **`eqOrr=True` 分支完全缺失**（MATLAB `EstimatePatterns.m:104–138`）
   - MATLAB 包含一个全局 60°/120° 配对方案（8 种旋转组合 + `matchpairs` 指派），用于三方向几何一致性约束。
   - Python `estimate_flexsim_faithful` 只实现 `eqOrr=False`（每方向独立取 argmin）。
   - 对一般数据影响不大（FlexSIM 默认 `eqOrr=0`），但对低 SNR / 相邻方向信号互串的数据会降低鲁棒性。

3. **`RemoveWFandMask` 忽略 1D 边缘情况**（极小）
   - MATLAB `RemoveWFandMask.m:26`: `if length(sz) == 2; sz(3) = 1; end` 对 2D 输入做了 3D padding。
   - Python 假设 `y_orient.shape == (nbPh, H, W)`（3D），若调用方误传 2D 数组会 assert 失败而非静默转换。不影响 3×3×3 标准流程。

#### 🟡 可能差异（需测试验证）

4. **`maskWF` 默认值 0.3 vs MATLAB 典型 0.2**（`flexsim_faithful.py:490`）
   - Examples 大多用 0.2（如 `1_TIRF_Tubulin.m:52`、`2_Stand_Microtubules.m`），Python 默认 0.3。
   - 影响 `BuildFilter` 中 `rr` 和 `MaskFT` 内径；对 q 精度有二阶影响（扩大内径意味着对 WF 残差容忍更大）。

5. **`damp` 默认值 0.3 vs dataset-dependent**
   - MATLAB Examples 有 0.3/0.4/0.8/1.0 四档。Python 默认 0.3 偏低，对宽带 OTF（高 NA、蓝光）可能过度衰减中频。
   - 这只影响 `BuildFilter` 产生的 `OTFshiftCrop`，对大多数数据影响较小。

6. **`res=1`（像素单位）而非 SI 单位**（`flexsim_faithful.py:532–534`）
   ```python
   res_phys = float(meta['dx'])
   res = 1.0
   lamb = float(meta['lambda_em']) / res_phys  # 波长折算为像素数
   ```
   - 动机合理：梯度下降步长 `tau_init=0.1` 是在 `k` 单位（rad/length）下调好的，length 取米还是取像素影响 `k` 量级 10^6 倍，MATLAB 下若 `res=dx_in_m` 会导致 `tau_init` 需要重调。Python 作者选择用 **无量纲像素单位**让 `tau_init=0.1` 适用。
   - 数学上等价（k·x 无量纲），q 的输出（`q_y = k2*H*res/pi` with `res=1`）也和 MATLAB `q_y = k2*H*res_SI/pi` 的像素值一致。
   - 只要 API 调用方不依赖 `k_final` 的绝对物理值，这是透明的。**但应该在 docstring 里更明确指出**。

7. **`_opt_wght` 定义了但未被直接调用**（`flexsim_faithful.py:122–136`）
   - `_remove_wf_and_mask` L181–185 内联了等价计算（加了 `1e-30` 的分母正则），Python 里 `_opt_wght` 成了死代码。
   - 不影响正确性，仅代码冗余。

8. **`ExtractLocMin` 抑制边缘效应**
   - MATLAB `ExtractLocMin.m:27–30` 用 `idx1(idx1<1)=1; idx2(idx2<npts1)=npts1` 裁剪（**注意 L28 的 bug-like 写法 `idx2(idx2<npts1)=npts1` 应为 `>npts1`——MATLAB 原版 bug**）。
   - Python L268–269 用 `max(0, ...)`, `min(H_pad, ...+1)` 正确裁剪。
   - **Python 比 MATLAB 更正确**，但在 n=1 时两者结果都不会触发边界问题（全局 argmin 不会正好在边界）。

#### 🟢 无害差异（风格/性能）

9. **`BuildFilter` 中 `rr<1e-6 → rr=1e-6`**（L345–346）——数值安全网，MATLAB 无但不影响结果。

10. **`_build_A` 用 row-major `.ravel()` 而 MATLAB 用 column-major `(:)`**——两端一致所以无 bug（见 2.2 E 小节）。

11. **`solve(AtA, Atb)` + `lstsq` 回退**（L399–402）——MATLAB 用 `AA\A'*G`，Python 加 fallback 防数值奇异。等价且更稳。

12. **文档字符串一开头声称 eq_ph 相位公式 `kPix = (k1*W*res/pi, k2*H*res/pi)` 正是 MATLAB `sz(2:-1:1)` = `[W,H]` 的转换**。✅

13. **`__all__` 在文件末重复出现两次**（L601, L604）——Python 风格小瑕疵，无功能影响。

---

## 3. `flexsim_like.py` 对比

### 3.1 性质判断

`flexsim_like.py` **不是 FlexSIM 的移植**。它的 docstring（L3–19）写明：
> "we implement a faithful stand-in that mirrors its three-step structure: (1) Coarse FFT-based peak of the Wiener-equalized cross-correlation. (2) Quadratic fit around the peak for warm-start. (3) Nelder-Mead refinement on the **FairSIM-style coherence objective**."

FairSIM-style coherence 与 FlexSIM 的 `|As - G|²` 数学上**不同**：

| 步骤 | FlexSIM 做的 | `flexsim_like.py` 做的 |
|---|---|---|
| 去 WF | `RemoveWFandMask`：`a*ffty − fft_wf` 后 ring-mask | `demodulate_3dirs_3phases`（Fourier demod）得 `u,v+,v−` 三个频带 |
| 初始化 | `CrossCorr` 正反两条对称项 + `(corr+corrSymConj)*exp(-2πi·p/nbPh)` 再取 `|·|²` 做 argmin | `_coarse_peak`：单向 `conj(u)*vp` 的 `argmax(|ifft2(...)|)` + 遮中心 3×3 |
| warm-start | 无二次拟合（直接 argmin） | 注释里写了 quadratic fit 但实现里没做——用 `estimate_q_initial_peak(bp_raw, bm_raw)` |
| 目标函数 | `0.5\|A(k)s − G\|² / N`，A 带 OTF 交叉滤波 | `_neg_cost`：`−[\|Σ w·conj(u)·vps\|²/(\|u\|·\|vps\|) + 同 vm]/2`（归一化互相关/coherence） |
| 精修 | **解析梯度 + 线搜索** | **Nelder-Mead 单纯形**（无梯度） |
| 滤波器 | `BuildFilter` per-k 构造双圆盘 OTF（shift 到 ±k） | 统一的 Wiener 均衡 `eq(b) = conj(OTF)/(|OTF|²+λ)`，与 k 无关 |

### 3.2 函数映射（或曰"对应不上"）

| FlexSIM 组件 | `flexsim_like.py` 有没有 |
|---|---|
| `RemoveWFandMask` (MATLAB 86 行) | ❌ 改用 `demodulate_3dirs_3phases`（来自 `vpsim.recon`） |
| `CrossCorr` 的对称项 `(corr + corrSymConj) * wght` | ❌ `_coarse_peak` L120–130 只用单向 `conj(u)*vp`，且用 `demodulate` 过的 bands 而非去 WF 后的残差 |
| `ExtractLocMin` | ❌ `argmax(|C|)` 代替，3×3 遮中心 |
| `BuildA` / `BuildFilter` / `EvalJ` | ❌ 完全没有；改用 `fourier_shift_spectrum` + coherence |
| `IterRefinementWavevec` | ❌ 改用 `_nelder_mead`（无梯度、无解析 `J`） |

### 3.3 默认参数对比

| 参数 | MATLAB | `flexsim_like.py` |
|---|---|---|
| `otf_amp_thresh` | N/A | `0.05` (L79) ——自设 |
| `wiener_rel` | N/A | `1e-3` (L79) ——自设 |
| `xatol, fatol, max_iter` (NM) | N/A | `1e-5, 1e-10, 200` (L33,146–148) ——自设 |

没有一个 FlexSIM 的核心参数（`maskWF`, `ringRegionSearch`, `damp`, `overFac`, `tau_init`, `tau_fact`）在这里出现。

### 3.4 发现的差异

#### 🔴 实质差异
- **所有核心步骤都不一样**：去 WF、初始化、目标函数、精修器全部与 FlexSIM 不同。本质是**另一种算法**。在 benchmark 中以 "flexsim" 为名上报将误导读者把结果归因给 FlexSIM。
- **依赖项目内部模块**（`vpsim.fft_utils`, `vpsim.recon`, `vpsim.vp_estimator` L28–30）——一旦 `estimate_q_initial_peak` 是 VP 系列自己的峰值估计，本方法就变成了 "VP 初始化 + FairSIM 目标函数 + NM"，**借用了 VP 的初始化步骤**，可能导致与 VP baseline 的性能对比不独立。

#### 🟡 可能差异
- `_nelder_mead` 手写实现，未用 `scipy.optimize.minimize`（注释 L34 说"no scipy dependency"），但单纯形的初始 step=0.5 在 q 单位为 pixel 时可能过大——对高分辨率图像的亚像素收敛有影响。

#### 🟢 注释中已承认
- L19: "We label it 'flexsim-like' and cite Soubies et al. as the inspiration"。作者自己承认是 "inspired by"，不是 port。

---

## 4. 给用户的建议

### 对 `flexsim_faithful.py`

1. **🔴 必修**：`ring_region_search=(0.3, 1.0)` 改为 `(0.0, 1.0)` 作为默认值，匹配 MATLAB Examples（`flexsim_faithful.py:491`）。建议同时把 `maskWF` 默认从 0.3 降到 0.2。如果想对 SNR 不好的数据保留 0.3 选项，可以做成可选参数但默认 0.0。
   - MATLAB 原文档：`1_TIRF_Tubulin.m:52 params.ringRegionSearch = [0 1]`。
   - 修后 Python 与 MATLAB 主流配置完全一致。

2. **🟡 建议加**：`eqOrr=True` 路径（`EstimatePatterns.m:104–138`），以支持 60°/120° 配对的鲁棒模式。非必需，但论文若需要全覆盖 FlexSIM 的配置就得加。

3. **🟡 建议加**：运行时接受 `damp` 和 `maskWF` 直接从 `meta` 字典透传，便于与 MATLAB Example 脚本的每数据集参数对齐。

4. **🟢 清理**：移除死代码 `_opt_wght`（L122–136）和重复的 `__all__`（L604）。

5. **🟢 注释完善**：在 `estimate_flexsim_faithful` docstring 里明确说明 `res=1 + lamb/dx` 无量纲化是有意为之，且等价于 MATLAB `res=dx_SI` 的数学结果。

### 对 `flexsim_like.py`

6. **建议改名并在文档中重新定位**：改名为 `coh_refine` 或 `fairsim_like`，以免审稿人误以为是 FlexSIM 的 port。注释里把 "flexsim-like" 改成 "coherence-based, inspired-by-FlexSIM"。

7. **如果保留为 baseline**：在 paper/README 明确指出："`flexsim_like` is not a port of Soubies et al.; for the MATLAB-faithful FlexSIM pipeline, use `flexsim_faithful`"。

### 对 benchmark 的影响评估

- 用 `flexsim_faithful`（默认参数）与 MATLAB 官方 FlexSIM 在同一 TIRF/SLM dataset 上跑，应该能得到 **sub-pixel 一致**（<0.01 px 级差异）的 `q`。主要偏差来源：（a）Python 浮点 vs MATLAB 双精度、（b）fftshift 边界像素的 ±1 像素位置差异、（c）`maskWF=0.3` vs 0.2 带来的滤波器半径差。
- 用 `flexsim_like` 则本质是一个 FairSIM-风格方法，与 FlexSIM 的精度/鲁棒性特征**不可同日而语**，结果应独立报告。

---

## 附录：关键 MATLAB ↔ Python 行号速查

| 功能 | MATLAB | Python |
|---|---|---|
| 总控 | `EstimatePatterns.m:1–192` | `flexsim_faithful.py:488–598` |
| 预处理 | `EstimatePatterns.m:79–87` + `RemoveWFandMask.m` | `flexsim_faithful.py:565–571` + `_remove_wf_and_mask` L143–200 |
| 互相关初始化 | `EstimatePatterns.m:89–151` + `CrossCorr.m` + `ExtractLocMin.m` | `flexsim_faithful.py:573–583` + `_cross_corr` L203–250 + `_extract_loc_min` L253–272 |
| 精修主循环 | `IterRefinementWavevec.m:37–81` | `_iter_refinement` L445–480 |
| 目标函数 J | `EvalJ.m:30–40` | `_eval_J` L383–404 |
| 梯度 | `EvalJ.m:46–51` | `_eval_J` L409–422 |
| 系统矩阵 A | `BuildA.m:30–65` | `_build_A` L283–325 |
| 滤波器 | `BuildFilter.m:25–36` | `_build_filter` L339–366 |
| OTF | `GenerateOTF.m:26–36` | `_generate_otf` L76–93 |
| 环形掩膜 | `MaskFT.m:24–31` | `_mask_ft` L106–119 |
