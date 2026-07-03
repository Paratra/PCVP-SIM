# VP-SIM Baseline Python 移植保真度：总报告

> 日期：2026-04-18
> 范围：对照 `baselines/` 下 7 种 baseline 方法的 Python 移植与其 MATLAB 已发表原版的逐项比对。
> **原则：MATLAB 源码为准**（已发表、经同行评议）；Python 有差异即视为"保真度问题"。
> 详细分析：见同目录下 `<method>_fidelity.md` 六份独立报告（共 2271 行）。

---

## 0. 一句话结论

| 方法 | Python 文件 | MATLAB 参考 | 保真度 | 关键问题 |
|---|---|---|---|---|
| **IRT** | `matlab_ports.py::estimate_irt` | `para_estimation_IRT.m` | 🟢 极高 | 无 |
| **POP** | `matlab_ports.py::estimate_pop` | `para_estimation_POP.m` | 🟢 极高 | 无 |
| **COR** | `matlab_ports.py::estimate_cor` | `para_estimation_COR.m` | 🟢 高 | 2 项非阻断差异 |
| **ACR** | `matlab_ports.py::estimate_acr` | `para_estimation_ACR.m` | 🟡 中高 | 1 项 `phaOff` 跨方向回写缺失（影响 dir 2,3 相位） |
| **PCA** | `matlab_ports.py::estimate_pca` | `para_estimation_PCA.m` | 🟡 中 | 2 项 🔴：(a) **预处理链缺失**（edge_fade + Lucy deconv），(b) ROI 中心 1 像素偏移 |
| **FlexSIM faithful** | `flexsim_faithful.py` | `src/EstimatePatterns/*.m` | 🟡 中高 | 🔴 GridEvalJ 粗搜被跳过、🔴 eqOrr 60° 分支缺失、📝 有意无量纲化 res=1 |
| **FlexSIM like** | `flexsim_like.py` | — | ❌ **命名误导** | 不是 FlexSIM 移植，是 FairSIM 风格相关度估计器 |

**按"论文对照风险"排序**（高→低）：
1. `flexsim_like` — 命名会误导审稿人，应改名
2. `pca` — 缺预处理、ROI 偏移，定量对照数值会偏
3. `flexsim_faithful` — 缺粗搜 + eqOrr，复杂场景可能掉 local minimum
4. `acr` — dir 2,3 的 phaOff 会有微差
5. `cor` — 仅下游重建用的 OTF 不会被重置，估计本身一致
6. `pop` / `irt` — 可放心引用

---

## 1. 每个方法的要点

### 1.1 IRT（🟢 极高保真度）
- MATLAB 原版只有约 30 行关键逻辑；Python 是**逐符号 1:1 直译**。
- 三相位重组系数 `[1, e^{-i2π/3}, e^{+i2π/3}]`、`fftshift(fft2(·))`、`-angle(Dck[pop_y,pop_x])` 全部照搬。
- **IRT 本质上不做亚像素精修**（像素级峰值是论文原版选择），Python 忠实保留。
- 唯一 🟡：`_find_peak_xy` 用 `np.abs` argmax 替 MATLAB `temp==max(max(temp))`（更稳健，语义等价）。
- 📄 详见 `irt_fidelity.md`。

### 1.2 POP（🟢 极高保真度）
- Python `estimate_pop`（L717–746）**几乎逐行复刻**。
- MATLAB 原版本身不做 subpixel 精修，只返回整数像素峰；Python 保留此行为。
- `baselines/api.py` 里可选的 `refine_peaks_subpixel` 是 Python 侧工程补丁，默认未启用，**不属于 MATLAB POP 的一部分**——**论文里应明确标注"POP 返回整数峰"**以避免混淆。
- 📄 详见 `pop_fidelity.md`。

### 1.3 COR（🟢 高保真度）
- 算法骨架逐行对应：**分 band → NotchFilter×band1 取整数峰 → 归一化后 fitPeak（3 轮 10×10，每轮缩 1/3）→ getPeak 取相位**。
- ⚠️ 差异 1（不影响 COR 估计本身）：MATLAB `para_estimation_COR.m:44-47` 估完之后**替换 OtfProvider** 为 `a=1, attStrength=0.9, attFWHM=1.0` 以供下游重建用；Python 不做。**COR 输出 `(px, py, pha_off, k0)` 一致**，但若把 Python 产出的 `param` 直接用于重建会偏差。
- ⚠️ 差异 2（🟡，数值等价）：`fit_peak` 每轮缩 `/3`（Python）vs `/5`（fairSIM Java）——PCASIM MATLAB 用 `/3`，所以 Python 与 PCASIM-MATLAB 一致，与 fairSIM Java 略差。
- 预期同输入下 Python 与 MATLAB 的 `(px,py)` **亚像素一致**（< 0.01 px）。
- 📄 详见 `cor_fidelity.md`。

### 1.4 ACR（🟡 中高保真度）
- **7 个核心步骤逐符号对应**（separateBands → NotchFilter → 整数峰 → OTF 提取 band0 → 频域平移 → 自相关 conj(B)·B_shift → 求和取 `-angle`）。
- 🔴 **唯一实质差异**：MATLAB `para_estimation_ACR.m:24` 会把本方向的 `phase_acr` 回写 `param.phaOff`，影响下一方向的 `separateBands` 入参；**Python 没有此状态回写**。
  - 影响：方向 1 的 `phaOff` 一致；方向 2、3 的 `phaOff` 会差一个"方向 1 的 `phase_acr`"。
  - `px, py, k0` 输出因为只依赖 raw FFT，**与 MATLAB bit-exact**；仅 `pha_off` 的方向 2、3 有差。
- 📄 详见 `acr_fidelity.md`。

### 1.5 PCA（🟡 中保真度，**有 2 项 🔴**）
- 核心算法（SVD 相位斜率拟合、band 分离、placeFreq + NfourierShift、ROI 裁剪、phasor 单位模化、逐列/逐行 unwrap-polyfit）数学上正确且对应 MATLAB。
- 🔴 **差异 1（预处理链缺失）**：MATLAB `simulation.m:58-63` 在 FFT 之前做了两步预处理：
  1. `importImages` —— 边缘余弦淡出（±10 px）
  2. `deconvlucy(·, PSF, 5)` —— 5 次 Richardson-Lucy 反卷积
  这两个函数 Python 侧都有实现（`edge_filter_stack`, `rl_deconvolve_stack`, `psf_from_otf`），**但 `run_parameter_estimators` 没串联起来**，直接把原栈 FFT 喂给 PCA。
- 🔴 **差异 2（ROI 中心 1 像素偏移）**：MATLAB 的 `Center = NPixel/2+1`（1-based）vs Python 的 `cy = n_pixel/2`（0-based），在 `2N×2N` placeFreq 映射后对奇偶尺寸会错开一个像素。常规 1024×1024 数据影响小但非零。
- 📄 详见 `pca_fidelity.md`。

### 1.6 FlexSIM faithful（🟡 中高保真度）
- 主路径 `RemoveWFandMask → CrossCorr → ExtractLocMin → IterRefinementWavevec`（梯度下降 + 线搜索）**基本逐行对应**。坐标、fftshift、OTF、滤波器、目标函数 J、解析梯度**全部照搬**。
- 🔴 **GridEvalJ 粗搜被跳过**：MATLAB 在 `IterRefinementWavevec` 之前做网格粗搜（`GridEvalJ`），Python 版直接跳到梯度下降 —— 难样本会落到局部极小。
- 🔴 **eqOrr=true 60° 配对分支完全缺失**：多方向联合估计时 FlexSIM 可以用 eqOrr 约束 3 个方向差 60°，Python 版没实现。
- 📝 **有意偏离（合理）**：Python 把物理像素无量纲化（`res=1`，`lamb` 折算），让 MATLAB 的 `tau_init=1e-1` 步长对任意物理像素都合理。
- 📄 详见 `flexsim_fidelity.md`。

### 1.7 FlexSIM like（❌ 命名误导）
- **`flexsim_like.py` 不是 FlexSIM 的移植**。
- 实际是 FairSIM 风格的"FFT 峰 + Nelder-Mead 精修归一化互相关 `|Σ w·conj(u)·vps|²`"。
- 与 FlexSIM 核心的 `|As − G|²` 最小二乘、`BuildA`、`BuildFilter`、OTF 偏移滤波器构造**完全不同**。
- 文件头注释的 "faithful stand-in" 措辞有误导性。
- **强烈建议改名**为 `fairsim_like` 或 `coh_refine`，以免论文审稿人看到 `baselines.flexsim_like` 以为是 FlexSIM。

---

## 2. 按严重度分类汇总

### 2.1 🔴 建议修复（会影响论文对照的定量数字）

| 编号 | 方法 | 问题 | 建议 |
|---|---|---|---|
| R1 | PCA | 预处理链（edge_fade + RL deconv 5 iters）缺失 | 在 `_matlab_method("pca", ...)` 入口加上两步预处理 |
| R2 | PCA | ROI 中心 1 像素偏移（MATLAB 1-based vs Python 0-based） | 核对 `estimate_pca` 里 ROI 起止索引 |
| R3 | FlexSIM faithful | `GridEvalJ` 粗搜被跳过 | 在 `IterRefinementWavevec` 前加格点粗搜 |
| R4 | FlexSIM faithful | `eqOrr=True` 60° 配对分支缺失 | 若不做多方向联合估计可不修（单方向不受影响） |
| R5 | ACR | `phaOff` 方向 2、3 未回写 | 补一行 `param.pha_off = pha_off` 保持与 MATLAB 一致 |
| R6 | flexsim_like 命名 | 名字会让人误以为是 FlexSIM 移植 | 改名 `fairsim_like` 或 `coh_refine` |

### 2.2 🟡 可选修复（语义等价或对常规数据无影响）

| 编号 | 方法 | 问题 |
|---|---|---|
| Y1 | COR | `fit_peak` 每轮缩 `/3`（PCASIM）vs fairSIM Java `/5` —— 已与 PCASIM 一致 |
| Y2 | COR | MATLAB 估完后替换 OtfProvider（只影响下游重建，不影响 COR 输出） |
| Y3 | 全体 | `_find_peak_xy` 用 `np.abs(·)` argmax 替 `temp==max(max(temp))` —— 常规数据一致，但并列极值时顺序可能不同 |
| Y4 | PCA | 奇数尺寸下 `fftshift` vs `ifftshift` 约定差 1 像素（1024 偶数无影响） |

### 2.3 🟢 正确对应（已核实的一致点）

- 全体：FFT 约定（`fftshift(fft2(·))`）一致
- 全体：中心像素定义（`n/2` 0-based vs `n/2+1` 1-based）等价
- 全体：`separate_bands` 3-相位分离矩阵一致
- COR：`commonRegion` OTF 掩膜 + 环形掩膜 + divide_by_otf
- COR：`fit_peak` 3 轮 10×10 搜索的网格参数
- COR：`getPeak` 共轭乘积求和 + `-angle(p1)` 相位提取
- PCA：SVD 的符号轴、`1:SIZE-1` 跳首点 polyfit、rank-1 截断 `S(1,1)`
- FlexSIM：目标函数 J、解析梯度、OTF、滤波器

---

## 3. 给用户的具体建议

### 3.1 论文对照前的最小必要工作
1. **改名 `flexsim_like.py` → `fairsim_like.py`**（避免审稿人误读）
2. **修 PCA 预处理**（R1）：在调用 `estimate_pca` 之前调用 `edge_filter_stack → rl_deconvolve_stack`
3. **修 ACR phaOff 回写**（R5）：一行代码
4. 把 `POP 返回整数峰、IRT 返回整数峰` 在论文 Methods 段落明确标注

### 3.2 可选的增强
- FlexSIM faithful 补 GridEvalJ 粗搜（R3）—— 复杂样本稳定性显著提升
- 若不需要 eqOrr 多方向联合估计可不补 R4

### 3.3 额外好消息
- 新增的 `fairsim` baseline（`baselines/fairsim_port.py`）已通过 smoke test，对应 fairSIM Java 的"空域互相关图 + locatePeak + 迭代 fitPeak"，与 PCASIM 的 COR **差异化合理**（粗峰定位方式不同）。
- 21 个单元测试全部通过（含 12 个 baseline + fairsim）。

---

## 4. 索引

- `docs/fidelity/flexsim_fidelity.md` — FlexSIM faithful + like，430 行
- `docs/fidelity/pca_fidelity.md`      — PCA-SIM，378 行
- `docs/fidelity/cor_fidelity.md`      — COR / FairSIM，498 行
- `docs/fidelity/pop_fidelity.md`      — POP，292 行
- `docs/fidelity/acr_fidelity.md`      — ACR，422 行
- `docs/fidelity/irt_fidelity.md`      — IRT，251 行

MATLAB 源码：
- `third_party/FlexSIM/src/EstimatePatterns/` (FlexSIM，官方 github)
- `third_party/PCASIM-code/Simulation/Func/` (PCASIM，论文补充材料)
- `third_party/fairSIM/src/main/java/org/fairsim/sim_algorithm/` (fairSIM，官方 github，Java)
