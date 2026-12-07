---
layout: notes
title: 海光 one-click-quant 技术笔记
---

<header class="doc-intro">
  <p class="doc-eyebrow">HYGON-AI / one-click-quant · main@9171d1f</p>
  <h1>海光 one-click-quant 架构、模型量化与推理优化</h1>
  <p class="doc-lead">
    本文先从零梳理大模型量化的完整原理（权重/激活/KV、数值编码、粒度、离群值与主流算法），再以海光开源工具 <code>one-click-quant</code> 源码为基线，拆解执行路径、七大模型族选层实战、新模型接入核验与推理性能优化。
  </p>
  <div class="doc-meta-bar">
    <span>更新：2026-12</span>
    <span>覆盖：零基础量化原理 · 7 大模型族实战</span>
    <a href="#architecture">交互式架构图 →</a>
    <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49" target="_blank" rel="noopener noreferrer">固定源码快照 ↗</a>
  </div>
</header>

<span class="section-anchor" id="principles"></span>

## 1. 量化原理

这一章按“先建立直觉，再看编码和算子，最后落回真实 checkpoint”的顺序，把大模型量化的核心概念串起来。你可以把它当成阅读后文源码和选层方案前的知识地图：每个概念都会交代**为什么需要它、用最小数字怎么算、工程上会踩什么坑**。

### 1.1 什么是量化：先分清权重、激活和 KV Cache

大语言模型的核心计算是大规模矩阵乘法，参数规模通常在几十亿到上万亿之间。训练完成后，这些参数一般以 **16 位浮点数（BF16 或 FP16，每个参数占 2 字节）** 存盘。

**量化（Quantization）**做的事情很直接：把原本用 16 位表示的数值，改用 **8 位（1 字节）或 4 位（0.5 字节）** 的低比特格式来近似表示，从而减少显存占用和访存搬运量。需要提前说明的是，位宽减半不等于推理速度自动翻倍——最终有没有加速、精度掉了多少，取决于瓶颈在哪一阶段以及底层算子是否真正命中低比特路径。

看懂 `W4A8`、`W8A8`、`W4A16` 这类缩写前，先分清大模型推理时的**三个对象**：

- **权重（Weights，简称 `W`）**：训练完成后固定在磁盘里的参数矩阵。推理时**不会随输入文本改变**，因此可以提前离线压缩，再由推理引擎直接加载。
- **激活（Activations，简称 `A`）**：输入一段提示词（Prompt）后，数据流经每一层线性层与注意力层实时算出的中间向量。每次输入不同，激活值就**实时变化**，因此不能直接存成固定低比特值，只能在推理时动态计算缩放系数，或用校准集提前估计缩放范围。
- **KV Cache（键值缓存）**：自回归生成时，模型每吐出一个新 token 都要和前面所有历史 token 做注意力计算。为了不重复计算历史部分的 Key 和 Value 向量，引擎会把它们缓存在显存里。上下文越长、并发越高，KV Cache 占用的显存越大，它的精度通常独立于权重和激活单独配置。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>图解：一次 Transformer 层前向中，权重 (W)、激活 (A) 与 KV Cache 的位置</strong>
    <span>区分 W4A8 / W8A8 / KV 量化分别作用在哪一部分</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 228" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Transformer 推理中权重、激活与 KV Cache 位置示意图">
      <defs>
        <marker id="arw1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a"/>
        </marker>
      </defs>
      <style>
        .t-h{font:600 12px "Inter","PingFang SC",sans-serif;fill:var(--text-1,#18181b)}
        .t-s{font:500 11px "Inter","PingFang SC",sans-serif;fill:var(--text-3,#71717a)}
        .t-m{font:600 11px "JetBrains Mono",Consolas,monospace}
        .box{fill:var(--bg,#fff);stroke:var(--border-strong,#d1d5db);stroke-width:1.2;rx:6}
        .box-w{fill:var(--int4-bg,#fef3c7);stroke:var(--border,#e5e7eb);stroke-width:1.2;rx:6}
        .box-a{fill:var(--int8-bg,#ccfbf1);stroke:var(--border,#e5e7eb);stroke-width:1.2;rx:6}
        .box-kv{fill:var(--fp8-bg,#dbeafe);stroke:var(--border,#e5e7eb);stroke-width:1.2;rx:6}
        .edge{stroke:#9ca3af;stroke-width:1.3;fill:none;marker-end:url(#arw1)}
      </style>
      <!-- Input Activation -->
      <rect x="12" y="48" width="132" height="58" class="box-a"/>
      <text x="78" y="71" text-anchor="middle" class="t-m" fill="var(--int8-fg,#0f766e)">激活 A (实时输入)</text>
      <text x="78" y="91" text-anchor="middle" class="t-s">随当前文本动态变化</text>

      <path d="M144 77 H172" class="edge"/>

      <!-- Attention Compute -->
      <rect x="176" y="30" width="232" height="94" class="box"/>
      <text x="292" y="53" text-anchor="middle" class="t-h">Attention 线性层：Y = A × Wᵀ</text>
      <rect x="194" y="64" width="196" height="46" class="box-w"/>
      <text x="292" y="84" text-anchor="middle" class="t-m" fill="var(--int4-fg,#92400e)">权重 W (固定存盘)</text>
      <text x="292" y="100" text-anchor="middle" class="t-s">可离线压成 INT4 / INT8 / FP8</text>

      <!-- KV Cache branch -->
      <path d="M292 124 V146" class="edge"/>
      <rect x="158" y="150" width="268" height="36" class="box-kv"/>
      <text x="292" y="172" text-anchor="middle" class="t-m" fill="var(--fp8-fg,#1d4ed8)">KV Cache · 历史 K/V 向量 (独立精度)</text>

      <!-- Middle Activation -->
      <path d="M408 77 H442" class="edge"/>
      <rect x="446" y="48" width="136" height="58" class="box-a"/>
      <text x="514" y="71" text-anchor="middle" class="t-m" fill="var(--int8-fg,#0f766e)">中间激活 A'</text>
      <text x="514" y="91" text-anchor="middle" class="t-s">送入 FFN / MoE</text>

      <!-- FFN / MoE -->
      <path d="M582 77 H618" class="edge"/>
      <rect x="622" y="30" width="224" height="94" class="box"/>
      <text x="734" y="53" text-anchor="middle" class="t-h">FFN / MoE 专家层</text>
      <rect x="638" y="64" width="192" height="46" class="box-w"/>
      <text x="734" y="84" text-anchor="middle" class="t-m" fill="var(--int4-fg,#92400e)">专家权重 W</text>
      <text x="734" y="100" text-anchor="middle" class="t-s">可单独选择量化精度</text>

      <!-- Bottom takeaway -->
      <line x1="12" y1="199" x2="848" y2="199" stroke="var(--border,#e5e7eb)"/>
      <text x="12" y="217" class="t-s">以 W4A8 为例：权重 W 离线存 4-bit，激活 A 推理时走 8-bit（scale 可动态或静态计算），KV Cache 精度独立配置</text>
    </svg>
  </div>
</div>

#### 显存与速度账：为什么 Prefill 和 Decode 受益方式不同？

先看最直观的**显存账**。下表只统计纯权重码值（使用十进制 GB；BF16 每参数 2 字节，8 位 1 字节，4 位 0.5 字节；混合列按典型大 MoE 结构举例，假定 94% 参数为 4 位、6% 为 8 位，平均 0.53 字节/参数，实际以具体模型选层统计为准）：

| 参数量 | BF16 | 8 位权重 | 4 位权重 | 94% 4 位 + 6% 8 位 |
| --- | --- | --- | --- | --- |
| 70B | 140 GB | 70 GB | 35 GB | 37.1 GB |
| 397B | 794 GB | 397 GB | 198.5 GB | 210.4 GB |
| 671B | 1342 GB | 671 GB | 335.5 GB | 355.6 GB |

除了码值本身，实际显存还要加上 scale、未量化张量、打包对齐与并行分片等开销。以“每 32 个 4 位值配 1 个 1 字节 scale”为例，每组权重码值占 16 字节，scale 占 1 字节，相对纯码值增加 `6.25%`。

> 注意十进制 `GB` 与硬件标称 `GiB` 的换算：671B BF16 模型的纯权重约 1342 GB（约 **1250 GiB**），单是权重就几乎占满 20 张 64 GiB 显存卡；再为 KV Cache 池、图捕获和激活工作区预留空间，并按常规 2 的幂次拓扑部署，往往需要 24–32 卡。采用混合 W4A8 后，纯权重降到约 355.6 GB（约 331 GiB），8 卡能否装下仍取决于分片方式、上下文长度和并发预算。

再看**速度账**。大模型推理分为两个阶段，量化对它们的作用机制不同：

1. **Decode（逐 token 生成，决定 TPOT）**：低并发时通常卡在**显存带宽**。用一个小算例就能看清数量级：假设一个 BF16 线性层权重矩阵为 `4096 × 4096`（约 `33.6 MB`），在 `batch = 1` 时每生成 1 个 token，必须把整张 `33.6 MB` 权重从 HBM 读进芯片，却只做 1 次向量-矩阵乘（每个参数做 1 次乘加 = 2 FLOPs，算术强度仅约 **1 FLOP/Byte**），矩阵计算单元大部分时间都在等数据搬运。此时把权重从 16 位压到 4 位（`W4A16` 或 `W4A8`），就能直接把单步权重读量降到约 1/4。但如果并发拉高或上下文极长，KV Cache 访存和跨卡通信也可能反过来成为主瓶颈。
2. **Prefill（并行处理整段输入，决定 TTFT）**：长输入时更容易卡在**计算吞吐**。沿用上面的 `4096 × 4096` 矩阵，如果一次并行处理 `1024` 个输入 token，同一份 `33.6 MB` 权重会被 1024 个 token 复用，计入激活读写后算术强度跃升到约 **683 FLOP/Byte**。此时单靠压缩权重（`W4A16`，算子仍以 BF16 矩阵乘执行）很难再加速计算；只有把激活也降到 8 位（`W4A8` 或 `W8A8`），并命中硬件更高吞吐的 INT8/FP8 矩阵指令，Prefill 才可能获得明显提速。

---

### 1.2 整数怎么表示小数：码值、步长、零点与裁剪

4 位或 8 位整数只能存离散的整数编号，要把连续小数放进去，只需要约定两个参数：**每一格代表多大的浮点跨度（步长 `scale`，记作 `s`）**，以及**浮点 `0` 落在哪一个整数编号上（零点 `zero-point`，记作 `z`）**。

#### 为什么严格对称范围总会少 1 个码值？

有符号整数按**二进制补码**编码，最高位为 1 表示负数，因此负数比正数多 1 个码值：

| 目标格式 | 有符号存储范围 | 常见严格对称量化范围 | 留出的码值 |
| --- | --- | --- | --- |
| INT4 | `[-8, 7]`，共 16 个 | `[-7, 7]`，共 15 个 | `-8` |
| INT8 | `[-128, 127]`，共 256 个 | `[-127, 127]`，共 255 个 | `-128` |

原因很简单：总共是偶数个码值（16 或 256），而 `0` 必须占掉 1 个，剩下的奇数个码值不可能正负平分。如果要求正负对称且 `z = 0`，就会空出 `-8` 或 `-128`。不过也有不少工程实现仍令 `z = 0`，但裁剪边界直接放宽到完整有符号范围 `[-8, 7]` 或 `[-128, 127]`（后文 MiniMax-M3.1 裁剪搜索就是如此）。核对某个脚本的真实规则时，必须同时看 `qmin`、`qmax` 和 `z`。[ONNX INT4 与 INT8 类型定义](https://onnx.ai/onnx/api/classes.html#onnx.TensorProto) · [ONNX INT4 码值定义](https://onnx.ai/onnx/technical/int4.html)

#### 手算例 1：同一组数做对称 INT4 与对称 INT8

假设有一行 3 个浮点数 `x = [-1, 0, 4]`，零点固定为 `z = 0`，采用最基础的**就近取整（Round to Nearest，RTN）**。因为最大绝对值是 `4`，我们用 `4` 除以正侧最大整数码值（INT4 为 `7`，INT8 为 `127`），得到每格的步长 `s`：

| 目标 | 步长 `s` | 量化码值 `q = round(x / s)` | 反量化结果 `q × s` |
| --- | --- | --- | --- |
| 对称 INT4 `[-7, 7]` | `4/7 ≈ 0.571429` | `[-2, 0, 7]` | `[-1.142857, 0, 4]` |
| 对称 INT8 `[-127, 127]` | `4/127 ≈ 0.031496` | `[-32, 0, 127]` | `[-1.007874, 0, 4]` |

看元素 `-1` 的还原过程：在 INT4 下，`-1 / (4/7) = -1.75`，就近取整得 `-2`，乘回 `4/7` 得到 `-1.142857`，误差约 `0.143`；在 INT8 下，`-1 / (4/127) = -31.75`，取整得 `-32`，乘回 `4/127` 得到 `-1.007874`，误差降到约 `0.008`。最大绝对值相同时，位宽越高、刻度越密，舍入误差越小。

#### 手算例 2：为什么会有非对称量化（UINT4）？

回头看上面的 `x = [-1, 0, 4]`：数据最小值只有 `-1`，但在对称 INT4 里，整个负半轴 `[-4, -1)` 对应的 5 个码值（`-7` 到 `-3`）全被闲置了。如果我们改用无符号 4 位码值 `[0, 15]`，把全部 16 个刻度紧贴在数据的真实区间 `[-1, 4]` 上，就是**非对称仿射量化**：

1. **算步长**：16 个码值之间有 15 个间隔，`s = (4 - (-1)) / 15 = 1/3 ≈ 0.333333`（比对称 INT4 的 `0.571` 细了不少）。
2. **找零点**：码值 `0` 对应最小值 `-1`，从 `-1` 走到浮点 `0` 需要 3 个步长，所以 `z = 3`（即码值 `3` 表示浮点 `0`）。
3. **量化与反量化**：计算 `q = round(x / s) + z` 得到 `[0, 3, 15]`；还原时先减零点再乘步长 `(q - 3) × (1/3)`，正好恢复 `[-1, 0, 4]`。

这三个数恰好都落在刻度上；如果数组里多一个 `1.1`，它会映射到 `round(1.1 / (1/3)) + 3 = 6`，反量化为 `(6 - 3) × (1/3) = 1`。非对称量化也可以用有符号存储，只需把码值和零点同时减 `8`（得到 `q = [-8, -5, 7]`、`z = -5`），反量化数值完全不变。

统一写成标准仿射量化公式（令 `z = 0` 即退化为对称量化）：

<div class="formula-card">
  <div class="formula-body">
    $$q = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = (q - z)\cdot s$$
  </div>
</div>

**工程取舍：既然非对称刻度更细，为什么大模型权重普遍用对称量化（`z = 0`）？**  
把反量化表达式代进矩阵点积就会看到代价：

<div class="formula-card">
  <div class="formula-body">
    $$\sum_k x_k \cdot (q_k - z) s = s \sum_k x_k q_k - s z \sum_k x_k$$
  </div>
</div>

只要权重零点 `z ≠ 0`，每次矩阵乘都必须额外计算一项输入激活求和 `-s·z·∑ x_k` 来做零点补偿，增加了存储和算子开销；而大模型线性层的权重分布通常近似关于 0 对称，省掉零点的精度损失很小，收益却非常直接。实际非对称 min/max 实现还会先让区间包含 `0`，再按 `z = round(qmin - xmin/s)` 取整裁剪（零点本身舍入也可能引入端点误差）。[整数仿射量化](https://arxiv.org/abs/1712.05877)

#### 为什么要裁剪极值：从 MSE 搜索到 MiniMax-M3.1 的步长精修

前面都直接按最大绝对值 `absmax` 算步长。但在真实权重里，如果一行 4096 个数中有 4095 个都在 `[-1, 1]`，只有 1 个极值是 `8`，硬按 `absmax = 8` 算步长会让绝大多数正常权重都挤在少数几个刻度上，整体舍入误差很大。

解决办法是**适当缩小拟合范围（裁剪，Clipping）**：主动把少数极端值截断在边界上（引入一点截断误差），换取区间内绝大多数数值拥有更细的刻度（大幅降低舍入误差）。究竟裁掉多少最划算？直接比较反量化后的平方误差之和 `∑ (w_i - s·q_i)²`（对同一通道，最小化平方误差和与最小化均方误差 MSE 等价）。

本仓 `MiniMax-M3.1` 量化脚本在逐通道 INT4 上进一步做了一步**闭式最小二乘精修**：

1. 先以 `absmax / 7`（`clamp(-7, 7)`）作基线，再遍历 17 组裁剪比例（`0.98` 到 `0.40`，裁剪候选放宽到 `clamp(-8, 7)` 并使用银行家舍入 `round_even`），挑出平方误差最小的候选。
2. 拿到当前整数码值 `q` 后，把 `q` 暂时固定，反过来问：“不改整数码值，只微调同一个步长 `s`，哪个 `s` 能让重建值 `q × s` 离原始权重 `w` 的平方误差之和最小？”把 `∑ (w_i - s·q_i)²` 对 `s` 求导并令导数为 0，直接解出一步到位的最优步长（这就是“闭式最小二乘”）：

<div class="formula-card">
  <div class="formula-body">
    $$s^* = \frac{\sum_i w_i q_i}{\sum_i q_i^2}$$
  </div>
</div>

拿 3 个数手算验证一下：设某行权重 `w = [0.9, -1.8, 3.2]`，若当前候选步长 `s = 1`，量化码值为 `q = [1, -2, 3]`，此时平方误差之和为 `(1 - 0.9)² + (-2 + 1.8)² + (3 - 3.2)² = 0.09`。固定 `q = [1, -2, 3]` 代入公式，得 `s* = (0.9 + 3.6 + 9.6) / (1 + 4 + 9) = 14.1 / 14 ≈ 1.00714`，重建误差降到约 `0.08929`。脚本随后还会用 `s*` 重新取整并评估，只在误差严格下降时采纳，最多精修两轮；整个搜索过程使用 `FP64`，避免近似并列的候选在 CPU 与 HCU 上因浮点舍入差异选出不同结果。[MiniMax-M3.1 量化源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py)

---

### 1.3 不止整数：低比特浮点（FP8 / FP4 / MXFP4 / NVFP4）与两套 INT4 打包契约

初学者常会问：**既然已经有了 INT4 和 INT8，为什么还要造 FP4 和 FP8？**

区别在于刻度分布。整数乘以同一个 `scale` 后，所有相邻刻度之间的间距完全一样；而大模型权重的数值分布通常在 `0` 附近非常密集，越往两边越稀疏。浮点数自带**指数位**，能把刻度安排成**靠近 `0` 更密、远离 `0` 更疏**，更贴合权重的钟形分布（前提是目标硬件具备对应的浮点计算或解码算子）。

#### 看懂 4 位浮点 E2M1 与 8 位浮点 FP8

浮点位布局用 `S / E / M` 三个字母表示：**S** 是符号位（Sign），**E** 是指数位（Exponent），**M** 是尾数位（Mantissa，存放有效数的小数部分）。

先看最小的 4 位浮点 **E2M1**（1 位符号 + 2 位指数 + 1 位尾数，指数偏置 `bias = 1`）：

- **正规数（指数位非 `00`）**：有效数隐含前导 `1`，数值为 `(-1)^S × (1 + M/2) × 2^(E - 1)`。例如 `0 | 10 | 1`：符号为正，指数 `10₂ = 2` 减去偏置 1 得实际指数 `1`，尾数 `1` 表示小数部分 `1/2`，数值为 `(1 + 1/2) × 2¹ = 3`；符号位改 1 就是 `-3`。
- **次正规数（指数位为 `00`）**：省去隐含 `1`，指数固定为 `2^(1 - bias) = 2⁰`。因此 `0 | 00 | 1` 表示 `0.5 × 2⁰ = 0.5`，`0 | 00 | 0` 表示 `0`。

把全部 8 个非负组合列出来，E2M1 只能表示 `0、0.5、1、1.5、2、3、4、6`（加上负号共 16 个编码，全部为有限数，没有无穷大也没有 NaN）。可以看到，0 到 2 之间间距是 `0.5`，2 到 4 之间变成 `1`，4 到 6 之间变成 `2`——越靠近 0 分辨率越高。[ONNX E2M1 编码表](https://onnx.ai/onnx/technical/float4.html)

再看常用的 8 位浮点 **FP8 E4M3FN**（1 位符号 + 4 位指数 + 3 位尾数，`bias = 7`）：按 ONNX 规范，**FN** 表示只编码有限数（没有正负无穷）并保留 **NaN**，最大有限正值是 `448`。在 ROCm / DCU 生态里，部分老平台或框架还会遇到 **E4M3FNUZ** 变体（`bias = 8`，去掉负零，最大正值 `240`），第 3 章转换不同源权重时需要注意核对具体是哪一种变体。[ONNX FP8 格式](https://onnx.ai/onnx/technical/float8.html)

#### FP4、MXFP4 与 NVFP4 是什么关系？

单个 E2M1 能表示的动态范围很窄（非零最小值 `0.5`，最大值 `6`），直接存一整张权重矩阵很容易溢出或下溢。所以工程上必须**把元素切成很小的块，每块共享一个 scale**——按分组大小和 scale 编码的不同，就分出了 **MXFP4** 和 **NVFP4**：

- **MXFP4**（OCP Microscaling 规范）：每 **32** 个 E2M1 元素共享 1 个 8 位纯指数 scale（`E8M0`，没有尾数，有效 scale 一定是 2 的整数次幂）。
- **NVFP4**（NVIDIA 规范）：每 **16** 个 E2M1 元素共享 1 个 8 位 `FP8 E4M3` 分块 scale（带尾数、缩放更精细），整个张量再额外配一个 `FP32` 全局 scale。

举个最简单的反量化例子：如果某个元素的 E2M1 解码值为 `3`，所在块的有效 scale 为 `2`，还原出的权重就是 `3 × 2 = 6`。常见浮点与整数格式汇总如下：

| 格式 | 数值编码 | 分组或 scale 规则 |
| --- | --- | --- |
| FP32 | `1S + 8E + 23M` | 单个数自带指数。常用于参考计算、累加器或全局 scale。 |
| FP16 | `1S + 5E + 10M` | 单个数自带指数。相比 BF16 指数范围更窄、尾数精度更高。 |
| BF16 | `1S + 8E + 7M` | 单个数自带指数。指数位宽与 FP32 相同，不易溢出，常作大模型默认存储精度。 |
| FP8 E4M3FN | `1S + 4E + 3M`，最大有限值 448 | 单个元素的编码；模型通常会再配逐通道或二维分块 scale（另需区分 `E4M3FNUZ`，最大 240）。 |
| INT8 | 有符号整数 `[-128, 127]` | 本仓 W8A8 示例中通常权重逐输出通道、激活逐 token 配 scale。 |
| INT4 | 有符号整数 `[-8, 7]` | 无原生硬件字节类型，打包布局与 scale 约定由目标 loader 和算子决定。 |
| FP4 E2M1 | `1S + 2E + 1M`，最大有限值 6 | 单个 4 位元素的编码，全 16 码字均有限（无 Inf/NaN）。 |
| MXFP4 | E2M1 元素 | 典型布局每 32 个值共用 1 个 `E8M0` scale（2 的幂）。 |
| NVFP4 | E2M1 元素 | 典型 1D 布局每 16 个值共用 1 个 `E4M3` 分块 scale，再配 1 个张量级 `FP32` 全局 scale。 |

读取外部已量化权重时，除了看格式名，还必须核对 **scale 是乘还是除**。以 MiniMax-M3.1 源 checkpoint 为例，源码解码 NVFP4 的公式是 `e2m1 × block_scale / weight_global_scale`（全局 scale 做除法），而另一些格式可能直接存乘数。字段名、张量形状和解码公式必须对照源码一起确认。[OCP MX 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [NVIDIA NVFP4 格式说明](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) · [MiniMax 源权重解码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py)

#### 同样的 INT4 码值，落盘打包有两套互不兼容的契约

量化算法决定了把浮点权重变成哪些 `[-8, 7]` 整数，但**磁盘和内存里没有原生的 4 位数据类型**，必须把多个 4 位码值拼进 `int8` 或 `int32` 容器里。即使量化算出的整数完全一致，如果导出脚本和推理加载器对打包规则的理解不同，推理时就会解包错位或数值缩放出错。

假设相邻两个权重的量化码值是 `[-2, 3]`，有效步长是 `0.5`，正确反量化结果应为 `[-1, 1.5]`。在 `one-click-quant` 中，这两套契约分别这样存盘：

- **契约 A：`compressed-tensors` 的 `pack-quantized`（如 GLM-5.3 / Hy4）**  
  先把每个有符号 4 位码值加 `8`，平移到无符号 `[0, 15]`，于是 `[-2, 3]` 变成 `[6, 11]`；再沿输入维 `K` 每 8 个拼进 1 个 `int32`：**索引小的放低 4 位**（`q0+8` 在 `bits 3..0`，`q1+8` 在 `bits 7..4`，依此类推）。解包时减回 `8` 再乘 `0.5`。这里的 `+8` 只是打包存储偏置，有效量化零点仍然是 `0`；`weight_scale` 直接保存 `0.5`（落盘 dtype 视脚本与加载器而定，例如 GLM-5.3 INT4 为 `bf16`）。
- **契约 B：本仓 `SlimQuant` 的 `nibble-pair`（如 Kimi-K3 / MiniMax-M3.1）**  
  不加 8，直接取 4 位补码：`-2` 是 `1110`，`3` 是 `0011`，每 2 个拼进 1 个 `int8` 字节，且**偶数索引放在高 4 位、奇数索引放在低 4 位**，打成 `0xE3`。  
  **为什么要把存盘的 `weight_scale` 预先除以 16（存成 `0.5 / 16 = 0.03125`）？** 因为推理算子把 1 个 `int8` 字节拆成两个有符号 `int8` 参与矩阵乘时，只需对偶数元素做 `b & 0xF0`、对奇数元素做 `b << 4`，把 4 位补码直接留在 `int8` 的高 4 位——符号位天然对齐到 bit 7，免去了算术右移和符号扩展指令。高 4 位展开相当于把码值放大了 16 倍（`[-2, 3]` 展开成 `[-32, 48]`），提前在离线 `weight_scale` 中除以 16，乘起来正好抵消，零运行时开销还原 `[-1, 1.5]`。

排障时可以记住一条速查反差：**MXFP4、NVFP4 和 `compressed-tensors` 都是把偶数索引放在低 4 位；唯独 `SlimQuant` 是把偶数索引放在高 4 位，并且 `weight_scale` 预先除以 16。** 仅凭 safetensors 里张量 dtype 是 `int8` 还是 `int32` 无法判断兼容性，必须同时核对半字节顺序、符号编码、scale 约定和目标 loader。[GLM 打包源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm/quantize_glm5_3_int4_channel.py) · [MiniMax SlimQuant 导出](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py)

<div class="visual-card">
  <div class="visual-card-head">
    <strong>位布局图解：低比特浮点格式与仓库两套 INT4 打包契约</strong>
    <span>源码实证：GLM-5.3 / Hy4 (契约 A) vs Kimi-K3 / MiniMax-M3.1 (契约 B)</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 296" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="低比特浮点格式与两套 INT4 打包契约位布局图">
      <style>
        .lbl{font:600 12px "Inter","PingFang SC",sans-serif;fill:var(--text-1,#18181b)}
        .sub{font:500 11px "JetBrains Mono",Consolas,monospace;fill:var(--text-3,#71717a)}
        .bit{font:600 11px "JetBrains Mono",Consolas,monospace;text-anchor:middle}
      </style>
      <text x="8" y="20" class="lbl">1. 低比特浮点格式（非均匀刻度，零点附近分辨率更高）</text>
      <text x="8" y="48" class="sub">BF16 (16b)</text>
      <rect x="116" y="33" width="26" height="22" rx="4" fill="var(--bf16-bg,#f4f4f5)" stroke="var(--border-strong,#d1d5db)"/><text x="129" y="48" class="bit" fill="var(--bf16-fg,#52525b)">1S</text>
      <rect x="145" y="33" width="114" height="22" rx="4" fill="var(--fp8-bg,#dbeafe)" stroke="var(--border,#e5e7eb)"/><text x="202" y="48" class="bit" fill="var(--fp8-fg,#1d4ed8)">8-bit Exponent</text>
      <rect x="262" y="33" width="98" height="22" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border,#e5e7eb)"/><text x="311" y="48" class="bit" fill="var(--int8-fg,#0f766e)">7-bit Mantissa</text>

      <text x="394" y="48" class="sub">FP8 E4M3FN</text>
      <rect x="486" y="33" width="24" height="22" rx="4" fill="var(--bf16-bg,#f4f4f5)" stroke="var(--border-strong,#d1d5db)"/><text x="498" y="48" class="bit" fill="var(--bf16-fg,#52525b)">1S</text>
      <rect x="513" y="33" width="66" height="22" rx="4" fill="var(--fp8-bg,#dbeafe)" stroke="var(--border,#e5e7eb)"/><text x="546" y="48" class="bit" fill="var(--fp8-fg,#1d4ed8)">4E (bias7)</text>
      <rect x="582" y="33" width="46" height="22" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border,#e5e7eb)"/><text x="605" y="48" class="bit" fill="var(--int8-fg,#0f766e)">3M</text>
      <text x="640" y="48" class="sub">max = 448</text>

      <text x="8" y="82" class="sub">MXFP4 (u8)</text>
      <rect x="116" y="67" width="106" height="22" rx="4" fill="var(--fp4-bg,#ede9fe)" stroke="var(--border,#e5e7eb)"/><text x="169" y="82" class="bit" fill="var(--fp4-fg,#6d28d9)">High: w[2i+1]</text>
      <rect x="226" y="67" width="100" height="22" rx="4" fill="var(--fp4-bg,#ede9fe)" stroke="var(--border-strong,#d1d5db)"/><text x="276" y="82" class="bit" fill="var(--fp4-fg,#6d28d9)">Low: w[2i]</text>
      <text x="338" y="82" class="sub">+ 每32元素共享 E8M0: s=2^(val-127) · E2M1=±{0,0.5,1,1.5,2,3,4,6}</text>

      <line x1="8" y1="104" x2="852" y2="104" stroke="var(--border,#e5e7eb)"/>

      <text x="8" y="128" class="lbl">2. INT4 契约 A：compressed-tensors pack-quantized（int32 8-in-1，低位放小索引，+8 偏置）</text>
      <text x="8" y="156" class="sub">int32 [N, K/8]</text>
      <g transform="translate(116,140)">
        <rect x="0"   y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="41"  y="17" class="bit" fill="var(--int4-fg,#92400e)">b31..28 q7+8</text>
        <rect x="85"  y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="126" y="17" class="bit" fill="var(--int4-fg,#92400e)">b27..24 q6+8</text>
        <rect x="170" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="211" y="17" class="bit" fill="var(--int4-fg,#92400e)">b23..20 q5+8</text>
        <rect x="255" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="296" y="17" class="bit" fill="var(--int4-fg,#92400e)">b19..16 q4+8</text>
        <rect x="340" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="381" y="17" class="bit" fill="var(--int4-fg,#92400e)">b15..12 q3+8</text>
        <rect x="425" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="466" y="17" class="bit" fill="var(--int4-fg,#92400e)">b11..8  q2+8</text>
        <rect x="510" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="551" y="17" class="bit" fill="var(--int4-fg,#92400e)">b7..4   q1+8</text>
        <rect x="595" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border-strong,#d1d5db)"/><text x="636" y="17" class="bit" fill="var(--int4-fg,#92400e)">b3..0   q0+8</text>
      </g>
      <text x="116" y="182" class="sub">键名：.weight_packed (int32) + .weight_scale (bf16/fp32) + .weight_shape (int64) · 有效零点为 0</text>

      <line x1="8" y1="198" x2="852" y2="198" stroke="var(--border,#e5e7eb)"/>

      <text x="8" y="222" class="lbl">3. INT4 契约 B：SlimQuant nibble-pair（int8 2-in-1，偶数 K 在高 4 位，scale 预除 16）</text>
      <text x="8" y="250" class="sub">int8 [N, K/2]</text>
      <g transform="translate(116,234)">
        <rect x="0"   y="0" width="164" height="26" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border-strong,#d1d5db)"/><text x="82"  y="17" class="bit" fill="var(--int8-fg,#0f766e)">bits 7..4 : q_even &amp; 0xF</text>
        <rect x="170" y="0" width="164" height="26" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border,#e5e7eb)"/><text x="252" y="17" class="bit" fill="var(--int8-fg,#0f766e)">bits 3..0 : q_odd &amp; 0xF</text>
        <rect x="348" y="0" width="329" height="26" rx="4" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border-strong,#d1d5db)"/><text x="512" y="17" class="bit" fill="var(--text-1,#18181b)">weight_scale = s_target / 16</text>
      </g>
      <text x="116" y="276" class="sub">键名：.weight (int8 [N, K/2]) + .weight_scale (fp32 [N, 1]) · 混用契约 A/B 会导致解包错位或缩放差 16 倍</text>
    </svg>
  </div>
</div>

<div class="callout danger">
  <div class="callout-title">高频陷阱 · MXFP4 E8M0 解码不可重复减 2</div>
  <p>FP4 E2M1 的最大正规指数为 <code>e_max = 2</code>（最大幅值 <code>6 = 1.5 × 2²</code>），按 OCP MX 规范，源权重在编码生成 E8M0 字节时已经减去过一次 2（即 <code>val = floor(log2(absmax)) - 2 + 127</code>）。因此离线解码还原 FP32 时，存储的 E8M0 字节已直接对应反量化缩放因子 \(s = 2^{\text{val} - 127}\)，不可再减 2，否则权重会整体缩小 4 倍。阅读 <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi/kimi_k3_mxfp4_to_int4.py"><code>kimi_k3_mxfp4_to_int4.py</code></a> 时需注意：其文件头注释仍留着旧写法 <code>2^(value - 127 - 2)</code>，实际以 <code>decode_mxfp_scale</code> 函数中的 <code>val - 127</code> 为准。</p>
</div>

---

### 1.4 哪些数共用一个 scale：量化粒度、算子约束与常见 W/A 组合

选定了数值格式后，下一个问题是**把权重矩阵拆成多大一块来共享一个 `scale`**。

如果整张矩阵只用 1 个 `scale`（Per-tensor），只要矩阵里有一行数值特别大，其他所有行的刻度都会被拉粗；如果拆得越细（按输出通道、按小组、按二维块），精度越高，但 scale 的存储开销和底层矩阵乘算子的复杂度也会随之上升。

以线性层权重 `W[N, K]` 为例（`N` 为输出通道数，`K` 为输入特征数，推理计算 `Y = X Wᵀ`）：

| 粒度 | 哪些元素共享一个 scale | 权重 scale 的逻辑形状 |
| --- | --- | --- |
| Per-tensor | 整张权重矩阵 | 标量 |
| Per-output-channel | 每个输出通道的一整行 | `[N, 1]` |
| Per-group | 每行沿输入维 `K` 每 `G` 个值一组 | `[N, ceil(K/G)]` |
| 二维 Per-block | 每个 `Bₙ × Bₖ` 矩形块，跨多行多列 | `[ceil(N/Bₙ), ceil(K/Bₖ)]` |

注意命名上的歧义：不少格式也会把一维分组称作 `block`（例如 MXFP4 的 32 元素块），因此看到 `block` 时必须确认它是一维还是二维，以及具体的块尺寸。另外，分组定义在逻辑矩阵 `W[N, K]` 上，如果权重经过转置、融合或打包，需按加载器约定还原对应维度。

#### 手算对比：scale 总数一样，为什么分组方向不同结果也不同？

看一张 `2 × 4` 的权重矩阵（竖线表示 `2 × 2` 分块边界），分别做逐输出通道 INT4 和 `2 × 2` 二维分块 INT4（都用 `[-7, 7]` 与 `absmax / 7`）：

~~~text
W = [ 1   -2  |  4   -8 ]
    [ 0.5 -1  |  2   -4 ]
~~~

- **逐输出通道（按行分）**：共 2 个 scale，第 1 行最大绝对值为 8（`s = 8/7`），第 2 行最大绝对值为 4（`s = 4/7`）。第 1 行的 `-2` 受同行的 `-8` 拖累，量化成 `-2`，反量化为 `-16/7 ≈ -2.286`。
- **二维分块（按左右块分）**：同样共 2 个 scale，但左块最大绝对值是 2（`s = 2/7`），右块最大绝对值是 8（`s = 8/7`）。第 1 行的 `-2` 落在左块里，量化成 `-7`，反量化正好等于 `-2`。

哪怕 scale 的总数量完全相同，只要分组轴和数值分布方向对得上，误差就会明显不同。

#### 关键算子约束：为什么仓库常把更细的 `128×128 block FP8` 转成 `per-channel INT8/INT4`？

初学者看到本仓很多模板把源模型的 `128×128 block FP8` 转成 `per-channel INT8/INT4` 时，往往会疑惑：**分块明明更细，为什么反倒要转成更粗的逐通道？**

看一眼单个输出元素的整数点积公式就能明白。假设输入激活按 token 共享 `s_x`，权重按输出通道共享 `s_w`：

<div class="formula-card">
  <div class="formula-body">
    $$\sum_{k=1}^{K} \bigl(s_x \cdot q_{x,k}\bigr)\bigl(s_w \cdot q_{w,k}\bigr) \;=\; s_x s_w \sum_{k=1}^{K} q_{x,k} q_{w,k}$$
  </div>
  <div class="formula-foot">
    <span>只要 <code>s_x</code> 和 <code>s_w</code> 都不随累加维 <code>k</code> 变化，就可以完整提到求和号外面：矩阵乘核心只需做纯整数累加，最后在输出阶段（epilogue）统一乘一次 <code>s_x · s_w</code>。</span>
  </div>
</div>

反过来，如果权重 scale 沿累加维 `K` 变化（如 Per-group 或二维 Per-block），`s_w` 就不能提到求和号外面——算子要么在 `K` 维循环内部每算完一个小块就停下来乘一次 scale 累加到浮点结果里，要么在进入矩阵乘之前提前反量化。这正是海光仓库将分块 FP8 重编码为逐通道 INT8/INT4 的工程取舍：放弃一部分静态分块精度，换取 scale 统一移到 GEMM 输出阶段，直接命中 DCU/HCU 上现有的高效融合算子。[仓库分块转逐通道模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/w8a8_block_cast_channel.py)

对于**激活 `A`**，还需要把**粒度**和**计算时机**分开看：
- **粒度**（如 Per-token）：指激活中每个 token 的一整条向量共享一个 scale。
- **时机**（动态 vs 静态）：**动态量化**是在推理现场根据当前激活实时求最大值算 scale，精度稳但多一次统计归约；**静态量化**是用校准集提前定死激活 scale，省掉现场统计，但如果线上输入分布漂移容易精度下降。

#### 常见权重与激活组合

| 方案 | 权重 `W` | 运行时激活 `A` | 适用定位 |
| --- | --- | --- | --- |
| <span class="badge badge-int4">INT4 W4A16</span> | 离线 INT4 权重 + scale | 保持 `BF16` / `FP16` | 显存压缩幅度大、激活零量化误差；主要缓解低并发 Decode 带宽压力，Prefill 仍走浮点矩阵乘。 |
| <span class="badge badge-int4">INT4 W4A8</span> | 离线逐通道 INT4 + scale | 动态逐 token `INT8` | **本仓大 MoE 主力**：兼具 4-bit 显存压缩与 INT8 矩阵乘算力。 |
| <span class="badge badge-int8">INT8 W8A8</span> | 离线逐通道 INT8 + scale | 动态或静态 `INT8` | **稳妥的 8-bit 方案**：适合共享专家、Dense MLP、敏感 Attention 与通用模型。 |
| <span class="badge badge-fp8">FP8 W8A8</span> | 离线 FP8 E4M3 + scale | 动态或分块 `FP8` | 权重与激活均走 FP8 路径，部署前须确认变体（E4M3FN/FNUZ）、scale 粒度与卡型支持。 |
| <span class="badge badge-fp4">MXFP4 W4A4</span> | 4-bit E2M1 + E8M0 scale | MXFP4 激活 | 权重与激活均按 MXFP4 执行；仅导出 MXFP4 权重不代表激活必然走 4-bit。 |

> **如何拆解一句完整的量化描述？** 遇到“**逐输出通道、对称、RTN、INT4 W4A8**”这样的长词时，拆成四个独立维度就能立刻读懂：**scale 粒度**（逐输出通道）+ **零点规则**（对称 `z = 0`）+ **选值算法**（直接取整 RTN）+ **权重与激活位宽**（权重 INT4、激活 INT8）。部署时再额外核对 KV Cache 格式与累加精度即可。

---

### 1.5 为什么直接取整会掉点：离群值、主流 PTQ 算法与混合精度

按介入模型生命周期的阶段，量化分两条路线：
- **QAT（Quantization-Aware Training，量化感知训练）**：在训练或继续训练阶段模拟量化误差并更新参数，精度损失通常更小，但需要高昂的重训练算力与数据成本。
- **PTQ（Post-Training Quantization，训练后量化）**：拿到训练好的权重直接离线压缩，几分钟到几小时即可完成，是 `one-click-quant` 的核心路线。其中部分方法会用几百条代表性样本做前向传播来收集激活统计信息（不更新训练目标），这批样本称为**校准集（Calibration Dataset）**。

#### 激活离群值为什么会拉垮量化精度？

在大模型中，经常会出现固定几个激活通道的幅值比其余通道大几十倍的现象（称为**离群值，Outliers**）。如果整条 token 向量共用一个按最大绝对值算出的 scale，这几个极端尖峰会把步长拉大几十倍，导致其余 99% 幅值较小的正常激活全部落到 `0` 或相邻的极少数整数码值上，大量有效信息丢失。

缓解这个问题的一类核心思路是**等价变换（Equivalent Transformation）**：在不改变浮点矩阵乘结果的前提下，提前调整激活和权重的数值分布，让两边都不再出现极端尖峰。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>图解：激活离群值对量化的影响，以及 SmoothQuant 如何把极值分摊到权重</strong>
    <span>左：激活存在极端通道、权重平滑 → 右：等价缩放后两边幅值都处于易量化区间</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 186" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="离群值与 SmoothQuant 等价缩放示意图">
      <style>
        .tl{font:600 12px "Inter","PingFang SC",sans-serif;fill:var(--text-1,#18181b)}
        .ts{font:500 11px "Inter","PingFang SC",sans-serif;fill:var(--text-3,#71717a)}
      </style>
      <!-- Left: Before SmoothQuant -->
      <rect x="10" y="10" width="380" height="166" rx="7" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border,#e5e7eb)"/>
      <text x="26" y="32" class="tl">变换前：激活存在极端尖峰通道（拉大整行步长）</text>
      <!-- Activation bars -->
      <text x="26" y="72" class="ts">激活 X</text>
      <g transform="translate(80,58)">
        <line x1="0" y1="42" x2="285" y2="42" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="32" width="16" height="10" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="38"  y="30" width="16" height="12" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="66"  y="34" width="16" height="8"  rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="94"  y="4"  width="16" height="38" rx="2" fill="var(--danger-bg,#fef2f2)" stroke="var(--danger-bd,#dc2626)"/>
        <text x="116" y="14" font-size="10.5" fill="var(--danger-fg,#991b1b)">离群 ×50</text>
        <rect x="122" y="31" width="16" height="11" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="150" y="33" width="16" height="9"  rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="178" y="30" width="16" height="12" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="206" y="34" width="16" height="8"  rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="234" y="32" width="16" height="10" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
      </g>
      <!-- Weight bars -->
      <text x="26" y="144" class="ts">权重 W</text>
      <g transform="translate(80,120)">
        <line x1="0" y1="36" x2="285" y2="36" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="38"  y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="66"  y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="94"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="122" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="150" y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="178" y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="206" y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="234" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
      </g>

      <!-- Arrow -->
      <text x="430" y="84" text-anchor="middle" class="ts">按通道缩放</text>
      <text x="430" y="104" text-anchor="middle" font-size="18" fill="var(--accent,#0d9488)">→</text>
      <text x="430" y="122" text-anchor="middle" class="ts">(X/s)(Ws)ᵀ</text>

      <!-- Right: After SmoothQuant -->
      <rect x="470" y="10" width="380" height="166" rx="7" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border,#e5e7eb)"/>
      <text x="486" y="32" class="tl">平滑后：激活尖峰压低、对应权重抬高（两边均衡）</text>
      <text x="486" y="72" class="ts">激活 X/s</text>
      <g transform="translate(546,58)">
        <line x1="0" y1="42" x2="285" y2="42" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="30" width="16" height="12" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="38"  y="28" width="16" height="14" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="66"  y="32" width="16" height="10" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="94"  y="20" width="16" height="22" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="122" y="29" width="16" height="13" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="150" y="31" width="16" height="11" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="178" y="28" width="16" height="14" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="206" y="32" width="16" height="10" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="234" y="30" width="16" height="12" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
      </g>
      <text x="486" y="144" class="ts">权重 W·s</text>
      <g transform="translate(546,120)">
        <line x1="0" y1="36" x2="285" y2="36" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="38"  y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="66"  y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="94"  y="12" width="16" height="24" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="122" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="150" y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="178" y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="206" y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="234" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
      </g>
    </svg>
  </div>
</div>

保持与 1.4 一致的形状约定（`X[T, K]`、`W[N, K]`，输出 `Y = X Wᵀ`），三类等价变换分别如下：

<div class="formula-card">
  <div class="formula-body">
    $$\text{通道等价缩放（SmoothQuant / AWQ）：}\quad Y = X W^{\top} = \bigl(X \cdot \mathrm{diag}(s)^{-1}\bigr)\bigl(W \cdot \mathrm{diag}(s)\bigr)^{\top}$$
    $$\text{SmoothQuant 迁移系数：}\quad s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_{:,j}|)^{1-\alpha}} \qquad\qquad \text{QuaRot 正交旋转：}\quad Y = (X H)(W H)^{\top},\;\; H^{\top} H = I$$
  </div>
  <div class="formula-foot">
    <span><strong>区分 SmoothQuant 与 AWQ：</strong>二者都采用上面的通道等价缩放形式，但确定 \(s_j\) 的方式不同——SmoothQuant 按两侧最大绝对值比值平衡激活与权重；AWQ / Flex AWQ-SSZ 侧重按激活幅值统计或网格搜索输出重建误差来放大显著通道权重。</span>
    <span><strong>离线吸收边界：</strong>当变换作用在可折叠子图上（如本仓 <code>preprocess/</code> 的 <code>Norm → Linear</code>、<code>Up → Down</code> 及折叠 RMSNorm 后的残差流旋转），可将变换直接合并到离线浮点权重中，推理零额外计算；而完整 QuaRot 论文中的部分层内变换仍需在线 Hadamard 算子支持。</span>
  </div>
</div>

主流 PTQ 算法最终导出的权重位宽相同，区别在于**如何确定步长、裁剪范围、权重缩放或误差补偿策略**：

| 算法 | 核心机制 | 是否需校准集 | 仓库入口与适用时机 |
| --- | --- | --- | --- |
| **RTN / MSE 裁剪** | 确定步长后直接就近取整，或搜索最优裁剪比例并精修步长以压低平方误差。 | 否 | `model_free_ptq`、`slimquant_ptq` 与多数 `examples/` 脚本。**首选基线**，最快且省显存。 |
| **GPTQ** | 按列分组依次量化权重，并利用校准集统计的二阶曲率（<code>H<sup>−1</sup></code>）把已量化列的误差实时补偿到后续未量化列上。 | 是 | `llmc_oneshot.py --alg gptq`、`utils/MoE-Quant/`。当 RTN 精度不达标时优先升级。[论文](https://arxiv.org/abs/2210.17323) |
| **AWQ / Flex AWQ-SSZ** | 根据激活统计挑出影响输出最显著的通道，按搜索得到的系数放大对应权重再量化，反向缩放折叠进前驱层以降低关键通道的相对舍入误差。 | 是（或代理统计） | `llmc_oneshot.py --alg awq`、`preprocess/` 中的 `flex_awq_ssz`。[论文](https://arxiv.org/abs/2306.00978) |
| **SmoothQuant / Flex Smooth** | 按迁移系数 `α` 缩小高幅值激活通道、同步放大对应权重输入列，把激活尖峰分摊给权重。 | 是（或采集 `acts.pt`） | `preprocess/` 中的 `flex_smooth_quant`、MiniMax DSpark、Kimi-K3 混合版。[论文](https://arxiv.org/abs/2211.10438) |
| **QuaRot** | 通过正交 Hadamard 矩阵 `H` 对激活和权重同步旋转，把集中在个别通道的极端幅值分散到全部维度，压低单通道极值。 | 否 | `main.py --alg preprocess --transforms quarot,...`（输出仍为浮点目录）。[论文](https://arxiv.org/abs/2404.00456) |

#### 为什么真实部署几乎都采用“混合精度”？

把一个大 MoE 模型的参数拆开看，不同模块的**体积占比**和**误差放大机制**差异极大，把所有层一刀切压到同一位宽既不划算也不安全：

- **MoE 路由专家（参数占比 90%+）**：占了绝大部分显存和 Decode 访存，且每个 token 仅经 Top-K 路由激活其中一小部分专家，压成 **INT4** 收益最大、误差相对可控，是低比特压缩的首选对象。
- **共享专家、Dense MLP 与大部分 Attention 投影（参数占比不足 10%）**：每个 token 都会经过这些层，误差会在每一层直接累积；同时它们体积远小于路由专家，保留为 **INT8 / FP8** 既能吃低比特计算加速，又能把误差压在很低水平。
- **高敏感小参数模块（参数占比不足 1%–3%）**：例如 **MoE 路由器（Router）**（其输出 logits 决定离散的 Top-K 专家选择，微小数值扰动就可能选错专家）、**词嵌入 Embedding / 输出头 LM Head**（直接决定输入表示与词表 logits 输出分布）、**各类归一化 Norm** 以及部分敏感注意力投影（如 `kv_b_proj` 或存在特定融合/BMM 约束的层）。它们保留 **BF16** 几乎不增加显存，却能避免整网精度大幅退化。

---

### 1.6 拿到一个 checkpoint 怎么落地：源格式判断与跨格式重编码

把前面 5 节串到真实工作流里，拿到一个新模型时第一步不是直接挑算法，而是先看清手里是哪一种源 checkpoint——同一个开源模型经常同时发布 BF16、分块 FP8、MXFP4 或 NVFP4 等多种版本：

| 手里的源 checkpoint | 部署目标 | 对应处理方式 |
| --- | --- | --- |
| BF16 / FP16 浮点权重 | INT8、INT4 或 FP8 | 直接读取浮点权重，按目标粒度算 scale、量化并打包导出。 |
| 已量化，且编码、scale、打包与目标引擎完全一致 | 直接部署现有产物 | 直接加载验证；若仅有容器布局差异且码值与 scale 语义不变，可只做重排或重打包。 |
| 已量化，但数值格式或 scale 粒度与目标不同 | 例如 `block FP8 → channel INT8` 或 `NVFP4 → INT4` | 先按源码值和源 scale 还原近似浮点值，再按目标规则重算 scale、重新量化并打包。 |
| 同时有高精度浮点版与已量化版 | 生成另一种低比特产物 | 优先用高精度浮点版作为输入并建立对照，避免把源格式的量化误差叠加带进目标产物。 |

#### 手算一遍跨格式重编码：`block FP8 → channel INT8`

假设某层源权重是二维分块 FP8，同一输出行的 4 个元素跨了两个源块：前两个 FP8 码值是 `[1, -2]`（所在源块 scale 为 `0.5`），后两个 FP8 码值是 `[1, -2]`（所在源块 scale 为 `2`）。把它转成逐输出通道对称 INT8，只需三步：

1. **按源格式还原浮点**：前两个值乘 `0.5` 得 `[0.5, -1]`，后两个值乘 `2` 得 `[2, -4]`，整行恢复为 `[0.5, -1, 2, -4]`。（源格式在这一步之前已经丢失的精度无法找回。）
2. **按目标粒度重算 scale 与码值**：整行最大绝对值是 `4`，逐通道对称 INT8 步长为 `s = 4 / 127`，取整得新码值 `q = [16, -32, 64, -127]`。
3. **写盘并更新元数据**：写出新的 INT8 权重、新 `weight_scale` 与目标 `config.json` 配置（中间浮点值可以按分片临时计算，也可以先落盘成浮点目录再走下游量化）。

掌握了从数值编码、打包契约、scale 粒度、等价变换到跨格式重编码这整套底层逻辑后，接下来第 2 章拆解海光 `one-click-quant` 的代码结构与命令路由，第 3 章对照七大模型族的真实选层与融合约束，第 4 章则给出新模型接入与五阶段上线验收的实操步骤。[跳至第 4 章：新模型的量化接入](#new-model) · [one-click-quant 分块转逐通道模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/w8a8_block_cast_channel.py)

---

<span class="section-anchor" id="repository"></span>

## 2. 仓库结构与执行路径

海光 [`HYGON-AI/one-click-quant`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49)（本文固定基线 `main@9171d1f`）把上述量化算法、主流大模型选层规则和权重打包封装成了统一工具箱。

**新手上手心智地图：** 拿到一个模型时，常规架构优先走根入口 `main.py`（自动查模板或调用 `slimquant_ptq` / `llmc_oneshot`）；涉及原生低比特解码、混合精度或草稿模型的超大型 MoE 则直接查阅 `examples/` 对应模型目录；若量化后精度不达标，先跑 `--analysis` 定位敏感层，再引入 `preprocess/` 预处理或 `utils/MoE-Quant/` GPTQ 校准。

### 2.1 模块职责

| 路径 | 核心职责 | 什么时候看它 |
| --- | --- | --- |
| [`main.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/main.py) | 总入口：解析命令行、读 `config.json` 识别架构与签名、决定走评测 / 分析 / 预处理 / 模板还是通用量化。 | 核对命令参数与实际执行分支。 |
| [`templates/quant_templates.yaml`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/quant_templates.yaml) | 路由查表文件：按 `architectures[0]` + `(hidden_size, num_hidden_layers)` + `scheme` 匹配脚本或默认 `ignore`。 | 查看哪些模型已内置自动规则，或注册新模板。 |
| [`llmc_oneshot.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/llmc_oneshot.py) | 基于 LLM Compressor 的通用量化路径，支持 PTQ / GPTQ / AWQ 与校准集加载。 | Transformers 原生可加载模型的常规量化。 |
| [`templates/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates) | 免加载流式脚本：`model_free_ptq`、`slimquant_ptq`、`fp8_to_bf16`、`w8a8_block_cast_channel` 等。 | 不依赖 Transformers、直接操作 safetensors 文件流式转换。 |
| [`examples/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples) | 七大模型族专用转换脚本：包含精细选层、三维专家拆分、原生 FP4/FP8 解码、打包与 MSE 校验。 | 大型 MoE 混合精度（W4A8+W8A8）与模型专用布局转换。 |
| [`preprocess/`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/preprocess.md) | 独立预处理框架（adapter + YAML），执行 QuaRot / Flex Smooth / Flex AWQ-SSZ，写出仍是浮点的 HF 目录。 | 先消除离群值并验证浮点等价性，再接下游任意量化。 |
| [`utils/MoE-Quant/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/utils/MoE-Quant) | 面向大 MoE 的单机校准 GPTQ 工具，量化与打包分步执行（支持 W4A16 / W4A8）。 | RTN 精度低于预期时引入校准 GPTQ。 |
| [`docs/precision-tuning.md`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/precision-tuning.md) | 离群通道 `outlier`、静态 `mse`、动态 `activation_sensi` 与 `fisher` 敏感度分析。 | 掉点后定量找出最敏感的几层加入 `ignore`。 |

### 2.2 `main.py` 执行路由流程图

`main.py` 按严格顺序路由分支。特别注意：若同一 `scheme` 命中了专用模板，即使你传了 `--alg gptq` 也可能依然走模板脚本，因此务必看运行日志里的 `matched template:` 或 `running generic quant via llmc_oneshot` 确认实际路径。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>main.py 执行路由决策流</strong>
    <span>源码依据：main.py L291–340 &amp; templates/quant_templates.yaml</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 320" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="main.py 执行路由流程图">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a"/>
        </marker>
      </defs>
      <style>
        .bx{fill:var(--bg,#fff);stroke:var(--border-strong,#d1d5db);stroke-width:1.2;rx:6}
        .bx-hi{fill:var(--accent-soft,#f0fdfa);stroke:var(--accent,#0d9488);stroke-width:1.3;rx:6}
        .bx-soft{fill:var(--bg-soft,#f6f6f7);stroke:var(--border,#e5e7eb);stroke-width:1.2;rx:6}
        .t1{font:600 12px "Inter","PingFang SC",sans-serif;fill:var(--text-1,#18181b)}
        .t2{font:500 10.8px "JetBrains Mono",Consolas,monospace;fill:var(--text-3,#71717a)}
        .ln{stroke:#9ca3af;stroke-width:1.3;fill:none;marker-end:url(#arr)}
      </style>
      <rect x="12" y="16" width="136" height="44" class="bx-hi"/>
      <text x="80" y="35" text-anchor="middle" class="t1">python main.py</text>
      <text x="80" y="50" text-anchor="middle" class="t2">解析 CLI 参数</text>

      <path d="M148 38 H184" class="ln"/>
      <rect x="188" y="12" width="166" height="52" class="bx"/>
      <text x="271" y="33" text-anchor="middle" class="t1">1. 优先工具分支</text>
      <text x="271" y="50" text-anchor="middle" class="t2">--lm-eval / --analysis</text>

      <path d="M354 38 H390" class="ln"/>
      <rect x="394" y="12" width="172" height="52" class="bx"/>
      <text x="480" y="33" text-anchor="middle" class="t1">2. 独立浮点预处理</text>
      <text x="480" y="50" text-anchor="middle" class="t2">--alg preprocess</text>

      <path d="M566 38 H604" class="ln"/>
      <rect x="608" y="12" width="238" height="52" class="bx-hi"/>
      <text x="727" y="33" text-anchor="middle" class="t1">3. 读 config.json 提取签名</text>
      <text x="727" y="50" text-anchor="middle" class="t2">(arch[0], hidden, layers)</text>

      <path d="M271 64 V92" class="ln"/>
      <rect x="194" y="96" width="154" height="32" class="bx-soft"/>
      <text x="271" y="116" text-anchor="middle" class="t2">run_lm_eval / analysis</text>

      <path d="M480 64 V92" class="ln"/>
      <rect x="394" y="96" width="172" height="32" class="bx-soft"/>
      <text x="480" y="116" text-anchor="middle" class="t2">templates/preprocess_ptq</text>

      <path d="M727 64 V144" class="ln"/>
      <text x="736" y="106" class="t2">--from-preprocessed</text>
      <text x="736" y="121" class="t2">先校验为纯浮点目录</text>

      <rect x="562" y="148" width="284" height="50" class="bx"/>
      <text x="704" y="168" text-anchor="middle" class="t1">4. 查询 quant_templates.yaml</text>
      <text x="704" y="185" text-anchor="middle" class="t2">精确签名 → (-1,-1) → "*" 通配</text>

      <path d="M562 173 H444 V238" class="ln"/>
      <path d="M704 198 V238" class="ln"/>
      <path d="M800 198 V218 H150 V238" class="ln"/>

      <rect x="12" y="242" width="272" height="64" class="bx-hi"/>
      <text x="148" y="263" text-anchor="middle" class="t1">A. 显式流式算法</text>
      <text x="148" y="280" text-anchor="middle" class="t2">--alg model_free_ptq / slimquant_ptq</text>
      <text x="148" y="295" text-anchor="middle" class="t2">跳过 YAML extra_kwargs 注入</text>

      <rect x="304" y="242" width="272" height="64" class="bx"/>
      <text x="440" y="263" text-anchor="middle" class="t1">B. 命中专用模板</text>
      <text x="440" y="280" text-anchor="middle" class="t2">日志：matched template: ...</text>
      <text x="440" y="295" text-anchor="middle" class="t2">DeepSeek / Qwen3.5 / Kimi / FP8→BF16</text>

      <rect x="596" y="242" width="250" height="64" class="bx-soft"/>
      <text x="721" y="263" text-anchor="middle" class="t1">C. 通用 llmc_oneshot</text>
      <text x="721" y="280" text-anchor="middle" class="t2">日志：running generic quant</text>
      <text x="721" y="295" text-anchor="middle" class="t2">继承 YAML ignore（若未显式覆盖）</text>
    </svg>
  </div>
</div>

<div class="callout warn">
  <div class="callout-title">新手易踩坑 · 两条路径中 <code>--ignore</code> 的行为完全相反</div>
  <ul>
    <li><strong><code>llmc_oneshot</code> / 通用路径：</strong>命令行传 <code>--ignore</code> 会<strong>完全覆盖</strong>默认和 YAML 排除规则（CLI &gt; YAML &gt; 内置默认）。如果只写 <code>--ignore "re:.*o_proj.*"</code> 忘了带上 <code>lm_head</code> 和 <code>mlp.gate</code>，输出头与路由器会被意外量化！</li>
    <li><strong><code>slimquant_ptq</code> 路径：</strong>命令行 <code>--ignore</code> 是<strong>追加（APPEND）</strong>到该架构自动匹配的默认排除清单之上。</li>
  </ul>
</div>

### 2.3 常用 CLI 命令速查与 OOM 避坑参数

```bash
# 1. 最简单上手：直接用内置模板转换（自动匹配 quant_templates.yaml）
python3 main.py --model /models/DeepSeek-R1 --scheme DeepseekV3_FP8_TO_INT8
python3 main.py --model /models/Qwen3-1.7B-FP8 --scheme FP8_TO_BF16

# 2. 免校准、免 Transformers 加载的 SlimQuant W4A8（MoE 专家 INT4 + 非 MoE INT8）
python3 main.py --model /models/DeepSeek-V3.2-bf16 \
  --alg slimquant_ptq --scheme W4A8 \
  --save-dir ./output-w4a8 \
  --ignore "re:.*self_attn.o_proj.*,re:.*self_attn.q_proj.*"

# 3. 两段式解耦预处理（先消除离群值落盘浮点目录，再做下游量化）
python3 main.py --alg preprocess \
  --model /path/Kimi-K3 --save-dir /path/Kimi-K3-preprocessed \
  --recipe preprocess/recipes/kimi_k3.yaml \
  --transforms quarot,flex_awq_ssz,flex_smooth_quant --preprocess-gpus 8

python3 main.py --alg slimquant_ptq \
  --model /path/Kimi-K3-preprocessed --scheme W4A8 \
  --save-dir /path/Kimi-K3-W4A8 --from-preprocessed

# 4. 量化掉点排查：扫描离群通道或动态激活敏感层，定位 Top-10 敏感模块
python3 main.py --model /models/Qwen3-4B --analysis outlier --analysis-top 10
python3 main.py --model /models/Qwen3-4B --save-dir /models/Qwen3-4B-W8A8 \
  --analysis activation_sensi --num-calibration-samples 128 --max-seq-length 512

# 5. 大模型带校准跑 GPTQ 显存不足（OOM）时的减负组合参数
python3 main.py --model /models/BigModel --scheme W8A8 --alg gptq \
  --pipeline sequential --sequential-targets Linear \
  --offload-hessians --device-map auto_offload --patch-for-llmc
```

> 大于 100B 模型用 `torchrun --nproc_per_node=N main.py` 加速时，上游建议 `N` 取 `2` 或 `4`；设为 `8` 可能触发 `shmem-rss`、`vm.max_map_count`、CPU RAM OOM 或多卡 hang 死。

### 2.4 导出到部署的六维核对

“脚本跑完写出文件”只是第一步，推理引擎（如 SGLang / vLLM）能不能正确读取、有没有跑进高效算子，取决于下面六个维度全部对齐：

| 核对维度 | 确认要点 | 不对齐的典型后果 |
| --- | --- | --- |
| **源权重真实格式** | 以 safetensors header 真实 dtype 与 scale 键名为准，区分 BF16、FP8 block、MXFP4、NVFP4。 | 把 `uint8` MXFP4 当普通整数或漏乘 global scale。 |
| **目标权重与激活** | 明确位宽与类型（`INT4 W4A8`、`INT4 W4A16`、`INT8 W8A8`、`FP8 W8A8`）。 | 混淆动态 INT8 与 FP8 激活路径，分发错误算子。 |
| **Scale 粒度与算法** | Per-channel / Per-group / Per-block；登记 RTN、MSE 搜索、GPTQ 或预处理。 | scale 形状（如 `[N,1]` vs `[N,K/g]`）不符导致启动报错。 |
| **分模块量化范围** | 分别写清 routed experts、shared experts、Dense MLP、Attention、Indexer、草稿与视觉分支。 | 融合投影两半精度不同，加载器崩溃。 |
| **落盘 Schema 与打包** | 区分 `compressed-tensors`（int32 8-in-1）与 `SlimQuant`（int8 2-in-1 + `/16` scale）。 | 契约混用导致解包错位或数值缩放差 16 倍。 |
| **引擎实际运行路径** | 核对精确镜像版本上的 loader、部署 kernel、TP/EP 本地 shape、融合开关与草稿接受率。 | 静默退回 eager 或通用反量化，量化后反而更慢。 |

---

<span class="section-anchor" id="model-quantization"></span>

## 3. 公开模型量化方案

开始读具体模型方案前，先用四句话扫清现代大模型里的常见架构词：

- **MoE（混合专家）**：把原本单一的大 FFN 拆成几十到几百个小专家（**路由专家 Routed Experts**），每个 token 经**路由器（Router）**只挑少数几个激活；此外通常还有 1～2 个所有 token 都会经过的**共享专家（Shared Experts）**，以及最前面几层常规的 **Dense MLP**。
- **新型注意力结构**：**MLA** 把 KV 压缩到低秩空间省显存；**DSA / CSA2** 通过 **Indexer** 筛选稀疏候选位置加速长上下文；**KDA / 线性注意力**与**滑窗注意力（SWA）**常与稀疏/全注意力交错排布以降低长文本开销。
- **投机解码草稿模型（MTP / DSpark / DFly）**：挂在主模型旁边的轻量级预测模块，先快速“草拟”接下来几个 token 再交由主模型一次并行验证，从而提速 Decode。草稿接受率（α）直接决定加速收益。
- **融合算子（Fused Kernel）**：推理引擎常把多个相邻矩阵合并成一个大矩阵一次算完（如 `q_a + kv_a` 融合为 `fused_qkv_a`），融合在一起的矩阵往往必须采用相同精度。

### 3.1 七大模型族横向速查矩阵

<div class="matrix-controls" id="model-matrix-controls">
  <div class="filter-pills" role="group" aria-label="按模型特性筛选">
    <button type="button" class="filter-pill is-active" data-filter="all">全部</button>
    <button type="button" class="filter-pill" data-filter="mla">MLA / DSA / CSA2</button>
    <button type="button" class="filter-pill" data-filter="linear">线性注意力</button>
    <button type="button" class="filter-pill" data-filter="swa">滑窗 SWA</button>
    <button type="button" class="filter-pill" data-filter="fp4">原生 FP4 源</button>
    <button type="button" class="filter-pill" data-filter="draft">含草稿模型</button>
    <button type="button" class="filter-pill" data-filter="dit">扩散 DiT</button>
  </div>
  <input id="model-matrix-search" class="matrix-search" type="search" placeholder="过滤模型名、精度或关键词…" aria-label="过滤模型矩阵">
</div>
<p class="matrix-count" id="model-matrix-count"></p>

<div class="table-scroll">
  <table id="model-matrix-table">
    <thead>
      <tr>
        <th>模型版本</th>
        <th>主干与专家</th>
        <th>注意力 / 特性</th>
        <th>源格式</th>
        <th>代表目标方案</th>
        <th>草稿与核心保留项</th>
        <th>入口</th>
      </tr>
    </thead>
    <tbody>
      <tr data-tags="mla draft">
        <td><strong>GLM-5.3</strong></td>
        <td>78L（3 Dense + 75 MoE）<br>256 选 8 + 1 共享</td>
        <td>MLA + DSA Indexer</td>
        <td><span class="badge badge-bf16">BF16</span> / <span class="badge badge-fp8">FP8</span></td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + <span class="badge badge-int8">INT8</span><br>另含 GPTQ W4A16</td>
        <td>MTP 1 层（默认 INT8，<code>--mtp-int4</code> 可降）；保留 <code>kv_b_proj</code>、Router</td>
        <td><a data-diagram-model href="./architecture/?model=GLM-5.3">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="mla linear draft">
        <td><strong>GLM-5.3-Flash</strong></td>
        <td>45L（3 Dense + 42 MoE）<br>288 选 8 + 1 共享</td>
        <td>34 KDA + 11 DSA + 视觉</td>
        <td><span class="badge badge-fp8">FP8 128×128</span></td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + <span class="badge badge-int8">INT8</span></td>
        <td>MTP 1 层；保留 KDA 门控/conv1d/状态、<code>kv_b_proj</code>、视觉</td>
        <td><a data-diagram-model href="./architecture/?model=GLM-5.3-Flash">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm/quantize_glm5_3_flash_int4_channel.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="mla draft">
        <td><strong>DeepSeek-V3</strong></td>
        <td>61L（3 Dense + 58 MoE）<br>256 选 8 + 共享</td>
        <td>MLA</td>
        <td><span class="badge badge-fp8">FP8 block</span></td>
        <td><span class="badge badge-int8">INT8 channel</span> / <span class="badge badge-fp8">FP8</span></td>
        <td>独立 MTP；根模板转换 + 独立预处理 recipe</td>
        <td><a data-diagram-model href="./architecture/?model=DeepSeek-V3">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/quant_templates.yaml" target="_blank" rel="noopener noreferrer">模板 ↗</a></td>
      </tr>
      <tr data-tags="mla fp4 draft">
        <td><strong>DeepSeek-V4.1-Flash</strong></td>
        <td>40L MoE<br>384 选 6 + 共享</td>
        <td>CSA2 + Engram</td>
        <td><span class="badge badge-fp4">MXFP4</span> + <span class="badge badge-fp8">FP8 32×32</span></td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + 分级 <span class="badge badge-int8">INT8</span></td>
        <td>DSpark（默认 INT4）；<code>wo_a</code> 留 BF16，<code>engram.embed</code> 透传原 FP8</td>
        <td><a data-diagram-model href="./architecture/?model=DeepSeek-V4.1-Flash">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/deepseek/quantize_deepseek_v4_1_flash_mixed_int4_int8.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="mla draft">
        <td><strong>Hy4 / Hy4-Flash</strong></td>
        <td>Hy4: 1 Dense + 77 MoE<br>Flash: 1 Dense + 41 MoE</td>
        <td>门控 MLA/DSA（Flash 含 SWA + Engram）</td>
        <td><span class="badge badge-bf16">BF16 3D融合</span><br>Preview: MXFP8</td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + 开关 <span class="badge badge-int8">INT8</span></td>
        <td>DFly2 草稿；<code>linear_gate</code> INT8 会触发融合回退 eager</td>
        <td><a data-diagram-model href="./architecture/?model=Hy4">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/hy4" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="linear fp4">
        <td><strong>Kimi K2.5 / Kimi-K3</strong></td>
        <td>K2.5: 61L (384→8)<br>K3: 93L (896→16, 2 共享)</td>
        <td>K2.5: MLA<br>K3: KDA + Attn Residuals</td>
        <td><span class="badge badge-fp4">MXFP4</span> / W4</td>
        <td><span class="badge badge-int4">SlimQuant INT4</span> + 混合 <span class="badge badge-int8">INT8</span></td>
        <td>支持 QuaRot / Flex AWQ-SSZ / Flex Smooth 两段式预处理</td>
        <td><a data-diagram-model href="./architecture/?model=Kimi-K3">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="swa fp4 draft">
        <td><strong>MiMo-V2.6-Flash-RL</strong></td>
        <td>48L MoE<br>256 选 8 + 共享</td>
        <td>全局 + 滑窗 SWA 交错</td>
        <td><span class="badge badge-fp4">MXFP4</span> + <span class="badge badge-fp8">FP8</span> + <span class="badge badge-bf16">BF16</span></td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + <span class="badge badge-int8">INT8</span>（含 GPTQ）</td>
        <td>源 TP 交错融合 QKV 须按原 TP 分片独立解码再拆分</td>
        <td><a data-diagram-model href="./architecture/?model=MiMo-V2.6-Flash-RL">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/mimo/quantize_mimo_v26_flash_rl_int4_channel.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="fp4 draft">
        <td><strong>MiniMax-M2.5 / M3.1</strong></td>
        <td>M2.5: 62L (256→8)<br>M3.1: 60L (128→4 + 共享)</td>
        <td>MoE + DSpark 独立草稿</td>
        <td>M2.5: <span class="badge badge-fp8">FP8</span><br>M3.1: <span class="badge badge-fp4">NVFP4</span> + MXFP8</td>
        <td><span class="badge badge-int4">SlimQuant INT4</span> + <span class="badge badge-int8">INT8</span></td>
        <td>M3.1 含 FP64 MSE 搜索；DSpark 独立导出 FP8 / INT8 / Smooth</td>
        <td><a data-diagram-model href="./architecture/?model=MiniMax-M3%20%2F%203.1-Flash">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="dit">
        <td><strong>MiniMax H3 DiT</strong></td>
        <td>扩散 Transformer 主干</td>
        <td>DiT + AdaLN + 音频/时间</td>
        <td><span class="badge badge-bf16">diffusers 权重</span></td>
        <td>中段 FFN <span class="badge badge-fp4">MXFP4</span>，QKV/AdaLN 可选 <span class="badge badge-fp8">FP8</span></td>
        <td>首 2 块与末 3 块按位置保留；音频/时间/外部投影保留</td>
        <td><a data-diagram-model href="./architecture/?model=MiniMax%20H3%20DiT">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_h3_t2va_mxfp4.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="linear mla draft">
        <td><strong>Qwen3.5 / Qwen3.8</strong></td>
        <td>3.5: 60L (512→10)<br>3.8: 48L (512→10)</td>
        <td>3.5: 45 Linear + 15 Full<br>3.8: 36 Linear + 12 Sparse + PLE</td>
        <td><span class="badge badge-bf16">BF16 3D融合</span> / NVFP4</td>
        <td>3.5: <span class="badge badge-int8">INT8</span><br>3.8: 4 阶段 <span class="badge badge-int4">W4A8</span> + <span class="badge badge-int8">INT8</span></td>
        <td>3.8 含 ~102GiB PLE ngram（Stage 3）与 MTP（Stage 4），逐段配 MSE 校验</td>
        <td><a data-diagram-model href="./architecture/?model=Qwen3.8-Flash-Next">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/qwen" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
    </tbody>
  </table>
</div>

<span class="section-anchor" id="architecture"></span>

### 3.2 模型架构图解

点击不同模型族与版本，选中任意模块可查看量化边界与加载约束；带青色圆点的版本支持切换真实 CLI 开关，直观观察哪些模块位宽随之改变。

<figure class="figure">
  <iframe id="model-diagram" title="模型架构与量化路径交互图" src="./architecture/?embed=1"></iframe>
  <figcaption>
    <span>覆盖 7 大模型族 20 个变体 · 支持真实 CLI 开关联动模拟</span>
    <a href="./architecture/">打开独立图解 ↗</a>
  </figcaption>
</figure>

### 3.3 七大模型族选层细节与工程约束

以下层数均指文本主干；离线脚本支持的布局、发布模型配置与推理引擎运行时布局需分别核对。

<div class="model-heading">
  <h4>GLM-5.3 与 GLM-5.3-Flash</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=GLM-5.3">在架构图中查看 →</a>
</div>

- **架构与选层**：GLM-5.3 为 78 层（前 3 层 Dense，后 75 层 MoE 256 选 8）+ 1 层 MTP，全层 MLA + DSA；W4A8 主干路由专家走 INT4，MTP 专家（默认 INT8，`--mtp-int4` 可降）、共享专家、Dense MLP、MLA 4 投影与 Indexer `wq_b/wk` 走 INT8，`kv_b_proj` 与 Router 保留。GLM-5.3-Flash 为 45 层混合注意力（34 层 KDA 线性 + 11 层 DSA 稀疏），288 选 8，从官方 `FP8 128×128` 转换，KDA 门控/conv1d/状态与视觉分支保留。
- **融合与映射约束**：`q_a_proj + kv_a_proj_with_mqa` 运行时融合为 `fused_qkv_a_proj_with_mqa`，必须同档；共享专家与路由专家精度不同，非自动关闭平台须加 `--disable-shared-experts-fusion`；CUDA 上 `indexer.wk` 融合冲突需设 `SGLANG_DISABLE_DSA_INDEXER_FUSION=1`（DCU 不融合）；MTP `layers.78` 运行时映射到 `model.decoder.*`，ignore 规则不可写死 `layers.N`。[GLM-5.3 配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) · [GLM 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm)

<div class="model-heading">
  <h4>DeepSeek-V3、DeepSeek-V4-Pro 与 DeepSeek-V4.1-Flash</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=DeepSeek-V4.1-Flash">在架构图中查看 →</a>
</div>

- **架构与选层**：DeepSeek-V3 为 61 层（3 Dense + 58 MoE，256 选 8）+ MTP，由根模板注册 `FP8 block → Channel INT8 / FP8`。DeepSeek-V4.1-Flash 为 40 层（384 选 6），含 CSA2（Full/Reindex/Reuse）、Engram 与 3 层 DSpark 草稿；源格式为 MXFP4 专家 + FP8 `32×32 (ue8m0)` 线性层。混合脚本提供 P1 默认（专家 INT4 + 共享 INT8）、`--int8-p2`（`wq_a/wkv/wq_b`）、`--int8-p3`（`wo_b/indexer.wq_b/engram.wkv`）与 `--mtp-experts` 三档体积权衡（`int4 6.34G / int8 12.67G / bf16 25.31G`）。
- **引擎约束**：`wo_a` 带 `is_bmm=True` 走手写分组 BMM 路径，仅支持 fp8/bf16，直接量化 INT8 会在 `profile_run` 抛 `view size` 崩溃；跑 compressed-tensors INT4 须绕过硬编码 MXFP4 的 MegaMoE 后端；`engram.embed` 须原样透传 FP8 + 裸 `.scale`。[V4.1-Flash 说明](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [V4.1-Flash 混合源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/deepseek/quantize_deepseek_v4_1_flash_mixed_int4_int8.py)

<div class="callout danger">
  <div class="callout-title">经典故障 · DSpark 草稿未与主干同档导致“主模型流畅，MTP 接受率精确归零”</div>
  <p>DSpark 运行时把 3 个草稿层直接注册在 <code>model.layers.40/41/42</code>，无 <code>mtp.</code> 前缀。开启 <code>--int8-p2</code> 移除兜底 ignore 后，INT8 配置组同时命中主干与草稿；若草稿对应权重仍存 BF16，加载器会静默截断为 int8 且 <code>weight_scale</code> 留在 <code>torch.empty</code> 未初始化脏内存。草稿因与主干共享 Embedding/LM Head 仍能吐出合法词元，但每步皆错，导致接受率精确塌到 0。</p>
</div>

<div class="model-heading">
  <h4>Hy4、Hy4-Flash 与 Hy4-Preview</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=Hy4">在架构图中查看 →</a>
</div>

- **架构与选层**：Hy4 为 1 Dense + 77 MoE（门控 MLA/DSA + Hyper-Connections + 视觉 + DFly2）；Hy4-Flash 为 1 Dense + 41 MoE（稀疏 + SWA 交错 + Engram + DFly2）；Hy4-Preview 面向 MXFP8 源并给 MTP 专家单留档位。BF16 源专家为融合三维张量 `gate_up_proj[E, 2I, H]` 与 `down_proj[E, H, I]`，脚本拆分为逐专家二维矩阵后再打包 INT4，其余线性层由 `--int8-mla / --int8-mlp / --int8-dfly` 等开关按需扩展。
- **引擎约束**：`self_attn.linear_gate` 区别于 MoE 路由 `mlp.gate`，HPC 融合 gated-MLA 内核硬性要求 BF16 gate，开启实验项 `--int8-linear-gate` 会退回 eager 模式降速；主干正则须带 `^(?!.*dfly_layers)` 防止误伤草稿；sglang 的 `normalize_hyv4_weight_scale` 与 dfly 校验默认仅放行 FP8/MXFP4，需确认镜像补丁。[Hy4 架构](https://github.com/Tencent-Hunyuan/Hy4) · [Hy4 转换示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/hy4)

<div class="model-heading">
  <h4>Kimi K2.5 与 Kimi-K3</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=Kimi-K3">在架构图中查看 →</a>
</div>

- **架构与选层**：Kimi K2.5 为 61 层（1 Dense + 60 MoE，384 选 8）+ MLA + 视觉，由根模板处理 W4 → INT8/FP8 channel。Kimi-K3 为 93 层（1 Dense + 92 MoE，896 选 16，2 共享专家）+ Kimi Delta Attention + Attention Residuals + 视觉。
- **两条路线**：纯专家脚本将原生 MXFP4 重编码为 SlimQuant INT4（int8 2-in-1，`scale / 16`），保留 Attention/共享专家/视觉；公开混合模型另结合 ModelSlim、Flex AWQ-SSZ 与 Flex SmoothQuant。使用 `preprocess/recipes/kimi_k3.yaml` 时须注意先解包 MXFP4 至 BF16 会使中间目录体积显著大于源 1.5 TB。[Kimi-K3 配置](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) · [Kimi 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi) · [K3 混合模型卡](https://modelscope.cn/models/hygon/Kimi-K3-Channel-W4A8-INT4-W8A8-INT8)

<div class="model-heading">
  <h4>MiMo-V2、MiMo-V2.5 与 MiMo-V2.6-Flash-RL</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=MiMo-V2.6-Flash-RL">在架构图中查看 →</a>
</div>

- **架构与选层**：三代均为 48 层全局 + 滑窗 SWA 交错、256 选 8 MoE。V2.6-Flash-RL RTN 脚本按源 dtype 与键名自动分流：MXFP4 专家 → INT4 W4A8，FP8 线性层 → INT8 W8A8，原有 BF16/FP32 原样保留；另有基于 `moe-quant-v2` 分支的校准 GPTQ W4A8 方案。
- **TP 融合 QKV 约束**：源融合 QKV 按原 `metadata.tp_size` 交错拼接，必须逐原 TP 分片独立解码再拆成标准 `q_proj/k_proj/v_proj`，禁止在整个拼接矩阵上直接广播 scale。启动时同步校验 index `total_size` 与 header 字节偏移。[MiMo-V2.6 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/config.json) · [MiMo 脚本](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/mimo)

<div class="model-heading">
  <h4>MiniMax-M2.5、M3 / M3.1-Flash 与 H3 DiT</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=MiniMax-M3%20%2F%203.1-Flash">在架构图中查看 →</a>
</div>

- **MoE 与草稿**：M2.5（62 层，256 选 8）先 FP8 转 BF16 再做无数据 W8A8 PTQ，排除 `lm_head`、`moe.gate` 与 `e_score_correction_bias`。M3.1-Flash（60 层，128 选 4 + 共享专家）分别解码原生 NVFP4 专家（经 FP64 17 档裁剪 MSE 搜索转 SlimQuant INT4）与 MXFP8 线性层（转 INT8）；DSpark 独立导出 FP8、直接 INT8 或激活采集 Smooth INT8。
- **H3 扩散 Transformer（DiT）**：不同于文本大模型按模块类型选层，扩散模型按去噪 block 位置选层——仅中段 block 的 FFN 默认量化为 MXFP4，首 2 块与末 3 块保留原精度，QKV 与 AdaLN 有独立 FP8 开关，音频/时间/外部投影保留。[M3.1-Flash 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/config.json) · [MiniMax 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax)

<div class="model-heading">
  <h4>Qwen2.5、Qwen3、Qwen3.5 MoE 与 Qwen3.8-Flash-Next</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=Qwen3.8-Flash-Next">在架构图中查看 →</a>
</div>

- **模板与 4 阶段流水线**：Qwen2.5-0.5B `(896, 24)`、Qwen3-1.7B `(2048, 28)` 与 Qwen3.5-397B（60 层：45 线性 + 15 全注意力，512 选 10）均由根模板处理。Qwen3.8-Flash-Next（48 层：36 线性 + 12 稀疏/全注意力，512 选 10）采用四阶段渐进混合量化，每阶段均配独立 `-MSE.py` 还原校验：
  1. **Stage 1**：主网融合专家拆分为逐专家二维矩阵 → INT4；
  2. **Stage 2**：追加 `self_attn.{q,k,v}_proj`、`shared_expert`、`linear_attn.{in_proj_qkv,in_proj_z}` → INT8；
  3. **Stage 3（可选）**：将约 102 GiB 的 PLE ngram 表压为 INT8（`per_tensor` 或 `per_channel`，需核对 lookup 反量化路径）；
  4. **Stage 4（可选）**：同步量化 MTP 专家 INT4 + 指定层 INT8，并更新 `compression_config` 移除整段 `re:^mtp\..*` 排除。[Qwen3.8 配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json) · [四阶段说明](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/qwen/qwen3_8-flash-next)

### 3.4 五条可复用的选层原则与转换管线

1. **按参数占比与真实算子红利定优先级**：MoE 路由专家永远优先评估 INT4；共享专家、Dense 与 Attention 投影从 INT8 / FP8 起步，前提是存在高效融合算子。
2. **以“运行时融合单元”为单位配位宽**：`fused QKV`、`q_a + kv_a`、`indexer.wk + weights_proj`、`shared + routed experts` 必须成组核对，严禁半边量化。
3. **保留项写明原因与物理动作**：区分原样复制、低精度解码转 BF16 与仅配置 ignore，注明出于质量、引擎限制还是收益考量。
4. **把草稿模型作为独立一等公民验收**：核对运行时层号映射、配置命中、接受率 α 与端到端 TPOT。
5. **单一分类清单驱动写盘与配置生成**：对每张张量维护 `(src_key, runtime_module, action, target_format)`，在 dry-run 阶段断言分组互斥与覆盖率。

| 源 → 目标转换 | 离线数值处理 | 落盘与核验重点 |
| --- | --- | --- |
| **BF16/FP16 → INT4 / INT8** | 转 FP32/FP64 → 按通道/组求 scale（max-abs 或 MSE 搜索）→ 取整裁剪。 | 核对契约 A（int32）还是契约 B（int8 + `/16`）与 scale dtype。 |
| **BF16/FP16 → Channel FP8** | 按输出通道求 scale，裁剪至 `[-448, 448]` 后强转 `float8_e4m3fn`。 | 核对 E4M3FN / E4M3FNUZ 变体与激活量化路径。 |
| **FP8 Block → BF16** | 按源 `weight_block_size` 还原浮点写 BF16。 | 清除过期源量化元数据，确保走纯浮点加载。[模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/fp8_to_bf16.py) |
| **FP8 Block → Channel INT8 / FP8** | 按源块（或原 TP 分片）解码到 FP32，按输出通道重算 scale 并量化。 | 同为 FP8 时因粒度由 block 变 channel 仍须完整重算。[模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/w8a8_block_cast_channel.py) |
| **MXFP4 / NVFP4 → INT4 / FP8** | 解包 nibble → 查 E2M1 表 → 乘 E8M0 或 FP8+Global scale 还原 FP32 → 重编码。 | 防 E8M0 重复减 2、防漏乘 global scale。[MiniMax 解码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py) |
| **预处理 / 校准后量化** | QuaRot / Smooth / AWQ 折叠进浮点权重，或 GPTQ 校准补偿误差。 | 预处理先按纯浮点加载验证等价性，再接入量化。 |

---

<span class="section-anchor" id="new-model"></span>

## 4. 新模型的量化接入

当你拿到一个仓库尚未收录的新模型时，不要一上来就盲跑整模转换，按“**定目标 → 查源格式 → 选路线 → 分阶段验收**”四步推进最稳妥。

### 4.1 锁定部署目标与算子约束

先登记目标硬件、引擎版本和延迟要求，可结合 [海光部署 Cookbook](https://github.com/HYGON-AI/inference-cookbook-das) 与 [海光 MoE 算子列表](https://github.com/HYGON-AI/Moe) 筛选候选精度，最终以目标镜像实测加载日志为准：

```text
目标环境：卡型 / 引擎与精确镜像 ID / TP-EP-PD 拓扑 / 质量红线 / TTFT 与 TPOT SLA
主干规格：专家目标位宽 / 激活类型 / scale 粒度 / 打包契约 (compressed-tensors 或 SlimQuant) / 本地 (N, K)
草稿规格：MTP / DSpark / DFly 独立格式 / 运行时层号映射 / 加载校验限制
执行路径：预期 loader / Prefill & Decode 后端 / 融合开关 / 是否启用 Graph
```

### 4.2 源 Checkpoint 零拷贝格式核验

先查 `config.json` 摸清结构和声明格式，再用下方无需 GPU 的小脚本直接读取 `.safetensors` 文件头部元数据（不加载庞大权重，几秒即可扫描 TB 级模型），确认真实 dtype 与权重/scale 是否同片：

| 配置类别 | 核对字段 | 检查目的 |
| --- | --- | --- |
| **架构与签名** | `architectures[0]`、`model_type`、`hidden_size`、`num_hidden_layers`、`text_config` | 对照 `main.py` 顶层优先、`text_config` 回退的签名逻辑。 |
| **Dense / MoE 边界** | `mlp_layer_types`、`first_k_dense_replace`、`moe_layer_freq`、`n_routed_experts` | 明确 Dense 层与 MoE 层范围及专家数量。 |
| **注意力与分支** | 头数/KV 头数、层注意力类型、MTP 层数、`vision_config`、PLE/Engram | 识别 MLA/KDA/SWA 交错规律及独立草稿/视觉分支。 |
| **源量化元数据** | `quant_method`、`format`、`weight_block_size`、`group_size`、`scale_fmt` | 判断直接量化浮点，还是先按 FP8/MXFP4/NVFP4 解码。 |
| **混合精度分组** | `config_groups`、`targets`、`ignore`、`weights`、`input_activations` | 拆清原生混合 checkpoint 各模块组的真实精度。 |

```python
#!/usr/bin/env python3
"""零拷贝扫描 checkpoint safetensors header：统计真实 dtype、后缀及跨分片 scale。"""
import json, struct, sys
from collections import Counter, defaultdict
from pathlib import Path

def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return {k: v for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}

def inspect(model_dir: str) -> None:
    root = Path(model_dir)
    idx = root / "model.safetensors.index.json"
    shards = sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values())) if idx.exists() else [p.name for p in sorted(root.glob("*.safetensors"))]

    dtypes, suffixes = Counter(), Counter()
    key_shard, samples = {}, defaultdict(list)

    for sh in shards:
        for name, info in read_header(root / sh).items():
            key_shard[name] = sh
            dt = info["dtype"]
            dtypes[dt] += 1
            for suf in (".weight_packed", ".weight_scale_inv", ".weight_scale", ".weight_global_scale", ".scale", ".weight"):
                if name.endswith(suf):
                    suffixes[suf] += 1
                    break
            if len(samples[dt]) < 3:
                samples[dt].append((name, info["shape"], sh))

    cross = []
    for k, sh in key_shard.items():
        for s_suf in (".weight_scale_inv", ".weight_scale", ".scale"):
            if k.endswith(s_suf):
                base = k[:-len(s_suf)]
                for w_suf in (".weight", ".weight_packed"):
                    if base + w_suf in key_shard and key_shard[base + w_suf] != sh:
                        cross.append((base + w_suf, key_shard[base + w_suf], k, sh))

    print("Dtypes:", dict(dtypes))
    print("Suffixes:", dict(suffixes))
    for dt, rows in samples.items():
        for name, shape, sh in rows:
            print(f"  [{dt:10s}] {str(shape):22s} {name} ({sh})")
    print("Cross-shard weight/scale pairs:", len(cross))

if __name__ == "__main__":
    inspect(sys.argv[1])
```

### 4.3 方案选型与五阶段上线验收

| 输入条件 | 转换路径 |
| --- | --- |
| 已有同架构、同源格式、同目标格式示例 | 复用 `examples/` 脚本与参数，先 `--dry-run` 核对新版本层数与命中统计。 |
| 常规浮点模型，仅排除少量层 | 使用通用 PTQ 或无校准模板，验证通过后注册到 `templates/quant_templates.yaml`。 |
| 需解码原生低比特、拆分融合专家或输出混合格式 | 参考 `examples/` 编写流式分片脚本，单一分类清单同时驱动写盘与配置生成。 |
| RTN 质量不达标 | `--analysis` 定位并保留敏感层；评估 MSE 裁剪搜索、`preprocess/` 或 `MoE-Quant` GPTQ。 |

| 验收阶段 | 验证动作 | 取证要点 |
| --- | --- | --- |
| **1. 数值单测** | 源解码参考对照、目标 pack/unpack 往返、scale dtype、非整除尾块。 | 相邻块必须使用**不同 scale**，避免全同 scale 掩盖轴序错误。 |
| **2. Dry-run 与单分片** | 执行 `--dry-run` 核对计数与互斥性；`--only-files` 抽转含专家/Attention/草稿的分片。 | 检查运行时模块名映射及局部分片是否完整写出索引与配置。 |
| **3. 引擎加载与功能** | 目标镜像按部署拓扑启动，短文本与长上下文压测 Prefill/Decode 与 Graph 回放。 | 核查日志实际 loader 与 kernel，确认无 eager 或通用反量化回退。 |
| **4. 质量对照** | 固定源基线、评测集、prompt 与采样参数，核对困惑度（PPL）与关键业务得分。 | 同步留存张量级误差与任务得分；更换源基线须分栏报告。 |
| **5. 性能与归档** | 同卡数同 SLA 下测稳态吞吐与草稿接受率；独立目录落盘重打包产物。 | 归档源版本、脚本 commit、CLI 参数、选层表、配置哈希与部署日志。 |

---

<span class="section-anchor" id="performance"></span>

## 5. 推理性能优化

量化上线后，常见的误区是“盲目把所有层都压到最低位宽”。实际优化应先定位瓶颈在哪一阶段，再每次只改一个变量做严格对照。

### 5.1 常见性能瓶颈与故障速查

| 现象 / 瓶颈 | 典型根因 | 单一对照变量与观测指标 | 优先工程动作 |
| --- | --- | --- | --- |
| **显存吃紧 / 并发受限** | 大 MoE 权重挤占 HBM，KV 池容量不足。 | 主干专家 W4A8 对 W8A8；KV 精度另作独立变量。观测 KV 池容量、OOM 频率与最少卡数。 | 优先压缩路由专家至 INT4 释放显存或降卡，确认降卡后本地 shape 命中高效 kernel。 |
| **Decode TPOT 偏慢** | 低 Batch 访存受限，或在线激活量化/解包未融合。 | 真实小 `M` 与波动路由下对比 W4A8 / W8A8 INT8 / FP8 / W4A16。测完整调用链与 Graph 回放。 | 用 AITER 复现部署实测 `(E, N, K, topk, tokens)` 耗时，定位是 GEMM 还是在线转换开销。 |
| **Prefill TTFT 偏慢** | 大 chunk 计算受限，或排队/KV 交接占主导。 | 固定专家位宽，单调共享专家/Dense/Attention 的 INT8/FP8；分离排队、计算与 KV 交接。 | 确认融合态保持生效；若通信/排队占主导，应调 P/D 拓扑而非继续压权重位宽。 |
| **MTP / 草稿接受率暴跌** | ① 层号重映射导致权重与 config 错配（接受率归零）；② 草稿 INT4 退化。 | 固定主干，单调草稿位宽（INT4/INT8/BF16/FP8）。记录草稿步耗时、接受率 α 与最终 TPOT。 | 先查草稿键名与 `config_groups` 匹配；若数值退化，升档草稿至 INT8 或采用 Smooth INT8。 |
| **量化精度掉点超标** | 敏感层被误压、解码/打包契约错写或纯 RTN 误差大。 | 单层反量化 MSE 排错；`--analysis` 排序敏感层；同格式对比 RTN / MSE 裁剪 / 预处理 / GPTQ。 | 优先回调 Top-K 敏感层且不破坏融合单元；验证无 bug 后再引入校准或预处理。 |
| **量化后变慢或启动崩溃** | 破坏融合约束（如 Hy4 `linear_gate` 退回 eager）或撞上手写路径（如 `wo_a` BMM 报错）。 | 比对 BF16 与量化版 profile kernel 清单与启动 loader 日志。 | 核对平台开关（`--disable-shared-experts-fusion` 等），回退触发回退的实验性开关。 |

### 5.2 对照实验规范与四步调优顺序

1. **固定基线**：锁定源 checkpoint、卡数、并行拓扑（TP/EP/PD）、镜像 ID、缓存开关、MTP 配置与压测负载；若新格式要求切后端，标记为格式与后端联合对照。
2. **先验路径再报跑分**：通过启动日志与 profiler 确认实际命中的 kernel、激活 dtype、融合态与 Graph 路径，将搬运、缓冲、激活量化与解包开销完整纳入。
3. **负载扫描与稳态验证**：相同到达过程与预热窗口下，先并发扫点找拐点，再持续 RPS 验稳态不积压；SLA 临界点附近拉长窗口重复多轮。
4. **统一达标吞吐口径**：

<div class="formula-card">
  <div class="formula-body">
    $$\text{每卡输出吞吐} = \frac{\text{测量窗口内完成并计入统计的输出 Token 总数}}{\text{测量窗口时长 (s)} \times \text{P 与 D 实际占用的总卡数}}$$
  </div>
  <div class="formula-foot">
    <span>须同时报告质量得分、延迟分位数、完成 RPS、成功率与峰值显存；Prefill-Only 分开报实际重算输入 tok/s 与缓存命中逻辑吞吐。</span>
  </div>
</div>

| 调优顺序 | 实验动作 | 判定依据 |
| --- | --- | --- |
| **1** | 在现有基线拆分阶段耗时（Router 排队、Prefill 计算、KV 交接、Decode）。 | 锁定瓶颈阶段及其中真正与量化相关的算子。 |
| **2** | 只改变瓶颈相关模块组与目标位宽（专家对比 W4A8/W8A8；草稿主导则固定主干调草稿）。 | 同步记录 kernel、显存、质量与达标吞吐。 |
| **3** | 在真实业务长度与持续负载下压测候选方案。 | 选出质量与 SLA 双达标的最大稳态吞吐并注明适用边界。 |
| **4** | 精度差临门一脚时回调敏感层，或同格式升级 MSE 裁剪 / 预处理 / GPTQ。 | 复验精度与算子路径未退化；P/D 拓扑调整另立部署对照。 |

**实验台账字段**：`产物 SHA | 改动模块 | 预期 kernel | 实际 kernel | 质量 | 独立 P/D 结果 | TTFT & TPOT | 达标 RPS | 输出 tok/s/卡 | 峰值显存`

### 5.3 各精度算子实验与 AITER 测试入口

加载器分发同时取决于权重/激活 dtype、scale 粒度、打包契约、卡型、融合方式与本地矩阵 shape。海光 MoE 仓库列出了 `INT4×INT8`、`INT8×INT8`、`FP8×FP8`、`INT4×BF16/FP16` 等实现，部署时须以精确安装版本实测确认。[海光 MoE 支持算子](https://github.com/HYGON-AI/Moe#supported-operators)

| 对照组 | 验证重点 | 易漏计的额外开销 |
| --- | --- | --- |
| <span class="badge badge-bf16">W16A16</span> | BF16/FP16 Dense / MoE GEMM 浮点参考。 | 原始权重容量、读取带宽与融合基线。 |
| <span class="badge badge-int8">W8A8 INT8</span> | INT8 权重 + 动态 INT8 激活；核对粒度实际分发。 | 激活求 scale、量化与重排是否融合及回退耗时。 |
| <span class="badge badge-fp8">W8A8 FP8</span> | FP8 权重 + FP8 激活；确认 dtype、scale 粒度与卡型支持。 | 激活转换、scale 处理与累加路径；与 INT8 同层同 shape 对照。 |
| <span class="badge badge-int4">W4A16</span> | 4-bit 权重 + BF16/FP16 激活；核对 group size、零点与打包。 | 解包/反量化耗时与融合度；小批 Decode 与大批 Prefill 分开测。 |
| <span class="badge badge-int4">W4A8</span> | 逐通道 INT4 权重 + 动态 INT8 激活；核对 packed 布局与后端。 | 权重解包 + 动态激活量化 + GEMM + Graph 回放。 |
| <span class="badge badge-fp4">原生 FP4</span> | 区分 MXFP4 / NVFP4 及激活精度，验证 WFP4 路径。 | scale 解码、分组布局，及保留原生与重编码 INT4 路径对照。 |

**三层计时边界**：须将**纯 GEMM**（输入预量化）、**完整算子调用链**（从统一 BF16/FP16 输入起，含在线量化/路由/融合）与**服务端端到端**（含调度与通信）分开计时。使用 GPU Event 或边界同步，充分预热后报分布；编译与首次 Graph 捕获单列，**仅纳入通过数值校验的结果**。

以下命令在已安装、与部署版本匹配的 `aiter-das` checkout 根目录执行。形状取自当前 W4A8 脚本默认值以便与 W8A8 对齐；正式实验请替换为部署实测 `(E, N, K, topk, tokens)`：

```bash
python op_tests/ci_tests/test_aiter_moe_with_config_w4a8_perchannel.py

python op_tests/ci_tests/test_aiter_moe_with_config_w8a8_channelwise.py \
  --quant int8 --dtype bf16 --e 256 --n 256 --k 7168 --topk 8 \
  --tokens 1 8 16 32 128 512 2048 --output w8a8_int8.csv

python op_tests/ci_tests/test_aiter_moe_with_config_w8a8_channelwise.py \
  --quant fp8 --dtype bf16 --e 256 --n 256 --k 7168 --topk 8 \
  --tokens 1 8 16 32 128 512 2048 --output w8a8_fp8.csv
```

> W4A16 使用同目录 `test_aiter_moe_with_config_w4a16.py` 并指定 `--group_size`。若卡型不支持而输出 `SKIP`，应如实登记为未测。以上命令整理自公开测试脚本，**本文未在物理设备上执行设备性能测试**。[AITER MoE 测试目录](https://github.com/HYGON-AI/aiter-das/tree/main/op_tests/ci_tests)
