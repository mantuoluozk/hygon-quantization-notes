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

### 1.1 什么是模型量化？先分清权重、激活与 KV Cache

大语言模型本质上是一个由几十亿到上万亿个小数（参数）组成的巨型矩阵计算网络。训练完成后，这些小数通常以 **16 位浮点数（BF16 或 FP16，每个数占 2 字节）** 存盘。

**量化（Quantization）**做的事情非常直白：把原本用 16 位高精度小数表示的数字，改用 **8 位（1 字节）甚至 4 位（0.5 字节）** 的低精度数字来近似表示。就像把一张无损高清图压缩成体积小 2～4 倍但肉眼几乎看不出差别的格式——用极小的精度损失，换取显存占用大幅下降和推理加速。

要看懂所有量化术语（比如 `W4A8`、`W8A8`），必须先分清大模型推理时的**三个核心对象**：

- **权重（Weights，简称 `W`）**：模型训练完成后固定保存在磁盘里的参数矩阵。它们在推理期间**不会随用户输入改变**，因此可以提前离线压缩好。
- **激活（Activations，简称 `A`）**：你输入一段提示词（Prompt）后，数据流经每一层神经网络时实时算出来的中间向量。每次输入内容不同，激活值也**实时变化**。
- **KV Cache（键值缓存）**：模型逐字生成回答时，为了不必每生成一个新字就重算前面所有字的注意力，把历史 token 的 Key 和 Value 向量缓存在显存里。对话越长、并发越高，KV Cache 占用的显存越大。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>直观图解：一次大模型推理中，权重 (W)、激活 (A) 与 KV Cache 各自在哪里</strong>
    <span>理解 W4A8 / W8A8 / KV 量化分别压的是哪一部分</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 205" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Transformer 推理中权重、激活与 KV Cache 位置示意图">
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
      <rect x="12" y="52" width="132" height="58" class="box-a"/>
      <text x="78" y="75" text-anchor="middle" class="t-m" fill="var(--int8-fg,#0f766e)">激活 A (实时输入)</text>
      <text x="78" y="95" text-anchor="middle" class="t-s">随当前文本动态变化</text>

      <path d="M144 81 H182" class="edge"/>

      <!-- Linear / Attention Compute -->
      <rect x="186" y="34" width="212" height="94" class="box"/>
      <text x="292" y="57" text-anchor="middle" class="t-h">矩阵乘计算：Y = A × W</text>
      <rect x="202" y="68" width="180" height="46" class="box-w"/>
      <text x="292" y="88" text-anchor="middle" class="t-m" fill="var(--int4-fg,#92400e)">权重 W (固定存盘)</text>
      <text x="292" y="104" text-anchor="middle" class="t-s">可离线压成 INT4 / INT8 / FP8</text>

      <!-- KV Cache branch -->
      <path d="M292 128 V152" class="edge"/>
      <rect x="176" y="156" width="232" height="38" class="box-kv"/>
      <text x="292" y="179" text-anchor="middle" class="t-m" fill="var(--fp8-fg,#1d4ed8)">KV Cache · 缓存历史记忆 (独立精度)</text>

      <!-- Middle Activation -->
      <path d="M398 81 H442" class="edge"/>
      <rect x="446" y="52" width="136" height="58" class="box-a"/>
      <text x="514" y="75" text-anchor="middle" class="t-m" fill="var(--int8-fg,#0f766e)">中间激活 A'</text>
      <text x="514" y="95" text-anchor="middle" class="t-s">进入下一层 FFN / MoE</text>

      <!-- FFN / MoE -->
      <path d="M582 81 H618" class="edge"/>
      <rect x="622" y="34" width="224" height="94" class="box"/>
      <text x="734" y="57" text-anchor="middle" class="t-h">FFN / MoE 专家层</text>
      <rect x="638" y="68" width="192" height="46" class="box-w"/>
      <text x="734" y="88" text-anchor="middle" class="t-m" fill="var(--int4-fg,#92400e)">专家权重 W (占全模 90%+)</text>
      <text x="734" y="104" text-anchor="middle" class="t-s">压缩收益最大，首选 INT4</text>

      <!-- Bottom takeaway -->
      <text x="12" y="182" class="t-s">W4A8 含义：权重 W 离线存 4-bit</text>
      <text x="446" y="182" class="t-s">激活 A 在算矩阵乘前动态量化成 8-bit · KV Cache 精度单独配置</text>
    </svg>
  </div>
</div>

#### 为什么要量化？算清显存与速度两笔账

大模型推理分为两个截然不同的阶段，量化对它们的帮助各不相同：

1. **Prefill 阶段（读入整段提示词，决定首字延迟 TTFT）**：一次并行处理成百上千个输入 token，属于**计算密集型（Compute-Bound）**。此时只有把权重和激活都量化到低比特（如 `W8A8`、`W4A8`）并命中硬件低比特矩阵乘单元，才能显著加速。
2. **Decode 阶段（逐字往外吐答案，决定每字延迟 TPOT）**：每吐出 1 个新字，计算量很小，但显卡必须把整批激活的权重从显存（HBM）搬运到计算核心里读一遍，属于**显存带宽受限（Memory-Bandwidth Bound）**。把权重从 16-bit 压到 4-bit，需要搬运的数据量直降近 4 倍，同时腾出巨量显存给 KV Cache 支持更长上下文与更高并发。

下面按“每参数字节数（含约 2%～3% scale 与保留层开销）”算一笔直观的纯权重显存账：

| 模型规模参考 | BF16 (16-bit) 纯权重 | W8A8 (8-bit) 纯权重 | 混合 W4A8（94% 专家 4-bit + 其余 8-bit） | 相对 BF16 体积 |
| --- | --- | --- | --- | --- |
| **70B 稠密模型** | ~140 GB | ~74 GB | ~40 GB（整网 4-bit 估算） | ~29% |
| **~397B 大 MoE**（如 Qwen3.5） | ~794 GB | ~417 GB | **~232 GB** | ~29% |
| **~671B 大 MoE**（如 DeepSeek-V3） | ~1,342 GB | ~704 GB | **~388 GB** | ~29% |

> 实际部署卡数除纯权重外，还须为 KV Cache 池和运行时激活缓冲预留显存。例如 671B BF16 模型单是权重就需要超过 20 张 64GB 显存卡，而压成混合 W4A8 后 8 卡即可轻松装载并留出充足 KV 空间。

---

### 1.2 整数量化怎么算？对称、非对称与裁剪搜索

理解量化公式最好的办法，是先用三个最简单的数 `[-1, 0, 4]` 手算一遍，把它们压缩进 **4 位整数**（4 个二进制位一共只能表示 16 个不同的整数）：

- **方法一：对称量化（以 0 为中心，码值用 `[-7, 7]`）**
  1. **找步长（scale `s`）**：看这组数离 0 最远的是 `4`，正侧最大整数刻度是 `7`，所以每格步长 `s = 4 / 7 ≈ 0.5714`。
  2. **除以步长并四舍五入取整**：`-1 / 0.5714 ≈ -1.75 → -2`；`0 → 0`；`4 / 0.5714 = 7 → 7`。这种直接就近取整的做法称为 **RTN（Round to Nearest）**。
  3. **用的时候乘回步长（反量化）**：`-2 × 0.5714 ≈ -1.143`、`0`、`4`。可以看到 `-1` 产生了 `0.143` 的误差，而且负半轴 `[-7, -3]` 的整数刻度完全没用到。
- **方法二：非对称量化（把 `[0, 15]` 全部铺在 `[-1, 4]` 区间上）**
  1. **找步长 `s`**：总跨度 `4 - (-1) = 5`，分给 15 个间隔，每格步长 `s = 5 / 15 = 1/3`。
  2. **定零点（zero-point `z`）**：看看浮点 `0` 落在第几格——距离最小值 `-1` 有 3 格，所以零点 `z = 3`。
  3. **映射与还原**：`[-1, 0, 4]` 精准映射到 `[0, 3, 15]`，反量化 `(q - z) × s` 得到精确的 `[-1, 0, 4]`，零误差！

把上面的手算过程写成通用数学公式，就是标准的**整数仿射量化**：

<div class="formula-card">
  <div class="formula-body">
    $$q = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = (q - z)\cdot s$$
  </div>
  <div class="formula-foot">
    <span><strong>对称量化：</strong> \(z = 0\)，常用 \(s = \frac{\max(|x|)}{q_{\max}}\)（INT8 取 \(127\)，INT4 取 \(7\)），矩阵乘中无零点交叉项，计算最快。</span>
    <span><strong>非对称量化：</strong> \(s = \frac{x_{\max} - x_{\min}}{q_{\max} - q_{\min}}\)，\(z = \mathrm{clip}\!\left(\mathrm{round}\!\left(q_{\min} - \frac{x_{\min}}{s}\right), q_{\min}, q_{\max}\right)\)，更贴合偏态分布，但需算子显式支持零点补偿。</span>
  </div>
</div>

> 大模型权重大多近似以 `0` 为中心对称分布，且对称量化在硬件矩阵乘中省去了零点交叉项 `z · Σaᵢ`，因此本仓 W8A8 / W4A8 权重绝大多数采用**对称量化**。[整数仿射量化论文](https://arxiv.org/abs/1712.05877)

#### 舍入误差 vs 裁剪误差：为什么“适当截断极值”反而更准？

可以把量化想象成**给夜景拍照定曝光**：如果画面里绝大多数物体亮度在 `0～1`，偏偏角落有一盏亮度为 `10` 的路灯。若强行把标尺拉到 `10`（纯 `absmax` RTN），标尺刻度会变得极粗，所有普通物体都会糊成一团（**舍入误差**暴增）。相反，如果我们把标尺主动缩到 `r · absmax`（比如 `r = 0.85`），虽然那盏路灯会过曝截断（引入少量**裁剪误差**），但整张画面的平均误差（MSE）却大幅下降。

仓库中 **MiniMax-M3.1** 的 [`quantize_minimax_m31_native.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py) 正是这一思想的典型落地：在 FP64 下对 17 个裁剪比例（`0.98 → 0.40`）逐通道搜索最小 MSE，再执行两轮最小二乘闭式精修：

<div class="formula-card">
  <div class="formula-body">
    $$s^* = \arg\min_{s} \sum_{i} (q_i \cdot s - w_i)^2 = \frac{\sum_{i} w_i \, q_i}{\sum_{i} q_i^2}$$
  </div>
  <div class="formula-foot">
    <span>先固定搜索得到的整数码 \(q_i\) 求最优步长 \(s^*\)，再重算 \(q_i\) 迭代两轮；用 FP64 保证 CPU 与 HCU 跨设备数值一致。</span>
  </div>
</div>

<div class="callout">
  <div class="callout-title">工程细节 · Scale 落盘前预舍入（GLM-5.3）</div>
  <p>如果离线脚本先用 <code>FP32 scale</code> 量化权重，写盘时再转成 <code>BF16 scale</code>，线上反量化读到的是舍入后的 <code>BF16</code> 值，两者并不一致。<code>quantize_glm5_3_int4_channel.py</code> 在量化权重之前即先把 <code>scale</code> 舍入到 <code>BF16</code>，确保离线与线上位级完全对齐。</p>
</div>

---

### 1.3 整数与浮点格式全景：BF16、FP8、INT8、INT4、MXFP4、NVFP4

初学者常问：**同样是 8 位或 4 位，INT8 和 FP8、INT4 和 FP4 到底有什么区别？**

- **整数（INT8 / INT4）是“等距标尺”**：相邻两个可表示数字的间隔全程相等。实现简单、硬件通用性强，但如果数据里偶尔出现极大值，等距标尺很难兼顾大数和小数。
- **浮点数（BF16 / FP8 / FP4）是“变速标尺”**：由 `符号位 S + 指数位 E（管数量级范围）+ 尾数位 M（管局部精度）` 组成。它在 `0` 附近刻度非常密集，离 `0` 越远刻度越疏——例如 4 位浮点 **E2M1** 的正数刻度是 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`。因为神经网络权重大多集中在 `0` 附近、少数分布在尾部，非均匀浮点往往比同位宽整数更贴合权重分布，但需要对应硬件或解码逻辑支持。

| 数据格式 | 数值编码结构 | 典型 Scale 编码与粒度 | 在本仓常见角色 |
| --- | --- | --- | --- |
| <span class="badge badge-bf16">BF16</span> | `1S + 8E + 7M`（范围同 FP32，精度略低于 FP16） | 无 | 浮点基线、Norm、Router、LM Head 等保留层 |
| <span class="badge badge-fp8">FP8 E4M3FN</span> | `1S + 4E + 3M`，最大值 `448`，无 Inf | 源常用二维块 `128×128` 或 `32×32 (ue8m0)`；目标常用 Per-channel | DeepSeek-V3/V4.1、GLM-5.3-Flash、MiMo 源或目标 |
| <span class="badge badge-int8">INT8</span> | 有符号等距整数 `[-127, 127]` | Per-output-channel FP32 `weight_scale [N, 1]` | 共享专家、Dense MLP、指定 Attention 投影 |
| <span class="badge badge-fp4">MXFP4</span> | 4-bit 浮点 **E2M1**，每 2 个值打包进 1 字节 `uint8`（低 4 位在前） | 每 32 个元素共享 1 字节 **E8M0** 纯指数（<code>s = 2<sup>val−127</sup></code>） | DeepSeek-V4.1、Kimi-K3、MiMo-V2.6 源专家；MiniMax H3 目标 |
| <span class="badge badge-fp4">NVFP4</span> | 4-bit 浮点 **E2M1**，打包进 `uint8` | 双层缩放：每 16 元素 1 个 FP8 E4M3 scale + 整张量 FP32 global scale | MiniMax-M3.1、Qwen3.8 源专家（4 个关联键名后缀） |
| <span class="badge badge-int4">INT4 契约 A</span> | **compressed-tensors (`pack-quantized`)**：`q ∈ [-8,7]` 加偏置 `+8` 转无符号，**8 个值打入 1 个 `int32`** | `s = absmax / 7`（`bf16`/`fp32`）；含 `.weight_packed` / `.weight_scale` / `.weight_shape` | GLM-5.3 / Flash、DeepSeek-V4.1、Hy4、MiMo-V2.6 RTN |
| <span class="badge badge-int4">INT4 契约 B</span> | **SlimQuant (`nibble-pair`)**：`(q_even << 4) | q_odd`，**2 个值打入 1 个 `int8`** | **<code>s = (absmax / 7) / 16</code>**（FP32），`/16` 抵消算子解包到 INT8 高 4 位的 `×16` | `slimquant_ptq`、Kimi-K3、MiniMax-M3.1、Qwen3.8 混合版 |

> **为什么 INT4 要“打包”？** PyTorch 与常规硬件最小存储单位是 1 字节（8-bit），没有原生 4-bit 张量类型，所以必须把 2 个 4-bit 塞进 1 个 `int8`（SlimQuant），或者把 8 个 4-bit 塞进 1 个 `int32`（compressed-tensors）。判断量化方式时不能只看文件里存的 `uint8`/`int32`，而必须核对打包契约与解包规则。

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
      <text x="338" y="82" class="sub">+ 每32元素共享 E8M0: s=2^(val-127) · E2M1={±0,0.5,1,1.5,2,3,4,6}</text>

      <line x1="8" y1="104" x2="852" y2="104" stroke="var(--border,#e5e7eb)"/>

      <text x="8" y="128" class="lbl">2. INT4 契约 A：compressed-tensors pack-quantized（int32 8-in-1，升序 nibble，+8 偏置）</text>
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
      <text x="116" y="182" class="sub">键名：.weight_packed (int32) + .weight_scale (s = absmax/7) + .weight_shape (int64) · 有效零点仍为 0</text>

      <line x1="8" y1="198" x2="852" y2="198" stroke="var(--border,#e5e7eb)"/>

      <text x="8" y="222" class="lbl">3. INT4 契约 B：SlimQuant nibble-pair（int8 2-in-1，偶数 K 在高 4 位，scale 预除 16）</text>
      <text x="8" y="250" class="sub">int8 [N, K/2]</text>
      <g transform="translate(116,234)">
        <rect x="0"   y="0" width="164" height="26" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border-strong,#d1d5db)"/><text x="82"  y="17" class="bit" fill="var(--int8-fg,#0f766e)">bits 7..4 : q_even &amp; 0xF</text>
        <rect x="170" y="0" width="164" height="26" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border,#e5e7eb)"/><text x="252" y="17" class="bit" fill="var(--int8-fg,#0f766e)">bits 3..0 : q_odd &amp; 0xF</text>
        <rect x="348" y="0" width="329" height="26" rx="4" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border-strong,#d1d5db)"/><text x="512" y="17" class="bit" fill="var(--text-1,#18181b)">weight_scale = (absmax / 7) / 16</text>
      </g>
      <text x="116" y="276" class="sub">键名：.weight (int8 [N, K/2]) + .weight_scale (fp32 [N, 1]) · 混用契约 A/B 会导致解包错位或缩放差 16 倍</text>
    </svg>
  </div>
</div>

<div class="callout danger">
  <div class="callout-title">高频陷阱 · MXFP4 E8M0 解码不可重复减 2</div>
  <p><code>kimi_k3_mxfp4_to_int4.py</code> 源码专门提醒：MXFP4 存储的 E8M0 字节已直接代表反量化指数 \(s = 2^{\text{val} - 127}\)。FP4 范围对齐只在源权重生成 scale 时执行一次，离线解码还原 FP32 时若再减 2，会导致权重整体缩小 4 倍。</p>
</div>

---

### 1.4 量化粒度、静态/动态与常见方案

**量化粒度（Granularity）**解决的是“**多少个数字共用同一把 scale 标尺**”的问题。标尺分得越细，精度越高，但额外存储和读取 scale 的开销也越大：

| 粒度 | 通俗理解（谁共用一把尺子） | 精度与工程权衡 |
| --- | --- | --- |
| **Per-tensor（逐张量）** | 整张大矩阵共用 1 把尺子 | 额外元数据最少，但哪怕 1 个异常值也会拉坏整张矩阵的精度（PLE ngram 表有时采用此粒度）。 |
| **Per-channel（逐通道）** | 权重 `[输出通道, 输入通道]` 每一行各配 1 把尺子 | **海光 W8A8 / W4A8 最常用粒度**。不同输出神经元互不干扰，且最容易融合进矩阵乘后处理。 |
| **Per-group（逐组）** | 把每一行再切成每 128 或 32 个数一小段，每段 1 把尺子 | 局部自适应更强、精度更高（常见于 W4A16 或部分 W4A8），但 scale 数量与算子约束增加。 |
| **Per-block（逐块）** | 把二维矩阵切成 `128×128` 或 `32×32` 的小方格，每格 1 把尺子 | DeepSeek 与 GLM-5.3-Flash 官方 FP8/FP4 源权重常用。转 channel 时须先还原浮点再重算。 |
| **Per-token（逐词元）** | 推理时每个输入 token 实时现场量 1 把尺子 | 动态激活量化标配，互不影响不同 token 间的数值波动；须关注求 max 是否与上游算子融合。 |

**常见 W/A 精度组合与静态/动态概念：**

- **静态（Static）**指 scale 提前算好固定存盘（权重量化都是静态的；激活也可以用样本提前估算固定 scale）。
- **动态（Dynamic）**指推理时按当前实际输入的激活向量现场求 scale（如逐 token 动态 INT8）。动态比静态精度更稳，代价是增加一点在线求 max 与转换耗时。

| 方案 | 权重 `W` | 运行时激活 `A` | 一句话定位 |
| --- | --- | --- | --- |
| <span class="badge badge-int4">INT4 W4A16</span> | 离线 INT4 权重 + scale | 保持 `BF16` / `FP16` | **只压权重**：省显存、加速 Decode 读权重；Prefill 仍按浮点算。 |
| <span class="badge badge-int4">INT4 W4A8</span> | 离线逐通道 INT4 + scale | 动态逐 token `INT8` | **本仓大 MoE 主力**：既有 4-bit 显存压缩，又能吃 INT8 矩阵算力。 |
| <span class="badge badge-int8">INT8 W8A8</span> | 离线逐通道 INT8 + scale | 动态或静态 `INT8` | **稳妥高精度低比特**：适合共享专家、Dense MLP、敏感 Attention 与通用模型。 |
| <span class="badge badge-fp8">FP8 W8A8</span> | 离线 FP8 E4M3 + scale | 动态或分块 `FP8` | 保留浮点动态范围，对离群值更宽容；需确认卡型原生支持 FP8 算子。 |
| <span class="badge badge-fp4">MXFP4 W4A4</span> | 4-bit E2M1 + E8M0 scale | MXFP4 激活 | 前沿低比特路径（如 MiniMax H3 扩散模型示例）。 |

> **如何读懂一句完整的量化描述？** 以“**逐输出通道、对称、RTN、INT4 W4A8**”为例，它其实只是把四个独立维度拼在一起：scale 粒度（逐输出通道）+ 零点规则（对称 `z=0`）+ 选值算法（直接取整 RTN）+ 权重与激活位宽（权重 INT4、激活 INT8）。

---

### 1.5 为什么会掉点？离群值、PTQ/QAT 与主流算法

按介入阶段分，量化有两条路线：**QAT（量化感知训练）**在模型训练阶段就模拟量化误差，精度上限高但训练成本极贵；**PTQ（训练后量化）**直接拿训练好的模型离线压缩，几分钟到几小时就能完成，是 `one-click-quant` 的核心路线。部分 PTQ 方法会拿几百条代表性文本跑一遍前向来观察激活分布，这批文本叫做**校准集（Calibration Dataset）**。

#### 为什么大模型量化常常“一压就掉点”？

研究者发现，大模型激活值里存在一种奇特的**激活离群值（Activation Outliers）**现象：在几千个隐藏维度里，绝大多数通道的数值都在 `[-1, 1]` 之间，但有极少数固定通道的数值高达 `50～100`！如果直接对整条向量做低比特量化，这几个“巨人通道”会把标尺 `scale` 撑大几十倍，导致其余 99% 的正常数值全被压扁成 `0`，模型输出瞬间胡言乱语。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>直观图解：激活离群值如何破坏量化，以及 SmoothQuant 如何“搬运难度”</strong>
    <span>左：激活有极高尖峰、权重平滑 → 右：等价缩放后两边都变得平缓易量化</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 186" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="离群值与 SmoothQuant 平滑迁移直觉示意图">
      <style>
        .tl{font:600 12px "Inter","PingFang SC",sans-serif;fill:var(--text-1,#18181b)}
        .ts{font:500 11px "Inter","PingFang SC",sans-serif;fill:var(--text-3,#71717a)}
      </style>
      <!-- Left: Before SmoothQuant -->
      <rect x="10" y="10" width="380" height="166" rx="7" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border,#e5e7eb)"/>
      <text x="26" y="32" class="tl">变换前：激活存在极端尖峰通道（极难量化）</text>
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
        <rect x="10"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="38"  y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="66"  y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="94"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="122" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="150" y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="178" y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="206" y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="234" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
      </g>

      <!-- Arrow -->
      <text x="430" y="86" text-anchor="middle" class="ts">等价缩放</text>
      <text x="430" y="104" text-anchor="middle" font-size="18" fill="var(--accent,#0d9488)">→</text>
      <text x="430" y="122" text-anchor="middle" class="ts">(X/s)(sW)</text>

      <!-- Right: After SmoothQuant -->
      <rect x="470" y="10" width="380" height="166" rx="7" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border,#e5e7eb)"/>
      <text x="486" y="32" class="tl">平滑后：激活尖峰削低、权重略抬高（两边皆好量化）</text>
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
      <text x="486" y="144" class="ts">权重 sW</text>
      <g transform="translate(546,120)">
        <line x1="0" y1="36" x2="285" y2="36" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="38"  y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="66"  y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="94"  y="12" width="16" height="24" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="122" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="150" y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="178" y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="206" y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
        <rect x="234" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="#d97706"/>
      </g>
    </svg>
  </div>
</div>

<div class="formula-card">
  <div class="formula-body">
    $$\text{SmoothQuant / AWQ：}\quad Y = X W = \bigl(X \cdot \mathrm{diag}(s)^{-1}\bigr)\bigl(\mathrm{diag}(s) \cdot W\bigr), \quad s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$$
    $$\text{QuaRot（正交旋转）：}\quad Y = X W = (X H)(H^{\top} W), \quad H^{\top} H = I$$
  </div>
  <div class="formula-foot">
    <span>这两种都是<strong>数学上完全等价</strong>的变换（乘积 \(XW\) 不变），但能把极难量化的离群尖峰提前消解掉，并直接吸收到离线权重里，推理时几乎零额外计算。</span>
  </div>
</div>

主流 PTQ 算法各有侧重，它们导出的是相同位宽，区别在于“如何更聪明地挑量化值”：

| 算法 | 一句话直觉 | 是否需校准集 | 仓库入口与适用时机 |
| --- | --- | --- | --- |
| **RTN / MSE 裁剪** | 确定步长后直接就近取整（或搜最优裁剪比例压低均方误差）。 | 否 | `model_free_ptq`、`slimquant_ptq` 与多数 `examples/` 脚本。**首选基线**，最快且省显存。 |
| **GPTQ** | 量化完矩阵第 1 列后，利用校准集算出的二阶曲率（<code>H<sup>−1</sup></code>）把误差立刻补偿给后面还没量化的列。 | 是 | `llmc_oneshot.py --alg gptq`、`utils/MoE-Quant/`。当 RTN 掉点超标时优先升级。[论文](https://arxiv.org/abs/2210.17323) |
| **AWQ / Flex AWQ-SSZ** | 用激活统计挑出最重要的 1% 显著通道，按比例放大其权重再量化以保护关键信息。 | 是（或代理统计） | `llmc_oneshot.py --alg awq`、`preprocess/` 中的 `flex_awq_ssz`。[论文](https://arxiv.org/abs/2306.00978) |
| **SmoothQuant / Flex Smooth** | 按迁移系数 `α` 把“激活尖峰”缩小、对应权重放大，把激活量化难度平滑地分摊给权重。 | 是（或采集 `acts.pt`） | `preprocess/` 中的 `flex_smooth_quant`、MiniMax DSpark、Kimi-K3 混合版。[论文](https://arxiv.org/abs/2211.10438) |
| **QuaRot** | 乘以正交 Hadamard 旋转矩阵 `H`，像摇匀水杯一样把集中在单个通道里的离群能量摊平到所有通道。 | 否 | `main.py --alg preprocess --transforms quarot,...`（输出仍为浮点目录）。[论文](https://arxiv.org/abs/2404.00456) |

#### 为什么现实工程几乎全是“混合精度”而不是一刀切？

如果把一个模型拆开看，各层对误差的敏感度天差地别：
- **MoE 路由专家（占比 90%+）**：体量最大、每次前向只激活少数几个，最耐压，是 **INT4** 的首选目标；
- **共享专家、Dense MLP 与大部分 Attention 投影**：占比不到 10%，压成 **INT8 / FP8** 既有加速又很稳健；
- **敏感关键小权重（占比不足 1%～3%）**：如 **MoE 路由器（Router）**（算错选错专家整层跑偏）、**词嵌入 Embedding / 输出头 LM Head**（文字进出口）、**各类归一化 Norm**、以及特定注意力投影（如 `kv_b_proj`），保留 **BF16** 几乎不费显存却能牢牢守住模型智商。

理解了这一整套原理后，下面正式进入海光 `one-click-quant` 工具链，看看这些原理在真实大模型的源码里是如何一步步落地的。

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
