---
layout: notes
title: 海光 one-click-quant 技术笔记
---

# 海光 one-click-quant 架构、模型量化与推理优化

2026-11-30 · 源码基线 `HYGON-AI/one-click-quant:main@9171d1f`

<span class="section-anchor" id="principles"></span>

## 1. 量化原理

### 1.1 对称量化与非对称量化

整数量化将浮点值映射到有限的整数码值。**scale** `s` 是相邻整数码值之间的浮点间隔，**零点** `z` 是浮点数 0 对应的整数码值。反量化得到原值的近似值。

```text
量化：     q = clip(round(x / s) + z, qmin, qmax)
反量化：   x_hat = (q - z) × s
```

- **对称量化**以浮点 0 为中心，常见有符号表示的零点为 0。一种常用方法是将这一组数的最大绝对值除以正侧量化上限得到 scale，再把缩放后的值取到最近的整数。这种取整方法称为 **RTN（Round to Nearest）**。例如，对称 INT8 可使用 `[-127, 127]`，INT4 的正侧上限为 7，负侧裁剪范围以脚本实现为准。
- **非对称量化**允许零点偏移。典型 min/max 实现使用 `s = (xmax - xmin) / (qmax - qmin)`，再将 `round(qmin - xmin / s)` 裁剪到整数范围作为零点。它可以更加充分地利用偏向某一侧的数据区间，需要加载器和算子支持对应的零点表示。[整数仿射量化](https://arxiv.org/abs/1712.05877)

以 `[-1, 0, 4]` 为例，对称 INT4 取 `s = 4/7`、`z = 0`，-1 量化为 -2，反量化约为 -1.14。若用非对称 4 位整数 `[0, 15]`，则 `s = 1/3`、`z = 3`，三个值分别映射到 `[0, 3, 15]`，反量化可恢复这组示例值。实际误差取决于整组数据的分布和裁剪范围。

**存储布局需单独核对。** 某些脚本把有符号 INT4 加一个固定偏置再写入无符号 nibble，以便打包。解包时扣回偏置，底层量化仍可以是对称的。判断量化方式时，以 scale、有效零点和解码规则为准。

### 1.2 量化粒度

| 粒度 | scale 共享范围 | 对权重或激活的影响 |
| --- | --- | --- |
| Per-tensor | 整个张量共用一组参数 | 元数据少。少量离群值可能放大整个张量的步长。 |
| Per-channel | 权重矩阵 `[输出通道, 输入通道]` 通常每个输出通道一组参数 | 各输出通道可使用不同范围。读代码时核对实际归约轴。 |
| Per-group | 一个输出通道沿输入维度切成若干组，每组单独确定范围 | 同一行的局部范围可单独适配，scale 数量和算子布局约束相应增加。 |
| Per-block | 按规定的块形状共享 scale。例如二维权重按行、列分块 | 解码依赖块大小、轴顺序和 scale 编码。最后一块可以不足整块。 |
| Per-token | 每个 token 的激活向量有独立 scale | 常用于动态激活量化，需要计入运行时求 scale 和转换开销。 |

源格式和目标格式的 scale 各自独立。将 **block FP8 转成 channel INT8** 时，先用源块 scale 还原近似浮点权重，再按目标输出通道计算新 scale。源 FP8 和 FP4 码值还需按具体浮点编码解释。它们与 INT8、INT4 的定步长整数网格有不同的数值含义。[分块权重转通道权重的模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/w8a8_block_cast_channel.py)

### 1.3 权重、激活与 scale 计算时机

`W` 表示权重，`A` 表示激活。位宽之外，还需要确认是 INT 还是 FP。

| 方案 | 权重 | 进入目标算子的激活 |
| --- | --- | --- |
| INT4 W4A16 | 离线生成 INT4 权重及 scale | BF16/FP16 |
| INT4 W4A8 | 离线生成 INT4 权重及 scale | 本仓常见实现为动态逐 token INT8 |
| INT8 W8A8 | 离线生成 INT8 权重及 scale | INT8，具体粒度和动态策略由方案决定 |
| FP8 W8A8 | 离线生成 FP8 权重及 scale | FP8，具体数据类型与粒度由方案决定 |

**静态**表示 scale 提前计算并固定，权重量化通常采用这种方式。静态激活量化也可以通过校准样本预先估计 scale。**动态**表示推理时按当前输入计算 scale，例如逐 token INT8。是否动态与是否对称属于独立配置。KV cache 的精度也需要单独登记。

### 1.4 量化算法与校准

这些算法的区别在于如何选择或改善量化后的数值。它们可以导出相同位宽，实际误差、scale 粒度和算子适配情况仍需分别核对。

| 方法 | 原理 | 输入数据与验证重点 |
| --- | --- | --- |
| **RTN（Round to Nearest，取最近整数）** | 确定 scale 后直接取最近整数码值。最大绝对值（max-abs）是常见的 scale 选法。 | 直接处理权重通常不需校准数据。检查离群值、裁剪范围和敏感层。 |
| **GPTQ** | 利用校准输入估计近似二阶信息，量化时补偿对层输出影响较大的误差。 | 需要代表性校准样本。固定目标格式后与 RTN 比较精度，并验证打包路径。 [GPTQ 论文](https://arxiv.org/abs/2210.17323) |
| **AWQ** | 用激活统计识别重要通道，通过等价缩放调节权重量化误差。 | 检查校准分布、缩放折叠方式和目标权重格式。 [AWQ 论文](https://arxiv.org/abs/2306.00978) |
| **SmoothQuant** | 在激活与相邻权重之间进行等价缩放，将部分激活量化难度转移到权重。 | 适用于激活离群值明显的场景。验证变换后的浮点输出，再验证 W8A8 结果。 [SmoothQuant 论文](https://arxiv.org/abs/2211.10438) |

例如，“**逐输出通道、对称、RTN、INT4 W4A8**”分别描述 scale 共享范围、零点表示、权重量化算法，以及权重和激活的目标精度。后续模型对照沿用这些维度。

<span class="section-anchor" id="repository"></span>

## 2. 仓库结构与执行路径

研究范围包括该提交中 `examples/` 的七个模型族、`preprocess/` 示例和根入口注册的模板。源码用于核对脚本的默认行为和条件分支，模型卡用于核对公开产物的配置。候选优化方案以目标环境的对照实验为验收依据。[固定源码快照](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49)

### 2.1 模块职责

| 位置 | 职责 | 适用场景 |
| --- | --- | --- |
| [`main.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/main.py) | 解析参数、识别架构与模型签名、选择执行路径。也提供 `--analysis` 和 `--lm-eval` 入口。 | 核对命令行参数与执行分支。 |
| [`templates/quant_templates.yaml`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/quant_templates.yaml) | 按架构、hidden size、层数和 scheme 注册转换脚本或 `ignore` 参数。 | 注册架构级量化配置或核对排除层。 |
| [`llmc_oneshot.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/llmc_oneshot.py) | 通用 LLM Compressor 路径，构建 recipe，根据算法和配置决定是否加载校准集。 | 适用于 Transformers 可加载模型的通用 PTQ、GPTQ 和 AWQ。 |
| [`templates/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates) | 包含 `model_free_ptq`、`slimquant_ptq`、FP8 转 BF16、FP8 block 转 channel 等实现。 | 流式转换、专用格式导出和通用路径之外的转换需求。 |
| [`examples/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples) | 按模型组织专用脚本。包括选层、专家拆分、scale 解码、权重重打包和输出索引。 | 模型专用布局的转换与复用已有示例。 |
| [`preprocess/`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/preprocess.md) | 通过 adapter 和 YAML 描述 QuaRot、Flex Smooth、Flex AWQ-SSZ 等变换，输出供后续量化使用的浮点 checkpoint。 | 量化前的离群值与激活敏感性处理。 |
| [`utils/MoE-Quant/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/utils/MoE-Quant) | 面向 MoE 的校准 GPTQ 路径，量化后另做打包。示例涵盖 W4A16/W4A8，实际命令以模型 recipe 为准。 | RTN 精度低于目标，或公开示例指定校准 GPTQ。 |
| [`docs/precision-tuning.md`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/precision-tuning.md) | 给出离群值、静态权重 MSE、激活敏感性和 Fisher 对角分析的用法。 | 定位需要保留或提高精度的模块。 |

`main.py` 优先处理评测、分析和预处理入口，其余请求读取模型配置并查询模板。显式选择 `model_free_ptq` 或 `slimquant_ptq` 时执行对应模板。其他请求优先使用匹配的模型脚本，未匹配时调用 `llmc_oneshot`。同一 scheme 存在专用模板时，`--alg gptq` 可能仍进入模型脚本。以运行日志中的 `matched template` 或 `running generic quant` 确认执行分支。

根入口注册的模型和转换包括 Qwen2.5 小模型的 FP8 忽略规则、Qwen3-1.7B W8A8、DeepSeek-V3 FP8 block→INT8/FP8 channel、Qwen3.5 MoE BF16→INT8 channel、MiniMax M2.5/M2.7 FP8 忽略规则、Kimi K2.5 W4→INT8/FP8，以及通配的 FP8→BF16 转换。

### 2.2 量化配置与部署兼容性

| 配置维度 | 核对内容 |
| --- | --- |
| 源权重的真实格式 | BF16/FP16、FP8 block、MXFP4、NVFP4。读配置和 safetensors header，确认真实 dtype 和 scale 的键名、形状、编码。 |
| 目标权重与激活 | INT4 W4A8、INT4 W4A16、INT8 W8A8、FP8 W8A8。W8A8 需明确区分 INT8 与 FP8。 |
| scale 粒度及量化方式 | 每输出通道、每组、每块、每张量。另记录对称方式、RTN、裁剪搜索、GPTQ 或平滑等。 |
| 量化范围 | 分别记录主干 routed experts、shared experts、普通 MLP、Attention、Indexer、MTP/DSpark、Embedding/LM Head 和视觉分支的目标精度。 |
| 输出格式 | 记录配置 schema、scale dtype、整数打包、模块名、融合前后的 layout。两套 INT4 格式可能分别用 int32 存 8 个值、用 int8 存 2 个值。 |
| 引擎实际运行路径 | 核对精确版本上的 loader、部署 kernel、TP/EP 后的 shape、融合、Graph、回退和 MTP 接受率。 |

GLM-5.3 和公开的 Kimi-K3 混合方案均采用逐通道对称量化。GLM 示例直接使用 RTN，Kimi 模型卡还列有 AWQ SSZ 和 SmoothQuant。导出流程、权重兼容性和推理性能需分别核对。[GLM-5.3 W4A8 模型卡](https://www.modelscope.cn/models/hygon/GLM-5.3-Channel-INT4-w4a8) · [Kimi-K3 混合量化模型卡](https://modelscope.cn/models/hygon/Kimi-K3-Channel-W4A8-INT4-W8A8-INT8)

<span class="section-anchor" id="model-quantization"></span>

## 3. 公开模型量化方案

表中转换示例来自仓库源码，模型发布方案来自对应模型卡。同一模型族的不同尺寸和 checkpoint 版本可能使用不同脚本。

| 模型族或版本 | 公开方案和选层 | 阅读入口 |
| --- | --- | --- |
| **GLM-5.3** | FP8 W8A8、INT8 W8A8、RTN INT4 W4A8、MoE-Quant GPTQ W4A16。W4A8 主干路由专家是 INT4，可用 `--mtp-int4` 将 MTP 路由专家一并量化为 INT4。共享专家、前几层 Dense MLP、指定 MLA/Indexer 是 INT8，`kv_b_proj`、路由器和 LM Head 等保留较高精度。GPTQ W4A16 示例对专家量化，量化与权重打包分步执行。 | [GLM 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm) |
| **GLM-5.3-Flash** | 有 FP8 转换脚本、INT8 W8A8、INT4 W4A8、GPTQ W4A16。混合精度脚本支持通过参数启用线性注意力、KDA Q/K/V/O 和 Indexer 的 INT8，并可独立选择 MTP INT4。Flash 的选层包含 KDA，需按该版本的结构核对。 | [GLM-Flash 命令及选项](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm/README.md) |
| **DeepSeek-V3 系列** | 注册了 FP8 block→INT8 channel 和 FP8 block→FP8 channel 模板。另外有独立预处理 recipe。 | [模板注册](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/quant_templates.yaml) · [DeepSeek-V3 预处理](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/preprocess.md) |
| **DeepSeek-V4-Pro-0813、V4.1-Flash / 1017** | Pro 有 channel FP8 W8A8 和混合 INT4 W4A8；Flash 目录同时有 FP8 channel、INT8 channel、W4A16/W4A8 专用脚本。Flash 的混合示例把 FP4/FP8 源权重解码后重编，支持单独调整 MTP、压缩器相关投影和 LM Head。1017 有独立 FP8 示例命令。 | [DeepSeek 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/deepseek) |
| **Hy4、Hy4-Preview、Hy4-Flash** | 有 channel FP8 和 INT4 混合路线。Hy4 的 BF16 脚本默认压主干路由专家，可另开共享专家、MLA 或 DFly 的 INT8。Preview 脚本从 MXFP8 读取，并可把主干专家或 MTP 专家提高到 INT8。Flash 的 DFly 提供 INT4/INT8/BF16 选择。源码记录了线性门控量化可能触发融合路径回退的限制。 | [Hy4 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/hy4) |
| **Kimi K2.5、Kimi-K3** | K2.5 在模板中有 W4→INT8/FP8 channel。K3 有专用 MXFP4 专家→对称 INT4 重编码脚本，也有 FP8 动态量化脚本。另有公开的 K3 混合发布模型，模型卡记录 ModelSlim、Flex AWQ SSZ 与 Flex SmoothQuant。两者各有独立配置和导出契约。 | [Kimi 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi) · [K3 混合模型卡](https://modelscope.cn/models/hygon/Kimi-K3-Channel-W4A8-INT4-W8A8-INT8) |
| **MiMo-V2/V2.5/V2.6** | 目录中有 BF16→channel 和 block FP8→channel 转换脚本。V2.6-Flash-RL 的 RTN 版按源 dtype 处理，MXFP4→INT4、FP8→INT8，已有 BF16/FP32 张量保留。V2.6 的校准 GPTQ 示例从 README 指定的 `moe-quant-v2` 分支运行，同样导出 W4A8。 | [MiMo 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/mimo) |
| **MiniMax-M2.5、M3.1、H3** | M2.5 有 INT8 W8A8 示例，根模板另定义了 M2.5/M2.7 的 FP8 排除层。M3.1 主模型 W4A8 的 INT4 方案包含权重 MSE 搜索；DSpark 草稿可以单独导出 FP8、直接 INT8 或采集激活后做 Smooth INT8。H3 示例是 MXFP4 W4A4。 | [MiniMax 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax) |
| **Qwen3.5-397B、Qwen3.8-Flash-Next** | Qwen3.5 示例有 channel FP8 / INT8 W8A8。Qwen3.8 有 FP8、NVFP4→MXFP4、专家 W4A16/W4A8 及分阶段混合量化。混合量化分阶段处理主网专家、指定 QKV、共享专家和线性注意力投影。PLE ngram 与 MTP 各有可选转换步骤，仓库还提供预处理配置。 | [Qwen 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/qwen) |

<span class="section-anchor" id="architecture"></span>

### 3.1 模型架构与量化边界

本节以公开 checkpoint 的配置和模型说明为架构依据，以所固定的仓库提交为转换依据。层数指文本主干，除非另行注明。参数名和数量仅适用于链接中的 checkpoint。开发脚本支持的布局、发布模型采用的配置和推理引擎运行时布局分别核对。

<figure class="figure">
  <iframe id="model-diagram" title="模型架构与量化路径交互图" src="./architecture/?embed=1" loading="lazy"></iframe>
  <figcaption><a href="./architecture/">打开独立图解 ↗</a></figcaption>
</figure>

#### GLM-5.3 与 GLM-5.3-Flash

<a class="model-link" data-diagram-model href="./architecture/?model=GLM-5.3">查看 GLM-5.3 架构图 ↑</a>

**GLM-5.3 主干**有 78 层，前 3 层为 Dense MLP，其余层为 MoE。每个 MoE 层有 256 个路由专家，每 token 选 8 个。注意力采用 MLA 与 DSA，MLA 负责低秩 KV 表示，DSA 的 indexer 负责候选位置选择。MTP 在主干之外有 1 层，checkpoint 的层编号继续接在主干后面，推理时可映射到独立模块。[GLM-5.3 配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

**GLM-5.3-Flash** 是多模态变体，45 层文本主干中包含 34 层线性注意力、11 层 DSA 稀疏注意力，路由专家为 288 选 8。转换脚本因此需要分别识别两种注意力：稀疏注意力的 MLA 投影及 Indexer，线性注意力的 KDA Q/K/V/O。W4A8 示例压主干路由专家，指定投影及共享专家采用 INT8；线性注意力中的门控、卷积、状态参数以及视觉分支保留。MTP 的路由专家位宽可单独改变。[GLM-5.3-Flash 模型配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json) · [Flash 权重分类和转换](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm/quantize_glm5_3_flash_int4_channel.py)

**量化边界。** 这里的 INT4 目标主要是专家的 Gate、Up 和 Down 三个权重。MLA/DSA 和 KDA 是不同模块，需分别匹配权重字段。Attention 投影的权重量化、注意力算子所用激活精度、KV 或递归状态的存储精度也应分别登记。

#### DeepSeek-V3、DeepSeek-V4 与 DeepSeek-V4.1-Flash

<a class="model-link" data-diagram-model href="./architecture/?model=DeepSeek-V4.1-Flash">查看 DeepSeek-V4.1-Flash 架构图 ↑</a>

**DeepSeek-V3** 为 61 层 MLA/MoE 主干，前三层是 Dense MLP，路由专家为 256 选 8，并有独立 MTP 权重。仓库为该架构注册 FP8 block 转 INT8/FP8 channel。每层的保留策略由模块范围决定；选中的权重按源块 scale 解码后重新计算通道 scale。仓库另有 DeepSeek-V3 的预处理配置。[DeepSeek-V3 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) · [模型模板和预处理](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/preprocess.md)

**DeepSeek-V4 系列**保留 MoE，并将长上下文注意力拆成稀疏与重压缩路径。**V4-Pro-0813** 有 61 个主干层，专家为 384 选 6，仓库提供专用的 channel FP8 和混合 INT4 两种入口。**V4.1-Flash** 的公开配置有 40 个主干层，专家同为 384 选 6。公开模型说明还列出 CSA2 的 Full、Reindex、Reuse 模式、Engram 条件记忆以及 DSpark 草稿。量化范围需区分独立计算的投影和跨层共享的 KV 或索引。[DeepSeek-V4 模型卡](https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf) · [V4-Pro-0813 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/main/config.json) · [DeepSeek-V4.1-Flash 说明与配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

**量化边界。** V4.1-Flash 示例把主干原生 FP4 路由专家重编码为 INT4，把选中的 FP8 线性权重按组转 INT8。其中 `wq_a/wkv` 要核对融合加载，Indexer 投影需复核稀疏位置选择，`wo_a` 涉及独立计算路径，Engram 表与 Engram 投影分别处理。草稿层在引擎中可注册到主干层编号之后，输出配置必须覆盖该映射。[V4.1-Flash 转换源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/deepseek/quantize_deepseek_v4_1_flash_mixed_int4_int8.py)

#### Hy4、Hy4-Preview 与 Hy4-Flash

<a class="model-link" data-diagram-model href="./architecture/?model=Hy4">查看 Hy4 架构图 ↑</a>

**Hy4** 的公开说明列出 1 层 Dense 和 77 层 MoE，采用门控 MLA/DSA、残差 Hyper-Connections、视觉编码器与 DFly2 草稿。**Hy4-Flash** 的文本主干为 1 层 Dense 加 41 层 MoE，稀疏注意力与滑窗注意力交错，另有 Engram 和 DFly2。DFly2 重用主模型的 KV 和稀疏索引。仓库中的 **Hy4-Preview** 转换入口读取另一种 MXFP8 checkpoint，并显式给 MTP 专家留了单独档位。[Hy4 架构说明](https://github.com/Tencent-Hunyuan/Hy4) · [Hy4-Flash 架构说明](https://github.com/Tencent-Hunyuan/Hy4-flash) · [Hy4 转换示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/hy4)

**量化边界。** BF16 专家输入是融合的三维张量，典型为 `gate_up_proj[E, 2I, H]` 和 `down_proj[E, H, I]`。转换脚本拆出每个专家的二维权重，再写成目标加载器识别的键名。主网专家的 INT4、共享专家的 INT8、门控和 DFly 的精度分别控制。Attention 层的 `linear_gate` 与 MoE 的路由器 `mlp.gate` 是两个模块。前者改变 dtype 可能影响 gated-MLA 融合，后者决定专家选择。

#### Kimi K2.5 与 Kimi-K3

<a class="model-link" data-diagram-model href="./architecture/?model=Kimi-K3">查看 Kimi-K3 架构图 ↑</a>

**Kimi K2.5** 文本配置为 61 层，前 1 层 Dense，路由专家为 384 选 8，另有共享专家和视觉分支。仓库通过 `KimiK25ForConditionalGeneration` 匹配 W4 源权重转 INT8/FP8 channel 的模板。**Kimi-K3** 的文本主干为 93 层，前 1 层 Dense，配置为 896 选 16、2 个共享专家。K3 模型说明列出了 Kimi Delta Attention 和 Attention Residuals，模型包含视觉编码器和多模态投影。[Kimi K2.5 配置](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/config.json) · [Kimi-K3 模型说明](https://huggingface.co/moonshotai/Kimi-K3) · [Kimi-K3 配置](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)

**量化边界。** K3 的专家转换脚本解码原生 MXFP4 后重编码为逐通道 INT4。另一个 FP8 示例排除了 Attention、视觉模块、部分 MoE 前后投影和残差投影；公开混合模型又有专门的 INT8 模块清单和预处理。比较三种产物时，先确定具体受到影响的参数组，再核对对应的 loader 和激活路径。[Kimi 专用脚本](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi) · [海光混合发布配置](https://modelscope.cn/models/hygon/Kimi-K3-Channel-W4A8-INT4-W8A8-INT8)

#### MiMo-V2、V2.5 与 MiMo-V2.6-Flash-RL

<a class="model-link" data-diagram-model href="./architecture/?model=MiMo-V2.6-Flash-RL">查看 MiMo-V2.6-Flash-RL 架构图 ↑</a>

**MiMo-V2-Flash、V2.5 与 V2.6-Flash-RL** 的公开文本配置都为 48 层，采用全局与滑窗注意力交错，路由专家为 256 选 8。V2-Flash 与 V2.5 的顶层架构名分别为 `MiMoV2FlashForCausalLM` 和 `MiMoV2ForCausalLM`，选脚本时也要区分源 checkpoint 格式。仓库有浮点权重转 channel、分块 FP8 转 channel，以及 V2.6-Flash-RL 原生 MXFP4/FP8 转整数三类入口。V2.6-Flash-RL 还包含 MTP/投机解码子模型，其 FP8 注意力涉及源 TP 交错的融合 QKV。[MiMo-V2-Flash 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/blob/main/config.json) · [MiMo-V2.5 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.5/blob/main/config.json) · [MiMo-V2.6-Flash-RL 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/config.json) · [MiMo 转换脚本](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/mimo)

**量化边界。** V2.6 的 RTN 脚本按“源 dtype + 权重名”判断。符合区域和类型的 MXFP4 专家进入 INT4，FP8 线性层进入 INT8，已有 BF16/FP32 权重保留。融合 QKV 要按原 TP 分片分别解码，然后才能拆分成标准 Q/K/V 张量。直接在整个拼接矩阵上广播 scale 会破坏源布局。独立子模型的量化和部署配置应单独记录。

#### MiniMax-M2.5、M3/M3.1-Flash 与 H3

<a class="model-link" data-diagram-model href="./architecture/?model=MiniMax-M3%20%2F%203.1-Flash">查看 MiniMax-M3 / 3.1-Flash 架构图 ↑</a>

**MiniMax-M2.5** 的公开配置为 62 层，MoE 路由专家为 256 选 8，并含 MTP。仓库的 INT8 示例先将源 FP8 转 BF16，再做无需数据的 W8A8 PTQ，明确排除 LM Head、MoE gate 和路由分数修正项。**MiniMax-M3** 的专用脚本按多模态架构选择加载类，再将专家映射为可量化的 Linear。**M3.1-Flash** 的主干公开配置为 60 层，路由专家为 128 选 4，另有共享专家，仓库为主模型和 DSpark 草稿分别导出权重。主模型中 NVFP4 专家和 MXFP8 线性层由不同解码分支处理。[M2.5 配置](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/main/config.json) · [M3.1-Flash 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/config.json) · [MiniMax 转换示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax)

**H3 是扩散 Transformer（DiT）转换示例。** 脚本处理 diffusers 目录中的 transformer 权重。默认量化中段 block 的 FFN 投影，首两块和末三块保留原精度。Q/K/V 可一起选入 FP8，AdaLN 有独立 FP8 开关，音频、时间和外部投影等模块保留。该脚本注明其选层参照已有实现，质量尚未评测。这个案例的选层依据是去噪主干的 block 位置、投影类型及加载约束。[H3 DiT 选层与格式](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_h3_t2va_mxfp4.py)

#### Qwen2.5、Qwen3、Qwen3.5 MoE 与 Qwen3.8-Flash-Next

<a class="model-link" data-diagram-model href="./architecture/?model=Qwen3.8-Flash-Next">查看 Qwen3.8-Flash-Next 架构图 ↑</a>

**Qwen2.5-0.5B、Qwen3-1.7B** 对应 Dense 模型模板。两者的签名分别为 `hidden_size=896、24 层` 和 `hidden_size=2048、28 层`。前者为 FP8 路径补充输出头排除规则，后者使用专用 W8A8 模板。**Qwen3.5-397B-A17B** 的公开文本配置为 60 层，45 层线性注意力与 15 层全注意力交错，路由专家为 512 选 10。仓库按 MoE 架构选用 BF16 转逐通道方案，量化器需同时认识专家与共享专家的张量结构。[模板注册](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/quant_templates.yaml) · [Qwen3.5-397B 配置](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)

**Qwen3.8-Flash-Next** 的文本主干为 48 层，其中 36 层是线性注意力、12 层为稀疏注意力所在的 full-attention 层。公开资料另列出稀疏注意力、残差连接和逐层嵌入（PLE）等结构，配置还有 1 层 MTP。仓库将主干专家、其他线性层、PLE ngram 表与 MTP 分成独立转换阶段。专家层可验证 INT4 GEMM，PLE 表的 INT8 则要验证 lookup 或加载时的反量化路径，两组性能指标应分别采集。[Qwen3.8-Flash-Next 架构说明](https://github.com/QwenLM/Qwen3.8-Flash-Next) · [Qwen3.8-Flash-Next 配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json) · [分阶段量化说明](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/qwen/qwen3_8-flash-next)

### 3.2 选层规则的实现

专用转换脚本通常在三个层面做判断。第一层根据 checkpoint 中的模块名、层号、张量形状或 dtype 分配目标精度。第二层根据命令行开关调整 Attention、共享专家和草稿模型的范围。第三层按推理引擎的模块名和融合方式生成加载配置。三层规则需要一致，否则可能出现文件已写成 INT8、加载器却按浮点权重解析的情况。

| 示例 | 分类依据 | 默认或显式启用的量化范围 | 保留项与约束 |
| --- | --- | --- | --- |
| GLM-5.3 RTN W4A8 | `load_layout()` 从配置读取 MoE 层及 MTP 层，`classify()` 再按权重名匹配。 | 主干路由专家 INT4。共享专家、Dense MLP、指定 MLA 与 DSA 投影 INT8。脚本默认将 MTP 路由专家设为 INT8，`--mtp-int4` 将其纳入 INT4。 | `kv_b_proj`、路由器、归一化和输出头等排除。生成配置时将 checkpoint 的 MTP 名称映射到引擎模块名。 [选层源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm/quantize_glm5_3_int4_channel.py) |
| DeepSeek-V4.1-Flash 混合 INT4/INT8 | 主干路由专家、共享专家、草稿专家使用不同匹配规则；Attention 由分组开关控制。 | 主干路由专家 INT4，共享专家 INT8。打开 `--int8-p2` 后，`wq_a`、`wkv`、`wq_b` 进入 INT8，覆盖主干及草稿对应投影。`--int8-p3` 扩展到 `wo_b`、Indexer 的 `wq_b` 及配置允许的 Engram 投影。 | `wo_a` 默认 BF16，单独启用 INT8 受运行时专用路径限制。MTP/DSpark 专家可独立选择 INT4、INT8 或 BF16；运行时可能用主干层编号注册草稿，配置匹配需覆盖该映射。 [选层源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/deepseek/quantize_deepseek_v4_1_flash_mixed_int4_int8.py) |
| Hy4 BF16 混合精度 | 融合专家张量按层识别；普通线性通过模块正则和独立开关筛选。 | 默认压缩主干路由专家。共享专家、普通 MLP、MLA、Indexer 和 DFly 通过各自的 INT8 开关扩展。 | `q_a/kv_a` 在目标加载路径中融合，需要同档位。线性门控的 BF16 融合算子对权重 dtype 有约束，脚本将门控 INT8 标为实验项。 [选层源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/hy4/quantize_hy4_mixed_int4_int8.py) |
| MiMo-V2.6-Flash-RL RTN | `Layout.classify()` 同时检查源 dtype 与张量名。packed U8 张量须符合已知 MXFP4 专家规则。 | MXFP4 专家转换为 INT4 W4A8，FP8 线性权重转换为 INT8 W8A8。 | BF16/FP32 原样保留。源融合 QKV 按原 TP 分片分别解码，之后输出规范的独立投影。 [选层源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/mimo/quantize_mimo_v26_flash_rl_int4_channel.py) |
| Qwen3.8-Flash-Next | 专家脚本识别 `gate_up_proj`、`down_proj` 等三维权重；混合版在后续步骤按模块名扩展 INT8。 | 专家脚本先拆出逐专家二维矩阵再量化 INT4。混合版分阶段加入 QKV、共享专家和线性注意力 INT8。 | 基础专家脚本保留其他 BF16 权重。PLE ngram 与 MTP 在混合流程中独立处理。Gate/Up 的拆分顺序是显式参数。 [专家转换脚本](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/qwen/quantize_qwen3_8_flash_next_int4_w4a16.py) · [混合转换说明](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/qwen/qwen3_8-flash-next) |
| Kimi-K3 专家转换 | 专用脚本识别原生 MXFP4 专家权重，示例通过 `compression_config.ignore` 排除 Attention、共享专家、视觉分支等模块。 | 专家权重解码后转逐通道对称 INT4，两个 INT4 存入一个 int8，使用目标 SlimQuant scale 约定。 | 公开混合发布模型另有 INT8 线性层与校准预处理配置，应独立核对。 [专家转换说明](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi/README.md) |
| MiniMax-M3.1 | 先校验模型架构和量化配置，再用索引中已有的 `.weight_packed` 与 `.weight_scale_inv` 分组，并对专家名和完整 scale 字段做自检。 | 主模型的 NVFP4 专家转 INT4，其他选中的 MXFP8 线性矩阵转逐通道 INT8。DSpark 草稿作为独立产物导出。 | 未进入原生量化矩阵清单的张量保留；主模型和草稿的转换入口分别验证架构。 [转换脚本](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py) |

### 3.3 可复用的选层原则

- **按参数规模与运行路径确定压缩优先级。** 大型 MoE 的路由专家通常贡献较多权重容量，适合作为 INT4 首选。共享专家和 Attention 线性层可从 INT8 或 FP8 开始对照，首要条件是存在匹配的高效算子。
- **按融合单元管理位宽。** 将 fused QKV、`q_a/kv_a`、Indexer 融合投影等作为配置单位。分别核对源张量拼接方式、加载切分方式及目标算子所需的 dtype 和 scale layout。源权重中可独立访问的投影，运行时可能只提供融合接口。
- **对保留项记录原因和实际动作。** 路由器、Norm、Embedding、LM Head 和视觉分支往往优先保留高精度。每个模块应注明是出于质量、引擎限制还是预期收益，并区分原样复制、低精度解码后存 BF16 和仅排除量化配置三种处理。
- **单独登记草稿模型。** MTP、DSpark 和 DFly 有独立的参数命名及模块映射。分别核对主干与草稿的目标位宽、加载规则、接受率和端到端延迟。主模型生成正常时，草稿仍可能因配置错配失去加速收益。
- **从同一份分类结果生成输出与加载规则。** 对每个张量保存“源键名、运行时模块名、处理动作、目标格式”。用同一份清单驱动写盘和配置生成，并检查量化组互斥、`ignore` 命中范围及预期字段。现有示例使用名称和正则是实现方式，复用时以可验证的实际覆盖范围为准。

### 3.4 源精度与目标精度的转换流程

| 转换 | 数值处理 | 输出与部署核验 |
| --- | --- | --- |
| **BF16/FP16 → INT4 或 INT8** | 选中权重转为浮点工作精度，按目标通道或组求 scale，除以 scale 后取整、裁剪。对称 max-abs RTN 可用 `absmax/7` 或 `absmax/127` 作为对应整数范围的 scale。 | INT4 写入 packed 权重、原始 shape 和 scale；INT8 写入整数张量和 scale。实际 scale dtype、打包偏置和激活配置遵循目标 loader。 |
| **BF16/FP16 → channel FP8** | 按输出通道计算 scale，将缩放后的权重限制在目标 FP8 表示范围内，再转换到指定浮点格式。 | 记录 E4M3 等具体 FP8 类型、浮点 scale 及激活配置。部署时核对 FP8 kernel 和 scale 粒度。 |
| **FP8 block → BF16** | 按源块定义和 scale 恢复近似浮点权重，转换并写为 BF16。 | 仅改写相关权重和源量化元数据。索引应引用新张量，加载器按浮点路径读取。 |
| **FP8 block → channel INT8 / FP8** | 按源块或原 TP 分片解码到浮点工作精度，然后按目标输出通道重新计算 scale，分别做整数取整或 FP8 dtype 转换。 | 即便输入输出都叫 FP8，源 scale 按块、目标 scale 按通道，仍需验证数值转换与元数据。 |
| **MXFP4 或 NVFP4 → INT4 / FP8** | 解包后按源格式解释 FP4 码值和缩放，再计算目标 scale。MXFP4 和 NVFP4 各有 scale 约定；部分 NVFP4 源还带全局 scale。 | 目标 INT4 重新按 loader 约定打包。先确认 nibble 顺序、符号编码、组边界和 scale 字段；两种张量的存储 dtype 即使相同，字节含义也可能不同。 |
| **低精度保留、原样复制或重打包** | 若权重编码、scale 含义和数值布局一致，仅复制或做等价布局变换。需要改变数值格式或 scale 粒度时，执行对应解码与重新量化。 | 用解包后的数值对照证明等价。保留原权重时，同时保留加载所需的 scale 与相关元数据。 |
| **校准 GPTQ / AWQ 或平滑后量化** | 使用校准样本估计误差或激活尺度，再执行量化。部分预处理将变换折叠入浮点权重或 Norm，之后调用目标转换脚本。 | 分别验证预处理输出、量化产物和推理目标。记录校准集、样本数、序列长度和目标格式。同一输出格式下，收益可能集中在质量。 |

离线阶段写出权重和激活量化声明。运行时的动态 INT8/FP8 激活由相应算子计算。W4A8 与 W4A16 在部分脚本可共用权重数据，由配置决定激活路径；两种模式仍需验证目标加载器和实际执行算子。[FP8 转 BF16 模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/fp8_to_bf16.py) · [分块转通道模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/w8a8_block_cast_channel.py) · [MiniMax 原生格式解码与导出](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py)

<span class="section-anchor" id="new-model"></span>

## 4. 新模型的量化接入

### 4.1 部署目标与算子约束

部署要求包括卡型、引擎与镜像、卡数、目标上下文、投机解码配置和 SLA。相近模型的部署记录可用于确定候选方案，最终需核对目标版本的量化加载器和算子。

```text
目标：BW1100 / SGLang 镜像 ID / IFB 或 PD / 质量基线 / TTFT 和 TPOT 上限
主干：专家权重类型、激活类型、scale 粒度、TP/EP 后的矩阵尺寸
草稿：MTP/DSpark/DFly 格式、配置解析、可用的 kernel
部署：预期加载器、Prefill/Decode 后端、是否需要 Graph 和融合
```

HCU 算子目录可用于筛选候选精度。实际运行时，需检查当前卡型、dtype、scale layout 和 shape 是否命中相应 kernel。[海光部署 cookbook](https://github.com/HYGON-AI/inference-cookbook-das) · [海光 MoE kernel](https://github.com/HYGON-AI/Moe)

### 4.2 源 checkpoint 格式核验

#### 模型配置初检

拿到模型后，优先查看该 checkpoint 对应 revision 的 `config.json`。它声明模型结构、源量化格式及部分模块范围，可用于确定适配的脚本和后续核验项。多模态或带草稿的 checkpoint 还要查看 `text_config`、视觉分支配置及独立草稿 checkpoint 的配置。

| 配置类别 | 重点字段或字段示例 | 检查目的 |
| --- | --- | --- |
| 架构与模板匹配 | `architectures`、`model_type`、`hidden_size`、`num_hidden_layers`、`text_config` | 判断是否已有通用模板或专用转换脚本。此仓库的 `main.py` 以顶层 `architectures[0]` 识别架构，hidden size 和层数优先读顶层，缺失时读 `text_config`。 |
| 层类型与专家范围 | `mlp_layer_types`、`first_k_dense_replace`、`n_routed_experts`、`num_experts_per_tok` 等 | 区分 Dense 层和 MoE 层，确定路由专家、共享专家与路由器的候选规则。各架构字段名不同，必要时对照建模代码确认默认值和层编号。 |
| Attention 与子模块 | 注意力头数、KV 头数、层类型、MTP 层数、视觉和独立草稿配置 | 估算矩阵尺寸，识别 MLA、KDA、融合投影和草稿模块。配置给出结构线索，融合顺序和推理模块名以加载器实现为准。 |
| 源权重格式 | `quantization_config` 或 `compression_config` 中的 `quant_method`、`format`、`weight_block_size`、`group_size`、scale 编码等 | 确定直接处理浮点权重，还是按 FP8、MXFP4、NVFP4 等源格式解码后再量化。块大小、轴顺序和 scale 编码共同决定恢复方式。 |
| 已有量化范围 | `config_groups`、`targets`、`ignore`、`weights`、`input_activations` 等 | 核对声明的权重和激活精度、scale 粒度，以及每组适用的模块。混合精度 checkpoint 按模块组记录，避免把整个模型视为一个 dtype。 |

`dtype` 或 `torch_dtype` 可表示模型的默认计算或加载精度。即使配置顶层写 BF16，分片里也可能有 FP8 权重或用整数容器存储的 packed 权重。配置字段缺失时，结合权重头和模型实现确认，不按模型目录名推断源格式。[仓库的架构与签名解析](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/main.py)

#### 权重索引与加载器交叉核验

1. 读取 `model.safetensors.index.json` 的 `weight_map`，定位代表性权重及配套 scale 所在分片。单文件 checkpoint 可直接读取其 header。若转换脚本只在当前分片内查找 scale，需确认权重与 scale 同片。
2. 检查 safetensors header 中每个张量的真实 dtype、shape 和键名。至少抽取普通线性、路由专家、Attention 和草稿各一组，验证配置声明与实际存储一致。
3. 对照目标引擎加载器，确认源键名到运行时模块名的映射、切分和融合方式，再编写选层规则。若配置声明与分片信息冲突，应定位是哪项元数据或布局存在差异，再决定是否转换。

分块格式的 scale 要按声明的块大小和轴展开，再裁剪到原矩阵尺寸。验证数据应让相邻块使用不同的 scale，并覆盖行尾与列尾。融合矩阵需要按源格式定义的专家、TP 分片或投影顺序解码，之后才能重排或重新打包。

### 4.3 转换方案选择

| 输入条件 | 转换方案 |
| --- | --- |
| 已有同架构、同源格式、同目标格式的例子 | 复用示例的选层规则和启动参数，指定源权重和独立输出目录。 |
| 常规浮点 checkpoint，少量模块排除 | 使用通用 PTQ 或兼容的无校准模板。命令行验证通过后，在 `quant_templates.yaml` 注册架构、签名和 `ignore`。 |
| 需要解码源低精度、拆分融合权重、输出混合格式 | 参考 `examples/` 为该格式写转换脚本。逐分片读写，明确模块规则、存储字段、输出 index 及 loader 名称映射。 |
| 低精度基线质量未达标 | 根据敏感性分析保留模块精度，或回调至 INT8/BF16。涉及范围较大时，比较裁剪、平滑等预处理和基于校准数据的 GPTQ/AWQ。 |

预处理命令应显式指定与模型匹配的 adapter 和 YAML。验证预处理产物可按浮点权重加载后，再执行量化。通过同一批小样本比较预处理前后的输出，可定位变换本身引入的偏差。[预处理接入说明](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/preprocess.md)

接入记录可采用下列字段。每个目标组至少抽检一个实际转换的分片，同时为保留组确认权重精度和配置排除规则。

```text
模块组 | 源键名及 dtype | 源 scale 编码和粒度 | 转换动作 | 目标权重和激活
       | 目标 scale 与打包 | 运行时模块名 | 预期 kernel | 排除或提精度的依据
```

分片验证通过后，在独立输出目录执行整模转换。按转换清单汇总各类张量数量，校验新索引及加载配置。源模型或目标算子改变时，重新核验选层规则和打包格式。

### 4.4 转换与部署验收

| 阶段 | 验证项目 | 取证要点 |
| --- | --- | --- |
| 数值用例 | 源解码参考、目标量化/解包、scale 的取整或 dtype、非整除尾块。 | 各块的 scale 都相同时，边界用错也可能测不出来。 |
| 元数据与单分片 | 对支持 `--dry-run` 的脚本执行范围检查，转换包含关键模块的分片，核对张量名、dtype、shape、索引和选层统计。 | 核对 dry-run 的执行范围及局部分片产物是否生成完整 config 和 index。 |
| 引擎加载与输出 | 在目标镜像中按部署计划配置 MTP、并行和 Graph，使用短文本及长上下文请求验证，并记录实际 loader 和 kernel。 | 检查通用反量化、eager 回退，以及长上下文和 Decode 阶段的兼容性。 |
| 质量对照 | 固定源 checkpoint、数据集、prompt 和采样配置。覆盖关键业务任务，并用独立样本复核。 | 同时记录张量误差与任务得分。改变源 checkpoint 时，按不同基线报告结果。 |
| 端到端性能 | 功能验证通过后，按相同卡数、缓存策略和 SLA 测试持续负载。记录成功率、延迟与吞吐。 | 分别统计单请求延迟与稳态吞吐。 |

输出需要保留源版本、脚本 commit、参数、选层表、转换统计、checkpoint 和配置哈希、引擎镜像、部署日志。校准和评测数据分别固定版本与 seed。离线重新打包时写入新目录，便于回退和按张量对照。

<span class="section-anchor" id="performance"></span>

## 5. 量化模型的推理性能优化

### 5.1 性能瓶颈与量化变量

| 性能瓶颈 | 对照变量 | 观测指标 |
| --- | --- | --- |
| 显存不足，长上下文或可用并发受限 | 主干 routed experts 的 W4A8 对 W8A8；必要时评估 KV cache 精度，作为独立变量。 | 记录 KV 池容量、OOM 频率、可用并发和最小部署卡数。 |
| Decode 的 TPOT 受专家 GEMM 或权重读带宽限制 | 比较目标平台上真实命中的 W4A8、W8A8 INT8、W8A8 FP8 kernel。 | 选取常见 batch 和 EP 本地专家 shape，统计动态激活量化和反量化开销、Graph 回放及回退。 |
| Prefill 的 TTFT 受线性投影 / GEMM 限制 | 固定专家配置，分别对照共享专家、Dense 或 Attention 投影的 INT8/FP8。 | 核对融合仍生效，区分 Prefill 计算、排队与 KV 交接。 |
| 质量达标但投机接受率或 Decode 速度下降 | 主网固定，只比较 MTP/DSpark/DFly 的 INT4、INT8、BF16 或已支持的 FP8。 | 同时记录草稿耗时、每步接受 token 数、接受率、最终 TPOT 和输出吞吐。 |
| 位宽已经可用，但质量仍不足 | 定位敏感层，并在相同输出格式下比较 RTN、裁剪、平滑和 GPTQ。 | 验证精度收益能否支持更低位宽、更高效的算子、更大的批量或更少的设备。 |
| 日志显示通信、排队或 KV 传输占主导 | 按阶段统计耗时并比较拓扑，评估能改变通信字节数或缓存容量的配置。 | 权重量化一般不直接改变 KV 传输或 EP dispatch 的协议、dtype 和数据量。 |

### 5.2 对照实验与统计口径

1. **固定基线。** 保留同一源 checkpoint、卡数、并行拓扑、引擎镜像、缓存开关、MTP 设置和负载。对比权重量化方案时固定其他条件。新格式要求切换后端时，记录为量化格式与后端同时变化的部署对照。
2. **执行路径确认。** 检查日志和 profile 中的实际 kernel、激活类型、融合状态和 Graph 路径。量化对照应记录数据搬运、临时缓冲、激活量化与解包开销。用代表性 shape 做算子测试，并以真实请求验证端到端结果。
3. **负载扫描。** 使用相同到达过程、预热窗口和统计口径，逐档检查成功率、队列是否持续增长、TTFT 和 TPOT。并发扫点用于估计工作区间，持续 RPS 测试用于验证稳态容量。SLA 阈值附近增加测量窗口和重复轮次。
4. **达标吞吐。** 整套 PD 的每卡输出吞吐是“完成并计入统计的输出 token ÷ 测量窗口秒数 ÷ P、D 实际占用的总卡数”。同时报告质量、目标延迟分位数、实际完成 RPS、成功率和峰值显存。Prefill Only 分开报请求吞吐，以及实际重算输入 token/s。单列缓存命中后的逻辑输入吞吐。

### 5.3 量化优化的对照顺序

| 顺序 | 实验 | 判定依据 |
| --- | --- | --- |
| 1 | 在现有配置测阶段耗时。PD 分开记录 Router 排队、Prefill 计算、KV 交接和 Decode。 | 确认瓶颈阶段及其中与量化相关的算子。 |
| 2 | 只更改瓶颈相关的模块组和目标位宽。专家 GEMM 可对照 W4A8 与 W8A8，草稿开销占主导时可固定主网并改变草稿位宽。 | 分别记录 kernel、显存、输出质量和达标吞吐。草稿实验增加接受率、每步接受 token 数和草稿步耗时。 |
| 3 | 在实际业务长度和负载下测试候选配置。 | 比较质量与 SLA 均达标的最大稳态吞吐，并记录实测配置和适用范围。 |
| 4 | 精度未达标时，调整已定位的敏感层，或引入校准。 | 验证目标精度及实际算子路径。P/D 拓扑调整另列为部署对照。 |

实验记录字段为 `产物 SHA / 改动模块 / 预期 kernel / 实际 kernel / 质量 / 独立 P、D 结果 / 端到端 TTFT、TPOT / 达标 RPS / 输出 tok/s/卡 / 峰值显存`。量化方案的适用范围以实测负载、卡型和镜像版本为准。

### 5.4 各精度的算子实验

位宽变化会改变加载器的分发条件。分发还取决于权重和激活 dtype、scale 粒度、打包布局、卡型、融合方式和本地矩阵形状。海光 MoE 仓库分别列出了 INT4×INT8、INT8×INT8、FP8×FP8、INT4×BF16/FP16 等实现。具体部署需要确认引擎命中的实现及安装版本。[海光 MoE 支持的精度](https://github.com/HYGON-AI/Moe#supported-operators)

| 对照组 | 算子实验重点 | 额外需要记录的开销 |
| --- | --- | --- |
| **W16A16** | BF16/FP16 Dense GEMM 或 MoE GEMM，作为浮点参考。 | 原始权重容量、读取带宽、算子与融合基线。 |
| **W8A8 INT8** | INT8 权重和动态 INT8 激活。检查 per-channel、per-block 或 per-tensor 对应的实际分发。 | 激活求 scale、量化和重排是否融合，融合输出与回退耗时。 |
| **W8A8 FP8** | FP8 权重和 FP8 激活。确认 FP8 dtype、scale 粒度和目标架构。 | 激活转换、scale 处理和累加路径。与 INT8 对照时保持同一模型层和形状。 |
| **W4A16** | 4 位整数权重与 BF16/FP16 激活。核对 group size、是否有零点及打包格式。 | 解包/反量化的耗时及其融合程度。小批 Decode 与大批 Prefill 分开测。 |
| **W4A8** | 逐通道 INT4 权重与动态 INT8 激活。核对 packed 权重、scale、专家矩阵形状与所选后端。 | 同时测权重解包、激活动态量化、MoE/GEMM 及 Graph 回放。与 W4A16 对照可观察激活路径变化。 |
| **原生 FP4** | 明确 MXFP4、NVFP4，及其对应激活精度。按实际版本验证 WFP4 路径。 | scale 解码、分组布局，以及保留原生格式与重编码 INT4 后的各自执行路径。 |

**实验输入。** 从部署日志或 profile 记录本地 `M/N/K`、本地专家数 `E`、`topk`、各专家 token 分布以及 TP/EP 配置。Decode 用真实小 `M` 和波动的路由分布，Prefill 用实际 chunk 对应的较大 `M`。随机均匀路由可用于算子正确性和基础测试，真实路由采样用于对照部署表现。

**计时边界。** 分别记录纯 GEMM、算子调用链和服务端三个结果。纯 GEMM 输入提前量化，计时不含离线打包。算子调用链从相同的 BF16/FP16 输入开始，覆盖在线激活量化、路由和融合操作，并记录实际输出 dtype。服务端保留实际的调度和通信。GPU 计时使用 event 或在计时边界同步，完成预热后报告延迟分布；编译与 Graph 捕获时间单独记录。各精度分别与浮点或参考实现做数值校验，性能比较只纳入校验通过的结果。

**AITER 测试入口。** 以下命令在已安装、与部署版本匹配的 `aiter-das` checkout 根目录执行。数值取自当前 W4A8 测试脚本的默认矩阵形状，便于与提供相同形状参数的 W8A8 脚本对照。以部署实测形状开展正式实验时，替换 W8A8 的参数，并同步调整 W4A8 测试入口中的用例形状。

```bash
python op_tests/ci_tests/test_aiter_moe_with_config_w4a8_perchannel.py

python op_tests/ci_tests/test_aiter_moe_with_config_w8a8_channelwise.py \
  --quant int8 --dtype bf16 --e 256 --n 256 --k 7168 --topk 8 \
  --tokens 1 8 16 32 128 512 2048 --output w8a8_int8.csv

python op_tests/ci_tests/test_aiter_moe_with_config_w8a8_channelwise.py \
  --quant fp8 --dtype bf16 --e 256 --n 256 --k 7168 --topk 8 \
  --tokens 1 8 16 32 128 512 2048 --output w8a8_fp8.csv
```

W4A16 使用同目录的 `test_aiter_moe_with_config_w4a16.py`，需按产物指定 `--group_size`。测试脚本的 `--dtype` 表示入口张量类型，W8A8 的目标量化类型由 `--quant` 指定。若架构不支持而输出 `SKIP`，记录该组合未测。以上命令是查看公开脚本后整理的实验入口，本文未执行设备性能测试。[AITER MoE 测试目录](https://github.com/HYGON-AI/aiter-das/tree/main/op_tests/ci_tests)
