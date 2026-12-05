# 海光 one-click-quant 技术笔记

以公开模型配置和海光 [`HYGON-AI/one-click-quant`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49)（基线 `main@9171d1f`）源码为依据，梳理大模型量化原理、低比特打包契约、七大模型族的选层实践与工程约束、新模型接入核验及推理性能优化。

- [在线文档](https://mantuoluozk.github.io/hygon-quantization-notes/)
- [Markdown 正文](docs/index.md)
- [独立交互式架构图](https://mantuoluozk.github.io/hygon-quantization-notes/architecture/)

正文在 `docs/index.md` 维护，采用类 VitePress / Mintlify 极简文档风格，支持深浅主题切换、`Ctrl+K` 站内搜索、KaTeX 公式排版、模型矩阵筛选与带 CLI 开关联动模拟的交互式架构图。GitHub Pages 直接从 `main` 分支的 `/docs` 构建，无需额外构建步骤。
