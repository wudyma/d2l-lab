# 教材、来源与更新说明

## 核心教材

张阿斯顿、Zachary C. Lipton、李沐、Alexander J. Smola：《动手学深度学习》第二版。

- [中文在线版](https://zh.d2l.ai/)
- [课程指定仓库 mazhengcn/d2l-zh](https://github.com/mazhengcn/d2l-zh)，已核对 master 分支 README。
- [英文版书籍与引用信息](https://d2l.ai/)

课件、讲义与小实验按中文第二版第 1–15 章主题重新组织，并非逐页翻译或教材全文复制；各章末有在线教材对应章节链接。书中完整网络、真实数据训练和工具附录作为进一步阅读。新增 Python 实验独立编写，原教材文本、图像和代码的授权仍以原项目声明为准。

## AI 应用补充

核对日期：2026-09-17。

- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1)：现代语言模型、预训练与微调的学习路径。
- [Transformer 架构](https://huggingface.co/learn/llm-course/chapter1/4)：编码器、解码器与语言建模。
- [KV cache](https://huggingface.co/docs/transformers/cache_explanation)：生成时复用历史键和值。
- [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)：工作流与 Agent 的区分。
- [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)：工具接口与评价。
- [Context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)：上下文管理与检索。

课程的 RAG 和工具实验使用实际公开课程资料。工具实验通过固定调用回放讲解协议与证据验收。真实模型的比较需要学生记录实际模型版本、日期、输入和输出。每次开课前复核补充链接和接口，不将模型价格或排名写死在教学要求中。

## 目标检测后处理实验（2026-11-25）

[COCO 2017](https://cocodataset.org/) 验证标签由 COCO Consortium 提供，按 [CC BY 4.0](https://cocodataset.org/dataset/termsofuse.htm) 使用。课程保留 12 张图的标注编号与类别，把 bbox 从 xywh 转成 xyxy，坐标保留两位小数。候选由 [YOLOX-Nano 官方 ONNX 权重](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) 生成，预处理和解码参考 [YOLOX 的 ONNX Runtime 示例](https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime)，具体差异与重建步骤见[数据说明](datasets/README.md)。

## 实现参考

- [Slidev](https://sli.dev/)；本仓库当前使用 52.14.1。
- [Fontsource Noto Sans SC](https://fontsource.org/fonts/noto-sans-sc) 与 [可变字体的本地加载](https://fontsource.org/docs/getting-started/variable)：中文与拉丁正文采用 `@fontsource-variable/noto-sans-sc` 5.3.0，代码采用 JetBrains Mono 5.3.0；字体由课程站点托管，许可证随 `public/licenses/` 分发。2026-10-07 调整字体层级、纸白/墨蓝/青绿配色、表格和数值算例版式。
- [Pyodide Worker](https://pyodide.org/en/stable/usage/webworker.html)；实验固定使用 0.27.7，避免运行时随最新版自动变化。
- [PyTorch 基础教程](https://docs.pytorch.org/tutorials/beginner/basics/)；本课程训练例子为自包含实现。

## 静态发布与浏览器运行

- [Pyodide 部署说明](https://pyodide.org/en/stable/usage/downloading-and-deploying.html)：静态托管与运行时资源；本课程固定使用 0.27.7。
- [Netlify rewrites](https://docs.netlify.com/manage/routing/redirects/rewrites-proxies/)：SPA 路由和已有文件优先规则。

本课程实现与验证记录见 DEPLOYMENT.md 和 VALIDATION.md。

## 教材细节扩充

新增材料以独立数值算例、代码与验收说明展开教材，不复制教材图表或大段原文。各新增讲解页标明小节与核心/拓展层级；完整对应表见 [教材细节路线](notes/18-textbook-details.md)。

实现约定特别说明：卷积 p 表示单侧填充；序列损失默认按有效词元平均；BatchNorm 数值核对采用 PyTorch 默认运行统计量机制；多头注意力的 blocked=True 表示禁止访问。这些约定不可直接混用不同框架或示例的变量定义。

## 数学系版本

2026-09-17 复核教材 [11.2 凸性](https://zh.d2l.ai/chapter_optimization/convexity.html)、[11.3 梯度下降](https://zh.d2l.ai/chapter_optimization/gd.html) 与 [4.5 权重衰减](https://zh.d2l.ai/chapter_multilayer-perceptrons/weight-decay.html)。以这些主题为入口补充矩阵微分、秩亏反例、SVD 正则化、正定二次型谱分析和条件抽样证明，属于本课程自行展开的讲解；完整假设、推导和题解见 [数学系视角](notes/19-mathematical-view.md)。新实验仅使用 Python 标准库，可在静态网站运行。

## 第一课环境与工具（2026-09-18）

按 uv、Ruff、Python Packaging、conda、VS Code、Zed 官方文档组织项目工作流；具体来源逐段链接于 [环境搭建讲义](notes/20-development-environment.md)。uv 项目是课程推荐路线，conda 和 venv/pip 是替代方案。模板提供经解析的锁文件、真实数值测试及编辑器配置；不把安装脚本或 AI 输出当作验证结果。

## 内容与设计重制（2026-09-27）

15 个“数学连接”页和单步训练交互为课程原创教学展开，不是新增教材原例；保留教材章序和原有例题数据。核对入口：[3.1 线性回归](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html)、[4.4 模型选择](https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html)、[10.3 注意力评分函数](https://zh.d2l.ai/chapter_attention-mechanisms/attention-scoring-functions.html)、[11.3 梯度下降](https://zh.d2l.ai/chapter_optimization/gd.html)。其他章对应入口保留在该章备注及阅读链接中。

新增连接包括训练分布变化、矩阵微分、误差递推、恢复训练的状态、残差反例、门控半衰期、注意力的键值分工、Amdahl 上限、IoU 坐标约定及嵌入梯度累加；完整说明见 [数学连接讲义](notes/21-concept-connections.md)。章节封面图为课程自行绘制的 SVG 示意，非教材复制图或真实训练记录。

修订依据：原 RAG 例子中的片段没有明确微积分先修要求，不能推出“不必先修”；现改为资料不足，强调“从零学深度学习”与“数学零基础”的区别。

## 教学表述复核（2026-09-29）

章首检查点改为具有明确条件的预测问题，并同步讲义与 Notebook 的 Markdown 说明。权重衰减的表述依据 [D2L 4.5](https://zh.d2l.ai/chapter_multilayer-perceptrons/weight-decay.html) 与 [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) 限定普通 SGD 中 L2 惩罚与乘法衰减的等价关系，区分 AdamW 的解耦更新。注意力补充由 $\Delta O=A\Delta V$ 得到的原创抵消反例：$A=(3/4,1/4)$、$\Delta V=(1,-3)^\top$ 时，值发生变化但输出不变；这是加权算子的零空间性质。上述调整不改变既有实验代码、例题数据或总学时。

二维投影使用独立教学数据 $u=(2,1)^\top$、$y=(1,3)^\top$，轴表示两条样本的响应。注意力交互保留原手算 q、k、v 数值，仅将各步和对照条件可视化。两幅交互均为本课程自行实现，不是教材复制图或真实模型输出。

## 现代深度学习与 AI 进展（2026-10-07 复核）

保留 D2L 中文第二版章序；以下均为课程补充，不冒充教材原例。本轮选取可接入本科数学的机制，而非追踪模型排名。年份指论文首发或文章发布日期，访问日期不充当研究发布日期。

| 来源与日期 | 用于解释 | 课程位置 |
| --- | --- | --- |
| [GQA](https://arxiv.org/abs/2305.13245) · 2023 | KV 头共享 | 第12章、实验25 |
| [FlashAttention](https://arxiv.org/abs/2205.14135) · 2022 | 精确注意力的 IO 优化 | 第12章选读 |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · 2024-12；[V3.2](https://arxiv.org/abs/2512.02556) · 2025-12 | MoE、潜在缓存与稀疏注意力的不同作用 | 第12章选读 |
| [LoRA](https://arxiv.org/abs/2106.09685) · 2021 | 低秩适配的基础数学 | 第15章、实验26 |
| [DeepSeek-R1 v1](https://arxiv.org/abs/2501.12948v1) · 2025-01；[v2](https://arxiv.org/abs/2501.12948v2) · 2026-01 | 可验证奖励、后训练与序列蒸馏；不混淆 R1-Zero 与 R1 | 第14章、AI专题 |
| [知识蒸馏](https://arxiv.org/abs/1503.02531) · 2015 | 教师分布与交叉熵 | AI专题选读 |
| [推理时计算预算](https://arxiv.org/abs/2408.03314) · 2024-08 | 候选、验证及预算分配 | AI专题、实验27 |
| [CLIP](https://arxiv.org/abs/2103.00020) · 2021 | 图文配对与对比目标 | 第13章 |
| [Qwen3-VL-Embedding / Reranker v2](https://arxiv.org/abs/2601.04720v2) · 2026-01 | 多模态双编码器召回与联合重排 | 第13章、AI专题 |
| [Flow Matching](https://arxiv.org/abs/2210.02747) · 2022；[Rectified Flow Transformers](https://arxiv.org/abs/2403.03206) · 2024 | 速度回归与图像生成的连接 | 第13章选读、实验28 |
| [Context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) · 2025；[Agent evals](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) · 2026-01-09 | 上下文组织、最终状态、重复试验与评价 | AI专题、项目协议 |

完整讲解与推导见[前沿讲义](notes/22-modern-deep-learning.md)。KV 的 4/1 GiB 算例、LoRA 的 2×3 矩阵、二元独立投票与相关混合模型、高斯流解析解、检索的 1000→20→4 设置均为课程原创教学构造，未复制论文基准数据，也未声称运行实际大模型。4 个新增 Notebook 的代码与对应标准库源码一致；SFT/RL/多模态模型训练仅讲机制，不作为已完成实验。

## 基础讲解与标题修订（2026-10-07）

新增 8 页并展开原反向传播页，保持教材的章节顺序与记号对应。核对入口：[2.1 数据操作](https://zh.d2l.ai/chapter_preliminaries/ndarray.html)、[3.1 线性回归](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html)、[4.1 多层感知机](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp.html)、[4.4 模型选择](https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html)、[4.7 前向与反向传播](https://zh.d2l.ai/chapter_multilayer-perceptrons/backprop.html)、[6.2 图像卷积](https://zh.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)、[8.7 通过时间反向传播](https://zh.d2l.ai/chapter_recurrent-neural-networks/bptt.html)。

房租数据和单隐藏单元反传沿用本课程已有数值。轴归约、广播、单隐藏层矩阵、早停检查点、感受野参数比较及线性 RNN 梯度均为独立教学构造；早停表不是训练日志，线性递推不冒充完整 tanh RNN。高斯似然的推导明确固定同方差且样本条件独立；完整假设与练习答案同步到相应章讲义及 Notebook。

## 全连接网络之后的实践案例（2026-11-25）

第 4–16 章的新增实践均为课程原创补充。内外环、角标图像、延迟读取序列、工单分数、检测框、词向量语料与六段课程检索资料均为受控教学数据。四组 PyTorch 案例使用固定种子在 CPU 上运行，课件表格摘取默认实验输出；并行时延采用明示的假设参数。RAG 案例只计算检索证据覆盖与误召回，真实生成的内容和引用需在上机时另行评价。页码、Notebook 和教材章节见[章节对应](TEACHING_MAP.md#第-4-章起的实践案例)。

## 公开数据案例（2026-11-25）

- [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)（Cortez 等，2009，CC BY 4.0）。白葡萄酒分组训练，红葡萄酒跨品种测试；复核场景与阈值目标由课程设定。
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)（Xiao、Rasul、Vollgraf，2017，MIT）。保留官方训练/测试边界，课程固定取子集并生成平移干预。截图来自实际模型预测，图像署名及许可见随附文件。
- [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)（Reyes-Ortiz 等，2013，CC BY 4.0）。按参与者沿用官方训练/测试划分，对公开的预处理窗口做定量取样、降采样和存储压缩。

课程实测值对应本地 CPU、固定种子和子集设置。[数据说明](datasets/README.md)列出处理方式、原始数据和许可；[案例索引](TEACHING_MAP.md#真实数据案例)给出页码与运行入口。

## 微批训练、CPU 计时和课程资料检索（2026-11-25）

- 微批训练和 CPU 计时复用上文的 Fashion-MNIST 教学子集。梯度与参数比对、训练及 batch 延迟表均来自本地运行。预热、样本单位与计时边界参考 [PyTorch benchmark 指南](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)。
- 课程资料检索语料取自本课程公开讲义和部署说明，开发题、测试题与证据标注为课程编制。排序参考 Robertson 与 Zaragoza 的 [BM25 综述](https://doi.org/10.1561/1500000019)，词项采用中英混合分词与正值 IDF 变体。上下文字符预算、门槛选择和指标均在 Notebook 中实现。

## 优化器曲线与跨来源短评（2026-11-25）

- 优化器曲线来自上文 Fashion-MNIST 子集的本地 CPU 实验。两个种子内固定训练样本、同种子初始化、批序和步数，以验证交叉熵选候选；图表由实跑记录生成。
- [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)（Kotzias，2015，CC BY 4.0）。三个来源各 1,000 条已标注英文短句，跨来源留出及基线、填充与切片诊断由课程设计。[数据许可与处理说明](datasets/README.md)。
