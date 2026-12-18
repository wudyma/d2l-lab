# 章节、教材与讲义对应

版本：2026-12-10，共 296 页。网页第 4 页可按章节或 16 次课导航，页脚“目录”可返回。以下页码按当前构建记录；章节跳转由元数据生成，不依赖本表中的页码。

课件按教材主题组织；48 学时的实际授课顺序与取舍见 [教学安排](SYLLABUS.md)。推导与小数据实验为本课程独立展开，原教材入口逐章列出。

| 章节 | 课件页码 | 教材入口 | 配套讲义 |
| --- | --- | --- | --- |
| 01 · 从数据到模型 | 7–32 | [第 1 章](https://zh.d2l.ai/chapter_introduction/index.html) | [讲义](notes/01-introduction.md) |
| 02 · 张量、微积分与梯度 | 36–51 | [第 2 章](https://zh.d2l.ai/chapter_preliminaries/index.html) | [讲义](notes/02-preliminaries.md) |
| 03 · 线性回归与分类 | 52–74 | [第 3 章](https://zh.d2l.ai/chapter_linear-networks/index.html) | [讲义](notes/03-linear.md) |
| 04 · 多层感知机与泛化 | 75–98 | [第 4 章](https://zh.d2l.ai/chapter_multilayer-perceptrons/index.html) | [讲义](notes/04-mlp.md) |
| 05 · 模型实现与实验复现 | 99–108 | [第 5 章](https://zh.d2l.ai/chapter_deep-learning-computation/index.html) | [讲义](notes/05-computation.md) |
| 06 · 卷积与局部结构 | 109–129 | [第 6 章](https://zh.d2l.ai/chapter_convolutional-neural-networks/index.html) | [讲义](notes/06-cnn.md) |
| 07 · 深层网络与残差连接 | 130–140 | [第 7 章](https://zh.d2l.ai/chapter_convolutional-modern/index.html) | [讲义](notes/07-modern-cnn.md) |
| 08 · 序列、状态与语言模型 | 141–157 | [第 8 章](https://zh.d2l.ai/chapter_recurrent-neural-networks/index.html) | [讲义](notes/08-rnn.md) |
| 09 · 门控与编码器—解码器 | 158–170 | [第 9 章](https://zh.d2l.ai/chapter_recurrent-modern/index.html) | [讲义](notes/09-gated-rnn.md) |
| 10 · 注意力与 Transformer | 171–188 | [第 10 章](https://zh.d2l.ai/chapter_attention-mechanisms/index.html) | [讲义](notes/10-attention.md) |
| 11 · 优化与学习率 | 189–208 | [第 11 章](https://zh.d2l.ai/chapter_optimization/index.html) | [讲义](notes/11-optimization.md) |
| 12 · 计算性能与并行 | 209–222 | [第 12 章](https://zh.d2l.ai/chapter_computational-performance/index.html) | [讲义](notes/12-performance.md) |
| 13 · 视觉任务与迁移学习 | 223–234 | [第 13 章](https://zh.d2l.ai/chapter_computer-vision/index.html) | [讲义](notes/13-vision.md) |
| 14 · 词表示与预训练 | 235–250 | [第 14 章](https://zh.d2l.ai/chapter_natural-language-processing-pretraining/index.html) | [讲义](notes/14-pretraining.md) |
| 15 · 下游任务与课程项目 | 251–265 | [第 15 章](https://zh.d2l.ai/chapter_natural-language-processing-applications/index.html) | [讲义](notes/15-nlp.md) |
| 16 · 大模型与 AI 应用 | 266–295 | [补充来源](SOURCES.md#ai-应用补充) | [讲义](notes/16-ai-applications.md) |

## 导读与专题

- 1–6 页：课程导读、48 学时安排、章节导航与资料入口。
- 9–15 页：房租预测、监督学习目标、浏览器基线实验与分布变化。
- 16 页：上机重建项目，完成后直达第 32 页验收。17–31 页为环境与工具参考，详见 [环境搭建](notes/20-development-environment.md)。
- 33–35 页：数学桥梁；贯穿各章的推导见 [数学系视角](notes/19-mathematical-view.md)。
- 58 页：单步训练交互，从同一初值切换前向、反向与参数更新。
- 60 页：二维最小二乘投影，联动观察残差内积、损失与正规方程。
- 174 页：注意力四步计算，交换 values 与掩码的数值对照。
- 15 个“数学连接”页：推导、算例与适用边界，见 [完整讲义](notes/21-concept-connections.md)。
- 15 个章末验收页：先回答，再展开核对；讲义仍保留参考答案。
- 296 页：课程总结。

教材细节小节与核心/拓展路线见 [教材细节路线](notes/18-textbook-details.md)。41 个 Notebook 与 [代码源码](snippets/) 对应，28 个标准库实验可直接在网页运行；12 个 PyTorch 实验在本地运行。

## 现代深度学习连接（2026-10-07）

- 214–216 页：KV/GQA 预算、实验 25，以及 FlashAttention / 稀疏注意力 / MoE 的分工。
- 228–230 页：图文对比目标、流匹配与选读实验 28。
- 242–243 页：SFT、可验证奖励与选读策略梯度。
- 256–257 页：LoRA 的低秩约束、预算与实验 26。
- 269–272 页：蒸馏、生成、推理预算与实验 27。
- 278、283、292 页：召回/重排、上下文组织与 Agent 多次试验。
- 294–295 页：前沿退出题与修订后的项目评价协议。

前沿扩充阶段净增 16 页。上述内容为教材之外的课程补充；推导、假设、题解与核心/选读安排见[现代深度学习讲义](notes/22-modern-deep-learning.md)，来源日期见 [SOURCES.md](SOURCES.md)。

## 基础讲解与算例（2026-10-07）

| 页码 | 知识点 | 配套材料 |
| --- | --- | --- |
| 11 | 监督学习的优化目标 | 第 1 章讲义与 Notebook |
| 38、40 | 张量的轴、归约与广播 | 第 2 章讲义与 Notebook |
| 56 | 高斯噪声与最小二乘 | 第 3 章讲义与 Notebook |
| 77、80、82 | 隐藏层前向、逐步反传、早停 | 第 4 章讲义与 Notebook |
| 118 | 感受野的逐层计算 | 第 6 章讲义与 Notebook |
| 145 | 时间展开与参数梯度累加 | 第 8 章讲义与 Notebook |

新增 8 页，重排 1 页反向传播算例；所有数值为课程教学算例，不作为实际训练结果。全课程标题改用知识点和算例名称；课堂预测与追问保留在正文或备注。

## 第 4 章起的实践案例

| 课件页码 | 课堂实现与验收 | 上机 Notebook |
| --- | --- | --- |
| 89–91 | 带噪环形分类：同条件训练、验证选轮次、测试误差切片 | [PyTorch 02](notebooks/pytorch-02-mlp.ipynb) |
| 106–107 | 中断训练：回放抽样、动量及权重轨迹 | [断点续训](notebooks/05-computation.ipynb) |
| 121–122 | 卷积分类：配对翻转角标、比较捷径依赖 | [PyTorch 03](notebooks/pytorch-03-cnn.ipynb) |
| 138–139 | 二维残差链：逆序反传与独立差分 | [残差反传](notebooks/07-modern-cnn.ipynb) |
| 151–152、169 | 变长延迟读取：比较 RNN/GRU，检验读错填充 | [PyTorch 06](notebooks/pytorch-06-sequence.ipynb) |
| 182–183 | 多头注意力：掩码、参考值与扰动负对照 | [PyTorch 04](notebooks/pytorch-04-attention.ipynb) |
| 204–205、218–219 | 固定批序的优化对照、不等长分片的梯度归约 | [优化轨迹](notebooks/11-optimization.ipynb) · [并行归约](notebooks/12-performance.ipynb) |
| 245–246 | Skip-gram 负采样更新 | [词向量训练](notebooks/14-pretraining.ipynb) |
| 259–260、276–277 | 不平衡阈值、RAG 多证据检索 | [阈值选择](notebooks/15-nlp.ipynb) · [RAG 评价](notebooks/16-rag.ipynb) |

## 真实数据案例

| 课件页码 | 案例 | 本地运行 |
| --- | --- | --- |
| 92–95 | 品评复核与跨品种阈值迁移 | [Notebook](notebooks/pytorch-07-wine-quality.ipynb) · [数据](datasets/wine-quality.zip) |
| 123–126 | 服饰商品图的配对偏移与误分类追踪 | [Notebook](notebooks/pytorch-08-fashion-robustness.ipynb) · [数据](datasets/fashion-mnist-course.npz) |
| 153–154、184–185 | 手机传感器的跨参与者分类与位置消融 | [Notebook](notebooks/pytorch-09-activity-recognition.ipynb) · [数据](datasets/uci-har-course.npz) |
| 261 | 复核预算与目标域阈值实验设计 | [品评复核 Notebook](notebooks/pytorch-07-wine-quality.ipynb) |

[数据来源、许可和重建方法](datasets/README.md)。

## 训练、推理与证据审计

| 课件页码 | 课堂任务 | 本地运行 |
| --- | --- | --- |
| 206–207、220–221 | 用真实图像核对不等长微批梯度，再按 p95 预算选择推理批量 | [批处理 Notebook](notebooks/pytorch-10-batching.ipynb) · [数据](datasets/fashion-mnist-course.npz) |
| 232–234 | 用真实 COCO 候选运行 NMS，按标注追踪误检和漏检 | [检测 Notebook](notebooks/13-vision.ipynb) · [候选与标注](datasets/coco-yolox-candidates.json) |
| 284–288 | 实际课程资料的 BM25、上下文预算、无答案门槛与证据定位 | [检索 Notebook](notebooks/29-course-search.ipynb) · 配套资料 ZIP 在课件中下载 |
| 289–292 | 按实际资料核对课时和起页，解释调用成功而证据仍缺 | [工具 Notebook](notebooks/17-tools.ipynb) · 课表与索引 ZIP 在课件中下载 |

## 优化器曲线与跨来源短评

| 课件页码 | 课堂任务 | 本地运行 |
| --- | --- | --- |
| 200–202 | 固定更新预算、配对比较学习率和种子、恢复验证检查点 | [优化器 Notebook](notebooks/pytorch-11-optimizer-curves.ipynb) · [数据](datasets/fashion-mnist-course.npz) |
| 247–249、262–264 | 训练词表、屏蔽填充、检验从商品与餐馆评论迁移到电影评论 | [短评 Notebook](notebooks/pytorch-12-sentiment.ipynb) · [数据](datasets/uci-sentiment-sentences.zip) |
