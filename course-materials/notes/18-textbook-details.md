# 教材细节与动手核对路线

这组材料把教材里的概念落实到数值、shape、训练状态和验收条件。先手算，再运行，最后解释差异；不要求把所有拓展页都讲完。

## 48 学时内怎么使用

仍按 16 次 × 3 学时安排。核心细节放入对应课堂的概念讲解与上机时段，用具体核对替代重复的概述；不额外增加课次。每个新增浏览器实验建议 8–10 分钟：2 分钟预测、3 分钟修改运行、3–5 分钟解释证据。初始化方差、两种规范化的比较、正弦编码和完整预训练作为课后拓展。

| 课次 | 核心核对 | 上机证据 |
| --- | --- | --- |
| 第 2–3 次 | mean/sum、detach、尾批统计 | 梯度 [1,2]、27 与 9；总体均值 4 |
| 第 4–5 次 | 稳定 softmax、Dropout、参数注册 | 损失 0.407606、差分误差 <1e-6；哪些参数真被更新 |
| 第 6–7 次 | 卷积尺寸、BatchNorm 统计 | (2,8,4,4)、224 参数；运行均值 0.2、方差 1.1 |
| 第 8 次 | 裁剪、PPL、有效词元损失 | [1.2,1.6]；PAD 不改变 0.425 |
| 第 9 次 | 分头、轴交换、因果边界 | 得分 (2,2,3,3)，输出 (2,3,8)，未来权重为 0 |
| 第 10–11 次 | Adam 状态、嵌入查表 | 零梯度时仍可能更新；重复编号产生累加梯度 |

## 新增浏览器实验

- **动手：稳定 softmax 与梯度核对**：[Notebook](../notebooks/18-stable-softmax.ipynb) · [源码](../snippets/18-stable-softmax.py)。概率和为 1；默认损失约 0.407606；差分误差应小于 1e-6。
- **动手：尾批如何影响统计结果**：[Notebook](../notebooks/19-minibatch-average.ipynb) · [源码](../snippets/19-minibatch-average.py)。正确均值始终为 4；批次大小为 2 时错误值为 5，大小为 3 时为 4.5。
- **动手：Dropout 保持的是期望**：[Notebook](../notebooks/20-dropout-expectation.ipynb) · [源码](../snippets/20-dropout-expectation.py)。带缩放均值接近 [2,4]；不缩放均值接近 (1-p) 倍输入。
- **动手：用窗口位置核对卷积尺寸**：[Notebook](../notebooks/21-convolution-shape.ipynb) · [源码](../snippets/21-convolution-shape.py)。默认窗口起点为 [0,2,4,6]，输出 (2,8,4,4)，参数为 224。
- **动手：PAD 不该改变有效词元损失**：[Notebook](../notebooks/22-masked-sequence-loss.ipynb) · [源码](../snippets/22-masked-sequence-loss.py)。词元均值保持 0.425，句子均值保持 0.45；错误分母产生约 0.283333。
- **动手：跟踪 Adam 的内部状态**：[Notebook](../notebooks/23-adam-state.ipynb) · [源码](../snippets/23-adam-state.py)。默认首步更新约 0.1，第二步仍为正；不校正首步约 0.316228。

## PyTorch 机制核对

[PyTorch 05 Notebook](../notebooks/pytorch-05-mechanics.ipynb) 在 CPU 上验证自动微分、参数注册、BatchNorm、卷积与残差 shape、范数裁剪、多头注意力、Embedding 和位置编码。无数据下载、无付费 API，不在浏览器 Python 编辑器中执行。

每个单元都包含预期结果、断言与单变量修改任务。先解释一个断言为什么应成立，再让 AI 帮助修改程序；提交实际运行证据。原来的四个 PyTorch 实验继续承担回归、分类、卷积训练与注意力边界验证。

## 对照教材的小节

### 02-preliminaries

- **核心 · 求和与求平均，梯度会差多少？**：[D2L 2.5 自动微分](https://zh.d2l.ai/chapter_preliminaries/autograd.html)。详解见[本章讲义](02-preliminaries.md)。
- **核心 · detach：数值相同，求导路径不同**：[D2L 2.5.3 分离计算](https://zh.d2l.ai/chapter_preliminaries/autograd.html)。详解见[本章讲义](02-preliminaries.md)。
### 03-linear

- **核心 · 最后一个小批量，不能按整批统计**：[D2L 3.2 从零实现线性回归](https://zh.d2l.ai/chapter_linear-networks/linear-regression-scratch.html)。详解见[本章讲义](03-linear.md)。
- **核心 · 从零实现与框架实现：平均只做一次**：[D2L 3.2–3.3 训练循环](https://zh.d2l.ai/chapter_linear-networks/linear-regression-scratch.html)。详解见[本章讲义](03-linear.md)。
- **核心 · logits 很大时，怎样仍算出概率？**：[D2L 3.6 softmax 回归](https://zh.d2l.ai/chapter_linear-networks/softmax-regression-scratch.html)。详解见[本章讲义](03-linear.md)。
- **核心 · 交叉熵的梯度：把概率误差传回去**：[D2L 3.4–3.6 softmax 与交叉熵](https://zh.d2l.ai/chapter_linear-networks/softmax-regression-scratch.html)。详解见[本章讲义](03-linear.md)。
### 04-mlp

- **核心 · Dropout：为什么留下的激活要放大？**：[D2L 4.6 暂退法](https://zh.d2l.ai/chapter_multilayer-perceptrons/dropout.html)。详解见[本章讲义](04-mlp.md)。
- **拓展 · 初始化：打破对称，还要控制尺度**：[D2L 4.8 数值稳定性与初始化](https://zh.d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html)。详解见[本章讲义](04-mlp.md)。
### 05-computation

- **核心 · 参数能求导，不代表优化器能找到它**：[D2L 5.2 参数管理](https://zh.d2l.ai/chapter_deep-learning-computation/parameters.html)。详解见[本章讲义](05-computation.md)。
### 06-cnn

- **核心 · 填充、步幅与膨胀：先算输出尺寸**：[D2L 6.3 填充和步幅](https://zh.d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html)。详解见[本章讲义](06-cnn.md)。
- **核心 · 卷积参数量，与图像面积无关吗？**：[D2L 6.4–6.5 通道与汇聚](https://zh.d2l.ai/chapter_convolutional-neural-networks/channels.html)。详解见[本章讲义](06-cnn.md)。
### 07-modern-cnn

- **核心 · BatchNorm：运行统计量怎样更新？**：[D2L 7.5 批量规范化](https://zh.d2l.ai/chapter_convolutional-modern/batch-norm.html)。详解见[本章讲义](07-modern-cnn.md)。
- **拓展 · BatchNorm 与 LayerNorm：沿哪一维计算？**：[D2L 10.7 加法与规范化](https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html)。详解见[本章讲义](07-modern-cnn.md)。
### 08-rnn

- **核心 · 梯度裁剪：限制长度，保留方向**：[D2L 8.5 梯度裁剪](https://zh.d2l.ai/chapter_recurrent-neural-networks/rnn-scratch.html)。详解见[本章讲义](08-rnn.md)。
- **核心 · 困惑度：平均损失怎样变成可解释的数？**：[D2L 8.3 语言模型](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-models-and-dataset.html)。详解见[本章讲义](08-rnn.md)。
### 09-gated-rnn

- **核心 · 填充只是占位，不应成为预测目标**：[D2L 9.7 序列到序列学习](https://zh.d2l.ai/chapter_recurrent-modern/seq2seq.html)。详解见[本章讲义](09-gated-rnn.md)。
- **核心 · 按词元平均，还是按句子平均？**：[D2L 9.7 损失掩码](https://zh.d2l.ai/chapter_recurrent-modern/seq2seq.html)。详解见[本章讲义](09-gated-rnn.md)。
### 10-attention

- **核心 · 多头注意力：把每一步的 shape 写出来**：[D2L 10.5 多头注意力](https://zh.d2l.ai/chapter_attention-mechanisms/multihead-attention.html)。详解见[本章讲义](10-attention.md)。
- **核心 · 拆头、拼头：reshape 不能代替轴交换**：[D2L 10.5 多头注意力实现](https://zh.d2l.ai/chapter_attention-mechanisms/multihead-attention.html)。详解见[本章讲义](10-attention.md)。
- **拓展 · 位置编码：同样的词，怎样区分先后？**：[D2L 10.6 位置编码](https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html)。详解见[本章讲义](10-attention.md)。
### 11-optimization

- **核心 · Adam 会记忆梯度，梯度归零也可能继续走**：[D2L 11.10 Adam](https://zh.d2l.ai/chapter_optimization/adam.html)。详解见[本章讲义](11-optimization.md)。
### 14-pretraining

- **核心 · Embedding：查表就是选中一行参数**：[D2L 14.1 词嵌入](https://zh.d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html)。详解见[本章讲义](14-pretraining.md)。
- **拓展 · 掩码语言模型：哪些位置真正产生监督？**：[D2L 14.8–14.10 BERT 预训练](https://zh.d2l.ai/chapter_natural-language-processing-pretraining/bert.html)。详解见[本章讲义](14-pretraining.md)。

## 统一实验记录

| 原始条件 | 单独修改项 | 运行前预测 | 实际输出/断言 | 解释及边界 |
| --- | --- | --- | --- | --- |
| 固定数据、初值、种子 | 每次只改一项 | 写出数值或 shape | 记录原始结果 | 说明哪条假设改变 |

一个实验通过，只能说明被检查的性质成立。例如尺寸正确不代表分类准确，梯度数值一致不代表数据划分正确，Dropout 期望保持不代表泛化必然改善。
