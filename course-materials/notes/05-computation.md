# 第 5 章　模型实现与实验复现

> 本讲为配套教学重组与独立编写的最小实验。教材：[D2L 第 5 章](https://zh.d2l.ai/chapter_deep-learning-computation/index.html)；[指定教材仓库](https://github.com/mazhengcn/d2l-zh)。

## 学习目标

- 组织层、模块和参数
- 区分训练状态与梯度开关
- 保存足以恢复训练的检查点

## 问题与推导

> **课前预测：** 同一梯度下，权重相同但动量不同的两个训练过程，下一次更新会相同吗？

**模型实现与实验复现**

$$
\theta_{t+1}=\operatorname{Update}(\theta_t,g_t,s_t),\quad s_t\text{ 为优化器状态}
$$

模型代码中，层既包含运算，也包含需要学习的状态。nn.Module 会注册子模块与 Parameter，优化器据此发现要更新的参数。将层放入普通 Python 列表可能使参数不能按预期被发现；应使用 ModuleList 或 Sequential。

全连接层从 d 个输入映射到 h 个输出时，有 dh 个权重和 h 个偏置。参数个数是计算存储成本的起点，却不是完整显存占用。训练还需要激活、梯度、优化器状态以及框架的工作空间，因此不能用参数字节数直接预测最大批量大小。

eval 和 no_grad 解决不同问题。前者改变 Dropout 与 BatchNorm 的前向行为，后者避免记录反向图。验证通常同时使用二者，下一轮训练前再调用 train。只使用 no_grad 仍可能让验证数据更新 BatchNorm 统计量。

保存推理模型通常保存 state_dict 与构造模型所需配置；恢复训练还要保存优化器状态、调度器、epoch 和随机数状态。加载之后用一组固定输入检查输出一致性。固定种子有助复现，但跨硬件、并行实现或不同库版本并不保证位级一致。

## 课堂展开：算例与代码对应
### 模型定义与批量输入

```python
class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = torch.nn.Linear(4, 8)
        self.output = torch.nn.Linear(8, 3)

    def forward(self, X):
        H = torch.relu(self.hidden(X))
        return self.output(H)
```

$X:(32,4)\to H:(32,8)\to logits:(32,3)$。

`__init__` 创建并注册参数，`forward` 描述这些参数如何参与运算。


### 训练模式与评价模式




### 训练阶段

`model.train()`

预测 → 损失 → 清零 → 反向 → 更新。

Dropout 开启；BatchNorm 使用批量统计并更新运行统计量。




### 验证阶段

`model.eval()` + `torch.no_grad()`

预测 → 汇总指标，不执行参数更新。

Dropout 关闭；BatchNorm 通常使用保存的统计量。




eval() 不会禁止求导；no_grad() 不会自动关闭 Dropout。


### 检查点的保存与恢复

```python
torch.save(model.state_dict(), "weights.pt")
clone = Classifier()  # 必须与原模型结构一致
clone.load_state_dict(torch.load("weights.pt", weights_only=True))
model.eval()
clone.eval()
with torch.no_grad():
    assert torch.allclose(model(fixed_X), clone(fixed_X))
```

这验证了**固定输入上的推理一致性**。要接着训练，还需保存优化器状态、训练步数、配置和随机状态。



**讲解提示：** 不把文件存在作为唯一验收。下一问：输入预处理变了，权重一样能否保证输出一样？

## 教材细节：从手算到实现

[完整路线](18-textbook-details.md) · [PyTorch 机制核对 Notebook](../notebooks/pytorch-05-mechanics.ipynb)（本地 CPU 执行）。

### 参数注册与优化器

自动微分与优化器参数集合是两件事。普通张量可以得到 `.grad`，但若创建优化器时只传入 `model.parameters()`，未注册张量就不会自动进入该集合。把它包装为 nn.Parameter 并作为模块属性保存，才会被模块机制发现。

同样，多个子层放在普通 Python 列表中，通常不会像 ModuleList 或 Sequential 那样自动被父模块注册。检查参数名和参数数量比仅看模型能否输出更可靠。

配套机制 Notebook 构造一个普通张量属性和一个 Parameter 属性，二者都得到非零梯度，但 optimizer.step() 后只有注册参数改变。buffer 不由梯度下降更新，却会进入 state_dict；这解释了为什么恢复模型不能只保存权重矩阵。

**阅读层级：** 核心；[教材 5.2 参数管理](https://zh.d2l.ai/chapter_deep-learning-computation/parameters.html)。


## 动手实验

[运行 Notebook](../notebooks/05-computation.ipynb) · [Python 源码](../snippets/05-computation.py)。

用单参数回归和动量 SGD 做断点实验。从第 3 步保存权重、动量、步数和随机状态，再用未中断的训练作为基准。完整恢复之后 5 步的批次与参数逐项相等。只清零动量时第 4 步仍抽到同一个样本，更新后的权重从 2.9499 变为 2.5067；重置随机种子时先看到抽样序列分叉。

复现实验要求固定实现与数据。框架版还应考虑缓冲区、学习率调度器、数据采样游标等实际使用的状态；检查恢复的第一步之外，再跟踪后续几步。

## 对照实验记录

1. 保持第 3 步的权重和随机状态，记录完整恢复后 5 步的批次与权重。
2. 动量改为 0 时，丢失动量的负对照应怎样改变？试着重写相应断言。
3. 分别提交丢失动量和重置种子时的最早差异，并解释原因。

## 课后练习

1. 计算 4→64→3 网络的参数量。
2. 为什么只保存权重可能无法精确恢复 Adam 训练？

## 参考答案与讨论

1. 4×64+64+64×3+3=515。
2. Adam 的一阶、二阶动量及步数影响后续更新，不能从权重唯一恢复。

## 阅读与拓展

阅读教材本章的其余模型和完整实现，把本讲最小实验推广到真实数据。比较前固定数据划分与评价指标，明确本实验能够说明的机制，以及尚未验证的性能结论。

## 数学连接与课堂验收

保存的是权重，恢复的是一段动力学

验收恢复时比较同一输入的输出，也比较下一步更新。

完整步骤、数值核对与边界条件见 [数学连接讲义](21-concept-connections.md)。
