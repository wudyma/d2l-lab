# 第 2 章　张量、微积分与梯度

> 本讲为配套教学重组与独立编写的最小实验。教材：[D2L 第 2 章](https://zh.d2l.ai/chapter_preliminaries/index.html)；[指定教材仓库](https://github.com/mazhengcn/d2l-zh)。

## 学习目标

- 追踪批量维与特征维
- 区分逐元素乘法、矩阵乘法和广播
- 用有限差分检查解析梯度

## 问题与推导

> **课前预测：** X 的形状是 (n,d)，残差 r 是 (n,1)；Xᵀr 与 Xr，哪一个可能是参数梯度？

**张量运算与自动微分**

$$
X\in\mathbb R^{n\times d},\quad w\in\mathbb R^d,\quad \nabla_w\frac{\|Xw-y\|^2}{2n}=\frac{X^\top(Xw-y)}{n}
$$

张量是具有多个轴的数据结构。对于批量大小 n、特征数 d 的样本，X 的形状为 (n,d)。线性层将最后一个特征轴映射为新的特征轴。读代码时先标注维度，往往比直接检查数值更快发现错误。

令 e=Xw-y。损失的微分为 dL=eᵀX dw/n，因此梯度为 Xᵀe/n。这里的 1/2 抵消平方求导产生的 2，1/n 则把样本贡献取平均。矩阵微积分并没有引入新的链式法则，只是把标量导数整理成一致的形状。

中心差分 [f(x+h)-f(x-h)]/(2h) 对光滑函数通常有 O(h²) 截断误差，但实际计算还包含约 O(ε/h) 的浮点误差。默认二次函数的中心差分在精确算术下没有截断误差，所以要改为四次函数才能观察两种误差的竞争。

在 PyTorch 中，只有需要梯度的浮点张量应设置 requires_grad=True。backward 默认累加梯度，多轮优化前需清零。detach 切断梯度路径，而不是把张量数值设为零。预处理均值和标准差只在训练集上估计，再应用于验证集和测试集。

## 课堂展开：算例与代码对应
### 矩阵乘法的样本计算

两套房屋，每套有“面积”和“房龄”两个特征：

$$
X=\begin{bmatrix}2&1\\3&2\end{bmatrix},\quad
w=\begin{bmatrix}0.5\\-0.1\end{bmatrix},\quad b=1.
$$

$$
Xw+b=\begin{bmatrix}2\times0.5+1\times(-0.1)+1\\3\times0.5+2\times(-0.1)+1\end{bmatrix}
=\begin{bmatrix}1.9\\2.3\end{bmatrix}.
$$

不是把所有数互相相乘：**每个样本的特征与对应权重相乘，再求和**。

X 的 shape 是 (2,2)，w 是 (2,1)，预测值为什么是 (2,1)？


### 广播导致的标签形状错误

```python
prediction = torch.tensor([[1.0], [2.0], [3.0]])  # (3,1)
target = torch.tensor([1.0, 2.0, 3.0])  # (3,)
error = prediction - target  # (3,3) !
```

$$
\text{error}=\begin{bmatrix}0&-1&-2\\1&0&-1\\2&1&0\end{bmatrix}
$$

本来三条预测都正确，广播却比较了**每条预测与每条标签**。

```python
target = target.reshape(-1, 1)
assert prediction.shape == target.shape
```



**讲解提示：** 现场让学生计算错误 MSE：12/9=4/3；正确 MSE 为 0。这是 AI 生成代码也必须核对 shape 的例子。



### 链式法则的标量计算

设 $x=2,w=1,b=0,y=5$，计算一条样本的损失：

$$
z=wx+b=2,\quad e=z-y=-3,\quad L=\tfrac12e^2=4.5.
$$

反向逐步计算：

$$
\frac{\partial L}{\partial e}=e=-3,\quad
\frac{\partial e}{\partial z}=1,\quad
\frac{\partial z}{\partial w}=x=2.
$$

因此 $\partial L/\partial w=(-3)\times1\times2=-6$，而 $\partial L/\partial b=-3$。

自动微分自动执行这些局部导数的组合；它不会替你判断损失和标签是否正确。


### 梯度累加与清零

```python
w = torch.tensor(1.0, requires_grad=True)
(w * 2).backward()
print(w.grad)  # 2
(w * 3).backward()
print(w.grad)  # 5，而不是 3
```

梯度默认**累加**，因为一个参数可能从多条路径收到贡献。

```python
optimizer.zero_grad()  # 每一轮独立更新前清空
loss.backward()  # 累加这一轮的贡献
optimizer.step()  # 用梯度更新参数
```

有意累加多个小批量可以模拟更大批量，但需正确缩放损失，不能把忘记清零当作该策略。

## 教材细节：从手算到实现

[完整路线](18-textbook-details.md) · [PyTorch 机制核对 Notebook](../notebooks/pytorch-05-mechanics.ipynb)（本地 CPU 执行）。

### 损失归约与梯度尺度

自动微分求的是你实际写出的目标函数的导数。令每项损失为 w_i²，求和的导数是 2w，均值的导数是 2w/n。两者最优点相同，但在固定学习率下更新步长不同。

`backward()` 无参数时需要只有一个元素的输出；向量输出可以先明确求和或求平均，也可以传入同形状的上游梯度。不能仅因为报错就随意加 `.sum()`：先确定希望优化的是哪个目标。

**核对：** 学习率为 0.1，求和后更新得到 [0.8,1.6]；求平均后得到 [0.9,1.8]。若框架损失已经取均值，再除 n 会让这一步额外缩小 n 倍。

**阅读层级：** 核心；[教材 2.5 自动微分](https://zh.d2l.ai/chapter_preliminaries/autograd.html)。

### detach 与计算图

将 x² 的结果分离后，前向数值仍是 9；反向传播只沿 u*x 中未分离的 x 返回梯度，所以得到 9。没有分离时，乘法两条路径都贡献梯度，总计 27。

`detach()` 返回的张量通常与原张量共享存储，不应用随意的原地修改来验证“独立性”；若确实需要独立快照，用 `detach().clone()`。这里只做求导机制核对，不依赖别名行为。

**迁移：** RNN 截断反向传播会保留隐状态的数值、截断其更早历史的计算图。它限制反传范围，并不抹去已有记忆。配套机制 Notebook 分别新建输入验证 27 与 9，避免梯度累加干扰。

**阅读层级：** 核心；[教材 2.5.3 分离计算](https://zh.d2l.ai/chapter_preliminaries/autograd.html)。


## 动手实验

可在课件中编辑运行，也可运行 `python3 snippets/02-preliminaries.py`；交互讲义见 [Notebook](../notebooks/02-preliminaries.ipynb)。

```python
def f(x):
    return (3 * x - 2) ** 2 / 2


x = 1.0
exact = 3 * (3 * x - 2)
for h in [1e-1, 1e-3, 1e-6, 1e-12]:
    numeric = (f(x + h) - f(x - h)) / (2 * h)
    print(f"h={h:.0e}, 导数={numeric:.8f}, 误差={abs(numeric - exact):.2e}")
```

**核对结果：** 默认解析导数为 3；过小的 h 可能放大浮点舍入误差。

**改变条件：** 将 f 改成 x**4，并同步修改 exact；哪种 h 更可靠？

记录原设置、修改设置、观测结果与解释。若结果不符合预期，先检查数据和公式，再检查循环、形状及数值范围。

## 对照实验记录

- **基线：** 运行二次函数的中心差分，核对解析导数 3。
- **修改：** 改为 f(x)=x**4、exact=4*x**3，保留同一组 h。
- **证据：** 列出 h 与绝对误差，区分大步长的截断误差和小步长的舍入误差。
- **先回答：** 为什么不能只用一个差分步长就断言解析梯度正确？

## 课后练习

1. X 是 (8,3)，W 是 (3,5)，XW 是什么形状？
2. 求 f(x)=x⁴ 在 x=2 的导数，并做差分验证。

## 参考答案与讨论

1. (8,5)。若偏置是 (5,)，它沿批量轴广播。
2. 4x³=32；h 过大有截断误差，过小有舍入误差。

## 阅读与拓展

阅读教材本章的其余模型和完整实现，把本讲最小实验推广到真实数据。比较前固定数据划分与评价指标，明确本实验能够说明的机制，以及尚未验证的性能结论。


## 数学视角与推导

### 从微分到反向传播

可微标量函数 $L:\mathbb R^d\to\mathbb R$ 在 $w$ 处的微分是一个线性泛函：

$$\mathrm dL_w[h]=\nabla L(w)^\top h,\qquad L(w+h)=L(w)+\mathrm dL_w[h]+o(\|h\|).$$

欧氏内积把这个线性泛函表示成梯度向量。在非驻点处，由 Cauchy–Schwarz 不等式，单位向量中使一阶变化最小的是 $u_*=-\nabla L/\|\nabla L\|$。若改用 $\langle a,b\rangle_M=a^\top Mb$，其中 $M\succ0$，同一微分对应的梯度变成 $M^{-1}\nabla L$。这说明“最速”依赖度量，也提供理解预条件优化的入口。

最速下降是局部的一阶结论，并不指定安全的有限步长。例：$L(w)=5w^2$，在 $w=1$ 使用步长 $0.3$ 会走到 $-2$，损失由 $5$ 增至 $20$。

对 $z=f(w)\in\mathbb R^m$、$L=\ell(z)$，链式法则给出

$$\mathrm dL=\nabla_z\ell^\top J_f\,\mathrm dw,\qquad \nabla_wL=J_f^\top\nabla_z\ell.$$

$J_f$ 的 shape 为 $m\times d$。反向模式传播的是上游梯度与局部 Jacobian 的乘积；深度学习框架一般使用各算子的局部规则，不需要把全网 Jacobian 存成稠密矩阵。PyTorch 的向量输出需要传入上游向量，例如 `z.backward(v)` 计算 $J_f^\top v$；标量损失通常隐含上游值 1。

#### 仿射层的矩阵梯度

设 $X\in\mathbb R^{n\times d}$、$W\in\mathbb R^{d\times m}$、$b\in\mathbb R^m$，$Z=XW+\mathbf1_n b^\top$，$G=\partial L/\partial Z$。使用 Frobenius 内积：

$$\mathrm dL=\operatorname{tr}(G^\top\mathrm dZ).$$

将 $\mathrm dZ=\mathrm dX\,W+X\,\mathrm dW+\mathbf1_n\mathrm db^\top$ 代入，用迹的循环性质把变化量放在最后，得到

$$\nabla_XL=GW^\top,\quad\nabla_WL=X^\top G,\quad\nabla_bL=G^\top\mathbf1_n.$$

例如 $X=[1,2]$、$W=[3,4]^\top$、$b=0$、$L=Z^2/2$，则 $Z=11$、$G=11$，三个梯度分别为 $[33,44]$、$[11,22]^\top$、$11$。按此顺序核对 shape 和数值，比记忆转置的位置可靠。

对均值损失，$G$ 已包含归约产生的因子；重复除以 $n$ 会使更新过小。共享参数的梯度累加则来自线性性，不是框架的任意约定。


完整路线与练习答案：[数学系视角](19-mathematical-view.md)。

## 数学连接与课堂验收

从微分到梯度：转置到底从哪里来？

梯度可先手算，再用自动微分与有限差分交叉核对。

完整步骤、数值核对与边界条件见 [数学连接讲义](21-concept-connections.md)。

## 补充：张量的轴与归约

取 $X=[[0,1,2],[3,4,5]]$，第 0 轴是样本、第 1 轴是特征。轴数为 2，形状为 (2,3)，总元素数为 6；这些概念均不同于线性代数中的矩阵秩。这里的轴含义是数据约定，框架不会自动判断哪个轴代表样本。

`sum(dim=0)` 对每一列求和，结果为 [3,5,7]，形状 (3,)；`sum(dim=1)` 对每一行求和，结果为 [3,12]，形状 (2,)。默认归约会移去对应的轴；使用 `keepdim=True` 则使该轴长度为 1，输出分别为 (1,3) 与 (2,1)。`mean` 有相同的轴规则，但数值还需除以被平均的项数。

练习：求每条样本的特征均值，并保留二维形状。答案：`X.float().mean(dim=1, keepdim=True)`，结果为 [[1],[4]]，形状 (2,1)。整数张量先转换为浮点张量再求均值。

## 补充：广播的形状推导

广播从最右侧对齐轴；每对长度必须相等，或至少有一方为 1。缺失的左侧轴视为长度 1。对齐后，长度 1 的轴按另一方的长度扩展。不要简单把广播理解为自动把一个向量变成行向量或列向量：扩展方向由实际形状决定。

(2,1) 与 (3,) 对齐为 (2,1) 与 (1,3)，所以逐元素相加得到 (2,3)。本例 [[10],[20]] + [1,2,3] 得到 [[11,12,13],[21,22,23]]。但 (2,3) 与 (2,) 的最右轴冲突，不能广播。矩阵乘法的规则不同：`@` 收缩内侧维度，`*` 是逐元素操作。

练习：预测形状 (B,1)，标签形状 (B,)，为何可能产生 (B,B)？答案：标签左补为 (1,B)，两个单例轴分别扩展，每条预测与每条标签配对；应先统一标签形状为 (B,1)。B=1 时错误可能暂时不暴露，因此不能只用单样本检查。
