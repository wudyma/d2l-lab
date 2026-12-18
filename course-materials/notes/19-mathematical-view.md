# 数学系视角：从假设、推导到可检验的结论

本课程面向具备 Python 基础的数学系学生，从零介绍深度学习。使用本科线性代数、微积分和基础概率；不要求预先学过神经网络、测度论或统计学习理论。若概率课程尚未修读，可先复习本讲的期望、协方差和条件抽样定义。

本讲是对应章节的数学主线。课堂完成核心推导，SVD 正则化和无放回方差作为拓展；48 学时与原有上机时间保持不变。推导用于解释代码，数值实验用于检验公式和暴露边界，实验本身不替代证明。

## 1. 经验风险：训练时到底最小化什么？

记样本 $S=((x_1,y_1),\ldots,(x_n,y_n))\sim P^n$，模型为 $f_\theta$，损失为 $\ell$。总体风险与经验风险分别为

$$R(\theta)=\mathbb E_P\ell(f_\theta(x),y),\qquad \hat R_S(\theta)=\frac1n\sum_{i=1}^n\ell(f_\theta(x_i),y_i).$$

对预先固定、与 $S$ 无关的参数，以及可积损失，期望的线性性给出 $\mathbb E_S\hat R_S(\theta)=R(\theta)$。然而训练算法输出 $\hat\theta=\mathcal A(S)$，参数本身也是样本的函数。不能把固定参数公式中的 $\theta$ 换成 $\hat\theta(S)$ 后仍声称无偏。

**可计算的反例**：总体标签 $Y\sim N(0,1)$，模型只输出常数 $\theta$，平方损失，训练算法选择样本均值 $\bar Y$。则平均训练误差的期望是 $(n-1)/n$；独立新样本的平均测试风险是 $1+1/n$。两者相差 $2/n$，尽管对每个固定的常数预测器，经验风险都是无偏估计。

推导：$\sum_i(Y_i-\bar Y)^2=\sum_iY_i^2-n\bar Y^2$，取期望得到 $n-1$。新标签 $Y'$ 独立于训练集，$\mathbb E(Y'-\bar Y)^2=\operatorname{Var}(Y')+\operatorname{Var}(\bar Y)=1+1/n$。

**实践**：用验证集选择超参数后，验证分数也会受到反复选择的影响；测试集留到最终评估。AI 工具提出的模型修改也算选择过程的一部分。

## 2. 从微分到反向传播

可微标量函数 $L:\mathbb R^d\to\mathbb R$ 在 $w$ 处的微分是一个线性泛函：

$$\mathrm dL_w[h]=\nabla L(w)^\top h,\qquad L(w+h)=L(w)+\mathrm dL_w[h]+o(\|h\|).$$

欧氏内积把这个线性泛函表示成梯度向量。在非驻点处，由 Cauchy–Schwarz 不等式，单位向量中使一阶变化最小的是 $u_*=-\nabla L/\|\nabla L\|$。若改用 $\langle a,b\rangle_M=a^\top Mb$，其中 $M\succ0$，同一微分对应的梯度变成 $M^{-1}\nabla L$。这说明“最速”依赖度量，也提供理解预条件优化的入口。

最速下降是局部的一阶结论，并不指定安全的有限步长。例：$L(w)=5w^2$，在 $w=1$ 使用步长 $0.3$ 会走到 $-2$，损失由 $5$ 增至 $20$。

对 $z=f(w)\in\mathbb R^m$、$L=\ell(z)$，链式法则给出

$$\mathrm dL=\nabla_z\ell^\top J_f\,\mathrm dw,\qquad \nabla_wL=J_f^\top\nabla_z\ell.$$

$J_f$ 的 shape 为 $m\times d$。反向模式传播的是上游梯度与局部 Jacobian 的乘积；深度学习框架一般使用各算子的局部规则，不需要把全网 Jacobian 存成稠密矩阵。PyTorch 的向量输出需要传入上游向量，例如 `z.backward(v)` 计算 $J_f^\top v$；标量损失通常隐含上游值 1。

### 仿射层的矩阵梯度

设 $X\in\mathbb R^{n\times d}$、$W\in\mathbb R^{d\times m}$、$b\in\mathbb R^m$，$Z=XW+\mathbf1_n b^\top$，$G=\partial L/\partial Z$。使用 Frobenius 内积：

$$\mathrm dL=\operatorname{tr}(G^\top\mathrm dZ).$$

将 $\mathrm dZ=\mathrm dX\,W+X\,\mathrm dW+\mathbf1_n\mathrm db^\top$ 代入，用迹的循环性质把变化量放在最后，得到

$$\nabla_XL=GW^\top,\quad\nabla_WL=X^\top G,\quad\nabla_bL=G^\top\mathbf1_n.$$

例如 $X=[1,2]$、$W=[3,4]^\top$、$b=0$、$L=Z^2/2$，则 $Z=11$、$G=11$，三个梯度分别为 $[33,44]$、$[11,22]^\top$、$11$。按此顺序核对 shape 和数值，比记忆转置的位置可靠。

对均值损失，$G$ 已包含归约产生的因子；重复除以 $n$ 会使更新过小。共享参数的梯度累加则来自线性性，不是框架的任意约定。

## 3. 最小二乘的三种视角

把偏置并入常数特征，考虑 $L(w)=\|Xw-y\|^2/(2n)$。微分得到梯度 $X^\top(Xw-y)/n$，Hessian 为 $X^\top X/n\succeq0$。这是凸二次型，因此驻点是全局最优点。

1. **优化视角**：正规方程 $X^\top Xw=X^\top y$。
2. **几何视角**：$y-Xw\perp\operatorname{col}(X)$，预测是 $y$ 到列空间的正交投影。
3. **统计视角**：若 $y_i=x_i^\top w+\epsilon_i$，且噪声独立服从 $N(0,\sigma^2)$，负对数似然去掉与 $w$ 无关的常数后与平方损失成正比。

列满秩时 $X^\top X\succ0$，参数解唯一。缺秩时，若 $w_*$ 是一个最优解，则 $w_*+v$ 对任意 $v\in\ker X$ 也是最优解，且所有解产生同一个预测。令 $X=[u,u]$、$y=u\ne0$，所有满足 $w_1+w_2=1$ 的参数都达到零损失。

**数值实现**：可使用 `torch.linalg.lstsq(X, y).solution`。显式求逆既非必要，也容易在病态问题中放大误差；理论中的逆矩阵表达式不能机械翻译成 `inverse() @ ...`。

## 4. softmax：梯度、Hessian 与不变性

单样本分类损失为 $\ell(z)=-z_y+\log\sum_j e^{z_j}$。令 $p_j=e^{z_j}/\sum_k e^{z_k}$，则

$$\frac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j),\quad \nabla\ell=p-e_y,\quad H=\operatorname{diag}(p)-pp^\top.$$

取 $J\sim p$，则 $v^\top Hv=\mathbb E[v_J^2]-\mathbb E[v_J]^2\ge0$。这是凸性的一个概率证明；$H$ 也等于类别 one-hot 随机向量的协方差矩阵。有限 logits 下所有 $p_j>0$，零空间正是公共常数方向。

由 $\ell(z+c\mathbf1)=\ell(z)$，可独立核对 $\mathbf1^\top\nabla\ell=0$ 及 $H\mathbf1=0$。如果实现打破了这些恒等式，应检查类别轴、归约与数值溢出。

**适用边界**：此处凸性是关于 $z$ 的。如果 $z$ 是参数的仿射函数，复合损失仍凸；如果 $z=f_\theta(x)$ 是多层网络，不再能作此推断。可分数据上的无正则逻辑回归还可能只有损失下确界，而没有有限的最优参数。

对应实验：`18-stable-softmax.ipynb` 验证公共平移、解析梯度和中心差分。将差分步长从 $10^{-2}$ 逐渐减至 $10^{-12}$，区分截断误差与浮点消减。

## 5. 岭回归：正则化如何改变谱？（拓展）

为对应均值损失，令 $A=X/\sqrt n$、$c=y/\sqrt n$。考虑对所有坐标使用同一惩罚的目标

$$L_\lambda(w)=\frac12\|Aw-c\|^2+\frac\lambda2\|w\|^2,\quad\lambda>0.$$

正规方程变成 $(A^\top A+\lambda I)w=A^\top c$。对于紧 SVD $A=U_r\Sigma_rV_r^\top$，

$$w_\lambda=\sum_{j=1}^r\frac{\sigma_j}{\sigma_j^2+\lambda}(u_j^\top c)v_j.$$

未正则化的最小范数解使用系数 $1/\sigma_j$；正则化相当于再乘 $\sigma_j^2/(\sigma_j^2+\lambda)$。当 $\sigma_j$ 很小时收缩更强。令 $A=\operatorname{diag}(1,0.01)$、$c=(1,0.01)$，最小二乘解为 $(1,1)$；若第二个观测增加 $0.01$，第二个参数增加 1。取 $\lambda=0.01$ 后，相同扰动只改变第二参数约 $0.009901$。稳定性提升同时改变了无噪声解，体现偏差与敏感性的取舍。

若偏置不惩罚，用对应的半正定惩罚矩阵替代 $I$，上面的统一谱滤波表达式不一定直接成立。普通 SGD 中加入 L2 梯度与乘法权重衰减的联系，也不能无条件推广到自适应预条件更新。

## 6. 结构归纳偏置：卷积、RNN 与注意力

### 卷积是结构化矩阵

固定长度为 2 的核 $(a,b)$，无填充、步幅 1 的互相关可写作 $y=T_kx$，其中 $T_k$ 的三行分别为 $(a,b,0,0)$、$(0,a,b,0)$、$(0,0,a,b)$。稀疏性对应局部连接，对角方向上重复系数对应参数共享，输入梯度为 $T_k^\top g$。

无限格点或合适的周期边界、步幅 1 下，卷积与平移算子可交换，即平移等变；有限边界和下采样需要另行处理。等变不等于不变，识别任务中的输出不变性可能来自后续汇聚或训练。

### RNN 的梯度是 Jacobian 的乘积

对于 $h_t=\tanh(Wh_{t-1}+Ux_t+b)$，$J_t=D_tW$，其中 $D_t=\operatorname{diag}(1-h_t^2)$。固定输入序列，状态敏感度是 $J_t\cdots J_{s+1}$，其谱范数不大于各因子谱范数的乘积。

若各因子都不超过 $\rho<1$，这是指数衰减的充分条件。若上界很大，只能说不能据此排除爆炸，不能断言一定爆炸；不同矩阵的方向对齐、激活饱和和非正规性都会影响结果。损失对共享参数的梯度还要累加多个时刻的路径。梯度裁剪限制已计算的梯度，不能恢复因衰减而丢失的学习信号。

### 注意力是输入依赖的行随机矩阵

单头、未施加注意力 dropout、输出投影之前，$A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt{d_k})$ 非负且每行和为 1，因此 $o_i=\sum_jA_{ij}v_j$ 在 values 的凸包中。标量 values $(2,5,11)$ 配权重 $(0.2,0.3,0.5)$ 得到 $7.4$。

固定 $Q,K$ 时，映射 $V\mapsto AV$ 线性；整个自注意力对输入一般非线性。凸包结论不能不加解释地应用于多头拼接后的输出投影、残差和 dropout。因果掩码还要求每一行至少有一个可见 key，整行 $-\infty$ 的 softmax 没有通常意义下的有效归一化。

## 7. 梯度下降：谱给出精确答案

设 $L(w)=w^\top Hw/2$，$H=Q\Lambda Q^\top\succ0$。换到特征坐标 $u=Q^\top w$ 后，梯度下降的每个坐标满足

$$u_{t,j}=(1-\eta\lambda_j)^t u_{0,j}.$$

因此对所有初值收敛到零，当且仅当 $\max_j|1-\eta\lambda_j|<1$，即 $0<\eta<2/\lambda_{\max}$。等号处，最高曲率方向符号交替但幅度不变；更大的步长使该方向中非零的初始分量发散。

对于正特征值，最坏方向的绝对倍率由谱区间的端点决定。让两个端点幅度相等，即 $1-\eta\lambda_{\min}=-(1-\eta\lambda_{\max})$，得到

$$\eta_* = \frac2{\lambda_{\min}+\lambda_{\max}},\qquad \rho_* = \frac{\kappa-1}{\kappa+1}.$$

这里 $\rho$ 是参数误差的最坏收缩因子；二次损失满足 $L(w_t)\le\rho^{2t}L(w_0)$。半正定矩阵的零空间方向保持初值，不能声称所有参数都趋于零。非凸神经网络的 Hessian 随位置改变，上式不是一般神经网络的全局学习率定理。

**交互图**：固定 $\lambda_1=1$，调节 $\kappa=\lambda_2$ 和 $\eta\lambda_2$；用旋转 30° 的坐标显示等高线。初值在特征坐标为 $(2,1)$。先让学生预测“临界”按钮的现象，再看图。轨迹自动缩放，比较稳定性时以数值 $\rho$ 与损失为准，不把图面大小误读为实际尺度。

**代码验证**：`24-spectral-descent.ipynb` 默认 $H=\operatorname{diag}(1,10)$、$\eta=0.16$。改成 $0.2$ 时第二坐标不衰减，改成 $0.21$ 时第二坐标幅度增长。把第二特征值改成 1 后，检查 $\eta=1$ 是否一步到零。

## 8. SGD：把“随机”说清楚

给定当前参数 $\theta$，令固定数据集上的单样本梯度为 $g_1,\ldots,g_n$，均值为 $\bar g$，均匀抽一个索引所得梯度的协方差为

$$\Sigma=\frac1n\sum_i(g_i-\bar g)(g_i-\bar g)^\top.$$

独立均匀有放回抽取 $B$ 次，则 $\hat g_B=B^{-1}\sum_b g_{I_b}$ 满足 $\mathbb E[\hat g_B\mid\theta]=\bar g$。协方差展开时独立样本的交叉项为零，因此 $\operatorname{Cov}(\hat g_B\mid\theta)=\Sigma/B$。

如果是从固定参数对应的梯度集合里均匀无放回抽取 $B$ 个、$1\le B\le n$、$n>1$，不同抽样位置的协方差为 $-\Sigma/(n-1)$；代入得到 $\frac{n-B}{B(n-1)}\Sigma$。$B=n$ 时恰为全批量，方差为零。

实际训练常先打乱数据再依次遍历。到某一步时，当前参数与先前抽到的样本相关，剩余样本集合也依赖抽样历史；不能直接用“每个样本一开始地位相同”断言每一步对当前参数条件无偏。

**精确而非随机近似的实验**：单样本标量梯度取 $(-2,0,4)$。枚举所有有放回批次，则均值为 $2/3$，单样本方差为 $56/9$；$B=2$ 时均值仍为 $2/3$，方差变为 $28/9$。新 Notebook 直接枚举这些结果，随后可自行加入随机抽样与置信区间。

## 9. 练习与答案

1. 为什么 $X$ 缺秩时预测仍唯一？**答**：最优预测是闭子空间 $\operatorname{col}(X)$ 上唯一的正交投影；参数可以沿 $\ker X$ 改变。
2. $H=\operatorname{diag}(1,10)$ 的最优常步长与误差收缩因子？**答**：$2/11$ 和 $9/11$；不要把误差倍率与损失倍率混淆。
3. 当 $H=\operatorname{diag}(0,10)$ 时，步长 0.1 从 $(2,1)$ 出发会到哪里？**答**：一步到 $(2,0)$，之后不再变化；它是最优解，但不是零向量。
4. 卷积矩阵 $T_k$ 中，同一个核参数多次出现，核梯度如何得到？**答**：累加所有共享位置的贡献；例如 $\partial L/\partial a=\sum_{i=1}^3g_ix_i$。
5. $H=\operatorname{diag}(p)-pp^\top$ 为什么有零特征值？**答**：$H\mathbf1=0$，对应 logits 的公共平移不变性。
6. 条件数 1 是否意味着任何步长都快？**答**：否；仍需满足稳定范围。$H=10I$ 时，步长 1 会发散。
7. 用 AI 工具检查推导时应要求什么？**答**：明确对象和维度、列出适用假设、验证一个可手算例子、构造去掉假设后的反例，再与自动微分或中心差分对照。流畅的解释不构成证明。

## 阅读与来源

按教材核心概念自行展开推导与算例；谱分析、秩亏反例和条件抽样说明是面向数学系的补充，不标作教材原文：

- [D2L 2.3 线性代数](https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html)、[2.5 自动微分](https://zh.d2l.ai/chapter_preliminaries/autograd.html)
- [3.1 线性回归](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html)、[3.4 softmax 回归](https://zh.d2l.ai/chapter_linear-networks/softmax-regression.html)
- [4.5 权重衰减](https://zh.d2l.ai/chapter_multilayer-perceptrons/weight-decay.html)
- [11.2 凸性](https://zh.d2l.ai/chapter_optimization/convexity.html)、[11.3 梯度下降](https://zh.d2l.ai/chapter_optimization/gd.html)、[11.5 小批量随机梯度下降](https://zh.d2l.ai/chapter_optimization/minibatch-sgd.html)
