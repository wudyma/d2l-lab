# 同一段手机信号，四种序列模型

手机放在腰间。读入一段 2.56 秒的六轴信号，识别步行、上楼、下楼、坐、站、躺。每个窗口有 64 个时间步，模型输出六个类别的 logits。

## 课堂入口

在仓库根目录运行。首次准备依赖用 `uv sync --locked`。数据已在仓库内，依赖就绪后可以离线演示。

```sh
uv run --locked python -m activity_recognition demo --run-dir outputs/har-class --resume
uv run --locked jupyter lab activity_recognition/notebooks/activity-recognition.ipynb
```

第一条命令会补齐缺少的训练、续跑中断的轮次、复用已完成的权重并重新评估。用浏览器打开 `outputs/har-class/report.html`，远程 Rex 终端也可执行 `preview outputs/har-class/report.html`。页面内置已算好的示例和全量测试指标，切换时无需 Python 服务。第二条命令打开[可逐格运行的 Notebook](notebooks/activity-recognition.ipynb)，能替换任意测试窗口、重训和查看模型中间张量。

### 建议讲法

1. **猜动作。** 先看波形，再点「显示模型预测」和「揭晓动作」。默认配置下，窗口 #68 来自受试者 2，四个模型都预测上楼。点「打乱时间」，RNN 和 GRU 改判为步行。换到 #162 看有位置向量的 Transformer 改判。窗口 #7 则是四个模型一起出错的例子。
2. **看结构。** 「拆开模型」左侧看 RNN 的 24 维隐状态，右侧切换 4 个注意力头。每行对应一个查询时刻，颜色按当前头的最大值缩放。整段动作已经发生，因此使用双向可见的编码器，无需因果遮罩。
3. **看全体。** 「比较测试结果」对照验证曲线、最佳轮次和混淆矩阵。时间重排保留每一步的六轴组合。改判数和 macro F1 变化描述不同的现象，改对和改错会相互抵消。页面刻意挑选了有对比的样本，评分始终使用全部 648 段测试信号。
4. **改代码。** 在 Notebook 里更换 `index` 和 `head`。把 `RETRAIN` 改成 `True` 后从头运行，结果保存在新的时间戳目录。

## 与 Fashion-MNIST 对应的工程流程

| 文件 | 职责 |
| --- | --- |
| `config.py`、`data.py` | 参数检查、按人留出验证集、仅从训练集估计标准化参数 |
| `model.py` | 原始 RNN、GRU、单层 Transformer 编码器、移除位置向量的对照组 |
| `training.py`、`checkpoint.py` | 训练、宏平均 F1 选模、按轮恢复。复用 `fashion_mnist.checkpoint` 的原子写入工具 |
| `inference.py` | 从检查点恢复预处理和权重、单段预测、分类召回率、混淆矩阵、分人准确率和时间乱序测试 |
| `benchmark.py`、`report.py`、`classroom.html` | 统一实验、导出可离线打开的交互页面 |
| `__main__.py` | `train`、`test`、`predict`、`demo` 命令入口 |

### 单独训练和恢复

下面用一个新的实验目录，中断在第 3 轮，随后按保存的计划继续到第 24 轮。可以把 `--architecture` 换成 `rnn`、`gru` 或 `no_position`，同时换用空目录。省略 `--run-dir` 会生成时间戳目录。

```sh
uv run --locked python -m activity_recognition train --architecture transformer --epochs 24 --stop-after 3 --run-dir outputs/har-example
uv run --locked python -m activity_recognition train --run-dir outputs/har-example --resume
uv run --locked python -m activity_recognition test --checkpoint outputs/har-example/best.pt
uv run --locked python -m activity_recognition predict --checkpoint outputs/har-example/best.pt --index 68 --top-k 3
```

外部信号可用 `--window` 代替 `--index`。接受无表头逗号分隔 CSV 或 NumPy `.npy`，矩阵形状为 64 × 6，按时间排列。列顺序为总加速度 XYZ（g）和角速度 XYZ（rad/s）。使用与课程数据一致的采样、方向和预处理，保留物理单位。运行 Notebook 的单样本单元可以导出示例 CSV。

```sh
uv run --locked python -m activity_recognition predict --checkpoint outputs/har-class/gru/best.pt --window outputs/har-class/window-68.csv
uv run --locked pytest -q tests/test_activity_recognition.py
```

每个模型保存 `config.json`、`environment.json`、`split.json`、`train.log`、`metrics.jsonl`、`best.pt` 和 `last.pt`。测试后生成 `test.json`。完整对比另存 `comparison.json` 和 `report.html`。结果位于 Git 忽略的 `outputs/` 下。若只想快速验证全流程，可运行 `uv run --locked python -m activity_recognition demo --epochs 2`。续跑自定义轮数的对比时沿用相同的 `--epochs`。

## 实验边界

使用 [UCI HAR 课程子集及其授权说明](../course-materials/datasets/README.md)。原始数据由 Jorge Reyes-Ortiz、Davide Anguita、Alessandro Ghio、Luca Oneto 和 Xavier Parra 提供，[UCI 2013](https://doi.org/10.24432/C54S4K)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。课程版按人、动作抽样，保留总加速度和角速度，相邻两点取均值，标签改为 0 到 5。

沿用课程脚本的划分。21 名训练池受试者中固定留出 4 人验证，官方测试组 9 人。训练、验证、测试各 1224、288、648 段。所有模型使用单线程 CPU、隐层宽度 24、AdamW、学习率 0.002、批大小 64 和梯度裁剪 1。随机种子分别为模型 32、批次 33、乱序 34、划分 41。恢复时会核对数据摘要和配置，保存优化器、模型及随机状态。

循环模型读取最后一步，Transformer 使用全序列均值。模型参数量不同，固定种子下的结果只描述本次设置。无位置向量时，自注意力随输入重排，均值池化使预测对重排保持不变。单次乱序实验不足以断言位置编码无用。
