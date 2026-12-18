# 第一课：可复现的 Python 项目

解压后用编辑器打开这个目录；所有命令在包含 `pyproject.toml` 的目录运行。需要先安装 uv，参见 [官方安装说明](https://docs.astral.sh/uv/getting-started/installation/)。

```sh
uv sync --locked
uv run --locked main.py
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv run --locked jupyter lab
```

运行 `main.py` 时，解释器路径应位于本项目的 `.venv`，基线 MSE 应为 `37.0`。两项 Ruff 检查和全部 pytest 测试均应通过。项目使用 Python 3.12，首次同步需要联网下载锁定的依赖。需要安装解释器时可运行 `uv python install 3.12`。

`uv sync --locked` 会安装 NumPy、Matplotlib、PyTorch、torchvision 和 HTTPX，以及 dev 组中的 Ruff、pytest、JupyterLab 和 ipykernel。

## 编辑器和 Notebook

VS Code：安装推荐扩展，执行 `Python: Select Interpreter` 选择本项目 `.venv`。已有工作区的选择不一定被 `defaultInterpreterPath` 覆盖。Notebook 右上角还需单独选择该环境的 kernel。

Zed：选择项目 `.venv` 的 Python toolchain；使用内置 Ruff。Notebook 的统一课堂路径是通过终端运行 `uv run --locked jupyter lab`，然后在浏览器打开 JupyterLab。两个编辑器共享 `pyproject.toml` 规则；命令行检查是验收标准。

在脚本或 Notebook 中执行 `import sys; print(sys.executable)`，与终端 `uv run python -c "import sys; print(sys.executable)"` 比较。环境出错时先检查路径，不要先反复安装包。不要将 `.venv` 提交给 Git。

## 开发与提交

若把解压目录作为全新的 Git 仓库，先运行 `git init`；已经在课程仓库中工作则无需重复初始化。首次提交前按 Git 提示配置自己的作者信息。

```sh
uv add matplotlib
uv add --dev pytest
uv run ruff check --fix .
uv run ruff format .
uv run pytest -q
git diff
```

pytest 已在模板的 dev 组中，这里演示开发依赖的声明方式。新依赖通过 `uv add` 写入声明与锁文件；不要只在环境里临时安装然后忘记记录。`--fix` 的修改也应检查 diff。升级依赖是单独的一次改动，例如 `uv lock --upgrade-package numpy`，之后重新运行测试。

提交源码、测试、`pyproject.toml`、`uv.lock`、`.python-version` 和共享编辑器配置；忽略 `.venv`、缓存、`.env`、数据及模型输出。不要提交 Notebook 的敏感输出、API 密钥或带令牌的 Jupyter 地址。锁文件记录软件解析结果，并不保证跨硬件训练逐位相同；还要记录数据、随机种子、设备、参数与 Git 提交。

## 验证 PyTorch 环境

同步完成后，在项目根目录查看 PyTorch 版本和 CUDA 可用性。

```sh
uv run --locked python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CPU 环境下 CUDA 可用性应为 `False`。在项目根目录启动 JupyterLab，打开 `course-materials/notebooks/` 中的课程 Notebook。

完整讲解：[第一课环境搭建讲义](https://zheng-teachings.netlify.app/deep-learning-ai/materials/notes/20-development-environment.md)。

## RNN、GRU 与 Transformer 动作识别实验

用同一段手机六轴信号比较循环网络和自注意力。查看[课堂演示与工程说明](activity_recognition/README.md)或打开[逐步实验 Notebook](activity_recognition/notebooks/activity-recognition.ipynb)。以下命令会训练或恢复四组模型，生成可离线打开的 `outputs/har-class/report.html`。

```sh
uv run --locked python -m activity_recognition demo --run-dir outputs/har-class --resume
```

## Fashion-MNIST 完整实验

[独立 Notebook](fashion_mnist/notebooks/fashion-mnist.ipynb) 从第 5 章拆出，覆盖数据划分与预处理、训练/验证、持久化日志、checkpoint、按轮恢复、最终测试和图片推理。Notebook 与命令行共用 [fashion_mnist 模块](fashion_mnist/)。

在项目根目录运行：

```sh
uv run --locked python -m fashion_mnist train --run-dir outputs/fashion-mlp
uv run --locked python -m fashion_mnist test --checkpoint outputs/fashion-mlp/best.pt
uv run --locked python -m fashion_mnist predict --checkpoint outputs/fashion-mlp/best.pt --image garment.png
```

默认复用 `notebooks/data/` 中的数据，首次缺失时下载；用 `--data-dir` 指定其他位置，`--no-download` 要求只使用本地缓存。自动选择 CUDA / MPS / CPU，也可通过 `--device cpu` 指定设备。Notebook 的配置 cell 会显示实际路径与设备。

命令行默认模型是 MLP，独立 Notebook 当前选用 CNN。对照实验可用 `--architecture cnn` 选择轻量 CNN，用 `--augment` 启用随机裁剪。比较增强效果时，为同一个 CNN 分别运行有增强和无增强两次，并使用相同的种子、数据划分和训练预算。

```sh
uv run --locked python -m fashion_mnist train --architecture cnn --run-dir outputs/fashion-cnn
uv run --locked python -m fashion_mnist train --architecture cnn --augment --run-dir outputs/fashion-cnn-aug
uv run --locked python -m fashion_mnist test --checkpoint outputs/fashion-cnn-aug/best.pt --shift-pixels 4
```

`--shift-pixels 4` 同时评估原图与上下左右平移 4 像素后的对应图片。方向由 checkpoint 里的种子生成。同一个种子下，不同模型接受相同的测试扰动。报告包含准确率变化、预测变更比例、各类召回率和两张混淆矩阵。配套讲义《卷积与局部结构》中的「服饰图像对构图偏移的稳健性」小节介绍了评估方法。

每个实验使用独立的输出目录，已存在的产物不会被新训练覆盖。目录中包含：

| 文件 | 内容 |
|---|---|
| `config.json` / `environment.json` | 超参数、版本、设备、Git 信息和实验代码摘要 |
| `train.log` | 每轮训练/验证、恢复和早停事件 |
| `metrics.jsonl` | 每轮 loss、accuracy、实际使用与下一轮学习率、耗时和早停计数 |
| `best.pt` | 验证 loss 最佳模型，包含配置、类别和训练子集的归一化参数 |
| `last.pt` | 模型、优化器、调度器、早停计数、历史、数据索引/指纹和随机状态 |
| `test.json` | 最佳模型在官方测试集上的 loss、accuracy、各类召回率与混淆矩阵，可选平移对照 |

演示中断后恢复（余弦调度始终沿用最初的 10 轮周期）：

```sh
uv run --locked python -m fashion_mnist train --run-dir outputs/resume-demo --epochs 10 --stop-after 3
uv run --locked python -m fashion_mnist train --run-dir outputs/resume-demo --resume
```

恢复以最近完成的 epoch 为边界，恢复 Python、NumPy、PyTorch 和 DataLoader RNG；worker 每轮重新创建。保持配置、代码、环境和设备一致，修改模型或调度周期时创建新实验。跨硬件/版本不保证逐位相同。测试覆盖连续训练与恢复训练的一致性（包含 Dropout、随机裁剪及多 worker）、早停恢复、样本加权指标与图片推理，全程不需要联网：

```sh
uv run --locked pytest -q
```
