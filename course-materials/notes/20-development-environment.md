# 第一课：Python 环境、编辑器与可复现实验

面向有 Python 基础的数学系学生。目标是把“我这里能运行”变成“同学按说明也能运行”。本节约 25 分钟讲解、30 分钟实操，计入第一课原有学时；安装工具与下载可作为课前准备。课堂主线是 **uv 按项目管理 + Ruff + pytest + VS Code / Jupyter**，Zed、conda 和 venv/pip 提供等价入口或替代路线。

[下载完整项目模板](https://zheng-teachings.netlify.app/deep-learning-ai/materials/d2l-starter.zip)；仓库内模板位于 `teachings/deep-learning-ai/starter/`。线上下载入口：[课程资料](https://zheng-teachings.netlify.app/deep-learning-ai/materials/)。

## 1. 先建立分工，而不是安装所有工具

| 层次 | 职责 | 本课选择 |
| --- | --- | --- |
| 解释器 | 执行 Python，决定语法和 ABI | Python 3.12 系列 |
| 环境与依赖 | 隔离项目，记录依赖，重建软件集合 | uv project；已有实验室可选 conda |
| 包安装器 | 向选定解释器的环境安装 Python 包 | uv 内部安装；传统路线用 pip |
| 编辑器 | 编辑、跳转、诊断、调试、打开终端 | VS Code 或 Zed |
| Notebook kernel | 实际执行单元格的进程 | 本项目 .venv 中的 Python |
| 质量工具 | 格式、静态问题、类型与行为 | Ruff、编辑器类型服务、pytest |

pip 本身不创建隔离环境，venv 才创建环境目录；conda 还能管理 Python 与其他原生二进制依赖。uv 的 project 接口围绕 `pyproject.toml`、`uv.lock` 和 `.venv` 工作。本课不要求把三种环境管理方式一起装上。传统工具边界见 [Python Packaging 指南](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/)。

Python 3.12 是课程的兼容性基线，使用仍受支持的补丁版本，记录 `python --version`。项目声明的 Python 范围与 `.python-version` 的选择不是同一个作用：前者参与依赖解析，后者用于选择解释器。模板约束为 `>=3.12,<3.13`，选择文件为 `3.12`；没有把补丁号冒充跨机器的完全一致保证。

## 2. 安装 uv：只选一条路径

macOS 已有 Homebrew：

```sh
brew install uv
```

Windows PowerShell 已有 WinGet：

```powershell
winget install --id=astral-sh.uv -e
```

Linux / macOS 的官方安装器：

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

运行前确认来源为官方，安装脚本可以先下载阅读。没有 WinGet 的 Windows 可使用官方 PowerShell 安装器，按 [uv 安装文档](https://docs.astral.sh/uv/getting-started/installation/)操作。安装后重开终端，用 `uv --version` 检查 PATH，再执行 `uv python install 3.12`。网络慢时不要重复启动多个安装过程，先阅读错误中的 URL、证书或连接原因；使用学校认可的镜像时记录源配置，不把 `--trusted-host` 当作默认排错方法。

这些是本机命令，不在课件的浏览器 Python 编辑器中执行。网页实验使用独立的 Pyodide 环境，与电脑上的 `.venv` 无关。

## 3. 从零新建，或使用模板

新建项目时，在希望保存课程作业的父目录执行：

```sh
uv init --bare --python 3.12 d2l-lab
cd d2l-lab
uv python pin 3.12
uv add numpy
uv add --dev ruff pytest jupyterlab ipykernel
```

`--bare` 创建最小项目，不预设应用包结构；然后编写 `main.py` 和测试。此路线适合理解过程。使用模板时已包含配置与程序，**不要重复 init/add**，直接在解压后的 `d2l-lab` 目录执行：

```sh
uv sync --locked
uv run --locked main.py
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

预期输出中 Python 路径位于本项目 `.venv`，MSE 为 `37.0`，三个测试通过。说明 uv 按项目运行命令的机制见 [uv 项目指南](https://docs.astral.sh/uv/guides/projects/)。不要在已有 JavaScript 课程仓库根目录误建 Python 项目；本仓库内测试模板，应先 `cd teachings/deep-learning-ai/starter`。

## 4. 项目里应该保存什么？

```text
d2l-lab/
├── pyproject.toml         # 直接依赖、Python 范围、检查规则
├── uv.lock                # 解析结果，交给 uv 维护
├── .python-version        # Python 版本选择
├── .gitignore             # 排除环境、缓存、凭据与大产物
├── main.py                # 可独立运行的实验
├── tests/test_baseline.py # 验证数学行为和输入边界
├── .vscode/               # 团队共享的 VS Code 配置
├── .zed/                  # 团队共享的 Zed 配置
└── .venv/                 # 同步时创建，不提交
```

模板把 NumPy 声明为运行依赖，把 Ruff、pytest、JupyterLab 和 ipykernel 放入 dev 组；`uv sync` 默认包含 dev 组。小型教学应用不需要为了使用 uv 而立即发布成 Python 包；代码扩大后可以提取 `src/` 包结构。数据、模型权重和实验输出按单独策略保存，README 写明来源、下载方法和所需目录。

解压模板本身没有 `.git`。若作为新作业仓库使用，先运行 `git init`，设置自己的 Git 作者信息；若已经在课程仓库内工作则无需重复初始化。Git 记录代码、配置、依赖声明与锁文件；不要记录 `.venv`、缓存、API 密钥或私人数据。Notebook 提交前检查输出，确保“重启 kernel 后从头运行”仍然成立。协作时优先审查源代码差异，不把庞大的执行输出混在逻辑修改里。

## 5. 依赖生命周期：开发和复现分开理解

新增依赖用 `uv add matplotlib`，开发工具用 `uv add --dev pytest`，删除用 `uv remove 包名`。这些是有意改变环境的操作；不要只运行一次 `pip install` 后忘记写进声明。

已有项目的复现使用 `uv sync --locked` 和 `uv run --locked ...`。`--locked` 会检查锁文件是否与项目声明一致，若过期则报错；`--frozen` 不做这一新鲜度检查，不是更严格的同义词。`uv sync` 默认精确同步，可能移除没有声明的包。详细语义见 [锁定与同步](https://docs.astral.sh/uv/concepts/projects/sync/)。

升级应作为一次可审查改动：

```sh
uv lock --upgrade-package numpy
uv sync --locked
uv run --locked pytest -q
git diff -- pyproject.toml uv.lock
```

锁文件控制依赖解析，不能消除所有实验差异。报告还应包含 Python 补丁版本、系统/架构、GPU/驱动、数据版本、随机种子、超参数和 Git 提交号。不要手工编辑锁文件，也不要在每次运行时把所有依赖升级到最新版。

## 6. conda 路线：适用于已有实验室环境

若课程或实验室已经有 conda 方案，使用独立的项目环境：

```sh
conda create -n d2l-lab python=3.12 numpy jupyterlab pip
conda activate d2l-lab
python -c "import sys; print(sys.executable)"
conda env export --from-history > environment.yml
```

同学可用 `conda env create -f environment.yml` 重建。记录所用 channel，不随意混用不相容的源。不要把所有课程依赖堆进 base。

如有 conda 未提供的包，在当前环境使用 `python -m pip install ...`，先 conda、后 pip，并把 pip 依赖另行声明。`--from-history` 有利于记录直接需求，但不是精确锁定，也不会完整捕获 pip 安装；不要据此保证另一台机器逐项相同。混合安装后若需要大幅调整，优先按声明重建。来源：[conda 环境管理](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html)。

## 7. venv + pip 路线：理解传统基础

使用选定的 Python 创建环境。在 macOS/Linux 上若命令名是 `python3`，把创建命令中的 `python` 换成它：

```sh
python -m venv .venv
```

macOS / Linux：`source .venv/bin/activate`。Windows PowerShell：`.venv\Scripts\Activate.ps1`。PowerShell 激活受限时，可直接用 `.venv\Scripts\python.exe -m pip ...`，不必修改系统级执行策略。

```sh
python -m pip install numpy jupyterlab
python -m pip check
python -m pip freeze > requirements.txt
```

`python -m pip` 明确向当前 Python 的环境安装；单独的 `pip` 命令可能来自另一个解释器。重建使用 `python -m pip install -r requirements.txt`。freeze 输出是当前安装集合的快照，可能含平台相关包，并不是记录依赖意图和跨平台解析的通用锁文件。必须从干净的项目环境导出，避免 `sudo pip`、全局混装或绕过系统包管理限制。

uv 项目不要额外维护一份手写 requirements 作为第二个真相来源；如需兼容 pip 用户，应从锁文件导出，并注明它是派生产物。

## 8. Formatter、linter、类型检查与测试

- **Formatter**：统一空格、缩进、引号和换行，让 diff 聚焦逻辑。Ruff formatter 不负责证明算法正确。[官方格式化说明](https://docs.astral.sh/ruff/formatter/)
- **Linter**：检查未使用导入、未定义名称及部分常见错误。本课采用 Ruff；某些诊断可自动修复，但修复后仍需检查差异。[官方 lint 说明](https://docs.astral.sh/ruff/linter/)
- **类型检查**：Pylance、basedpyright 等根据标注与推断发现调用/类型不一致。类型检查不能替代张量 shape 断言和数值检验。
- **测试**：验证具体行为，例如手算 MSE、错误 shape 和空数据。工具全部通过仍不是一般数学命题的证明，但能防止已知算例回归。

模板的 Ruff 配置：

```toml
[tool.ruff]
target-version = "py312"
line-length = 88
[tool.ruff.lint]
select = ["E4", "E7", "E9", "F", "I", "B", "UP"]
```

E4/E7/E9 和 F 是基础静态检查，I 排序导入，B 关注常见 bug，UP 提示适合目标 Python 的现代写法。先选择少量可解释规则；不要一开始启用全部规则，也不要为了让工具变绿而大面积忽略诊断。

开发时：

```sh
uv run ruff check --fix .
uv run ruff format .
uv run pytest -q
```

提交前与 CI：

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

CI 使用同样的命令，固定 Python、uv 工具版本并使用项目锁文件；失败时退出非零，不在 CI 里静默改代码。第一课不要求开通云 CI，先让终端检查成为可重复操作。团队只选一个 Python formatter，避免 Ruff 与 Black 在保存时相互覆盖。

## 9. VS Code：工作区解释器与 Notebook kernel

打开整个项目文件夹，安装 Microsoft Python、Pylance、Jupyter 以及 Astral Ruff 扩展。模板的 `.vscode/extensions.json` 给出扩展 ID，`.vscode/settings.json` 提供项目级保存格式化和导入整理规则。

执行命令面板中的 `Python: Select Interpreter`，选择本项目 `.venv`。`python.defaultInterpreterPath` 是默认提示，不保证覆盖工作区之前保存的选择。Notebook 右上角还需单独选择 kernel；已经打开的 Notebook 进程不会因为终端 activate 就自动切换。

在 Notebook 中运行：

```python
import sys

print(sys.executable)
```

与 `uv run python -c "import sys; print(sys.executable)"` 比较。两者应属于同一个项目环境。[VS Code 解释器](https://code.visualstudio.com/docs/python/environments)、[Notebook 与 kernel](https://code.visualstudio.com/docs/datascience/jupyter-notebooks)。

模板设置 Ruff 从环境中获取工具；编辑器诊断有异议时，终端中由锁文件固定版本的 Ruff 是课堂验收依据。不要把团队规则只保存在某个人的全局设置里。

## 10. Zed 与命令行

Zed 打开同一个目录，在 toolchain 选择器中确认项目 `.venv`。当前 Zed 内置 Ruff，项目设置可指定保存格式化与导入整理；模板提供 `.zed/settings.json`，规则主体仍在 `pyproject.toml`。[Zed Python 文档](https://zed.dev/docs/languages/python)、[Ruff 编辑器集成](https://docs.astral.sh/ruff/editors/setup/)。

Notebook 的统一课堂路径是：

```sh
uv run --locked jupyter lab
```

终端启动本环境的 JupyterLab，在浏览器打开；不要把带 token 的访问地址公开分享。ipykernel 已在项目 dev 依赖中；需要额外注册具名 kernel 时按 [uv 与 Jupyter 指南](https://docs.astral.sh/uv/guides/integration/jupyter/)操作，记录环境移动后如何重新注册。

终端基础也需要练习：确认当前目录（macOS/Linux 用 `pwd`，PowerShell 用 `Get-Location`），`cd` 进入项目，`ls` 或 `Get-ChildItem` 查看文件。路径有空格时加引号。用 Ctrl+C 停止前台进程；读取完整 traceback，从最靠近错误的自有代码行开始分析。`git status` 看变更范围，`git diff` 看修改内容，命令退出码用于自动验收。

## 11. PyTorch 与 GPU 留到需要它的时候

第一课只下载 NumPy 和开发工具，先完成环境、格式化和测试验收。进入训练课时再在项目内增加 PyTorch。模板 README 提供 Linux/Windows CPU 索引与 macOS PyPI 两条起步命令，并说明命名索引、`explicit = true` 和跨平台 marker 的区别。

GPU 版本依赖操作系统、架构和驱动组合，应参考 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)与 [uv PyTorch 集成](https://docs.astral.sh/uv/guides/integration/pytorch/)，不要把某台服务器的 CUDA 命令复制到所有电脑。CPU 环境中 `torch.cuda.is_available()` 为 False 是正常的。

## 12. AI 协作与故障定位

让 AI 工具先读 README 和 pyproject，再处理一项边界清楚的任务。提供执行命令、当前目录、解释器路径、版本、最小输入和去敏后的 traceback；新增依赖必须通过项目声明记录。要求它展示实际命令与结果，再由学生用手算验证关键数值。

| 现象 | 常见原因 | 先做什么 |
| --- | --- | --- |
| ModuleNotFoundError | 错解释器、漏声明、错目录 | 看 sys.executable 和 pyproject |
| 终端成功，Notebook 失败 | kernel 指向别的环境 | 切换 kernel，重启后全部运行 |
| uv sync --locked 失败 | 声明改了但锁未同步 | 确认是复现还是有意开发，不直接删锁 |
| 同学结果不同 | 数据、随机种子、参数或设备不同 | 比较实验记录与提交号 |
| Ruff 格式反复变化 | 保存时运行多个 formatter | 保留项目约定的一套 |

## 13. 上机验收与答案

1. 从模板同步，记录 `uv --version`、Python 路径、NumPy 版本和 MSE。**预期**：路径在 `.venv`，MSE=37.0。
2. 先添加未使用的 `import math`，观察 Ruff 的 F401；再去掉函数参数逗号后的空格，观察 formatter 检查。随后把 `main.py` 中的平方删掉。**预期**：格式与部分静态检查仍可通过，MSE 测试失败；错误结果是 −6 而不是 37。
3. 用 shape 为 `(2,1)` 的预测和 `(2,)` 的标签调用函数。**预期**：明确报错，避免 NumPy 广播生成 `(2,2)` 的错误损失。
4. 修复代码，运行格式检查、lint 与三个测试。**预期**：全部通过，学生能解释每项检查的作用。
5. 在新目录解压同一模板，按锁文件同步，再运行相同命令。**预期**：不依赖原目录环境；如果网络不可用，应说明首次依赖下载尚未完成，而不是修改测试掩盖问题。

以上是本课程基于官方工具文档组织的工作流建议，核对日期 2026-09-18；不假设软件按钮、默认值与版本永久不变。教师开课前应复核安装与编辑器文档。
