# 真实数据实验

下载 Notebook 和对应的数据文件，放在同一目录。训练案例使用本地 CPU、PyTorch 和 NumPy。检测后处理与课程资料案例可用标准库运行。

| 数据文件 | 原始数据与许可 | 课程处理 |
| --- | --- | --- |
| `wine-quality.zip` | Paulo Cortez、A. Cerdeira、F. Almeida、T. Matos、J. Reis，Wine Quality，UCI（2009），[DOI 10.24432/C56S3T](https://doi.org/10.24432/C56S3T)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 官方 ZIP 原样保留。以感官分数至少 7 为正类，白葡萄酒按相同特征分组划分，红葡萄酒用于跨分布测试。 |
| `fashion-mnist-course.npz` | Han Xiao、Kashif Rasul、Roland Vollgraf，Zalando Research，[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)（2017），[MIT 许可原文](fashion-mnist-LICENSE.txt) | 官方训练数据每类固定抽取 500 张训练、100 张验证，从官方测试数据另取每类 100 张。保留原图、标签及从零开始的原始行号。训练和测试中的平移由实验代码产生。 |
| `uci-har-course.npz` | Jorge Reyes-Ortiz、Davide Anguita、Alessandro Ghio、Luca Oneto、Xavier Parra，Human Activity Recognition Using Smartphones，UCI（2013），[DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 维持官方按人训练/测试划分。对每个参与者、每种动作在原顺序中均匀选最多 12 段已预处理信号。保留总加速度 XYZ 与角速度 XYZ；相邻两点取均值，压至 64 步，传感值以 float16 存储，加载后转 float32。标签从 1–6 改为 0–5，参与者编号不变。 |

`.npz` 中每个键带有数据划分前缀。图像子集含 `images`、`labels`、`rows`，分别为像素、类别和原始行号。活动子集含 `windows`、`labels`、`subjects`、`rows`，分别为信号窗口、动作、参与者与原始行号。HAR 的四位验证参与者从官方训练组选择，具体种子见 Notebook。

## 重建课程子集

从 [Fashion-MNIST 项目](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)取得四个官方 IDX gzip 文件，从 [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)取得原始下载并命名为 `har.zip`，放入同一个目录。在课程目录运行：

```bash
python scripts/prepare-case-data.py /path/to/archives
```

原始 Wine Quality 数据来自 [UCI 官方 ZIP](https://archive.ics.uci.edu/static/public/186/wine+quality.zip)，SHA-256 为 `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4`。原始 UCI HAR ZIP 的 SHA-256 为 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`。重建脚本按来源发布的 MD5 核对 Fashion-MNIST 输入。

在训练环境中安装 Matplotlib 后，运行 `python scripts/plot-fashion-errors.py` 可重新生成课件的实际误分对照图。

## 课程资料检索

`course-search.zip` 由课程构建从当前公开讲义打包。把它与 `29-course-search.ipynb` 放在同一目录，使用 Python 标准库运行。语料清单、开发题、测试题和等价证据标注均在包内 `course-search-questions.json`。每个问题的证据按必需命题分组，同组任一个原文摘录即可支持该命题。

## 跨来源短评分类

`uci-sentiment-sentences.zip` 来自 [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)（Kotzias，2015，[DOI](https://doi.org/10.24432/C57604)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。课程包把官方三个标签文本和说明文件原样复制到 ZIP 根目录。原始 UCI ZIP 的 SHA-256 为 `afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343`。下载配套 Notebook 后将文件放在同一目录。去重、词表拟合与来源划分由代码完成。

训练曲线使用上表中的 `fashion-mnist-course.npz`。在 PyTorch 环境安装 Matplotlib 后，运行 `python scripts/plot-optimizer-curves.py` 可重生成曲线图。

## COCO 目标检测后处理

`coco-yolox-candidates.json` 用于 `13-vision.ipynb`。图像来自 [COCO 2017 验证集](https://cocodataset.org/#download)。临时原图与官方权重只用于推理；课堂数据保留变换后的标注和候选。标注版权归 COCO Consortium，按 [CC BY 4.0](https://cocodataset.org/dataset/termsofuse.htm) 使用。

道路、宠物和桌面各取符合条件的前四张图，按 COCO 图像 ID 排序。每张图至少含一项场景定义类别、两个标注类别和 3–12 个实例，无 crowd 标注；三组图像不重叠。JSON 保留图像 ID、文件名、尺寸、标注 ID、类别和连续 xyxy 框。每个预测行含网格编号、最高得分类别、分数（objectness × 类别分数）及预测框。缓存保留分数至少 0.08 的候选，坐标保留两位小数，分数保留六位。

重建时从 COCO 下载页的 Train/Val annotations 包提取 `instances_val2017.json`，并取出 JSON 所列文件名对应的原图。权重使用 [YOLOX-Nano 0.1.1rc0 ONNX](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)。生成使用 ONNX Runtime 1.31.1（CPU）、NumPy 2.5.5、Pillow 13.0.0。输入维持长边 416、左上对齐、右下补 114 和 BGR 通道顺序，插值使用 Pillow 双线性。

```bash
python scripts/prepare-detection-case.py /path/to/instances_val2017.json /path/to/yolox_nano.onnx /path/to/val2017 datasets/coco-yolox-candidates.json
```

生成时的输入 SHA-256 记录在 JSON 中。

## 课程课表与章节工具

`course-tools.zip` 由课程构建打包同版 `SYLLABUS.md` 与 `TEACHING_MAP.md`。与 `17-tools.ipynb` 放在同一目录，用标准库运行。课件第 290 页也可以直接运行，无需单独下载数据。
