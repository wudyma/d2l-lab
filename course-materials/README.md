# 动手学深度学习 · 课堂演示资料

按 2026-12-10 的本地 `teachings/deep-learning-ai` 课程资料同步，课件共 296 页。

- [讲义目录](notes/README.md) · [教学安排](SYLLABUS.md) · [章节与课件页码](TEACHING_MAP.md)
- [Notebook](notebooks/) · [配套数据与来源](datasets/README.md) · [Python 源码](snippets/)

## 本地讲义与训练

在上机项目根目录运行 `uv run --locked jupyter lab`，在 JupyterLab 中打开 `course-materials/notebooks/` 下的 Notebook，并选择本项目的 Python 内核。课内数据已经放好，可以直接运行。短实验使用 Python 标准库，训练实验使用项目环境里的 NumPy 和 PyTorch。

| 上机演示 | Notebook |
| --- | --- |
| 均值基线与测试标签平移 | [01-introduction](notebooks/01-introduction.ipynb) |
| 平移增强与衬衫误分类 | [pytorch-08-fashion-robustness](notebooks/pytorch-08-fashion-robustness.ipynb) |
| 优化器与验证曲线 | [pytorch-11-optimizer-curves](notebooks/pytorch-11-optimizer-curves.ipynb) |
| 真实目标检测与漏检归因 | [13-vision](notebooks/13-vision.ipynb) |
| 跨来源短评情感分类 | [pytorch-12-sentiment](notebooks/pytorch-12-sentiment.ipynb) |
| 课程资料检索 | [29-course-search](notebooks/29-course-search.ipynb) |
| 课程查询与工具调用 | [17-tools](notebooks/17-tools.ipynb) |

[项目原有的 Fashion-MNIST 演示](../fashion_mnist/notebooks/fashion-mnist.ipynb)使用自己的训练数据和 checkpoint。课程材料中的 Fashion-MNIST 实验使用另行打包的课程子集。
