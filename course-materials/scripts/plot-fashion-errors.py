"""Reproduce the paired Shirt example on the slide from the course experiment."""

import runpy
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
case = runpy.run_path(str(root / "snippets/pytorch-08-fashion-robustness.py"))
if "shirt_example" not in case:
    raise ValueError("本次运行没有增强后新增误分的衬衫，无法生成对照图。")
index = case["shirt_example"]
images = [
    case[key][index, 0].mul(255).round().byte().numpy()
    for key in ("x_test", "shifted_test")
]
gap = np.full((28, 3), 255, dtype=np.uint8)
Image.fromarray(np.column_stack((images[0], gap, images[1]))).resize(
    (472, 224), Image.Resampling.NEAREST
).save(root / "public/fashion-shift-errors.png")
