"""Check the classroom notebook against the script and replay it on CPU."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "notebooks" / "rnn_transformer.py"


def test_notebook_matches_script():
    book = json.loads(SCRIPT.with_suffix(".ipynb").read_text())
    cells = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
    assert all(not c["outputs"] and c["execution_count"] is None for c in cells)
    code = "\n".join("".join(c["source"]) for c in cells)
    assert ast.dump(ast.parse(code)) == ast.dump(ast.parse(SCRIPT.read_text()))


def test_classroom_demo(tmp_path):
    # Keep PyTorch threads, seeds and plotting backend local to the demo.
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        env=dict(os.environ, MPLCONFIGDIR=str(tmp_path / "mpl")),
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "(0.25, 0.25) (0.25, 0.125)" in result.stdout
    assert result.stdout.count("切断后") == 3
    assert result.stdout.count("填充扰动后最大得分变化 0.000000") == 3
    for plot in ("learning", "first-bit"):
        assert (
            (tmp_path / "outputs/rnn-transformer" / f"{plot}.png")
            .read_bytes()
            .startswith(b"\x89PNG")
        )
