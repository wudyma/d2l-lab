"""Execute this lesson and make a self-contained classroom handout with Pandoc."""

import subprocess
from pathlib import Path

import nbformat
from nbclient import NotebookClient

here = Path(__file__).resolve().parent
out = here.parent / "outputs" / "rnn-transformer"
out.mkdir(parents=True, exist_ok=True)
book = nbformat.read(here / "rnn_transformer.ipynb", as_version=4)
NotebookClient(book, timeout=120, kernel_name="python3").execute(cwd=str(here))
executed = out / "rnn_transformer.ipynb"
nbformat.write(book, executed)

# Render only our executed lesson. Keep figures, math and styling in one local file.
s = subprocess.run(
    [
        "pandoc",
        str(executed),
        "--from=ipynb",
        "--to=html5",
        "--standalone",
        "--math-method=mathml",
        "--embed-resources",
        "--ipynb-output=all",
        "--metadata",
        "title=RNN、GRU 与 Transformer 课堂演示",
        "--css=" + str(here / "classroom.css"),
    ],
    text=True,
    capture_output=True,
    check=True,
).stdout
f = out / "结构演示.html"
header = """<nav class="switcher" aria-label="课堂演示章节">
<select aria-label="跳到实验"></select>
<button id="prev">上一节</button><button id="next">下一节</button>
<button id="code">显示代码</button><button id="result">隐藏结果</button>
</nav>"""
if 'id="run-13"' not in s or 'id="summary"' not in s:
    raise ValueError("Expected Pandoc to preserve Notebook cell IDs")
s = s.replace("<body>", "<body>" + header)
js = (here / "classroom.js").read_text()
s = s.replace("</body>", "<script>" + js + "</script></body>")
f.write_text(s)
print(f)
