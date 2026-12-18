const el = (id) => document.getElementById(id);
const selector = document.querySelector("select");
const parts = Array.from(document.querySelectorAll('[id^="explain-"]'));
for (const [i, section] of parts.entries()) {
  selector.add(
    new Option(
      i ? section.querySelector("h2").innerText.split("·")[0] : "课堂演示 · 已运行的 Notebook",
      String(i),
    ),
  );
}
function jump(i) {
  selector.selectedIndex = i;
  for (const [j, part] of parts.entries()) {
    part.hidden = j !== i;
    part.nextElementSibling.hidden = j !== i;
  }
  el("summary").hidden = i !== 13 || document.body.classList.contains("no-result");
  el("prev").disabled = i === 0;
  el("next").disabled = i === 13;
  window.scrollTo(0, 0);
}
selector.onchange = () => jump(selector.selectedIndex);
el("prev").onclick = () => jump(selector.selectedIndex - 1);
el("next").onclick = () => jump(selector.selectedIndex + 1);
document.body.classList.add("no-code");
el("code").onclick = () => {
  el("code").textContent = document.body.classList.toggle("no-code") ? "显示代码" : "隐藏代码";
};
el("result").onclick = () => {
  el("result").textContent = document.body.classList.toggle("no-result") ? "显示结果" : "隐藏结果";
  el("summary").hidden =
    selector.selectedIndex !== 13 || document.body.classList.contains("no-result");
};
const fast = document.createElement("div");
fast.className = "fast";
for (const [n, label] of [
  [1, "递推与梯度"],
  [7, "Transformer 块"],
  [8, "未来泄漏"],
  [10, "训练曲线"],
  [11, "翻转首位"],
  [13, "切断路径"],
]) {
  const btn = document.createElement("button");
  btn.textContent = label;
  btn.onclick = () => jump(n);
  fast.appendChild(btn);
}
parts[0].appendChild(fast);
jump(0);
