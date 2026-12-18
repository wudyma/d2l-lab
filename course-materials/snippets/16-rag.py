import re
from collections import Counter
from math import log1p

docs = {
    "课程": "本课程共48学时，面向具备Python基础的数学系学生，从零介绍深度学习。",
    "实验": "浏览器实验使用Python标准库，训练实验使用PyTorch。",
    "评价": "测试集只用于最终评价，调参使用验证集。",
    "提交": "项目提交包含可运行代码、环境说明、数据划分、基线与消融。",
    "离线": "首次打开浏览器课件时下载运行时；离线访问需要提前准备课件文件。",
    "展示": "课程项目最后一周展示，评分包含复现与失败分析。",
}


def grams(text):
    """按连续字母、数字或汉字切分，保留每段内部的二元组。"""
    return {
        run[i : i + 2]
        for run in re.findall(r"[a-z0-9\u4e00-\u9fff]+", text.lower())
        for i in range(len(run) - 1)
    }


index = {key: grams(text) for key, text in docs.items()}
document_frequency = Counter(gram for tokens in index.values() for gram in tokens)


# region rank
def rank(query, weighted=False):
    tokens = grams(query)
    hits = []
    for key, document in index.items():
        overlap = tokens & document
        if overlap:
            score = sum(
                log1p(len(docs) / document_frequency[g]) if weighted else 1.0
                for g in sorted(overlap)
            )
            hits.append((key, score))
    return sorted(hits, key=lambda row: (-row[1], row[0]))


# endregion rank


def retrieve(query):
    hits = rank(query)
    if not hits:
        return None, "资料不足"
    key, _ = hits[0]
    return key, docs[key]


cases = [
    ("课程多少学时？", {"课程"}),
    ("测试集能调参吗？", {"评价"}),
    ("浏览器实验用什么语言？项目提交需要什么？", {"实验", "提交"}),
    ("课程项目何时展示？需要提交什么？", {"展示", "提交"}),
    ("浏览器课件的账号密码是什么？", set()),
    ("火星的温度？", set()),
]


# region evaluate
def evaluate(k, weighted):
    full = answerable = false_hits = unanswerable = 0
    for query, required in cases:
        retrieved = {key for key, _ in rank(query, weighted)[:k]}
        if required:
            answerable += 1
            full += required <= retrieved
        else:
            unanswerable += 1
            false_hits += bool(retrieved)
    return full, answerable, false_hits, unanswerable


# endregion evaluate


for weighted, k in [(False, 1), (False, 2), (True, 2), (True, 3)]:
    full, total, false_hits, impossible = evaluate(k, weighted)
    print(
        f"{'IDF' if weighted else '重叠数'}@{k} | 全证据覆盖 {full}/{total}"
        f" | 无答案却返回片段 {false_hits}/{impossible}"
    )

for query, required in cases:
    hits = rank(query, weighted=True)[:2]
    retrieved = {key for key, _ in hits}
    print(f"{query} → {[key for key, _ in hits]} | 缺失 {sorted(required - retrieved)}")
    for key, score in hits:
        print(f"  [{key}] ({score:.2f}) {docs[key]}")
