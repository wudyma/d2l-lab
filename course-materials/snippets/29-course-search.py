import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log1p
from pathlib import Path
from zipfile import ZipFile

BUNDLE = Path("course-search.zip")
LABELS = "course-search-questions.json"
CANDIDATES = 8
BUDGET = 500


def load_sources():
    if BUNDLE.is_file():
        with ZipFile(BUNDLE) as archive:
            cases = json.loads(archive.read(LABELS))
            documents = {
                name: archive.read(name).decode("utf-8") for name in cases["documents"]
            }
    else:
        root = (
            Path(__file__).resolve().parents[1]
            if "__file__" in globals()
            else Path.cwd()
        )
        cases_path = root / "datasets" / LABELS
        if not cases_path.is_file():
            raise FileNotFoundError(f"Place {BUNDLE} next to this Notebook.")
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
        documents = {
            name: (root / name).read_text(encoding="utf-8")
            for name in cases["documents"]
        }
    return cases, documents


@dataclass(frozen=True)
class Passage:
    path: str
    heading: str
    part: int
    text: str

    def citation(self):
        return f"{self.path} / {self.heading} / {self.part}"

    def render(self):
        return f"[{self.citation()}]\n{self.text}"


def markdown_passages(path, source, limit=420):
    """Keep paragraphs and short tables together within one Markdown section."""
    heading, part = "正文", 0
    length, pending, paragraph, fence = 0, [], [], None

    def flush_paragraph():
        nonlocal pending, length, part
        if not paragraph:
            return
        body = "\n".join(paragraph)
        paragraph.clear()
        pieces = re.split(r"(?<=[。！？])", body) if len(body) > limit else [body]
        for piece in filter(None, pieces):
            if pending and length + len(piece) + 2 > limit:
                part += 1
                yield Passage(path, heading, part, "\n\n".join(pending))
                pending, length = [], 0
            pending.append(piece)
            length += len(piece) + (2 if len(pending) > 1 else 0)

    for raw in source.splitlines() + ["#"]:
        line = raw.strip()
        marker = re.match(r"^(`{3,}|~{3,})", line)
        if marker and (
            not fence or marker[1][0] == fence[0] and len(marker[1]) >= len(fence)
        ):
            yield from flush_paragraph()
            fence = None if fence else marker[1]
        elif fence is None:
            title = re.match(r"^#{1,6}(?:\s+(.+)|$)", line)
            if title:
                yield from flush_paragraph()
                if pending:
                    part += 1
                    yield Passage(path, heading, part, "\n\n".join(pending))
                heading, part, pending, length = title[1], 0, [], 0
            elif line:
                paragraph.append(line)
            else:
                yield from flush_paragraph()


def tokens(text):
    for word in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9_]+", text.lower()):
        if "\u4e00" <= word[0] <= "\u9fff":
            if len(word) == 1:
                yield word
            else:
                yield from (word[i : i + 2] for i in range(len(word) - 1))
        else:
            yield word


class SearchIndex:
    def __init__(self, passages):
        self.passages = passages
        self.postings = defaultdict(list)
        self.lengths = []
        for index, passage in enumerate(passages):
            counts = Counter(tokens(f"{passage.heading} {passage.text}"))
            self.lengths.append(counts.total())
            for term, count in counts.items():
                self.postings[term].append((index, count))
        self.avgdl = sum(self.lengths) / len(self.lengths)

    # region rank
    def rank(self, question, method):
        scores, matches = defaultdict(float), Counter()
        terms = sorted(set(tokens(question)))
        for term in terms:
            posting = self.postings.get(term, ())
            idf = log1p(
                (len(self.passages) - len(posting) + 0.5) / (len(posting) + 0.5)
            )
            for index, tf in posting:
                normalizer = 1.2 * (0.25 + 0.75 * self.lengths[index] / self.avgdl)
                weight = idf * tf * 2.2 / (tf + normalizer)
                scores[index] += weight if method == "bm25" else 1
                matches[index] += 1
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        return [
            (self.passages[i], matches[i] / len(terms)) for i in ranked[:CANDIDATES]
        ]

    # endregion rank


# region pack
def pack_context(hits, budget, minimum_coverage=0.0):
    if not hits or hits[0][1] < minimum_coverage:
        return [], ""
    included, blocks = [], []
    for passage, _ in hits:
        block = passage.render()
        cost = len(block) + (2 if blocks else 0)
        if cost <= budget:
            included.append(passage)
            blocks.append(block)
            budget -= cost
    return included, "\n\n".join(blocks)


# endregion pack


def covered(passages, evidence):
    return [
        any(
            p.path == path and quote in p.text
            for p in passages
            for path, quote in alternatives
        )
        for alternatives in evidence
    ]


def audit(index, questions, method, budget, minimum_coverage=0.0):
    rows = []
    for question in questions:
        hits = index.rank(question["question"], method)
        included, context = pack_context(hits, budget, minimum_coverage)
        ranked = [passage for passage, _ in hits]
        evidence = question["evidence"]
        rows.append(
            {
                "id": question["id"],
                "question": question["question"],
                "required": len(evidence),
                "ranked": sum(covered(ranked, evidence)),
                "packed": sum(covered(included, evidence)),
                "characters": len(context),
                "citations": [p.citation() for p in included],
                "context": context,
            }
        )
    return rows


def summarize(rows):
    supported = [row for row in rows if row["required"]]
    unsupported = [row for row in rows if not row["required"]]
    return (
        sum(row["ranked"] == row["required"] for row in supported),
        sum(row["packed"] == row["required"] for row in supported),
        sum(bool(row["context"]) for row in unsupported),
    )


labels, documents = load_sources()
passages = [
    p for path, source in documents.items() for p in markdown_passages(path, source)
]
for split in ("dev", "test"):
    for question in labels[split]:
        assert all(covered(passages, question["evidence"])), (
            f"{question['id']}: missing gold passage"
        )
assert set(q["id"] for q in labels["dev"]).isdisjoint(q["id"] for q in labels["test"])
index = SearchIndex(passages)
print(f"语料: {len(documents)} 份资料 / {len(passages)} 个片段 | Top-{CANDIDATES}")

# Tune on development only. An additional complete evidence set and a prevented
# empty-answer context have equal value for this classroom decision.
candidates = (0.0, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32)
development = [
    (cut, summarize(audit(index, labels["dev"], "bm25", BUDGET, cut)))
    for cut in candidates
]
threshold, dev_metrics = max(
    development, key=lambda row: (row[1][1] - row[1][2], row[1][1], row[0])
)
print(f"开发集选择首条覆盖率门槛 {threshold:.2f}: {dev_metrics}")

runs = [
    ("词项重合", "overlap", BUDGET, 0.0),
    ("BM25", "bm25", BUDGET, 0.0),
    ("BM25 + 门槛", "bm25", BUDGET, threshold),
    ("BM25 + 门槛 + 大预算", "bm25", 750, threshold),
]
reports = {}
answerable = sum(bool(q["evidence"]) for q in labels["test"])
unanswerable = len(labels["test"]) - answerable
for name, method, budget, cut in runs:
    rows = audit(index, labels["test"], method, budget, cut)
    assert all(row["characters"] <= budget for row in rows)
    reports[name] = rows
    ranked, packed, false_context = summarize(rows)
    print(
        f"{name} | Top-{CANDIDATES} 全证据 {ranked}/{answerable}"
        f" | 上下文全证据 {packed}/{answerable} | 无答案仍放入片段 {false_context}/{unanswerable}"
    )

for row in reports["BM25 + 门槛"]:
    print(
        f"{row['id']} | 候选 {row['ranked']}/{row['required']}"
        f" | 上下文 {row['packed']}/{row['required']} | {row['characters']} 字符"
        f" | {'; '.join(row['citations'])}"
    )

example = next(row for row in reports["BM25 + 门槛 + 大预算"] if row["id"] == "T05")
print(f"\n{example['question']}\n\n{example['context']}")
