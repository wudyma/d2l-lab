import re
from collections import Counter, defaultdict
from copy import deepcopy
from math import log
from pathlib import Path
from random import Random
from statistics import mean
from typing import NamedTuple
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
DATASET = "uci-sentiment-sentences.zip"
course_data = (
    Path(__file__).resolve().parents[1] / "datasets"
    if "__file__" in globals()
    else Path("datasets")
)
data_file = Path(DATASET) if Path(DATASET).is_file() else course_data / DATASET
if not data_file.is_file():
    raise FileNotFoundError(f"Place {DATASET} next to the Notebook or in {course_data}")

SOURCES = {
    "Amazon": "amazon_cells_labelled.txt",
    "Yelp": "yelp_labelled.txt",
    "IMDb": "imdb_labelled.txt",
}
PAD, UNK, MAX_TOKENS = 0, 1, 48


class Review(NamedTuple):
    source: str
    row: int
    text: str
    words: tuple
    label: int


def read_examples(path):
    examples = []
    with ZipFile(path) as archive:
        for source, filename in SOURCES.items():
            # Use LF for records; IMDb embeds two U+0085 separators inside review text.
            for row, line in enumerate(
                archive.read(filename).decode("utf-8").split("\n"), start=1
            ):
                if not line.strip():
                    continue
                text, label = line.rsplit("\t", maxsplit=1)
                text = " ".join(text.split())
                words = tuple(
                    re.findall(
                        r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower().replace("’", "'")
                    )
                )
                if words:
                    examples.append(Review(source, row, text, words, int(label)))
    return examples


raw = read_examples(data_file)
assert Counter(row.source for row in raw) == {name: 1000 for name in SOURCES}
groups = defaultdict(list)
for row in raw:
    groups[row.words].append(row)

# Keep one representative per normalized sentence. Conflicting labels are excluded.
# If a group is in the held-out IMDb domain, it never enters training or validation.
deduplicated = []
for group in groups.values():
    if len({row.label for row in group}) == 1:
        deduplicated.append(
            next((row for row in group if row.source == "IMDb"), group[0])
        )
rng = Random(76)
partitions = {"train": [], "val": [], "source": [], "target": []}
for source in ("Amazon", "Yelp"):
    for label in (0, 1):
        rows = [
            row for row in deduplicated if (row.source, row.label) == (source, label)
        ]
        rng.shuffle(rows)
        n_train, n_val = int(0.70 * len(rows)), int(0.15 * len(rows))
        partitions["train"].extend(rows[:n_train])
        partitions["val"].extend(rows[n_train : n_train + n_val])
        partitions["source"].extend(rows[n_train + n_val :])
partitions["target"] = [row for row in deduplicated if row.source == "IMDb"]
sets = [{row.words for row in rows} for rows in partitions.values()]
assert sum(len(group) for group in sets) == len(set.union(*sets))
print("split sizes:", {name: len(rows) for name, rows in partitions.items()})


# region encode
word_counts = Counter(
    word for row in partitions["train"] for word in row.words[:MAX_TOKENS]
)
word_ids = {
    word: i
    for i, word in enumerate(
        sorted(word for word, count in word_counts.items() if count >= 2), start=2
    )
}


def encode(rows):
    ids = torch.full((len(rows), MAX_TOKENS), PAD, dtype=torch.long)
    for i, row in enumerate(rows):
        sentence = [word_ids.get(word, UNK) for word in row.words[:MAX_TOKENS]]
        ids[i, : len(sentence)] = torch.tensor(sentence)
    return ids


# endregion encode


def ngrams(words):
    yield from ((word,) for word in words)
    yield from zip(words, words[1:], strict=False)


document_frequency = Counter(
    term for row in partitions["train"] for term in set(ngrams(row.words[:MAX_TOKENS]))
)
terms = sorted(term for term, count in document_frequency.items() if count >= 2)
term_ids = {term: i for i, term in enumerate(terms)}
idf = [
    1 + log((1 + len(partitions["train"])) / (1 + document_frequency[t])) for t in terms
]


def tfidf(rows):
    features = torch.zeros(len(rows), len(terms))
    for i, row in enumerate(rows):
        for term, count in Counter(ngrams(row.words[:MAX_TOKENS])).items():
            if term in term_ids:
                col = term_ids[term]
                features[i, col] = (1 + log(count)) * idf[col]
    return F.normalize(features, p=2, dim=1)


class MeanClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(word_ids) + 2, 32, padding_idx=PAD)
        self.classifier = nn.Linear(32, 1)

    # region masked_mean
    def forward(self, ids):
        mask = ids.ne(PAD).unsqueeze(-1)
        embedded = self.embedding(ids)
        pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.classifier(pooled).squeeze(-1)

    # endregion masked_mean


class ConvolutionalClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(word_ids) + 2, 32, padding_idx=PAD)
        self.convolution = nn.Conv1d(32, 32, kernel_size=3, padding=1)
        self.classifier = nn.Linear(32, 1)

    # region masked_convolution
    def forward(self, ids):
        mask = ids.ne(PAD).unsqueeze(1)
        embedded = self.embedding(ids).transpose(1, 2)
        activation = F.relu(self.convolution(embedded))
        maximum = activation.masked_fill(~mask, -torch.inf).amax(dim=-1)
        pooled = torch.where(mask.any(dim=-1), maximum, 0.0)
        return self.classifier(pooled).squeeze(-1)

    # endregion masked_convolution


def build_data(transform):
    return {
        name: (
            transform(rows),
            torch.tensor([row.label for row in rows], dtype=torch.float32),
        )
        for name, rows in partitions.items()
    }


bag, sequence = build_data(tfidf), build_data(encode)
print(f"vocabulary: {len(terms)} n-grams, {len(word_ids)} words")
criterion = nn.BCEWithLogitsLoss()


@torch.inference_mode()
def scores(model, data):
    model.eval()
    return torch.cat([model(x) for x in data.split(128)])


def train(model, data):
    batches = DataLoader(
        TensorDataset(*data["train"]),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(72),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    best_loss, weights = float("inf"), None
    for _ in range(15):
        model.train()
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()
            optimizer.step()
        val_loss = criterion(scores(model, data["val"][0]), data["val"][1]).item()
        if val_loss < best_loss:
            best_loss, weights = val_loss, deepcopy(model.state_dict())
    model.load_state_dict(weights)
    return model


def confusion(probability, truth, cut):
    ids = 2 * truth.long() + probability.ge(cut).long()
    return torch.bincount(ids, minlength=4)


def macro_f1(probability, truth, cut):
    tn, fp, fn, tp = confusion(probability, truth, cut).tolist()
    return mean([2 * tn / max(1, 2 * tn + fp + fn), 2 * tp / max(1, 2 * tp + fp + fn)])


def threshold(probability, truth):
    choices = [n / 20 for n in range(1, 20)]
    return max(
        choices, key=lambda cut: (macro_f1(probability, truth, cut), -abs(cut - 0.5))
    )


target_words = [row.words[:MAX_TOKENS] for row in partitions["target"]]
high_unknown = torch.tensor(
    [
        sum(w not in word_ids for w in words) / len(words) >= 0.25
        for words in target_words
    ]
)
negation = torch.tensor(
    [
        any(w in ("no", "not", "never", "nothing") or w.endswith("n't") for w in words)
        for words in target_words
    ]
)
result = {}
for name, make_model, data in [
    ("TF-IDF", lambda: nn.Sequential(nn.Linear(len(terms), 1), nn.Flatten(0, 1)), bag),
    ("Masked mean", MeanClassifier, sequence),
    ("TextCNN", ConvolutionalClassifier, sequence),
]:
    torch.manual_seed(8)
    model = train(make_model(), data)
    cut = threshold(scores(model, data["val"][0]).sigmoid(), data["val"][1])
    target_probability = scores(model, data["target"][0]).sigmoid()
    target_labels = data["target"][1]
    source_probability = scores(model, data["source"][0]).sigmoid()
    source_labels = data["source"][1]
    source_f1 = macro_f1(source_probability, source_labels, cut)
    target_f1 = macro_f1(target_probability, target_labels, cut)
    print(
        f"{name:12s} threshold={cut:.2f} | source macro F1={source_f1:.3f} | IMDb macro F1={target_f1:.3f}"
    )
    result[name] = (cut, source_f1, target_f1)
    for source in ("Amazon", "Yelp"):
        mask = torch.tensor([row.source == source for row in partitions["source"]])
        print(
            f"  {source:18s} n={int(mask.sum()):3d} F1={macro_f1(source_probability[mask], source_labels[mask], cut):.3f}"
        )
    for label, mask in [
        ("UNK≥25%", high_unknown),
        ("UNK<25%", ~high_unknown),
        ("negation", negation),
        ("no negation marker", ~negation),
    ]:
        print(
            f"  {label:18s} n={int(mask.sum()):3d} F1={macro_f1(target_probability[mask], target_labels[mask], cut):.3f}"
        )
    if name == "TextCNN":
        ids = data["target"][0][:16]
        torch.testing.assert_close(
            scores(model, ids), scores(model, F.pad(ids, (0, 8)))
        )
        predicted = target_probability.ge(cut)
        for subset in (negation, high_unknown & ~negation):
            wrong = torch.where(predicted.ne(target_labels) & subset)[0]
            if not len(wrong):
                continue
            i = int(wrong[(target_probability[wrong] - cut).abs().argmax()])
            row = partitions["target"][i]
            missing = sum(word not in word_ids for word in target_words[i])
            print(
                f"  IMDb row {row.row}: truth={row.label} score={target_probability[i]:.3f}"
                f" | UNK {missing}/{len(target_words[i])} | {row.text}"
            )
