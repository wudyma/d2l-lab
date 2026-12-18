import json
from collections import Counter
from pathlib import Path

DATASET = "coco-yolox-candidates.json"
MATCH_IOU = 0.50


def load_dataset():
    if "LAB_DATA_JSON" in globals():
        return json.loads(globals()["LAB_DATA_JSON"])
    root = (
        Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    )
    for path in (Path(DATASET), root / "datasets" / DATASET):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Place {DATASET} next to this Notebook.")


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    overlap = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    intersection = area(overlap)
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


# region nms
def nms(candidates, threshold, class_aware=True):
    kept, blocked = [], {}
    for candidate in sorted(candidates, key=lambda row: (-row[2], row[0])):
        anchor, label, _, box = candidate
        for winner, winner_label, _, winner_box in kept:
            if threshold is None or (class_aware and label != winner_label):
                continue
            overlap = iou(box, winner_box)
            if overlap > threshold:
                blocked[anchor] = (winner, overlap)
                break
        else:
            kept.append(candidate)
    return kept, blocked


# endregion nms


# region match
def match(kept, targets):
    unused = {target[0] for target in targets}
    errors = []
    for anchor, label, _, box in kept:
        overlaps = [
            (iou(box, true_box), target, true_label)
            for target, true_label, true_box in targets
        ]
        same = [hit for hit in overlaps if hit[2] == label]
        available = [hit for hit in same if hit[1] in unused]
        overlap, target, _ = max(available, default=(0.0, None, None))
        if overlap >= MATCH_IOU:
            unused.remove(target)
            continue
        reason, target, overlap = false_positive(same, overlaps, label)
        errors.append((anchor, reason, target, overlap))
    return errors, unused


# endregion match


def false_positive(same, overlaps, label):
    own_iou, own_id, _ = max(same, default=(0.0, None, None))
    other = [hit for hit in overlaps if hit[2] != label]
    other_iou, other_id, _ = max(other, default=(0.0, None, None))
    if own_iou >= MATCH_IOU:
        return "重复框", own_id, own_iou
    if other_iou >= MATCH_IOU:
        return "错类", other_id, other_iou
    if own_iou >= 0.10:
        return "定位偏差", own_id, own_iou
    return "背景", None, None


def eligible(candidates, label, box):
    return [
        row for row in candidates if row[1] == label and iou(row[3], box) >= MATCH_IOU
    ]


def miss_origin(target, candidates, selected, kept):
    _, label, box = target
    if eligible(kept, label, box):
        return "匹配"
    if eligible(selected, label, box):
        return "NMS"
    if eligible(candidates, label, box):
        return "分数门槛"
    return "缓存候选不足"


def audit(images, score_min, threshold, class_aware=True):
    counts, fp, fn, slices = Counter(), Counter(), Counter(), {}
    details = {}
    for image in images:
        candidates, targets = image["candidates"], image["targets"]
        selected = [row for row in candidates if row[2] >= score_min]
        kept, blocked = nms(selected, threshold, class_aware)
        errors, unused = match(kept, targets)
        hits = len(targets) - len(unused)
        counts.update(TP=hits, FP=len(errors), FN=len(unused))
        scene = slices.setdefault(image["scene"], Counter())
        scene.update(TP=hits, targets=len(targets))
        for target in targets:
            target_id, _, box = target
            if area(box) < 32**2:
                counts.update(small_hit=int(target_id not in unused), small_target=1)
        misses = {
            target[0]: miss_origin(target, candidates, selected, kept)
            for target in targets
            if target[0] in unused
        }
        fp.update(reason for _, reason, _, _ in errors)
        fn.update(misses.values())
        details[image["id"]] = {"blocked": blocked, "errors": errors, "misses": misses}
    return counts, fp, fn, slices, details


data = load_dataset()
images = data["images"]
configs = {
    "关闭 NMS": (0.20, None, True),
    "按类 0.45": (0.20, 0.45, True),
    "按类 0.65": (0.20, 0.65, True),
    "跨类 0.45": (0.20, 0.45, False),
    "分数升至 0.35": (0.35, 0.45, True),
}
reports = {name: audit(images, *config) for name, config in configs.items()}
print(
    f"{len(images)} 张 COCO 图像 · {sum(len(x['targets']) for x in images)} 个标注 · 匹配 IoU ≥ {MATCH_IOU:.2f}"
)
for name, (counts, fp, _fn, _, _) in reports.items():
    tp, extra, missed = (counts[key] for key in ("TP", "FP", "FN"))
    precision = tp / max(1, tp + extra)
    recall = tp / max(1, tp + missed)
    print(
        f"{name} | TP/FP/FN {tp}/{extra}/{missed} | P={precision:.3f} R={recall:.3f}"
        f" | 重复 {fp['重复框']}"
    )
counts, fp, fn, slices, _ = reports["按类 0.45"]
print("按类 0.45 的误检:", dict(fp), "漏检:", dict(fn))
print(
    "场景召回:",
    {name: f"{row['TP']}/{row['targets']}" for name, row in slices.items()},
    f"| 框面积 < 32²: {counts['small_hit']}/{counts['small_target']}",
)

# Trace one annotated object back to the candidate that cross-class NMS removed.
image = next(row for row in images if row["id"] == 1532)
target = next(row for row in image["targets"] if row[0] == 362973)
by_anchor = {row[0]: row for row in image["candidates"]}
candidate = by_anchor[1676]
cross = reports["跨类 0.45"][4][image["id"]]
if candidate[0] in cross["blocked"] and target[0] in cross["misses"]:
    winner, pair_iou = cross["blocked"][candidate[0]]
    categories = data["categories"]
    print(
        f"图 {image['id']} / 标注 {target[0]}:"
        f" {categories[str(by_anchor[winner][1])]} {winner} ({by_anchor[winner][2]:.3f})"
        f" 抑制 {categories[str(candidate[1])]} {candidate[0]} ({candidate[2]:.3f})"
        f" | 框间 IoU {pair_iou:.3f} | 候选与标注 IoU {iou(candidate[3], target[2]):.3f}"
    )
