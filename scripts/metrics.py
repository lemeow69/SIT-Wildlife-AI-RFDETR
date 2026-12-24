import gc
import hashlib
import io
import json
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

NAMES = ["clouded_monitor", "common_emerald_dove", "white_crested_laughingthrush", "spotted_dove"]
CONFIDENCE = 0.50
MAX_DETECTIONS = 500
def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    return intersection / (aw * ah + bw * bh - intersection)


def operating_metrics(ground_truth, predictions, kinds):
    by_image_class = defaultdict(list)
    for box in ground_truth["annotations"]:
        by_image_class[box["image_id"], box["category_id"]].append(box)
    used = set()
    counts = {i: Counter() for i in range(1, 5)}
    negatives = {kind: {"images": 0, "images_with_fp": 0, "fp_boxes": 0} for kind in
                 ("empty_forest", "non_target_animal") if kind in kinds.values()}
    image_kind = {im["id"]: kinds[im["file_name"]] for im in ground_truth["images"]}
    for kind, count in Counter(image_kind.values()).items():
        if kind in negatives:
            negatives[kind]["images"] = count
    flagged_images = defaultdict(set)
    for prediction in sorted(predictions, key=lambda row: -row["score"]):
        if prediction["score"] < CONFIDENCE:
            break
        image_id, category = prediction["image_id"], prediction["category_id"]
        candidates = [(box_iou(box["bbox"], prediction["bbox"]), box["id"])
                      for box in by_image_class[image_id, category] if box["id"] not in used]
        iou, box_id = max(candidates, default=(0, None))
        if iou >= 0.5:
            used.add(box_id)
            counts[category]["tp"] += 1
        else:
            counts[category]["fp"] += 1
            kind = image_kind[image_id]
            if kind in negatives:
                negatives[kind]["fp_boxes"] += 1
                flagged_images[kind].add(image_id)
    for box in ground_truth["annotations"]:
        if box["id"] not in used:
            counts[box["category_id"]]["fn"] += 1
    per_class = {}
    for category, name in enumerate(NAMES, 1):
        tp, fp, fn = (counts[category][key] for key in ("tp", "fp", "fn"))
        per_class[name] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0,
        }
    for kind, values in negatives.items():
        values["images_with_fp"] = len(flagged_images[kind])
        values["image_fp_rate"] = values["images_with_fp"] / values["images"]
    overall = {key: sum(s[key] for s in per_class.values()) / len(NAMES)
               for key in ("precision", "recall", "f1")}
    overall.update({key: sum(s[key] for s in per_class.values()) for key in ("tp", "fp", "fn")})
    return overall, per_class, negatives


def evaluate(model, archive, kinds, expected_images, average_precision=True):
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ground_truth = json.loads(archive.read("test/_annotations.coco.json"))
    ground_truth.setdefault("info", {})
    images = ground_truth["images"]
    assert [(c["id"], c["name"]) for c in ground_truth["categories"]] == list(enumerate(NAMES, 1))
    assert len(images) == expected_images
    assert set(kinds) == {im["file_name"] for im in images}
    assert list(model.class_names) == NAMES
    predictions = []
    for start in range(0, len(images), 4):
        batch = images[start:start + 4]
        rgb = [Image.open(io.BytesIO(archive.read("test/" + im["file_name"]))).convert("RGB")
               for im in batch]
        results = model.predict(rgb, threshold=0.001, shape=(640, 640), include_source_image=False)
        assert len(results) == len(batch)
        for im, detections in zip(batch, results, strict=True):
            raw = zip(detections.xyxy, detections.confidence, detections.class_id,
                      detections.data["class_name"], strict=True)
            # RF-DETR may return the no-object slot at low confidence.
            foreground = (row for row in raw
                          if not (row[2] == len(NAMES) and row[3] == "__background__"))
            ranked = sorted(foreground, key=lambda item: -item[1])
            for box, score, label, name in ranked[:MAX_DETECTIONS]:
                x1, y1, x2, y2 = map(float, box)
                assert 0 <= label < len(NAMES) and NAMES[label] == name, (label, name)
                if x2 > x1 and y2 > y1:
                    predictions.append({"image_id": im["id"], "category_id": int(label) + 1,
                                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    overall, per_class, negatives = operating_metrics(ground_truth, predictions, kinds)
    if not average_precision:
        metrics = ("precision", "recall")
        return {
            "images": len(images),
            "overall": {key: overall[key] for key in metrics},
            "by_species": {name: {key: row[key] for key in metrics} for name, row in per_class.items()},
        }, predictions
    actual = COCO()
    actual.dataset = ground_truth
    actual.createIndex()
    if predictions:
        detected = actual.loadRes(predictions)
    else:
        detected = COCO()
        detected.dataset = {**ground_truth, "annotations": []}
        detected.createIndex()
    evaluator = COCOeval(actual, detected, "bbox")
    evaluator.params.maxDets = [1, 10, MAX_DETECTIONS]
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    recall = evaluator.eval["recall"][:, :, 0, -1]

    def score(values):
        applicable = values[values >= 0]
        return float(applicable.mean()) if applicable.size else None

    overall.update(mAP_50_95=score(precision), mAP_50=score(precision[0]),
                   mAP_75=score(precision[5]), mAR=score(recall))
    for i, name in enumerate(NAMES):
        per_class[name].update(AP_50_95=score(precision[:, :, i]), AR=score(recall[:, i]))
    return {"images": len(images), "boxes": len(ground_truth["annotations"]),
            "overall": overall, "by_species": per_class, "negative_images": negatives}, predictions


