"""Micro P/R at IoU .50 on a folder in COCO128 layout. See README for limitations."""
import argparse
import json
from pathlib import Path


def iou(a, b):
    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return inter / max(1e-9, area(a) + area(b) - inter)


def truth(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        cid, x, y, w, h = map(float, line.split())
        result.append((int(cid), [y-h/2, x-w/2, y+h/2, x+w/2]))
    return result


def score(dataset, predictions, threshold, subset=None):
    hits = total = proposed = 0
    for name, detections in predictions.items():
        remaining = [(c, b) for c, b in truth(dataset / "labels/train2017" / (name + ".txt"))
                     if subset is None or c in subset]
        total += len(remaining)
        for det in sorted(detections, key=lambda d: -d["confidence"]):
            if det.get("objectness", det["confidence"]) < threshold:
                continue
            if subset is not None and det["class_id"] not in subset:
                continue
            proposed += 1
            match, idx = max(((iou(box, det["bbox"]), i) for i, (cid, box) in enumerate(remaining)
                              if cid == det["class_id"]), default=(0, None))
            if match >= 0.5:
                hits += 1
                remaining.pop(idx)
    print(f"{threshold:.2f}  TP {hits} / {proposed} predictions / {total} actual  "
          f"P {hits/max(proposed,1):.3f}  R {hits/max(total,1):.3f}  F1 {2*hits/max(1,proposed+total):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--predictions", type=Path, help="Previously cached detector output by photo stem")
    args = parser.parse_args()
    images = sorted((args.dataset / "images/train2017").glob("*.jpg"))
    if len(images) != 128 or not (args.dataset / "labels/train2017").is_dir():
        parser.error("Expected COCO128 images and labels")
    if args.predictions:
        outputs = json.loads(args.predictions.read_text())
        assert set(outputs) == {p.stem for p in images}
    else:
        from PIL import Image
        from app.detector import detect, load_session
        session = load_session()
        outputs = {p.stem: detect(session, Image.open(p).convert("RGB"), 0.1) for p in images}
    for classes in ({0, 1, 2, 9, 16}, None):
        print("Five original categories" if classes else "All categories")
        for cutoff in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
            score(args.dataset, outputs, cutoff, classes)
