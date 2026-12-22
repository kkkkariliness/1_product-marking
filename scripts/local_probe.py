"""Сохраняет ответы на фиксированной части валидации для повторного разбора."""
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.local_ocr import create_engine, read_orientations


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    directory = next(ROOT.parent.glob("Проект*"))
    refs = rows(ROOT / "data/tz1/references.csv")
    validation = {r["filename"]: r for r in refs if r["split"] == "validation"}
    names = [r["filename"] for r in rows(ROOT / "reports/tz1-ocr-validation-benchmark.csv")]
    for fmt in ("В", "V", "Z"):
        more = [name for name, row in validation.items() if row["marking_format"] == fmt and name not in names]
        names.extend(random.Random(42).sample(sorted(more), 12))
    engine = create_engine()
    path = ROOT / "reports/local-validation.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["filename"] for line in path.read_text("utf-8").splitlines()}
    with path.open("a", encoding="utf-8") as out:
        for name in names:
            if name in done:
                continue
            assert name in validation
            start = time.perf_counter()
            image = cv2.imdecode(np.fromfile(directory / name, np.uint8), 1)
            variants = list(read_orientations(engine, image))
            row = dict(filename=name, seconds=time.perf_counter()-start, variants=variants)
            print(json.dumps(row, ensure_ascii=False, default=float), file=out, flush=True)


if __name__ == "__main__":
    main()
