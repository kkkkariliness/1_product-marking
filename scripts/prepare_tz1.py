"""Проверка источников ТЗ1 и формирование независимых выборок по плавкам."""
import argparse
import csv
import hashlib
import io
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metadata import parse_filename

DATA = ROOT / "data"
DEFAULT_IMAGES = ROOT.parent / "Проект создание системы автоматического считывания маркировки продукции (буквенные и цифровые изображения)"


def comparison(value):
    return value.replace("B", "В")


def read_table(name, files):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row["filename"]: row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() != files:
        raise ValueError(f"{name}: набор файлов или уникальность строк нарушены")
    return indexed


def divide(counts):
    """Фиксируем долю плавок и выбираем вариант, ближайший к целевым долям кадров."""
    heats = sorted(counts)
    n = max(1, round(len(heats) * 0.15))
    if 2 * n >= len(heats):
        raise ValueError("Для трёх выборок требуется минимум три плавки формата")
    rng = random.Random(42)
    target = sum(counts.values()) * 0.15
    best_score = float("inf")
    for _ in range(5000):
        rng.shuffle(heats)
        validation, test = heats[:n], heats[n:2*n]
        score = sum((sum(counts[h] for h in group) - target) ** 2 for group in (validation, test))
        if score < best_score:
            best_score = score
            assignment = dict.fromkeys(heats, "train")
            assignment.update(dict.fromkeys(validation, "validation"))
            assignment.update(dict.fromkeys(test, "test"))
    return assignment


def csv_bytes(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=os.getenv("IMAGES_DIR", DEFAULT_IMAGES))
    parser.add_argument("--output", type=Path, default=DATA / "tz1")
    args = parser.parse_args()
    files = sorted(p.name for p in args.images.glob("*.jpg"))
    if not files:
        parser.error(f"Нет JPG: {args.images}")
    metadata, local, original = [read_table(name, set(files)) for name in
                                 ("metadata.csv", "references_local.csv", "references.csv")]
    by_format = defaultdict(Counter)
    changes = []
    records = []
    for name in files:
        label = parse_filename(name)
        if label is None:
            raise ValueError(name)
        heat, sheet = comparison(label.heat), label.sheet
        family = comparison(label.heat_prefix)
        for row, family_col in ((metadata[name], "marking_format"), (local[name], "format")):
            if (comparison(row["heat"]), row["sheet"], comparison(row[family_col])) != (heat, sheet, family):
                raise ValueError(f"Конфликт метаданных: {name}")
        old = original[name]
        if (comparison(old["ref_heat"]), old["ref_sheet"]) != (heat, sheet):
            changes.append((name, old["ref_heat"], heat, old["ref_sheet"], sheet,
                            "Полные строковые значения из имени JPG, сверены с двумя таблицами"))
        by_format[family][heat] += 1
        records.append((name, family, heat, sheet))
    assignment = {}
    for family, counts in sorted(by_format.items()):
        assignment.update(divide(counts))
    references = [(name, assignment[h], family, h, sheet) for name, family, h, sheet in records]
    heat_sets = {
        split: {row[3] for row in references if row[1] == split}
        for split in ("train", "validation", "test")
    }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = heat_sets[left] & heat_sets[right]
        if shared:
            raise ValueError(f"{left}/{right}: пересечение плавок {shared}")
    summary = []
    for family, counts in sorted(by_format.items()):
        for split in ("train", "validation", "test"):
            group = [h for h in counts if assignment[h] == split]
            summary.append((family, split, sum(counts[h] for h in group), len(group)))
    outputs = {
        "references.csv": csv_bytes(("filename","split","marking_format","ref_heat","ref_sheet"), references),
        "split.csv": csv_bytes(("filename","split","marking_format","heat"),
                               [row[:4] for row in references]),
        "split_summary.csv": csv_bytes(("format","split","images","heats"), summary),
        "reference_changes.csv": csv_bytes(("filename","old_heat","heat","old_sheet","sheet","reason"), changes),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        path = args.output / name
        if path.exists() and path.read_bytes() != data:
            parser.error(f"Результат изменился: {name}. Укажите новый --output для сравнения.")
    for name, data in outputs.items():
        path = args.output / name
        if not path.exists():
            with NamedTemporaryFile(dir=args.output, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
    print(len(files), len(assignment), len(changes), hashlib.sha256(outputs["split.csv"]).hexdigest())
    print(summary)


if __name__ == "__main__":
    main()

