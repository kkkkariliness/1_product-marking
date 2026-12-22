"""Короткие пути для диалога загрузки Windows, без номеров в имени."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
directory = next(root.parent.glob("Проект*"))
target = root / "demo"
target.mkdir(exist_ok=True)
with (root/"data/tz1/references.csv").open(encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        name = row["filename"]
        if row["split"] == "validation" and name.split()[1] in {"№31854", "№37226", "№41370"}:
            out = target / (row["marking_format"] + ".jpg")
            data = (directory/name).read_bytes()
            if not out.exists():
                out.write_bytes(data)
            if out.read_bytes() != data:
                raise FileExistsError(out)
            print(out)

