"""Собирает эталоны для проверки OCR из имён исходных фотографий."""
import argparse
import csv
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
DATA = DATA_DIR.parent.parent / "Проект создание системы автоматического считывания маркировки продукции (буквенные и цифровые изображения)"
LABEL = re.compile(r"Труба №(\d+) Плавка №(\d+-([ВVZ])\d+) Лист №(\d+)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "references_local.csv")
    args = parser.parse_args()
    images = sorted(args.images.glob("*.jpg"))
    if not images:
        parser.error(f"Нет фотографий JPG в {args.images}")
    rows = []
    for image in images:
        match = LABEL.fullmatch(image.stem)
        if not match:
            parser.error(f"Неизвестный формат имени: {image.name}")
        tube, heat, family, sheet = match.groups()
        rows.append((image.name, tube, heat, sheet, family))
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filename", "tube", "heat", "sheet", "format"))
        writer.writerows(rows)
    print(f"Записано строк: {len(rows)}")


if __name__ == "__main__":
    main()
