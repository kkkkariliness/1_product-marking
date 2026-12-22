"""Выполнять только после согласования состава выборки и проверки экспертом."""
import argparse
import csv
import json
import random

from acceptance_rules import LOCK, ROOT, REPORTS, check_lock, manifest, labels_for, summarize
from local_probe import rows
from local_validation import metrics
from readability_tool import build_tz1_queue, DEFAULT_TZ1_DIR, DEFAULT_TZ1_IMAGES
from validation_all import init, process


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--run-once", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        with LOCK.open("x", encoding="utf8") as file:
            json.dump(manifest(),file,indent=2,ensure_ascii=False)
        return
    check_lock()
    names = build_tz1_queue(DEFAULT_TZ1_DIR,10000,split="test")
    marks = REPORTS/"expert-test.csv"
    labels = labels_for(names,marks)
    refs = rows(ROOT/"data/tz1/references.csv")
    lookup = {r["filename"]:r for r in refs if r["split"]=="test"}
    used = {r["ref_heat"].replace("B","В") for r in refs if r["split"]!="test"}
    if any(lookup[name]["ref_heat"].replace("B","В") in used for name in names):
        raise ValueError("Пересечение по плавкам")
    random.Random(42).shuffle(names)
    output = REPORTS/"acceptance.csv"
    if output.exists():
        raise SystemExit("Приёмка уже запускалась. Результаты сохранены.")
    if not all((DEFAULT_TZ1_IMAGES/name).is_file() for name in names):
        raise SystemExit("Нет доступа к части кадров")
    init()
    records = []
    with output.open("x",encoding="utf-8-sig",newline="") as stream:
        for index,name in enumerate(names):
            row = dict(lookup[name], **process(DEFAULT_TZ1_IMAGES/name))
            if not index:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            records.append(row)
            stream.flush()
    result = summarize(records,labels,metrics)
    (REPORTS/"acceptance.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),"utf8")


if __name__=="__main__":
    main()
