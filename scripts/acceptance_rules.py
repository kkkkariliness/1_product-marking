"""Ограничения и метрики приёмки. Без запуска OCR при неполной разметке."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import rapidocr_onnxruntime

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
LOCK = REPORTS / "candidate.json"
EXCLUDED = ("2023-V31967", "2022-Z26080")


def manifest():
    model_dir = Path(rapidocr_onnxruntime.__file__).parent
    files = {str(f.relative_to(ROOT)): f for f in [
        *sorted((ROOT/"src").glob("*.py")), ROOT/"requirements-local.txt",
        ROOT/"data/tz1/references.csv", ROOT/"data/tz1/split.csv",
        ROOT/"scripts/acceptance.py", ROOT/"scripts/acceptance_rules.py",
        ROOT/"scripts/local_validation.py", ROOT/"scripts/evaluate.py",
        ROOT/"scripts/readability_tool.py", ROOT/"scripts/validation_all.py",
        ROOT/"scripts/local_probe.py", ROOT/"src/templates/index.html", ROOT/"scripts/rescore_local.py",
    ]}
    files.update({f.name: f for f in sorted((model_dir/"models").glob("*.onnx"))})
    if len(list((model_dir/"models").glob("*.onnx"))) != 3:
        raise ValueError("Проверьте установку весов RapidOCR")
    return {"excluded_heats":list(EXCLUDED),
            "sha256":{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items()}}


def check_lock():
    if not LOCK.exists() or json.loads(LOCK.read_text("utf8")) != manifest():
        raise SystemExit("Зафиксируйте согласованную версию до начала экспертной разметки.")


def labels_for(names, path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {}
    for r in rows:
        values = r["heat_readability"], r["sheet_readability"]
        if r["filename"] in labels or any(v not in ("readable","partial","unreadable") for v in values):
            raise ValueError("Повтор кадра или неверная отметка")
        labels[r["filename"]] = values == ("readable","readable")
    if set(labels) != set(names) or len(names) != len(labels):
        raise ValueError("Требуются две экспертные отметки для каждого кадра согласованного списка")
    return labels


def summarize(records, labels, score):
    good = [r for r in records if labels[r["filename"]]]
    bad = [r for r in records if not labels[r["filename"]]]
    result = {"total":len(records), "readable":len(good), "other":len(bad)}
    rates = {}
    if good:
        s = score(good)
        result["counts"] = s
        rates.update(zip(("heat","sheet","both"),(v/len(good) for v in s["correct"])))
        rates["cer"] = s["edits"]/s["length"]
        rates["confident_errors"] = s["confident"]/len(good)
    if bad:
        rates["review"] = sum(r["status"]!="ok" for r in bad)/len(bad)
    if len(records) >= 10:
        rates["seconds"] = mean(float(r["elapsed"]) for r in records[:10])
    minima = {"heat":.70, "sheet":.70, "both":.60, "review":.80}
    maxima = {"cer":.10, "confident_errors":.05, "seconds":5.}
    result["rates"] = rates
    result["passed"] = {k: (None if k not in rates else rates[k]>=v if k in minima else rates[k]<=v)
                        for k,v in {**minima,**maxima}.items()}
    return result

