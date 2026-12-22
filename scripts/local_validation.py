"""Валидация через интерфейс загрузки. Номера из имён в OCR не передаются."""
import io
import statistics
import csv
import json
import time
import sys
from local_probe import ROOT, rows
from evaluate import levenshtein
from src.local_ocr import LocalOCR
from src.app import create_app, FIELD_THRESHOLDS

reports = ROOT / "reports"


def measure(ten=False):
    images = next(ROOT.parent.glob("Проект*"))
    refs = {r["filename"]: r for r in rows(ROOT/"data/tz1/references.csv") if r["split"] == "validation"}
    names = [json.loads(line)["filename"] for line in (reports/"local-validation.jsonl").read_text("utf8").splitlines()]
    assert len(set(names)) == len(names) == 45 and set(names) <= refs.keys()
    client = create_app(LocalOCR().recognize).test_client()
    if ten:
        names = names[:10]
    with (reports/("control-ten.csv" if ten else "local-final.csv")).open("w", encoding="utf-8-sig", newline="") as out:
        for index, name in enumerate(names):
            data = (images/name).read_bytes()
            start = time.perf_counter()
            response = client.post("/recognize", data={"image": (io.BytesIO(data), "input.jpg")})
            elapsed = time.perf_counter()-start
            assert response.status_code == 200
            obj = response.get_json()
            row = dict(refs[name], heat=obj["heat"], sheet=obj["sheet"], status=obj["status"],
                       elapsed=round(elapsed, 4), ocr_text=obj["text"].replace("\n", " | "),
                       heat_score=obj["field_confidence"]["heat"], sheet_score=obj["field_confidence"]["sheet"])
            if index == 0:
                writer = csv.DictWriter(out, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(index, row["heat"], row["sheet"], row["elapsed"], flush=True)


def metrics(group):
    correct = [0,0,0]
    errors = size = confident = 0
    for r in group:
        both = True
        for i,k in enumerate(("heat","sheet")):
            ref, val = r["ref_"+k], r[k].replace("B","В")
            errors += levenshtein(ref.replace("B","В"),val)
            size += len(ref)
            ok = ref.replace("B","В") == val
            correct[i] += ok
            both &= ok
            confident += int(not ok and bool(val) and float(r.get(k+"_score", r.get("confidence",0))) >= (FIELD_THRESHOLDS[k] if k+"_score" in r else .7)
                             and (k+"_score" in r or r["status"]=="ok"))
        correct[2] += both
    return dict(n=len(group), correct=correct, edits=errors, length=size, cer=round(errors/size,4),
                confident=confident, review=sum(r["status"]!="ok" for r in group),
                mean=round(statistics.mean(float(r["elapsed"]) for r in group),3))


def compare():
    old, new = [rows(reports/name) for name in ("tz1-validation-labels.csv","local-final.csv")]
    labels = rows(reports/"tz1-ocr-validation-benchmark.csv")
    assert [r["filename"] for r in old] == [r["filename"] for r in new[:9]] == [r["filename"] for r in labels]
    assert len(new) == 45 and all(r["split"]=="validation" for r in new)
    for r in new:
        if r["status"] != "not_recognized":
            r["status"] = "partial" if any(float(r[k+"_score"])<v for k,v in FIELD_THRESHOLDS.items()) else "ok"
    sweep = {}
    for threshold in (.7,.75,.8,.85,.9,.94,.95,.96,.97,.98,.99):
        approved = [(r,k) for r in new for k in ("heat","sheet")
                    if r[k] and float(r[k+"_score"]) >= threshold]
        wrong = sum(r[k].replace("B","В") != r["ref_"+k].replace("B","В") for r,k in approved)
        sweep[threshold] = dict(accepted=len(approved), wrong=wrong)
    stats = {"thresholds":FIELD_THRESHOLDS, "sweep":sweep}
    for key, group in (("paddle",old),("local",new[:9])):
        stats[key] = metrics(group)
        for label in ("readable","partial","unreadable"):
            stats[key+"_"+label] = metrics([r for r,l in zip(group,labels) if l["frame_readability"]==label])
    stats["ten"] = metrics(new[:10])
    stats["all"] = metrics(new)
    for fmt in ("В","V","Z"):
        stats[fmt] = metrics([r for r in new if r["marking_format"]==fmt])
    result = json.dumps(stats, ensure_ascii=False, indent=2)
    print(result)
    (reports/"local-final-metrics.json").write_text(result, "utf8")


if __name__ == "__main__":
    if "--ten" in sys.argv:
        measure(True)
        control = rows(reports/"control-ten.csv")
        all_rows = {r["filename"]:r for r in rows(reports/"validation-adjusted.csv")}
        for r in control:
            assert all(r[k]==all_rows[r["filename"]][k] for k in ("heat","sheet","status"))
        result = json.dumps(metrics(control),indent=2)
        (reports/"control-ten.json").write_text(result,"utf8")
        print(result)
    else:
        if "--rescore" not in sys.argv:
            measure()
        compare()
