"""Валидация всех кадров через Flask. Сохранение после каждого ответа."""
import csv
import hashlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from local_probe import ROOT, rows
from local_validation import metrics, reports
from src.local_ocr import LocalOCR
from src.app import create_app, FIELD_THRESHOLDS

client = None


def init():
    global client
    client = create_app(LocalOCR().recognize).test_client()


def process(path):
    data = path.read_bytes()
    start = time.perf_counter()
    response = client.post("/recognize", data={"image": (io.BytesIO(data), "input.jpg")})
    elapsed = time.perf_counter() - start
    if response.status_code != 200:
        raise RuntimeError(response.status_code)
    obj = response.get_json()
    return dict(heat=obj["heat"], sheet=obj["sheet"], status=obj["status"],
                elapsed=round(elapsed, 4), ocr_text=obj["text"].replace("\n", " | "),
                heat_score=obj["field_confidence"]["heat"], sheet_score=obj["field_confidence"]["sheet"])


def main():
    directory = next(ROOT.parent.glob("Проект*"))
    refs = {r["filename"]:r for r in rows(ROOT/"data/tz1/references.csv") if r["split"]=="validation"}
    out = reports/"validation-current.csv"
    fingerprint = hashlib.sha256(b"".join((ROOT/"src"/name).read_bytes() for name in
        ["local_ocr.py","supplements.py","pipeline.py","postprocessing.py","preprocessing.py","app.py"])).hexdigest()
    prior = rows(out) if out.exists() else []
    if any(r["version"] != fingerprint or r["filename"] not in refs for r in prior):
        raise SystemExit("Для новой версии укажите другой файл результатов.")
    names = sorted(set(refs) - {r["filename"] for r in prior})
    if names:
        with ProcessPoolExecutor(2, initializer=init) as pool, out.open("a", encoding="utf-8-sig", newline="") as stream:
            writer = None
            for i, (name,result) in enumerate(zip(names,pool.map(process,[directory/n for n in names]))):
                row = dict(refs[name], **result, version=fingerprint)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    if not prior:
                        writer.writeheader()
                writer.writerow(row)
                stream.flush()
                if i%25==0:
                    print(len(prior)+i+1, "/", len(refs),flush=True)
    records = rows(out)
    assert len(records)==len(refs)==len({r["filename"] for r in records})
    stats = {"thresholds":FIELD_THRESHOLDS,"all":metrics(records)}
    for fmt in ("В","V","Z"):
        stats[fmt] = metrics([r for r in records if r["marking_format"]==fmt])
    for threshold in (.7,.75,.8,.85,.9,.95,.98,.99):
        accepted = [(r,k) for r in records for k in ("heat","sheet") if r[k] and float(r[k+"_score"])>=threshold]
        wrong = sum(r[k].replace("B","В")!=r["ref_"+k].replace("B","В") for r,k in accepted)
        stats[str(threshold)] = dict(accepted=len(accepted), wrong=wrong)
    result = json.dumps(stats, ensure_ascii=False, indent=2)
    print(result)
    (reports/"validation-current.json").write_text(result,"utf8")


if __name__=="__main__":
    main()
