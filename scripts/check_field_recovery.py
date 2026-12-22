"""Сверка правок разбора на сохранённой валидации и повторный OCR изменившихся кадров."""
import io
import json
from local_probe import ROOT, rows
from local_validation import metrics, reports
from rescore_local import apply_fields
from src.local_ocr import LocalOCR
from src.app import create_app


def main():
    before = rows(reports / "validation-adjusted.csv")
    raw = rows(reports / "validation-all.csv")
    assert len(raw) == len(before) == 437
    assert all(r["split"] == "validation" for r in raw)
    assert [r["filename"] for r in before] == [r["filename"] for r in raw]
    after = list(map(apply_fields, raw))
    client = create_app(LocalOCR().recognize).test_client()
    images = next(ROOT.parent.glob("Проект*"))
    result = {"before": metrics(before), "replay": metrics(after), "photos": []}
    for old, new in zip(before, after):
        if all(old[k] == new[k] for k in ("heat", "sheet")):
            continue
        name = old["filename"]
        payload = (images / name).read_bytes()
        reply = client.post("/recognize", data={"image": (io.BytesIO(payload), "input.jpg")})
        assert reply.status_code == 200
        obj = reply.get_json()
        item = {"photo": name, "before":[old["heat"], old["sheet"]],
                "replay":[new["heat"], new["sheet"]], "actual":[obj["heat"], obj["sheet"]],
                "review":obj["needs_review"], "seconds":obj["elapsed_seconds"]}
        result["photos"].append(item)
        print(item, flush=True)
    (reports / "field-recovery.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf8")


if __name__ == "__main__":
    main()
