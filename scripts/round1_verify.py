"""Проверка всех изменившихся ответов на оригиналах через приложение."""
import argparse
import io
import json

from round1 import ROOT, OUT
from round1_metrics import read_batch, summarize
from src.local_ocr import LocalOCR
from src.app import create_app


def verify(directory):
    images = next(ROOT.parent.glob("Проект*"))
    client = create_app(LocalOCR().recognize).test_client()
    checked = []
    for mode in ("validation","train"):
        batch = read_batch(mode, directory)
        summarize(batch)
        for r in batch:
            if not r["changes"]:
                continue
            photo = io.BytesIO((images/r["filename"]).read_bytes())
            response = client.post("/recognize", data={"image": (photo,"input.jpg")})
            assert response.status_code == 200
            body = response.get_json()
            for k in ("heat","sheet","text","needs_review","status","field_confidence"):
                assert body[k] == r["final"][k], (r["filename"],k,body[k],r["final"][k])
            receipt = body["receipt"]
            saved = client.post("/save", json=dict(receipt=receipt,heat=body["heat"],sheet=body["sheet"])).get_json()
            assert saved["recognized"] == saved["final"] == {k:body[k] for k in ("heat","sheet")}
            assert saved["ocr_text"] == body["text"] and not any(saved["manually_edited"].values())
            checked.append(dict(filename=r["filename"],split=mode,record=saved))
            if len(checked)%10 == 0:
                print(len(checked),flush=True)
    (directory/"round1-verified.json").write_text(json.dumps(checked,ensure_ascii=False,indent=2),"utf8")
    print("Проверены все изменившиеся ответы и JSON",len(checked))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=".")
    verify(OUT / parser.parse_args().folder)
