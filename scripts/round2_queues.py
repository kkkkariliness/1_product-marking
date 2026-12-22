"""Проверка очередей ТЗ1. Ответы для проверки формы существуют только во временной копии."""
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from round1_review import review_app, ROOT, REPORTS, table


def main():
    cv2.setNumThreads(1)
    images = next(ROOT.parent.glob("Проект*"))
    result = {}
    with tempfile.TemporaryDirectory(dir=ROOT/".venv") as tmp:
        folder = Path(tmp)
        for file in ("round1-signatures.csv","round1-bindings.jsonl","round1-errors.csv"):
            shutil.copyfile(REPORTS/file, folder/file)
        client = review_app(images,folder).test_client()
        for mode,size in (("signatures",200),("bindings",204),("errors",6)):
            if mode == "bindings":
                records = [json.loads(s) for s in (folder/"round1-bindings.jsonl").read_text("utf8").splitlines()]
            else:
                records = table(folder/f"round1-{mode}.csv")
            names = {r["filename"] for r in records}
            assert len(records) == len(names) == size
            path = REPORTS/f"round1-expert-{mode}.csv"
            marks = table(path) if path.exists() else []
            assert len(marks)==len({r["filename"] for r in marks}) and all(r["filename"] in names for r in marks)
            for i in range(size):
                assert client.get(f"/{mode}/{i}").status_code == 200
                response = client.get(f"/image/{mode}/{i}?rot={i%4*90}")
                assert response.status_code == 200
                frame = cv2.imdecode(np.frombuffer(response.data,np.uint8),0)
                assert frame.shape == ((1280,720) if i%2 else (720,1280))
            assert client.get(f"/image/{mode}/{size}").status_code==404
            assert client.post(f"/{mode}/0",data={"heat":"yes"}).status_code==400
            entry = dict(heat="unclear",sheet="unclear",note="smoke")
            if mode == "bindings":
                entry.update(heat_line="0",sheet_line="0")
            assert client.post(f"/{mode}/0",data=entry).status_code==302
            again = review_app(images,folder).test_client()
            assert again.get("/"+mode).location.endswith("/1")
            result[mode] = dict(pages=size,images=size,unique=len(names),resume=True,
                                real_records=len(marks),pending=size-len(marks))
            print(mode,result[mode],flush=True)
    (REPORTS/"round2-queues.json").write_text(json.dumps(result,indent=2),"utf8")


if __name__=="__main__":
    main()

