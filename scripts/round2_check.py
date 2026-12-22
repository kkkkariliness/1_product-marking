"""Сверка архива и страниц без записи экспертной разметки."""
import json
import zipfile
from pathlib import Path
import cv2
import numpy as np
from round2_dataset import (DATA, ROOT, REPORTS, indexed, table, sha, train_only,
                            viewer, build, prioritized)
from collections import Counter
import tempfile
def main():
    cv2.setNumThreads(1)
    refs=indexed(DATA/"tz1/references.csv")
    ledger=indexed(DATA/"tz1/split.csv")
    train=train_only(refs,ledger)
    photos=next(ROOT.parent.glob("Проект*"))
    records=[json.loads(s) for s in (REPORTS/"round1-bindings.jsonl").read_text('utf8').splitlines()]
    items,rejected=build(records,train,photos)
    ordered=prioritized(items,records,photos)
    vheats={sha(r["ref_heat"].replace("B","В").encode()) for r in refs.values() if r["split"]=="validation"}
    source={sha((photos/r['filename']).read_bytes()) for r in records}
    assert len(source)==204
    assert not {m['heat_group'] for m,png in items.values()} & vheats
    assert all(m["source_sha256"] in source for m,png in items.values())
    with tempfile.TemporaryDirectory(dir=ROOT/".venv") as tmp:
        client=viewer(ordered,Path(tmp)/"test.csv").test_client()
        with zipfile.ZipFile(REPORTS/"round2-candidates.zip") as archive:
            assert archive.testzip() is None
            assert [json.loads(l) for l in archive.read("manifest.jsonl").decode().splitlines()]==[m for m,png in items.values()]
            for i,(k,(m,png)) in enumerate(ordered.items()):
                page=client.get(f"/item/{i}")
                assert page.status_code==200 and k in page.text and ".jpg" not in page.text
                assert client.get("/line/"+k).data==archive.read(k+".png")==png
                assert sha(png)==m["sha256"]
                assert cv2.imdecode(np.frombuffer(png,np.uint8),0).shape[0]>=12
    print("Проверено",len(items),"страниц и фрагментов. Хеши совпадают. Нет общих плавок с валидацией.")
    obs=table(REPORTS/"round2-year-audit.csv")
    for i in [obs[:25],obs[25:]]:
        print(Counter((a["marking_format"],a["year_status"]) for a in i))
    assert len(obs)==len({r["ref_heat"] for r in obs})==37
    assert all(r["filename"] in train and cv2.imdecode(np.fromfile(photos/r["filename"],np.uint8),0).shape==(720,1280) for r in obs)
    print("Проверены снимки из train. Совпало видимых годов:",sum(r['seen_year']==r['ref_heat'][:4] for r in obs))


if __name__=="__main__":
    main()

