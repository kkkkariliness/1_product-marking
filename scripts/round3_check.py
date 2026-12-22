"""Независимая сверка итогов на полном выходе сети, без обучения."""
import json
import zipfile
from round3_pilot import Head, HASH, decode
from round3_labels import OUT, ARCHIVE, prepare, manual_review, sha, queue
from round3_onnx import extract
from round2_dataset import train_only, DATA, indexed
import numpy as np
import cv2


def main():
    cv2.setNumThreads(1)
    runs = json.loads((OUT/"round3-pilot.json").read_text("utf8"))
    rows = prepare()
    train = train_only(indexed(DATA/"tz1/references.csv"),indexed(DATA/"tz1/split.csv"))
    groups = {sha(r["ref_heat"].replace("B","В").encode()) for r in train.values()}
    assert all(r["heat_group"] in groups for r in rows)
    client = manual_review(rows).test_client()
    for i,r in enumerate(queue(rows)):
        page = client.get("/item/"+str(i))
        assert page.status_code==200 and r["id"] in page.text
        assert sha(client.get("/line/"+r["id"]).data)==r["sha256"]
    head = Head()
    _,w,b = extract(head.path.read_bytes())
    with np.load(OUT/runs["checkpoint"],allow_pickle=False) as ck:
        assert str(ck["source"])==HASH
        np.testing.assert_array_equal(ck["indices"],head.indices)
        projected = np.vstack([w,b]).astype(float)
        projected[:,head.indices] = ck["weight"]
    pred = {r["id"]:r for r in runs["predictions"]}
    assert set(pred)=={r["id"] for r in rows if r["label"]}
    with zipfile.ZipFile(ARCHIVE) as z:
        for key,row in pred.items():
            png = z.read(key+".png")
            x = head.features(png,3)[0]
            direct = decode((x @ projected).argmax(axis=1),head.chars)
            assert direct==row["after"]
    print("Контроль",len(rows),"страниц и PNG, полный выход",len(head.chars),"классов,",len(pred),"ответов совпали")


if __name__=="__main__":
    main()

