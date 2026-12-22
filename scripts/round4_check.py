"""Воспроизведение прогнозов по полному слою и проверка очереди этапа 4."""
import round4_pilot as pilot
from round4_labels import prepare, export, review, sha, snapshot, REPORTS, DATA, ARCHIVE
from round3_labels import prepare as previous
from round1_audit import ROOT, table
import json
import zipfile
import numpy as np
from unittest.mock import patch, mock_open


def check_review(items):
    queue=table(REPORTS/"round4-review.csv")
    app=review(items)
    client=app.test_client()
    assert client.get("/").status_code==302
    for i,((r,png),m) in enumerate(zip(items,queue,strict=True)):
        assert m==dict(position=str(i+1),id=r["id"],sha256=r["sha256"])
        page=client.get(f"/item/{i}")
        assert page.status_code==200 and r["id"] in page.text
        assert client.get("/line/"+r["id"]).data==png
        assert r["heat_group"] not in page.text and r["source"] not in page.text
    assert client.get(f"/item/{len(items)}").status_code==404
    assert client.get("/line/missing").status_code==404
    # Синтетическая запись только в памяти, без обращения к ответам пользователя.
    with patch("pathlib.Path.exists",return_value=False):
        mock=review(items).test_client()
    key=items[0][0]["id"]
    with patch("pathlib.Path.open",mock_open()) as stream,patch("os.replace") as rename:
        assert mock.post("/item/0",data={"id":"other"}).status_code==409
        assert mock.post("/item/0",data=dict(id=key,action="accept",text="??")).status_code==400
        stream.assert_not_called()
        assert mock.post("/item/0",data=dict(id=key,action="accept",text="V00001")).status_code==302
        assert "V00001" in mock.get("/item/0").text
        assert mock.get("/").location=="/item/1"
        assert mock.post("/item/0",data=dict(id=key,action="reject")).status_code==302
        assert "V00001" not in mock.get("/item/0").text
        assert rename.call_count==2


def main():
    pilot.cv2.setNumThreads(1)
    items=prepare()
    export(items)
    check_review(items)
    rows=[r for r,_ in items if r["label"]]
    pilot.assign(rows)
    with zipfile.ZipFile(ARCHIVE) as archive:
        raw=[json.loads(s) for s in archive.read("manifest.jsonl").splitlines()]
        for m in raw:
            assert m["split"]=="train" and sha(archive.read(m["id"]+".png"))==m["sha256"]
    assert not {r["heat_group"] for r in raw}&{r["heat_group"] for r in previous() if r["label"]}
    assert not {r["source"] for r in raw}&{r["source"] for r in previous()}
    assert len(raw)==len(items)+len(table(REPORTS/"round4-skipped.csv"))==222
    result=json.loads((REPORTS/"round4-pilot.json").read_text("utf8"))
    assert result["labels_sha256"]==sha((REPORTS/"round4-labels.csv").read_bytes())
    original=json.loads((REPORTS/"round1-audit.json").read_text("utf8"))
    assert sha((DATA/"tz1/split.csv").read_bytes())==result["split_sha256"]==original["split_sha256"]
    src=sha(b"".join(p.read_bytes() for p in sorted((ROOT/"src").glob("*.py"))))
    assert src==json.loads((REPORTS/"round1-metrics.json").read_text("utf8"))["final_version"]
    head=pilot.r3.Head()
    _,w,b=pilot.r3.extract(head.path.read_bytes())
    base=np.vstack([w,b]).astype(float)
    def projection(name):
        weights=base.copy()
        weights[:,head.indices]=pilot.load_weights(head,name)
        return weights
    old=projection(result["previous"])
    combined=result["combined_unscored"]
    pilot.load_weights(head,combined["checkpoint"])
    assert combined["ids"]==[r["id"] for r in rows if r["role"]=="pilot"]
    blobs={r["id"]:png for r,png in items}
    pred={r["id"]:r for r in result["predictions"]}
    assert len(pred)==len(result["predictions"])==len(rows)
    seen=set()
    for i,run in enumerate(result["folds"]):
        train,check=pilot.split(rows,i)
        assert [r["id"] for r in train]==run["ids"]
        assert not {r["heat_group"] for r in check}&seen
        seen.update(r["heat_group"] for r in check)
        updated=projection(run["checkpoint"])
        for r in check:
            rec=pred[r["id"]]
            assert all(rec[k]==r[k] for k in ("heat_group","format","fold","label"))
            x=head.features(blobs[r["id"]],result["eval_kernel"])[0]
            for key,proj in (("before",base),("round3",old),("after",updated)):
                assert pilot.r3.decode((x@proj).argmax(axis=1),head.chars)==rec[key]
    assert seen=={r["heat_group"] for r in rows}
    assert pilot.summarize(list(pred.values()))==result["oof"]
    checks=dict(queue=len(items),png=len(items),predictions=3*len(pred),classes=len(head.chars),
                verified_heats=len(seen),overlap=0,previous_fit_check_overlap=0,
                pilot_sha256=sha((REPORTS/"round4-pilot.json").read_bytes()),
                src_sha256=src,split_sha256=result["split_sha256"],base_sha256=pilot.r3.HASH)
    print(checks)
    snapshot(REPORTS/"round4-check.json",json.dumps(checks,indent=2).encode())


if __name__=="__main__":
    main()
