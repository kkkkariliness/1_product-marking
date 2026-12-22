from io import BytesIO
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from scripts.round2_dataset import build, train_only, training, viewer, validate, decisions, sha


def row(name="1.jpg", split="train", heat="2023-V01234"):
    return dict(filename=name,split=split,ref_heat=heat,ref_sheet="01",marking_format=heat[5])


@pytest.mark.parametrize("split", ["validation","test"])
def test_split_guard(split):
    refs = {"a":row("a","train","2022-B123456"),"b":row("b",split,"2022-В123456")}
    ledger = {k:dict(split=r["split"],heat=r["ref_heat"]) for k,r in refs.items()}
    with pytest.raises(ValueError):
        train_only(refs,ledger)
    refs["b"]["ref_heat"] = ledger["b"]["heat"] = "2021-В123456"
    assert list(train_only(refs,ledger)) == ["a"]
    ledger["b"]["split"] = "train"
    with pytest.raises(ValueError):
        train_only(refs,ledger)


def test_refuse_before_reading(tmp_path):
    with pytest.raises(ValueError):
        build([row("unseen.jpg","validation")],{},tmp_path)


@pytest.fixture()
def items(tmp_path):
    image = np.zeros((64,160),np.uint8)
    image[12:22,12:22]=255
    image[38:52,100:106]=255
    (tmp_path/"1.jpg").write_bytes(cv2.imencode(".jpg",image)[1].tobytes())
    lines = [([[0,top],[150,top],[150,top+24],[0,top+24]],"wrong",0) for top in (5,34,-1,5)]
    data = dict(row(),lines=lines,heat={"indices":[0,1]},sheet={"indices":[1,2]},code={"indices":[0,3]})
    crops,errors = build([data],{"1.jpg":row()},tmp_path)
    assert len(crops)==2 and errors=={"outside":1,"duplicate":1}
    return crops


def test_confirm_and_export(items,tmp_path):
    path = tmp_path/"marks.csv"
    first,second = items
    client = viewer(items,path).test_client()
    page = client.get("/item/0")
    assert page.status_code==200
    assert b"wrong" not in page.data and b"V01234" not in page.data
    assert client.get("/line/"+first).data==items[first][1]
    assert client.get("/line/other").status_code==404
    assert training(items,path)==(None,0,0)
    assert client.post("/item/0",data={"id":second}).status_code==409
    mark = dict(decision="accept",id=first,dots="yes",text="V00123 0123 01")
    assert client.post("/item/0",data=mark).status_code==400
    mark["complete"]="yes"
    assert client.post("/item/0",data=mark).status_code==302
    again = viewer(items,path).test_client()
    assert again.get("/").location.endswith("/1")
    assert again.post("/item/1",data=dict(id=second,decision="reject",text="123")).status_code==302
    payload,done,accepted = training(items,path)
    assert (done,accepted)==(2,1) and training(items,path)[0]==payload
    with ZipFile(BytesIO(payload)) as archive:
        assert archive.namelist()==["train.tsv",f"lines/{first}.png"]
        assert archive.read("train.tsv").decode()==f"lines/{first}.png\tV00123 0123 01\n"
        assert sha(archive.read(f"lines/{first}.png"))==items[first][0]["sha256"]
    assert again.post("/item/0",data=dict(id=first,decision="reject")).status_code==302
    assert training(items,path)==(None,2,0)
    content = path.read_text("utf-8-sig")
    path.write_text(content+content.splitlines()[1]+"\n","utf8")
    with pytest.raises(ValueError):
        decisions(items,path)


@pytest.mark.parametrize("alter",[
    dict(text=""),dict(text="20??-В123456"),dict(text="12\t32"),dict(text=" 01"),
    dict(text="01\n"),dict(text="Z"),dict(complete=""),dict(dots=""),
    dict(decision="auto"),dict(sha256="wrong"),dict(id="missing")
])
def test_bad_marks(items,alter):
    key = next(iter(items))
    mark = dict(id=key,sha256=items[key][0]["sha256"],decision="accept",text="00120-0001",
                complete="yes",dots="yes")
    with pytest.raises(ValueError):
        validate({**mark,**alter},items)

