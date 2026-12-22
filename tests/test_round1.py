import json
from io import BytesIO

import cv2
import numpy as np
import pytest

from scripts import round1_review
from src.app import create_app
from src.fragments import fragment_fields
from src.local_ocr import candidate
from src.row_retry import apply_retry, consistent, read_strip


@pytest.mark.parametrize("values,expected", [
    ([], None), (["01"], None), (["01","01"],"01"),
    (["1","01","01"],"01"), (["01","01","1","1"],None),
    (["01","01","1","2"],None),
])
def test_consensus(values,expected):
    choice = consistent([(v,v,[]) for v in values])
    assert (choice and choice[0]) == expected


def test_strip():
    def engine(image, **kwargs):
        assert image.shape == (48,306)
        assert kwargs == {"use_cls":False,"use_det":False}
        return [("01234-0050",.86)],None
    image = np.zeros((512,512),np.uint8)
    q = [[10,10],[430,10],[430,58],[10,58]]
    values = list(read_strip(engine,image,q,(-13,48,293,96),(3,5)))
    assert len(values)==2
    assert np.allclose(np.array(values[0][1])*512,[[-3,58],[303,58],[303,106],[-3,106]])
    assert not list(read_strip(engine,image,[[1,1]]*4,(-13,48,293,96),(3,)))


@pytest.mark.parametrize("text,heat,sheet,expected", [
    ("2021-B01234510\n00012-0034","","",("2021-В012345","000120034")),
    ("2021-B01234510","","",("","")),
    ("021-B01234510\n00012-0034","","",("","")),
    ("2021-B01234510\n00012-0034","2021-В022345","",("2021-В022345","")),
    ("2021-B01234510\n00012-0034","","011110000",("","011110000")),
    ("2021-B012345999\n00012-0034","","",("","")),
    ("2000V00123:223401","","",("V00123","01")),
    ("V00123:223401","2021-V00123","",("2021-V00123","01")),
    ("V00123:223401","V00124","",("V00124","")),
    ("V00123:223401\nV00123:223402","","",("","")),
    ("V00123:223401\n02","V00123","",("V00123","")),
    ("03732101 123401\nP2012431","","",("Z32101","01")),
    ("03732101 123401","","",("","")),
    ("727306721283\n12220912020","","",("","")),
    ("17249512020\n12220912020","","",("","")),
    ("03732101 123401\n03732102 123401\nP2012431","","",("","")),
    ("03732101 123401\nP2012431","Z32101","05",("Z32101","05")),
])
def test_fragments(text,heat,sheet,expected):
    assert fragment_fields(text,heat,sheet)==expected


@pytest.mark.parametrize("retry",[True,False])
def test_suggestions_always_flagged_and_saved(retry):
    q = [[1,1],[100,1],[100,20],[1,20]]
    if retry:
        entry = ("000120034","00012-0034",q)
        result = apply_retry(candidate([(q,"2021-B012345",.99)],0,[q])[1],
                             {"sheet":[entry,entry]})
    else:
        result = candidate([(q,"2021-B01234510",.99),(q,"00012-0034",.98)],0,[q,q])[1]
    client = create_app(lambda _:result).test_client()
    png = cv2.imencode(".png",np.zeros((20,20,3), np.uint8))[1].tobytes()
    body = client.post("/recognize",data={"image":(BytesIO(png),"2022-Z12345.png")}).get_json()
    assert body["status"]=="partial"
    assert body["heat"]=="2021-В012345" and body["sheet"]=="000120034"
    assert body["needs_review"]["sheet"] and body["field_confidence"]["sheet"]==0
    assert "00012-0034" in body["text"]
    saved = client.post("/save",json=dict(receipt=body["receipt"],heat=body["heat"],sheet="000120033")).get_json()
    assert saved["ocr_text"]==body["text"]
    assert saved["recognized"]["sheet"]=="000120034"
    assert saved["final"]["sheet"]=="000120033"
    assert saved["manually_edited"]=={"heat":False,"sheet":True}


def test_review_resume_and_validate(monkeypatch,tmp_path):
    ref = dict(filename="photo.png",split="train",ref_heat="2021-V12345",ref_sheet="00")
    second = dict(ref,filename="other.png",split="validation")
    monkeypatch.setattr(round1_review,"eligible",lambda:{r["filename"]:r for r in (ref,second)})
    signatures = tmp_path/"round1-signatures.csv"
    header = ",".join(ref)+"\n"
    signatures.write_text(header+",".join(ref.values())+"\n"+",".join(second.values())+"\n","utf8")
    binding = tmp_path/"round1-bindings.jsonl"
    binding.write_text(json.dumps(dict(ref,lines=[],heat={"indices":[]},sheet={"indices":[]})),"utf8")
    (tmp_path/"round1-errors.csv").write_text(header+",".join(second.values())+"\n","utf8")
    (tmp_path/"photo.png").write_bytes(cv2.imencode(".png",np.zeros((24,80,3),np.uint8))[1].tobytes())
    client = round1_review.review_app(tmp_path,tmp_path).test_client()
    assert client.get("/errors/0").status_code==200
    assert client.get("/image/bindings/0?rot=90").status_code==200
    assert client.get("/image/bindings/1").status_code==404
    assert client.post("/bindings/0",data=dict(heat="yes",sheet="no",heat_line="0",sheet_line="0")).status_code==400
    assert client.post("/signatures/0",data=dict(heat="yes")).status_code==400
    assert client.post("/signatures/0",data=dict(heat="partial",sheet="no")).status_code==302
    again = round1_review.review_app(tmp_path,tmp_path).test_client()
    assert again.get("/signatures").location.endswith("/signatures/1")
    binding.write_text(json.dumps(second),"utf8")
    with pytest.raises(ValueError):
        round1_review.review_app(tmp_path,tmp_path)
    binding.write_text(json.dumps(dict(ref,filename="foreign.png")),"utf8")
    with pytest.raises(ValueError):
        round1_review.review_app(tmp_path,tmp_path)
