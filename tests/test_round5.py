"""Проверки выбора слоя, отказа, сохранения и воспроизводимости этапа 5."""
import sys
import io
import json
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import cv2
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from round5_guard import guarded,fragment
from round5_live import Experiment,create_app
from round5_compare import cached,inputs,read,sha,OUT
from src.pipeline import RecognitionResult
from src.app import FIELD_THRESHOLDS


def sample():
    text="712345000401"
    base=dict(heat="",sheet="",text=text,field_confidence=dict(heat=0.,sheet=0.),
              needs_review=dict(heat=True,sheet=True),status="partial")
    row=[text,"Z12345 0004 01","Z12345000401"]
    return base,[dict(index=0,passes=[row,row.copy()])]


def test_empty_only_and_no_year():
    b,rows=sample()
    original=deepcopy(b)
    result,changes=guarded(b,rows)
    assert b==original
    assert (result["heat"],result["sheet"])==("Z12345","01")
    assert result["status"]=="partial" and all(result["needs_review"].values())
    assert len(changes)==2 and all(r["source"]=="p4" for r in changes)


@pytest.mark.parametrize("reason",["conflict","different_digits","existing_heat","existing_pair","no_region","no_support"])
def test_return_work(reason):
    b,rows=sample()
    if reason=="conflict":rows[0]["passes"][1][1]="V00000000401"
    if reason=="different_digits":b["text"]="722345000401"
    if reason=="existing_heat":b["heat"]="2021-В000012"
    if reason=="existing_pair":b.update(heat="V00001",sheet="1")
    if reason=="no_region":rows=[]
    if reason=="no_support":rows[0]["passes"][0][2]="?"
    got,changes=guarded(b,rows)
    assert got is b and not changes


def test_fragments_ambiguous():
    assert fragment([["V01230","V01231","V01231"]]*2)==("V01230","base")
    assert fragment([["712345","712345","Z12345"]]*2)==("Z12345","p4")
    assert fragment([["2020-8001234","2020-В001234","2020-8001234"]]*2)==("2020-В001234","p3")


def test_failure():
    exp=Experiment.__new__(Experiment)
    exp.reader=object()
    raw=RecognitionResult("123",("123",),0,0,0,field_confidence={"heat":0.,"sheet":0.})
    with patch("round5_live.evidence",side_effect=RuntimeError("недоступно")):
        assert exp.supplement(None,raw) is raw and exp.failure=="RuntimeError"
    exp.reader=None
    assert exp.supplement(None,raw) is raw


def test_experimental_json_and_filename():
    b,rows=sample()
    exp=Experiment.__new__(Experiment)
    exp.reader=object()
    raw=RecognitionResult(b["text"],(b["text"],),0,0,0,field_confidence=b["field_confidence"])
    client=create_app(lambda im:exp.supplement(im,raw)).test_client()
    png=cv2.imencode(".png",np.ones((32,32,3),np.uint8))[1].tobytes()
    with patch("round5_live.evidence",return_value=rows):
        for name in ("input.png","1999-В121212 01234.png"):
            data=client.post("/recognize",data={"image":(io.BytesIO(png),name)}).get_json()
            assert data["heat"]=="Z12345" and data["sheet"]=="01" and data["status"]=="partial"
            assert all(data["needs_review"].values()) and data["thresholds"]==FIELD_THRESHOLDS
            saved=client.post("/save",json=dict(receipt=data["receipt"],heat=data["heat"],sheet="02"))
            obj=json.loads(saved.data)
            assert obj["recognized"]["sheet"]=="01" and obj["final"]["sheet"]=="02"
            assert obj["manually_edited"]=={"heat":False,"sheet":True}
            assert obj["ocr_text"]==b["text"]


def test_validation_invariants():
    output=read("round5-guard.json")
    rows=cached()
    records=inputs()
    assert len(rows)==len(records)==437
    assert sha((OUT/"round5-rows.jsonl").read_bytes())==read("round5-comparison.json")["validation"]["cache"]
    changes=[]
    for i,((ref,work,_),obs) in enumerate(zip(records,rows,strict=True)):
        assert ref["split"]=="validation"
        final,trace=guarded(work,obs["rows"])
        if not trace:
            assert work==final
            continue
        changes.append(dict(i=i,delta=trace))
        for change in trace:
            k=change["field"]
            assert not work[k] and final["needs_review"][k] and final["field_confidence"][k]==0
            if k=="heat" and "-" in final[k]:
                assert final[k] in work["text"].replace("B","В")
    assert changes==output["changes"]

