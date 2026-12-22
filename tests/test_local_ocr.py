import numpy as np
import pytest

from src.local_ocr import candidate, LocalOCR
from src.postprocessing import extract_fields
from scripts.readability_tool import create_tz1_app, build_tz1_queue


@pytest.mark.parametrize("text, fields", [
    ("2023-B106305100\n19210-0001", ("2023-В106305", "192100001")),
    ("2023-B106305999", ("", "")),
    ("0701070V31062281501", ("V31062", "01")),
    ("000Z32230218610", ("Z32230", "10")),
    ("2022-Z12345 2186 09", ("2022-Z12345", "09")),
])
def test_fields(text, fields):
    data = [([[0,0],[100,0],[100,30],[0,30]], t, .97) for t in text.splitlines()]
    result = candidate(data, 0, [])[1]
    assert result.raw_text == text
    assert extract_fields(result.lines) == fields
    if fields[0].startswith(("V","Z")):
        assert result.field_confidence["heat"] < .7


def test_blank():
    result = LocalOCR.__new__(LocalOCR).recognize(np.zeros((40,60,3), np.uint8))
    assert not result.lines and not result.confidence


def rotation_result(text, confidence=.97, regions=None):
    data = [([[0,0],[100,0],[100,30],[0,30]], line, confidence)
            for line in text.splitlines()]
    return candidate(data, 0, regions or [])[1]


def test_incomplete_orientation_uses_fallback_and_restores_regions():
    ocr = LocalOCR.__new__(LocalOCR)
    empty = rotation_result("unrelated")
    region = [[.1,.2],[.3,.2],[.3,.4],[.1,.4]]
    complete = rotation_result("2023-B106305100\n19210-2000", regions=[region])
    results = iter([
        (rotation_result("2023-B106305100"),) * 2 + ({},),
        (empty, empty, {}),
        (complete, complete, {}),
        (empty, empty, {}),
    ])
    calls = []
    def compare(image):
        calls.append(image.shape)
        return next(results)
    ocr.compare = compare
    result = ocr.recognize(np.zeros((720,1280,3), np.uint8))
    assert len(calls) == 3
    assert extract_fields(result.lines) == ("2023-В106305", "192102000")
    assert result.raw_text == complete.raw_text
    assert result.angle == 180
    assert result.regions[0][0] == pytest.approx([.9,.8])


def test_complete_pair_does_not_trigger_fallback():
    ocr = LocalOCR.__new__(LocalOCR)
    complete = rotation_result("Z32230218610")
    calls = []
    def compare(image):
        calls.append(image.shape)
        return complete, complete, {}
    ocr.compare = compare
    result = ocr.recognize(np.zeros((720,1280,3), np.uint8))
    assert len(calls) == 1
    assert result.raw_text == complete.raw_text


def test_expert(tmp_path):
    (tmp_path/"references.csv").write_text(
        "filename,split,marking_format,ref_heat\n" +
        "".join(f"{n}.jpg,{s},{fmt},demo\n" for n,(s,fmt) in enumerate(
            ( (s,f) for s in ("validation","test") for f in "ВVZ" ))) +
        "old.jpg,test,V,2023-V31967\n", encoding="utf8")
    assert set(build_tz1_queue(tmp_path, split="test")) == {"3.jpg","4.jpg","5.jpg"}
    marks = tmp_path/"marks.csv"
    client = create_tz1_app(tmp_path,tmp_path,marks).test_client()
    assert client.get("/item/0").status_code == 200
    assert client.post("/item/0", data={"heat_readability":"partial"}).status_code == 400
    assert client.post("/item/0", data={"heat_readability":"partial","sheet_readability":"readable"}).status_code == 302
    assert "partial,readable,partial" in marks.read_text("utf8")


@pytest.mark.parametrize("text, heat, expected", [
    ("190S0-1001", "2023-В306000", ("2023-В306000","190501001")),
    ("190S0-10O1", "2023-В306000", ("2023-В306000","")),
    ("C.41P.19 \n0672730672128332", "", ("Z30672","32")),
    ("0672730672128332", "", ("","")),
    ("C.41P.19\n48006700671230672 1283", "", ("","")),
    ("0V31066.282614", "V31066", ("V31066","14")),
    ("0V310662826.04", "", ("V31066","04")),
    ("2\n2", "V31066", ("V31066","2")),
    ("2\n3", "V31066", ("V31066","")),
    ("2000V31994-223512", "2000-V31994", ("V31994","12")),
    ("2021-V31994 2235 04", "2021-V31994", ("2021-V31994","")) ,
])
def test_review_only_fields(text, heat, expected):
    from src.supplements import supplements
    assert supplements(text,heat,"")==expected

def test_local_confidence_and_correction():
    import cv2
    from io import BytesIO
    from src.app import create_app, LOCAL_THRESHOLD
    data = [([[0,0],[100,0],[100,20],[0,20]], t, .91) for t in ("2023-B306000","190S0-1001")]
    result = candidate(data,0,[])[1]
    client = create_app(lambda image: result).test_client()
    png = cv2.imencode(".png",np.zeros((20,20,3), np.uint8))[1].tobytes()
    body = client.post("/recognize", data={"image":(BytesIO(png),"2020-V00000.png")}).get_json()
    assert body["threshold"]==LOCAL_THRESHOLD
    assert (body["heat"],body["sheet"],body["status"]) == ("2023-В306000","190501001","partial")
    saved = client.post("/save",json=dict(receipt=body["receipt"],heat=body["heat"],sheet="000000001")).get_json()
    assert saved["needs_review"]=={"heat":True,"sheet":True}
    assert saved["manually_edited"]=={"heat":False,"sheet":True}
    assert client.post("/recognize",data={"image":(BytesIO(b""),"empty.png")}).status_code==400


def test_slanted_truncated_year_retries_from_pixels():
    from src.local_ocr import retry_slanted
    anchor = [[100,300],[475,59],[502,101],[127,342]]
    detected = [(anchor,"022-B203536100",.92)]
    def read_crop(crop, use_cls):
        assert crop.shape == (360,640)
        assert not use_cls
        box = [[80,160],[520,160],[520,210],[80,210]]
        return [(box,"2023-B203536 100",.91),(box,"19160-2000",.78)],None
    img = np.zeros((720,1280,3),np.uint8)
    _, result = retry_slanted(read_crop,img,detected)
    assert result.angle == 33
    assert extract_fields(result.lines) == ("2023-В203536","191602000")
    assert result.confidence == .78
    assert len(result.regions)==2
    assert retry_slanted(lambda *a,**kw:(detected,None),img,detected) is None
    assert retry_slanted(read_crop,img,[(anchor,"V31062",.8)]) is None

@pytest.mark.parametrize("text, expected", [
    ("2021.B012345 100\n00120 0001", ("2021-В012345", "001200001")),
    ("V123452234:02", ("V12345", "02")),
    ("V123452234:02\nV123452234:04", ("","")),
    ("731145243712\n19200103", ("Z31145","12")),
    ("731145243712", ("","")),
    ("727306721283\n12220912020", ("","")),
    ("48006700671230672 1283\n12220912020", ("","")),
    ("022-B203536100", ("","")),
])
def test_review_recovery(text, expected):
    from src.supplements import supplements
    assert supplements(text, "", "") == expected
