"""Подготовить кандидаты привязки на 10% обучающих изображений, без подстановки в OCR."""
import json
import math
import random

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from round1_audit import ROOT, REPORTS, eligible
from src.local_ocr import deskew
from src.preprocessing import mask_overlay, connect_dots


def sample(train):
    picked = []
    for fmt in "ВVZ":
        group=sorted(n for n,v in train.items() if v["marking_format"]==fmt)
        picked.extend(random.Random(73).sample(group,math.ceil(len(group)/10)))
    random.Random(73).shuffle(picked)
    return picked


def detect(engine,image,fmt):
    # Формат из таблицы задаёт ориентацию при подготовке учебных строк, только здесь.
    h,w=image.shape[:2]
    masked=mask_overlay(image)
    if fmt=="В":
        data=engine(connect_dots(masked,"dilate3"))[0] or []
        return [(q,t,float(c)) for q,t,c in data]
    aligned,m=deskew(np.rot90(cv2.cvtColor(masked,cv2.COLOR_BGR2GRAY)).copy())
    joined=cv2.dilate(aligned,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    data=engine(255-joined,use_cls=False)[0] or []
    lines=[]
    for q,t,c in data:
        pts=cv2.transform(np.float32([q]),cv2.invertAffineTransform(m))[0]
        lines.append(([[round(w-1-float(y)),round(float(x))] for x,y in pts],t,float(c)))
    return lines


def closest(lines,ref):
    # Минимальное расстояние до фрагмента строки. Короткий лист часто
    # встречается в нескольких строках: равные расстояния явно помечаем.
    candidates=[]
    for i,(_,text,_) in enumerate(lines):
        value=text.replace("B","В")
        if not value:
            continue
        prev=[0]*(len(value)+1)
        for j,ch in enumerate(ref.replace("B","В"),1):
            cur=[j]
            for k,c in enumerate(value,1):
                cur.append(min(prev[k]+1,cur[-1]+1,prev[k-1]+int(c!=ch)))
            prev=cur
        candidates.append((min(prev),i))
    if not candidates or min(candidates)[0]>=len(ref):
        return {"distance":None,"indices":[]}
    best=min(candidates)[0]
    return {"distance":best,"indices":[i for distance,i in candidates if distance==best]}


def main():
    cv2.setNumThreads(1)
    directory=next(ROOT.parent.glob("Проект*"))
    train={n:r for n,r in eligible().items() if r["split"]=="train"}
    names=sample(train)
    out=REPORTS/"round1-bindings.jsonl"
    prior=[json.loads(line) for line in out.read_text("utf8").splitlines()] if out.exists() else []
    assert [r["filename"] for r in prior]==names[:len(prior)]
    engine=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,text_score=.25)
    with out.open("a",encoding="utf8") as file:
        for i,name in enumerate(names[len(prior):],len(prior)+1):
            r=train[name]
            image=cv2.imdecode(np.fromfile(directory/name,np.uint8),1)
            lines=detect(engine,image,r["marking_format"])
            record=dict(r,lines=lines,heat=closest(lines,r["ref_heat"]),sheet=closest(lines,r["ref_sheet"]),
                        code=closest(lines,r["ref_heat"].split("-")[-1]))
            print(json.dumps(record,ensure_ascii=False),file=file,flush=True)
            if i%25==0 or i in (1,len(names)):
                print(i,len(names),flush=True)


if __name__=="__main__":
    main()
