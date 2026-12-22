"""Новые строки обучения. Локализация по геометрии, без чтения текста."""
import json
import random
from collections import defaultdict, Counter

import cv2
import numpy as np
from round2_dataset import train_only, indexed, sha, DATA, REPORTS, ROOT, pack, snapshot
from round3_labels import prepare as previous
from src.local_ocr import deskew


def pool():
    train = train_only(indexed(DATA/"tz1/references.csv"),indexed(DATA/"tz1/split.csv"))
    old = {r["heat_group"] for r in previous() if r["label"]}
    used = set(indexed(REPORTS/"round2-year-audit.csv"))
    for fn in ("round1-bindings.jsonl","round1-train.jsonl"):
        used.update(json.loads(s)["filename"] for s in (REPORTS/fn).read_text("utf8").splitlines())
    groups = defaultdict(list)
    for name,r in train.items():
        heat = sha(r["ref_heat"].replace("B","В").encode())
        if heat not in old and name not in used:
            groups[r["marking_format"],heat].append(name)
    return groups


def rows(gray,mmk):
    gray[:55,:125]=0
    gray[-92:,:320]=0
    if not mmk:
        gray = np.rot90(gray).copy()
    img,matrix=deskew(gray)
    white=cv2.morphologyEx(img,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    y,x=np.where(white>45)
    if len(x)<400:
        return
    ink=np.uint8(white>max(38,np.percentile(white[y,x],75)*.45))
    # Отыскиваем полосы с высокой плотностью штрихов.
    density=ink.sum(axis=1).astype(float)
    hist=np.convolve(density,np.ones(24),"same")
    peaks=[]
    for _ in range(7):
        mid=int(hist.argmax())
        if hist[mid]<300:
            break
        hist[max(0,mid-33):mid+33]=0
        peaks.append(mid)
    for mid in sorted(peaks):
        if mid<38 or mid+38>len(img):
            continue
        section=ink[mid-16:mid+17]
        points=np.where(section.sum(axis=0)>=2)[0]
        if len(points)<55:
            continue
        chunks=np.split(points,np.where(np.diff(points)>85)[0]+1)
        widest=max(chunks,key=len)
        x1,x2=int(widest[0]),int(widest[-1]+1)
        if x2-x1<230:
            continue
        ys=np.where(ink[mid-34:mid+35,x1:x2].sum(axis=1)>max(6,len(widest)*.038))[0]+mid-34
        if not len(ys):
            continue
        top=int(min(ys,key=lambda v:abs(v-(mid-14))))
        bottom=int(min(ys,key=lambda v:abs(v-(mid+14))))
        while top-1 in ys and mid-top<24:top-=1
        while bottom+1 in ys and bottom-mid<24:bottom+=1
        top-=5
        bottom+=6
        if bottom-top<20:
            continue
        rect=[max(x1-8,0),top,min(img.shape[1],x2+8),bottom]
        left,_,right,_=rect
        strip=img[top:bottom,left:right]
        score=len(widest)*min(1.0,(x2-x1)/515)
        score*=min(1.0,45/(bottom-top))
        yield dict(score=round(score,4),rect=rect,matrix=matrix.tolist()),cv2.imencode(".png",strip)[1].tobytes()


def build():
    cv2.setNumThreads(1)
    rng=random.Random(4377)
    groups=pool()
    images=next(ROOT.parent.glob("Проект*"))
    result=[]
    for fmt in ("V","Z","В"):
        heats=sorted(h for f,h in groups if f==fmt)
        rng.shuffle(heats)
        for h in heats[:28 if fmt=="В" else 60]:
            ranked=[]
            names=sorted(groups[fmt,h])
            rng.shuffle(names)
            for name in names[:6 if fmt=="В" else 16]:
                data=(images/name).read_bytes()
                gray=cv2.imdecode(np.frombuffer(data,np.uint8),0)
                cands=list(rows(gray,fmt=="В"))
                if not cands:continue
                if fmt!="В":
                    cands=cands[:1]
                for meta,png in cands:
                    digest=sha(png)
                    meta.update(id=digest[:24],sha256=digest,source=sha(data),heat_group=h,format=fmt,split="train")
                    ranked.append((meta,png))
            ranked.sort(key=lambda t:-t[0]["score"])
            # Для ММК в целевой полосе обычно 11–16 символов.
            result.extend(ranked[:2 if fmt!="В" else 3])
        print(fmt,len(result),flush=True)
    rng.shuffle(result)
    if len({m["id"] for m,_ in result})!=len(result):
        raise ValueError("Повтор")
    data=pack([("manifest.jsonl","".join(json.dumps(m,ensure_ascii=False)+"\n" for m,_ in result))]+
              [(m["id"]+".png",png) for m,png in result])
    snapshot(REPORTS/"round4-candidates.zip",data)
    print(len(result),sha(data))


if __name__=="__main__":
    build()

