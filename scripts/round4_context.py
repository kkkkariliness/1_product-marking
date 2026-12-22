"""Восстановление контекста строки из исходных обучающих изображений."""
import json
import zipfile
import cv2
import numpy as np
from round4_crops import pool
from round2_dataset import REPORTS, ROOT, sha, pack, snapshot

ARCHIVE=REPORTS/"round4-candidates.zip"


def prepare():
    if sha(ARCHIVE.read_bytes())!="425d52ca5a8080bab24dd84fd0354392c6f06a8f4fb8adfadbb02434f8e9eefa":
        raise ValueError("Другой архив")
    with zipfile.ZipFile(ARCHIVE) as archive:
        rows=[json.loads(line) for line in archive.read("manifest.jsonl").decode().splitlines()]
    names=pool()
    images=next(ROOT.parent.glob("Проект*"))
    lookup={}
    chunks=[]
    for i,r in enumerate(rows,1):
        key=r["format"],r["heat_group"]
        if key not in lookup:
            lookup[key]={sha((images/n).read_bytes()):n for n in names[key]}
        src=images/lookup[key][r["source"]]
        gray=cv2.imdecode(np.fromfile(src,np.uint8),0)
        if key[0]!="В":
            gray=np.rot90(gray).copy()
        left,top,right,bottom=r["rect"]
        m=np.array(r["matrix"])
        m[:,2]-=[left,top-12]
        view=cv2.warpAffine(gray,m,(right-left,bottom-top+24))
        chunks.append((f"{i:03}.png",cv2.imencode(".png",view)[1].tobytes()))
    snapshot(REPORTS/"round4-context.zip",pack(chunks))


if __name__=="__main__":
    cv2.setNumThreads(1)
    prepare()

