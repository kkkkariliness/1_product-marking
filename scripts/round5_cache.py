"""Подготовка входов эксперимента. Фотографии допускаются только из валидации."""
import round5_read as model
from round1 import OUT,ROOT,choose
from round1_metrics import final_fields
from round2_dataset import train_only, indexed, DATA, sha
import json
import cv2
import numpy as np
import time
from pathlib import Path

CACHE=OUT/"round5-rows.jsonl"
FIELDS=("text","regions","heat","sheet","field_confidence","needs_review","status","angle")


def read(name):
    return json.loads((OUT/name).read_text("utf8"))


def version():
    return sha(Path(model.__file__).read_bytes()+(OUT/"round1-validation.jsonl").read_bytes()+
               (DATA/"tz1/split.csv").read_bytes())


def inputs():
    train=train_only(indexed(DATA/"tz1/references.csv"),indexed(DATA/"tz1/split.csv"))
    heats={sha(r["ref_heat"].replace("B","В").encode()) for r in train.values()}
    raw=choose("validation")
    val={sha(r["ref_heat"].replace("B","В").encode()) for r in raw}
    if len(val)!=39 or len(heats)!=178 or val&heats:
        raise ValueError("Пересечение плавок")
    import csv
    for stage in (3,4):
        with (OUT/f"round{stage}-labels.csv").open(encoding="utf-8-sig",newline="") as f:
            if any(r["split"]!="train" or r["heat_group"] not in heats for r in csv.DictReader(f)):
                raise ValueError(stage)
    check=read("round4-check.json")
    if (sha((DATA/"tz1/split.csv").read_bytes())!=check["split_sha256"] or
        sha(b"".join(p.read_bytes() for p in sorted((ROOT/"src").glob("*.py"))))!=check["src_sha256"]):
        raise ValueError("Другая версия")
    data=[]
    for ref,s in zip(raw,(OUT/"round1-validation.jsonl").read_text("utf8").splitlines(),strict=True):
        row=json.loads(s)
        if ref["split"]!="validation" or any(row[k]!=v for k,v in ref.items()):
            raise ValueError("Разные реестры")
        base=final_fields(row)
        data.append((ref,{k:base[k] for k in FIELDS},row["seconds"]))
    return data


def payload(ref):
    if ref["split"]!="validation" or Path(ref["filename"]).name!=ref["filename"]:
        raise ValueError("Файл вне валидации")
    return (next(ROOT.parent.glob("Проект*"))/ref["filename"]).read_bytes()


def evidence(reader,image,base):
    if base["heat"] and base["sheet"]:
        return []
    lines=base["text"].splitlines()
    result=[]
    for idx,strip in model.strips(image,lines,base["regions"]):
        result.append(dict(index=idx,passes=[reader.read(strip,k) for k in (5,7)]))
    return result


def main():
    cv2.setNumThreads(1)
    data=inputs()
    tag=version()
    reader=model.Reader()
    prior=[json.loads(s) for s in CACHE.read_text("utf8").splitlines()] if CACHE.exists() else []
    if len(prior)>len(data) or any(r["version"]!=tag or r["i"]!=i for i,r in enumerate(prior)):
        raise ValueError("Другая очередь")
    with CACHE.open("a",encoding="utf8") as f:
        for i,(ref,b,_) in enumerate(data):
            raw=payload(ref)
            digest=sha(raw)
            if i<len(prior):
                if prior[i]["sha256"]!=digest:raise ValueError(i)
                continue
            img=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            start=time.perf_counter()
            out=evidence(reader,img,b)
            record=dict(i=i,sha256=digest,version=tag,rows=out,extra_seconds=time.perf_counter()-start)
            print(json.dumps(record,ensure_ascii=False),file=f,flush=True)
            if i%50==0 or i==len(data)-1:print(i+1,flush=True)


if __name__=="__main__":
    main()
