"""Сравнение до ручной правки. Используются только архивы train и кадры validation."""
from round5_cache import CACHE,OUT,inputs,read,sha,version,model
from round5_route import MODES,route,decide
from round1_metrics import score
from round4_pilot import scores
from round2_dataset import snapshot
import cv2
import numpy as np
from collections import Counter
import json
import zipfile
import statistics
from pathlib import Path


def save(name,data):
    snapshot(OUT/("round5-"+name+".json"),json.dumps(data,ensure_ascii=False,indent=2).encode())


def fragments(reader):
    old=read("round4-pilot.json")
    rows=[]
    with zipfile.ZipFile(OUT/"round4-codes.zip") as z:
        for fold in old["folds"]:
            reader.select(fold["checkpoint"])
            fit={r["heat_group"] for r in old["predictions"] if r["id"] in fold["ids"]}
            for r in old["predictions"]:
                if r["fold"]!=fold["fold"]:continue
                assert r["heat_group"] not in fit
                png=z.read(r["id"]+".png")
                assert sha(png)[:24]==r["id"]
                gray=cv2.imdecode(np.frombuffer(png,np.uint8),0)
                passes=[reader.read(gray,k) for k in (5,7)]
                assert passes[0]==[r["before"],r["round3"],r["after"]]
                auto,source=route(passes,True)
                rows.append(dict(**r,**dict(zip(MODES,passes[0]+[auto])),source=source,second=passes[1]))
    assert len({r["id"] for r in rows})==len(rows)==44
    summary={}
    for f in ("all","В","V","Z"):
        group=[r for r in rows if f in ("all",r["format"])]
        summary[f]={m:scores(group,m) for m in MODES}
        print(f,{m:summary[f][m]["exact"] for m in MODES},Counter(r["source"] for r in group))
    return dict(summary=summary,rows=rows)


def cached():
    records=[json.loads(line) for line in CACHE.read_text("utf8").splitlines()]
    tag=version()
    if len(records)!=437 or any(r["i"]!=i or r["version"]!=tag for i,r in enumerate(records)):
        raise ValueError("Версия или порядок")
    return records


def diff(group,m):
    delta=Counter()
    for r in group:
        for fix in r["changes"][m]:
            key=fix["field"]
            val=fix["value"].replace("B","В")
            ref=r["ref_"+key].replace("B","В")
            exact=val==ref
            delta[key+"_ok" if exact else key+"_not_exact"]+=1
            if key=="heat":
                delta["code_ok" if val.split("-")[-1]==ref.split("-")[-1] else "code_error"]+=1
            delta["source_"+fix["source"]]+=1
    return dict(delta)


def photos():
    cases=[]
    reads=cached()
    for (ref,base,_),obs in zip(inputs(),reads,strict=True):
        row=dict(i=obs["i"],format=ref["marking_format"],ref_heat=ref["ref_heat"],ref_sheet=ref["ref_sheet"],
                 work=base,changes={})
        for m in MODES:
            pred,changes=decide(base,obs["rows"],m)
            for k in ("heat","sheet"):
                if pred[k]!=base[k]:
                    assert not base[k] and pred["needs_review"][k] and pred["field_confidence"][k]==0.
            row[m]=pred
            row["changes"][m]=changes
        cases.append(row)
    summary={}
    baseline=read("round1-metrics.json")["validation"]["scores"]
    for fmt in ("all","В","V","Z"):
        group=[r for r in cases if fmt in ("all",r["format"])]
        stats={m:score(group,m) for m in ("work",*MODES)}
        assert stats["work"]==baseline[fmt]["final"]
        for m in MODES:
            stats[m]["delta"]=diff(group,m)
        summary[fmt]=stats
        print(fmt)
        for k,r in stats.items():
            print(k,*[r[f] for f in ("code","heat","sheet","both","edits","wrong_unflagged")],r.get("delta",""))
    small=[dict(i=r["i"],changes=r["changes"]) for r in cases if any(r["changes"].values())]
    return dict(summary=summary,changed=small,extra_mean=statistics.mean(r["extra_seconds"] for r in reads),
                strips=sum(len(r["rows"]) for r in reads),cache=sha(CACHE.read_bytes()),
                processed=sum(bool(r["rows"]) for r in reads),expert=None,heat_overlap=0)


if __name__=="__main__":
    cv2.setNumThreads(1)
    full=photos()
    parts=fragments(model.Reader())
    save("comparison",dict(validation=full,fragments=parts,
         route_sha256=sha(Path(__file__).with_name("round5_route.py").read_bytes())))

