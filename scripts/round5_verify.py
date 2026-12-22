"""Покадровый журнал и независимая сверка метрик. Не запускает детектор."""
from round5_compare import read,inputs,cached,sha,OUT,save,snapshot
from round5_route import MODES,decide
from round5_guard import guarded
from round3_pilot import distance
import csv
from collections import Counter
import io
from pathlib import Path


def main():
    first=read("round5-comparison.json")
    second=read("round5-guard.json")
    assert sha(Path(__file__).with_name("round5_route.py").read_bytes())==first["route_sha256"]
    assert sha(Path(__file__).with_name("round5_guard.py").read_bytes())==second["guard_sha256"]
    assert sha((OUT/"round5-rows.jsonl").read_bytes())==first["validation"]["cache"]
    prev=read("round1-metrics.json")
    assert prev["thresholds"]==dict(heat=.94,sheet=.975)
    records=[]
    totals={}
    different=set()
    affected=set()
    for (ref,work,_),obs in zip(inputs(),cached(),strict=True):
        fmt=ref["marking_format"]
        heat=ref["ref_heat"].replace("B","В")
        sheet=ref["ref_sheet"]
        group=sha(heat.encode())
        entry=dict(index=obs["i"],sha256=obs["sha256"],heat_group=group,format=fmt)
        outputs={m:decide(work,obs["rows"],m)[0] for m in MODES}
        outputs.update(work=work,strict=guarded(work,obs["rows"])[0])
        strict=outputs["strict"]
        for field in ("heat","sheet"):
            if work[field]!=strict[field]:
                assert not work[field] and strict["needs_review"][field]
                assert strict["field_confidence"][field]==0.
                different.add(obs["i"])
                affected.add(group)
        for m,pred in outputs.items():
            h=pred["heat"].replace("B","В")
            s=pred["sheet"]
            recognized=h.split("-")[-1]
            code=heat.split("-")[-1]
            silent=sum(not pred["needs_review"][k] and v!=target
                       for k,v,target in (("heat",h,heat),("sheet",s,sheet)))
            entry.update({m+"_heat":h,m+"_sheet":s,m+"_heat_review":pred["needs_review"]["heat"],
                          m+"_sheet_review":pred["needs_review"]["sheet"]})
            for f in (fmt,"all"):
                ctr=totals.setdefault((f,m),Counter())
                ctr.update(n=1,heat=h==heat,code=recognized==code,sheet=s==sheet,both=(h,s)==(heat,sheet),
                           code_and_sheet=(recognized,s)==(code,sheet),edits=distance(h,heat)+distance(s,sheet),
                           length=len(heat)+len(sheet),wrong_unflagged=silent,silent_frames=int(silent>0),
                           review=pred["status"]!="ok",empty_both=not h and not s)
        records.append(entry)
    assert different=={r["i"] for r in second["changes"]}
    for (f,m),ctr in totals.items():
        expected=second["stats"][f]["validation"] if m=="strict" else first["validation"]["summary"][f][m]
        assert all(ctr[k]==expected[k] for k in ctr if k!="silent_frames"),(f,m)
        assert ctr["edits"]/ctr["length"]==expected["cer"]
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=records[0])
    writer.writeheader()
    writer.writerows(records)
    data=buf.getvalue().encode("utf-8-sig")
    snapshot(OUT/"round5-fields.csv",data)
    result=dict(n=len(records),versions=len(MODES)+2,groups=len({r["heat_group"] for r in records}),
                strict_changes=len(different),affected_heats=len(affected),
                silent_frames={m:v["silent_frames"] for (f,m),v in totals.items() if f=="all"},
                sha256=sha(data))
    save("verified",result)
    print(result)


if __name__=="__main__":
    main()
