"""Сверка второго правила с теми же контрольными данными и первым правилом."""
from round5_compare import read,inputs,cached,save,score,scores,diff,sha,Path
from round5_guard import guarded,fragment
from collections import Counter


def main():
    first=read("round5-comparison.json")
    frags=first["fragments"]["rows"]
    for r in frags:
        p=[[r[k] for k in ("base","p3","p4")],r["second"]]
        r["strict"],r["selected"]=fragment(p)
    full=[]
    for (ref,work,_),obs in zip(inputs(),cached(),strict=True):
        pred,delta=guarded(work,obs["rows"])
        full.append(dict(**ref,work=work,strict=pred,i=obs["i"],changes={"strict":delta}))
        for k in ("heat","sheet"):
            if pred[k]!=work[k]:
                assert not work[k] and pred["needs_review"][k] and pred["field_confidence"][k]==0
        if not delta:assert pred==work
    stats={}
    for f in ("all","В","V","Z"):
        group=[r for r in full if f in ("all",r["marking_format"])]
        parts=[r for r in frags if f in ("all",r["format"])]
        assert score(group,"work")==first["validation"]["summary"][f]["work"]
        rows=score(group,"strict")
        bits=scores(parts,"strict")
        stats[f]=dict(validation=rows,fragments=bits,changes=diff(group,"strict"),
                      selected=Counter(r["selected"] for r in parts))
        print(f,stats[f])
    changes=[dict(i=r["i"],delta=r["changes"]["strict"]) for r in full if r["changes"]["strict"]]
    save("guard",dict(stats=stats,changes=changes,fragments=frags,
         guard_sha256=sha(Path(__file__).with_name("round5_guard.py").read_bytes())))


if __name__=="__main__":
    main()
