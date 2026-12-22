"""Пилот V и Z. Три проверки по плавкам внутри train. В остаётся только контролем."""
import round3_pilot as r3
import random
import re
import json
from collections import Counter
import numpy as np
import cv2
from round4_labels import prepare, export, REPORTS, sha, snapshot, DATA

PREVIOUS="round3-head-815f3dc8aaab5bff.npz"
FORMATS=("В","V","Z")
SEED=473
STEPS=16
EVAL_KERNEL=5
KERNELS=(3,5)


def code(text):
    m=re.fullmatch(r"(?:[0-9]{4}[- ])?(В[0-9]{6}|[VZ][0-9]{5})",text.replace("B","В"))
    return m.group(1) if m else ""


def assign(rows):
    rng=random.Random(SEED)
    parts={}
    for fmt in FORMATS:
        groups=sorted({r["heat_group"] for r in rows if r["format"]==fmt})
        if len(groups)<3 or set(groups)&parts.keys():
            raise ValueError("Нарушена группировка")
        rng.shuffle(groups)
        parts.update({g:i%3 for i,g in enumerate(groups)})
    for r in rows:
        if not code(r["label"]) or r["split"]!="train" or r["reason"]!="repeat":
            raise ValueError(r["id"])
        r["fold"]=parts[r["heat_group"]]


def groups(rows):
    return dict(n=len(rows),heats=len({r["heat_group"] for r in rows}),
                formats=Counter(r["format"] for r in rows))


def split(rows,i):
    fit=[r for r in rows if r["fold"]!=i and r["role"]=="pilot"]
    check=[r for r in rows if r["fold"]==i]
    for key in ("heat_group","source","id","label"):
        if {r[key] for r in fit}&{r[key] for r in check}:
            raise ValueError(key)
    if {r["format"] for r in fit}!={"V","Z"} or {r["format"] for r in check}!=set(FORMATS):
        raise ValueError(i)
    return fit,check


def load_weights(head,name):
    with np.load(REPORTS/name,allow_pickle=False) as ck:
        np.testing.assert_array_equal(ck["indices"],head.indices)
        w=ck["weight"]
        if str(ck["source"])!=r3.HASH or sha(w.tobytes())[:16]!=name[-20:-4] or w.shape!=head.base.shape:
            raise ValueError(name)
        return w


def train(head,features,fit,tag):
    examples=[]
    for row in fit:
        y=[head.symbols.index(c) for c in row["label"]]
        for k in KERNELS:
            examples.append((features[row["id"],k],y))
    w,loss=r3.fit(head,examples)
    if not np.isfinite(w).all() or not np.isfinite(loss).all():
        raise ValueError(tag)
    name=f"round4-{tag}-{sha(w.tobytes())[:16]}.npz"
    path=REPORTS/name
    if not path.exists():
        with path.open("xb") as file:
            np.savez(file,weight=w,source=r3.HASH,indices=head.indices)
    weights=load_weights(head,name)
    np.testing.assert_array_equal(w,weights)
    return weights,dict(checkpoint=name,training=groups(fit),ids=[r["id"] for r in fit],loss=loss)


def scores(rows,key):
    result=r3.metrics(rows,key)
    result.update(visible_exact=sum(code(r[key])==code(r["label"]) for r in rows),
                  full_exact=sum(sha(r[key].replace("B","В").encode())==r["heat_group"] for r in rows),
                  visible_year=sum(bool(re.match(r"^[0-9]{4}[- ]",r["label"])) for r in rows),
                  invented_year=sum(r["format"]!="В" and bool(re.match(r"^[0-9]{4}[- ]",r[key])) for r in rows),
                  wrong_code=sum(bool(code(r[key])) and code(r[key])!=code(r["label"]) for r in rows),
                  invalid=sum(not code(r[key]) for r in rows))
    return result


def summarize(pred):
    result={}
    for fmt in (*FORMATS,"all"):
        sub=[r for r in pred if fmt in ("all",r["format"])]
        result[fmt]=dict(**groups(sub),**{k:scores(sub,k) for k in ("before","round3","after")})
    return result


def main():
    cv2.setNumThreads(1)
    r3.EPOCHS=STEPS
    items=prepare()
    export(items)
    rows=[r for r,_ in items if r["label"]]
    assign(rows)
    head=r3.Head()
    old=load_weights(head,PREVIOUS)
    features={}
    for r,png in items:
        if r["label"]:
            for k in KERNELS if r["role"]=="pilot" else (EVAL_KERNEL,):
                features[r["id"],k]=head.features(png,k)
    folds=[]
    pred=[]
    for i in range(3):
        fit,check=split(rows,i)
        weights,run=train(head,features,fit,f"fold{i}")
        folds.append(dict(fold=i,check=groups(check),**run))
        print(i,run["training"],groups(check),flush=True)
        for r in check:
            feature=features[r["id"],EVAL_KERNEL]
            pred.append(dict(id=r["id"],format=r["format"],label=r["label"],heat_group=r["heat_group"],
                             fold=i,before=head.predict(feature,head.base),round3=head.predict(feature,old),
                             after=head.predict(feature,weights)))
    if Counter(r["id"] for r in pred)!=Counter(r["id"] for r in rows):
        raise ValueError("Пропуск или повтор прогноза")
    stats=summarize(pred)
    # Отдельные веса на всех допустимых V и Z. Метрики относятся только к трём проверкам.
    fit=[r for r in rows if r["role"]=="pilot"]
    _,combined=train(head,features,fit,"combined")
    result=dict(source=r3.HASH,previous=PREVIOUS,seed=SEED,epochs=STEPS,lr=r3.LR,
                train_kernels=KERNELS,eval_kernel=EVAL_KERNEL,expert=False,split="train",
                labels_sha256=sha((REPORTS/"round4-labels.csv").read_bytes()),
                split_sha256=sha((DATA/"tz1/split.csv").read_bytes()),
                classes=len(head.chars),max_diff=head.max_diff,folds=folds,combined_unscored=combined,
                fit_chars=Counter("".join(r["label"] for r in fit)),
                oof=stats,predictions=pred)
    if sha(head.path.read_bytes())!=r3.HASH:
        raise ValueError("Изменились веса")
    snapshot(REPORTS/"round4-pilot.json",json.dumps(result,ensure_ascii=False,indent=2).encode())
    print(json.dumps(stats,ensure_ascii=False))


if __name__=="__main__":
    main()
