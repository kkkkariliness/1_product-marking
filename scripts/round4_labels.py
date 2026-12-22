"""Два чтения новых вырезок с раздельной очередью подтверждения."""
import json
import random
import csv
import zipfile
import io
import argparse
from collections import Counter

import cv2
import numpy as np
from round2_dataset import REPORTS, snapshot, pack, sha, train_only, indexed, DATA
from round4_context import ARCHIVE
from round4_crops import pool

BUNDLE=REPORTS/"round4-codes.zip"


def selected():
    names=pool()
    with zipfile.ZipFile(ARCHIVE) as z:
        records=[json.loads(s) for s in z.read("manifest.jsonl").decode().splitlines()]
    targets={}
    for s in (REPORTS/"round4-pass1.csv").read_text("utf-8-sig").splitlines():
        i,x1,x2,label,*angle=s.split(",")
        if int(i) in targets or not 1<=int(i)<=len(records):
            raise ValueError(i)
        targets[int(i)]=(int(x1),int(x2),label.replace("_"," "),bool(angle))
    order=list(targets)
    random.Random(4632).shuffle(order)
    items=[]
    with zipfile.ZipFile(REPORTS/"round4-context.zip") as z:
        for i in order:
            m=records[i-1]
            assert m["split"]=="train" and (m["format"],m["heat_group"]) in names
            x1,x2,label,flip=targets[i]
            im=cv2.imdecode(np.frombuffer(z.read(f"{i:03}.png"),np.uint8),0)
            if not 0<=x1<x2<=im.shape[1]:
                raise ValueError((i,x1,x2,im.shape))
            crop=im[8:-8,x1:x2]
            if flip:
                crop=np.rot90(crop,2).copy()
            blob=cv2.imencode(".png",crop)[1].tobytes()
            d=sha(blob)
            items.append((dict(index1=i,index2=len(items)+1,x1=x1,x2=x2,flip=flip,first=label,
                               source=m["source"],heat_group=m["heat_group"],format=m["format"],
                               split="train",id=d[:24],sha256=d),blob))
    if len(set(r["id"] for r,_ in items))!=len(items):
        raise ValueError("Повтор")
    snapshot(BUNDLE,pack([(r["id"]+".png",png) for r,png in items]))
    return items


def prepare():
    items=selected()
    if sha(BUNDLE.read_bytes())!="945e42225aedfae16faa2d1c93084d746794deef6307781710ceb1fd4fd35044":
        raise ValueError("Изменился порядок второго чтения")
    answers=(REPORTS/"round4-pass2.csv").read_text("utf-8-sig").splitlines()
    for (r,_),s in zip(items,answers,strict=True):
        i,b=s.split(",")
        if int(i)!=r["index2"]:
            raise ValueError(i)
        b=b.replace("_"," ")
        reason="uncertain" if b=="?" else "repeat" if r["first"]==b else "disagree"
        r.update(second=b,origin="assistant_visual_twice",expert=False,reason=reason,
                 label=b if reason=="repeat" else "",role="hold" if reason!="repeat"
                 else "control" if r["format"]=="В" else "pilot")
    # Реестр только отбраковывает расхождения. Текст для CTC берём из двух чтений.
    train=train_only(indexed(DATA/"tz1/references.csv"),indexed(DATA/"tz1/split.csv"))
    heats={sha(v.encode()):v for v in (a["ref_heat"].replace("B","В") for a in train.values())}
    for r,_ in items:
        ref=heats[r["heat_group"]]
        label=r["label"]
        if label and label.replace(" ","-")!=(ref if r["format"]=="В" else ref.split("-")[-1]):
            r.update(role="hold",reason="registry_conflict",label="")
    priority={"registry_conflict":0,"disagree":1,"uncertain":2,"repeat":3}
    return sorted(items,key=lambda pair:(priority[pair[0]["reason"]],pair[0]["index2"]))


def save(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    snapshot(REPORTS/f"round4-{name}.csv",buf.getvalue().encode("utf-8-sig"))


def export(items):
    rows=[r for r,_ in items]
    save("labels",rows)
    save("review",[dict(position=i,id=r["id"],sha256=r["sha256"]) for i,r in enumerate(rows,1)])
    with zipfile.ZipFile(ARCHIVE) as z:
        count=len(z.read("manifest.jsonl").splitlines())
    seen={r["index1"] for r in rows}
    save("skipped",[dict(index1=i,origin="assistant_visual",reason="no_confident_target")
                    for i in range(1,count+1) if i not in seen])
    print(count,Counter(r["reason"] for r in rows),Counter(r["role"] for r in rows))


def review(items):
    from flask import Flask, render_template_string, request, abort, redirect, Response
    from round1_audit import table
    import os
    import re
    from threading import Lock
    path=REPORTS/"round4-expert.csv"
    checks={r["id"]:r["sha256"] for r,_ in items}
    saved={}
    for m in table(path) if path.exists() else []:
        if m["id"] in saved or checks.get(m["id"])!=m["sha256"]:
            raise ValueError("Проверьте журнал эксперта")
        saved[m["id"]]=m
    app=Flask(__name__)
    lock=Lock()

    @app.get("/")
    def start():
        return redirect("/item/"+str(next((i for i,(r,_) in enumerate(items) if r["id"] not in saved),0)))

    @app.get("/line/<key>")
    def line(key):
        for r,png in items:
            if key==r["id"]:
                return Response(png,mimetype="image/png")
        abort(404)

    @app.route("/item/<int:i>",methods=["GET","POST"])
    def item(i):
        if i>=len(items):
            abort(404)
        r=items[i][0]
        key=r["id"]
        if request.method=="POST":
            if request.form.get("id")!=key:
                abort(409)
            action=request.form.get("action")
            value=request.form.get("text","")
            if action=="reject":
                value=""
            elif action!="accept" or not re.fullmatch(r"(?:[0-9]{4}[- ])?(?:[ВB][0-9]{6}|[VZ][0-9]{5})",value):
                return "Проверьте все символы кода или отложите фрагмент.",400
            with lock:
                mark=dict(id=key,sha256=r["sha256"],decision=action,text=value)
                updated={**saved,key:mark}
                tmp=path.with_suffix(".tmp")
                with tmp.open("x",encoding="utf-8-sig",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=mark)
                    writer.writeheader()
                    writer.writerows(updated.values())
                os.replace(tmp,path)
                saved[key]=mark
            return redirect("/")
        return render_template_string(PAGE,key=key,i=i,n=len(items),done=len(saved),old=saved.get(key,{}))
    return app


PAGE="""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка кода плавки</title>
<style>body{max-width:880px;margin:6vh auto;padding:16px;background:#102331;color:white;font:18px/1.5 Segoe UI,sans-serif}
section{overflow:auto;background:#243d4a;padding:20px}img{width:100%;cursor:zoom-in}img.big{width:175%}
a{color:#8deadd;margin-right:18px}button,input{font:inherit;padding:10px;margin:8px 0;border-radius:6px;border:0}
button{cursor:pointer}button:first-of-type{background:#80e7d4}input[type=text]{width:90%}</style>
<p>Фрагмент {{i+1}} из {{n}} · Проверено {{done}}{% if done==n %} · Проверка завершена{% endif %}</p>
<nav>{% if i %}<a href="/item/{{i-1}}">Назад</a>{% endif %}
{% if i+1<n %}<a href="/item/{{i+1}}">Пропустить</a>{% endif %}<a href="/">К первому без ответа</a></nav>
<h2>Прочитайте код плавки</h2><p>Введите только видимые символы. Сохраните дефис, пробел и ведущие нули.
Вносите год, только если он виден. Если часть кода обрезана или символ неясен, отклоните фрагмент.</p>
<section><img alt="Код плавки" src="/line/{{key}}" onclick="this.classList.toggle('big')"></section>
<form method="post"><input type="hidden" name="id" value="{{key}}">
<label>Код с изображения<input type="text" name="text" autocomplete="off" required maxlength="12"
value="{{old.get('text','')}}"></label><br>
<button name="action" value="accept">Подтвердить</button>
<button name="action" value="reject" formnovalidate>Отклонить</button></form>
<p>{% if old %}Сохранено · {{'принято' if old.decision=='accept' else 'отклонено'}}{% endif %}</p></html>"""


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=("prepare","review"))
    items=prepare()
    if parser.parse_args().step=="review":
        review(items).run(host="127.0.0.1",port=5005)
    else:
        export(items)
