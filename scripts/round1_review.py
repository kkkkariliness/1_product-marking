"""Локальная сверка подписей и привязок. В очередях нет тестовой выборки."""
import csv
import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template_string, request, abort, redirect, Response

if __package__:
    from .round1_audit import REPORTS, ROOT, eligible, table
else:
    from round1_audit import REPORTS, ROOT, eligible, table

MODES = {"signatures":"Подписи", "bindings":"Привязки строк"}
LABELS = {"yes":"Совпадает", "partial":"Виден фрагмент", "no":"Ошибка", "unclear":"Не разобрать"}
PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Сверка маркировки</title>
<style>
*{box-sizing:border-box}body{font:16px/1.45 Segoe UI,sans-serif;background:#102331;color:#edfaf9;max-width:1450px;margin:16px auto;padding:0 16px}
main{display:grid;grid-template-columns:minmax(0,1fr) 370px;gap:16px}
a{color:#70e1d0;margin-right:12px}nav{margin-bottom:14px}
aside,section{background:#1b3646;padding:14px;border-radius:10px}
section{overflow:auto;max-height:85vh;align-self:start}img{width:100%;cursor:zoom-in}
img.large{width:auto;max-width:none;cursor:zoom-out}
code,b{color:#ffe49e}input,button,select{color:#102331;padding:9px;border-radius:5px;border:none;font-size:16px;max-width:100%}
button{background:#70e1d0;cursor:pointer}select,input{width:100%}
label{display:block;margin:10px 0}li{overflow-wrap:anywhere}
@media(max-width:850px){main{grid-template-columns:1fr}}
</style>
<nav>{% for key,name in modes.items() %}<a href="/{{key}}">{{name}}</a>{% endfor %}
{{ modes[mode] }} · {{i+1}} / {{total}} · проверено {{done}}
{% if i %}<a href="/{{mode}}/{{i-1}}">Назад</a>{% endif %}
{% if i+1<total %}<a href="/{{mode}}/{{i+1}}">Пропустить</a>{% endif %}</nav>
<main><section><button onclick="turn()">Повернуть</button>
{% if mode=="bindings" %}<button onclick="boxes=!boxes;paint()">Рамки</button>{% endif %}
<p>Щелчок по фото меняет масштаб</p>
<img id="pic" src="/image/{{mode}}/{{i}}?rot=0&boxes=1" onclick="this.classList.toggle('large')" alt="Фото для сверки">
</section>
<aside>
{% if done==total %}<b>Очередь пройдена. Ответы сохранены.</b>{% endif %}
{% if mode=="bindings" %}
Выберите строку с маркировкой. Когда номер разделён между рамками, отметьте фрагмент. Отсутствие года фиксируйте отдельно от полного совпадения.
<ol>{% for q,t,c in row.lines %}<li>{{t}}</li>{% endfor %}</ol>
{% else %}Сверьте оба эталона со снимком. Если год отсутствует, укажите, что виден фрагмент.{% endif %}
{% if mode=="errors" %}<p>{{ row.reason }}. OCR выдал <code>{{ row.heat or "пусто" }} / {{ row.sheet or "пусто" }}</code>. Оцените соответствие эталонов фотографии.</p>{% endif %}
<form method="post">
{% for key,name in [('heat','Плавка'),('sheet','Лист')] %}
<label>{{name}} <b>{{ row['ref_'+key] }}</b>
{% if mode=="bindings" %}
<div>Предложения OCR {% for index in row[key].indices %}№{{index+1}} {% else %}нет{% endfor %}</div>
<select required name="{{key}}_line"><option value="">Выберите строку</option>
{% for j in range(row.lines|length+1) %}<option value="{{j}}" {% if mark.get(key+'_line')==j|string %}selected{% endif %}>{{'Нет строки' if j==0 else 'Строка '+j|string}}</option>{% endfor %}
</select>{% endif %}
<select required name="{{key}}"><option value="">Оценка</option>
{% for v,title in labels.items() %}<option value="{{v}}" {% if mark.get(key)==v %}selected{% endif %}>{{title}}</option>{% endfor %}</select>
</label>{% endfor %}
<label>Примечание или исправление<input name="note" maxlength="300" value="{{mark.get('note','')}}"></label>
<button>Сохранить и продолжить</button></form>
<p>Эталоны и оценки читаемости остаются без изменений.</p></aside></main>
<script>let angle=0,boxes=true;function turn(){angle=(angle+90)%360;paint()}
function paint(){document.querySelector('#pic').src='/image/{{mode}}/{{i}}?rot='+angle+'&boxes='+Number(boxes)}</script></html>"""


def review_app(images, folder=REPORTS):
    folder, images=Path(folder), Path(images)
    refs=eligible()
    queues={"signatures":table(folder/"round1-signatures.csv"),
            "bindings":[json.loads(l) for l in (folder/"round1-bindings.jsonl").read_text("utf8").splitlines()]}
    errors = folder / "round1-errors.csv"
    if errors.exists() and (flagged := table(errors)):
        queues["errors"] = flagged
    modes = {**MODES, "errors":"Ошибки OCR"} if "errors" in queues else MODES
    for mode,queue in queues.items():
        seen=set()
        for row in queue:
            n=row["filename"]
            if n in seen or n not in refs or Path(n).name!=n or any(row[k]!=refs[n][k] for k in ("ref_heat","ref_sheet","split")):
                raise ValueError("Неверная запись очереди")
            if mode=="bindings" and refs[n]["split"]!="train":
                raise ValueError("Привязки только для обучения")
            if mode=="errors" and refs[n]["split"]!="validation":
                raise ValueError("Разбор ошибок только на валидации")
            seen.add(n)
    app=Flask(__name__)
    paths={m:folder/f"round1-expert-{m}.csv" for m in modes}
    saved={m:{v["filename"]:v for v in table(p)} if p.exists() else {} for m,p in paths.items()}
    lock=threading.Lock()

    @app.get("/")
    def home():
        return redirect("/signatures")

    @app.get("/<mode>")
    def start(mode):
        if mode not in modes:
            abort(404)
        i=next((i for i,r in enumerate(queues[mode]) if r["filename"] not in saved[mode]),0)
        return redirect(f"/{mode}/{i}")

    def item(mode,i):
        if mode not in queues or not 0<=i<len(queues[mode]):
            abort(404)
        return queues[mode][i]

    @app.route("/<mode>/<int:i>",methods=["GET","POST"])
    def show(mode,i):
        row=item(mode,i)
        n=row["filename"]
        if request.method=="POST":
            entry={"filename":n}
            for k in ("heat","sheet"):
                entry[k]=request.form.get(k)
                if entry[k] not in LABELS:
                    abort(400)
                if mode=="bindings":
                    v=request.form.get(k+"_line","")
                    if v not in {str(j) for j in range(len(row["lines"])+1)} or (v=="0" and entry[k]=="yes"):
                        abort(400)
                    entry[k+"_line"]=v
            entry["note"]=request.form.get("note","")[:300]
            with lock:
                p=paths[mode]
                tmp=p.with_suffix(".tmp")
                updated={**saved[mode],n:entry}
                with tmp.open("w",encoding="utf-8-sig",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=entry)
                    writer.writeheader()
                    writer.writerows(updated.values())
                os.replace(tmp,p)
                saved[mode]=updated
            return redirect("/"+mode)
        return render_template_string(PAGE,mode=mode,i=i,total=len(queues[mode]),modes=modes,
                                      done=sum(r["filename"] in saved[mode] for r in queues[mode]),
                                      row=row,mark=saved[mode].get(n,{}),labels=LABELS)

    @app.get("/image/<mode>/<int:i>")
    def image(mode,i):
        row=item(mode,i)
        data=cv2.imdecode(np.fromfile(images/row["filename"],np.uint8),1)
        if data is None:
            abort(404)
        turns=(request.args.get("rot",0,type=int)//90)%4
        if turns:
            data=np.rot90(data,-turns).copy()
        if mode=="bindings" and request.args.get("boxes")!="0":
            for j,(quad,_,_) in enumerate(row["lines"],1):
                q=np.int32(quad)
                if turns:
                    for k in range(turns):
                        height=data.shape[(turns-k)%2]
                        q=np.column_stack([height-1-q[:,1],q[:,0]])
                cv2.polylines(data,[q],True,(90,255,170),2)
                x,y=q.min(axis=0)
                pt=(max(0,int(x)),max(22,int(y)))
                for color,width in [((0,0,0),5),((100,240,255),2)]:
                    cv2.putText(data,str(j),pt,cv2.FONT_HERSHEY_SIMPLEX,.8,color,width)
        return Response(cv2.imencode(".png",data)[1].tobytes(),mimetype="image/png")
    return app


if __name__=="__main__":
    review_app(next(ROOT.parent.glob("Проект*"))).run(host="127.0.0.1",port=5003)

