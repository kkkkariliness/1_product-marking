"""Кандидаты строк из train. Транскрипцию вносит эксперт по пикселям."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import threading
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, redirect, render_template_string, request

if __package__:
    from .round1_audit import ROOT, DATA, REPORTS, indexed, table
else:
    from round1_audit import ROOT, DATA, REPORTS, indexed, table

MARKS = REPORTS/"round2-expert-lines.csv"
FIELDS = ["id","sha256","decision","dots","complete","text"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def train_only(refs, ledger):
    if set(refs) != set(ledger):
        raise ValueError("Разные реестры")
    heats = {}
    train = {}
    for name,r in refs.items():
        heat = r["ref_heat"].replace("B","В")
        split = r["split"]
        row = ledger[name]
        if (split not in {"train","validation","test"} or split != row["split"]
                or heat != row["heat"].replace("B","В") or heats.setdefault(heat,split) != split):
            raise ValueError("Расхождение реестров или пересечение плавок")
        if split == "train":
            if name != Path(name).name or r["filename"] != name:
                raise ValueError("Неверное имя")
            train[name] = r
    return train


def rectify(gray, quad):
    p = np.float32(quad)
    if p.shape != (4,2) or not np.isfinite(p).all() or not cv2.isContourConvex(p):
        return None, "geometry"
    h,w = gray.shape
    if np.any(p < 0) or np.any(p >= [w,h]):
        return None, "outside"
    width,height = [round(float(np.linalg.norm(p[j]-p[0]))) for j in (1,3)]
    if height < 12 or width < height:
        return None, "small_or_vertical"
    dst = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    crop = cv2.warpPerspective(gray,cv2.getPerspectiveTransform(p,dst),(width,height))
    if np.ptp(crop) < 4:
        return None,"blank"
    return cv2.imencode(".png",crop)[1].tobytes(), None


def build(records, train, images):
    items, rejected, seen, unique = {}, Counter(), set(), set()
    for r in records:
        name = r["filename"]
        if name in seen or name not in train or any(r[k] != train[name][k] for k in
                ("split","marking_format","ref_heat","ref_sheet")):
            raise ValueError("Чужая или повторная запись")
        seen.add(name)
        slots = {i for k in ("heat","code","sheet") for i in r[k]["indices"]}
        if any(type(i) is not int or not 0 <= i < len(r["lines"]) for i in slots):
            raise ValueError("Индекс за границей")
        if not slots:
            continue
        data = (images/name).read_bytes()
        source = sha(data)
        gray = cv2.imdecode(np.frombuffer(data,np.uint8),0)
        if gray is None:
            raise ValueError("Повреждён исходник")
        for i in sorted(slots):
            quad = r["lines"][i][0]
            png, reason = rectify(gray,quad)
            if reason:
                rejected[reason] += 1
                continue
            digest = sha(png)
            if digest in unique:
                rejected["duplicate"] += 1
                continue
            unique.add(digest)
            key = sha((source+":"+str(i)+":"+digest).encode())[:24]
            if key in items:
                raise ValueError("Повтор id")
            meta = dict(id=key,source_sha256=source,sha256=digest,split="train",line=i+1,
                        quad=quad,format=r["marking_format"],heat_group=sha(r["ref_heat"].replace("B","В").encode()))
            items[key] = (meta,png)
    return items,rejected


def prioritized(items, records, images):
    # OCR влияет только на порядок просмотра. Поле ввода всегда пустое.
    scores = {}
    for r in records:
        source = sha((images/r["filename"]).read_bytes())
        for i,(_,text,_) in enumerate(r["lines"],1):
            code = r["code"]
            close = i-1 in code["indices"] and code["distance"] <= 1
            shape = re.search(r"[BVZВ][0-9]{4}|[0-9]{5}[- ][0-9]{4}",text)
            scores[source,i] = 0 if close or shape else 1
    def score(key):
        meta = items[key][0]
        return scores[meta["source_sha256"],meta["line"]]
    return {k:items[k] for k in sorted(items,key=score)}


def validate(mark, items):
    key = mark["id"]
    if key not in items or mark["sha256"] != items[key][0]["sha256"]:
        raise ValueError("Неизвестный или изменённый фрагмент")
    if mark["decision"] == "reject" and not mark["text"]:
        return
    if (mark["decision"] != "accept" or mark["dots"] != "yes" or mark["complete"] != "yes"
            or not re.fullmatch(r"[0-9ВBVZ .-]{1,80}",mark["text"])
            or not re.search("[0-9]",mark["text"]) or mark["text"].strip() != mark["text"]):
        raise ValueError("Требуется полная проверенная расшифровка точечной строки")


def decisions(items, path):
    result = {}
    for row in table(path) if path.exists() else []:
        if set(row) != set(FIELDS) or row["id"] in result or any(v is None for v in row.values()):
            raise ValueError("Неверная или повторная запись")
        validate(row,items)
        result[row["id"]] = row
    return result


def pack(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w") as archive:
        for name,value in entries:
            archive.writestr(zipfile.ZipInfo(name),value)
    return buf.getvalue()


def snapshot(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Содержимое прежнего снимка изменилось")
    else:
        with path.open("xb") as file:
            file.write(payload)


def training(items, path):
    marks = decisions(items,path)
    selected = [k for k in items if k in marks and marks[k]["decision"]=="accept"]
    if not selected:
        return None, len(marks), 0
    labels = "".join(f"lines/{k}.png\t{marks[k]['text']}\n" for k in selected)
    archive = pack([("train.tsv",labels)] + [(f"lines/{k}.png",items[k][1]) for k in selected])
    return archive,len(marks),len(selected)


def prepare(items, rejected, records, directory, export=False):
    meta = [r for r,png in items.values()]
    summary = dict(source_frames=len(records),proposed=len(items)+sum(rejected.values()),
                   rejected=rejected, candidates=len(meta),formats=Counter(r["format"] for r in meta),
                   frames=len({r["source_sha256"] for r in meta}),heats=len({r["heat_group"] for r in meta}),
                   other_split_heats=0)
    manifest = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in meta)
    archive = pack([("manifest.jsonl",manifest)]+[(k+".png",png) for k,(_,png) in items.items()])
    summary["candidate_sha256"] = sha(archive)
    snapshot(directory/"round2-candidates.zip",archive)
    payload,done,accepted = training(items,directory/MARKS.name)
    summary.update(reviewed=done,approved=accepted,pending=len(items)-done,training_zip=None)
    if export and payload:
        name = "round2-train-"+sha(payload)[:16]+".zip"
        snapshot(directory/name,payload)
        summary.update(training_zip=name,training_sha256=sha(payload))
    text = json.dumps(summary,ensure_ascii=False,indent=2)
    (directory/"round2-selection.json").write_text(text,"utf8")
    print(text)
    if export and not payload:
        print("Подтверждённых строк нет. Обучающий архив не создан.")
    return summary


PAGE = r"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Расшифровка строки</title>
<style>body{margin:4vh auto;max-width:980px;background:#102331;color:#edfaf9;font:18px/1.5 Segoe UI,sans-serif;padding:16px}
section{padding:18px;background:#1b3646;border-radius:12px;overflow:auto}img{width:100%;min-width:320px;cursor:zoom-in}
img.big{width:180%}a{color:#70e1d0;margin-right:20px}button,input{font:inherit;padding:10px;border-radius:5px;border:0}
button{background:#70e1d0;cursor:pointer;margin:8px 10px 0 0}label{display:block;margin:10px 0}
input[type=text]{width:94%;font-family:Consolas,monospace}button.alt{background:#d7e5ef}</style>
<p>Строка {{i+1}} из {{n}} · проверено {{done}} · принято {{accepted}}</p>
{% if done==n %}<strong>Очередь пройдена. Ответы сохранены.</strong>{% endif %}
<nav>{% if i %}<a href="/item/{{i-1}}">Назад</a>{% endif %}
{% if i+1<n %}<a href="/item/{{i+1}}">Пропустить</a>{% endif %}<a href="/">К первой непроверенной</a></nav>
<h2>Введите всю видимую строку</h2>
<p>Оставляйте пробелы, дефисы и начальные нули. Не добавляйте год. Если есть сомнения, обрезанные знаки,
посторонний текст, размеры или сплошной шрифт, отклоните фрагмент.</p>
<section><img alt="Фрагмент строки" src="/line/{{key}}" onclick="this.classList.toggle('big')"></section>
<form method="post"><input type="hidden" name="id" value="{{key}}">
<label>Текст · цифры, В, B, V, Z, пробел, точка, дефис</label>
<input type="text" name="text" maxlength="80" autocomplete="off" required
pattern="[0-9ВBVZ .\-]*[0-9][0-9ВBVZ .\-]*" value="{{old.get('text','')}}">
<label><input required name="dots" type="checkbox" value="yes"> Это точечная маркировка плавки или листа</label>
<label><input required name="complete" type="checkbox" value="yes"> Сверены все символы фрагмента</label>
<button name="decision" value="accept">Подтвердить</button>
<button class="alt" name="decision" value="reject" formnovalidate>Отклонить</button>
</form><p>{{'Прошлый ответ сохранён' if old else ''}} · Щелчок по строке увеличивает изображение.</p></html>"""


def viewer(items, path=MARKS):
    saved = decisions(items,path)
    keys = list(items)
    lock = threading.Lock()
    app = Flask(__name__)

    @app.get("/")
    def start():
        if not keys:
            return "Нет фрагментов"
        return redirect("/item/"+str(next((i for i,k in enumerate(keys) if k not in saved),0)))

    @app.get("/line/<key>")
    def line(key):
        if key not in items:
            abort(404)
        return Response(items[key][1],mimetype="image/png")

    @app.route("/item/<int:i>",methods=["GET","POST"])
    def item(i):
        if i >= len(keys):
            abort(404)
        k = keys[i]
        if request.method=="POST":
            if request.form.get("id") != k:
                abort(409)
            mark = {field:request.form.get(field,"") for field in FIELDS}
            mark["sha256"] = items[k][0]["sha256"]
            if mark["decision"]=="reject":
                mark.update(text="",complete="",dots="")
            try:
                validate(mark,items)
            except ValueError as exc:
                return str(exc),400
            with lock:
                updated = {**saved,k:mark}
                tmp = path.with_suffix(".tmp")
                with tmp.open("w",encoding="utf-8-sig",newline="") as stream:
                    writer = csv.DictWriter(stream,fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(updated.values())
                os.replace(tmp,path)
                saved[k]=mark
            return redirect("/")
        return render_template_string(PAGE,key=k,i=i,n=len(keys),done=len(saved),old=saved.get(k,{}),
                                      accepted=sum(r["decision"]=="accept" for r in saved.values()))
    return app


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("prepare","review","export"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    train = train_only(indexed(DATA/"tz1/references.csv"), indexed(DATA/"tz1/split.csv"))
    records = [json.loads(s) for s in (REPORTS/"round1-bindings.jsonl").read_text("utf8").splitlines()]
    if len(records)!=204:
        raise ValueError("Нужна полная очередь из 204 фото")
    images = next(ROOT.parent.glob("Проект*"))
    items,rejected = build(records,train,images)
    if args.step=="review":
        viewer(prioritized(items,records,images)).run(host="127.0.0.1",port=5004)
    else:
        prepare(items,rejected,records,REPORTS,export=args.step=="export")

