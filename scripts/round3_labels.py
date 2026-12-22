"""Воспроизведение двух визуальных проходов. Экспертные ответы не используются."""
import csv
import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"reports"
ARCHIVE = OUT/"round2-candidates.zip"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_pass(number):
    return (OUT/f"round3-pass{number}.txt").read_text("utf-8-sig").splitlines()


def reviewed():
    if sha(ARCHIVE.read_bytes()) != "1a6b438d5eb5d32f0e92de5b6bd292f27523db9e8add2a39cd049263864ff8f9":
        raise ValueError("Изменился архив")
    with zipfile.ZipFile(ARCHIVE) as z:
        rows = [json.loads(s) for s in z.read("manifest.jsonl").decode().splitlines()]
        lookup = {r["id"]:r for r in rows}
        keys = sorted(k[:-4] for k in z.namelist() if k.endswith(".png"))
        if len(set(keys))!=308 or set(keys)!=set(lookup):
            raise ValueError("Изменился набор")
        for k in keys:
            if lookup[k]["split"]!="train" or sha(z.read(k+".png"))!=lookup[k]["sha256"]:
                raise ValueError(k)
    random.Random(3051).shuffle(keys)
    first = dict(zip(keys,read_pass(1),strict=True))
    second = [k for k,t in first.items() if len(t)>1 or t.isdigit()]
    random.Random(3052).shuffle(second)
    checked = dict(zip(second,read_pass(2),strict=True))
    for i,k in enumerate(keys,1):
        a,b = first[k],checked.get(k,"")
        yield i,lookup[k],a,b,second.index(k)+1 if b else ""


PROBLEMS = {"?":"uncertain","x":"unrelated","s":"solid","f":"fragment","r":"rotated"}


def split_rows(rows):
    # Один и тот же хеш плавки обязан целиком попасть только в одну группу.
    val = set()
    for fmt in ("В","V","Z"):
        groups = sorted({r["heat_group"] for r in rows if r["format"]==fmt and r["label"]})
        if len(groups)<2:
            raise ValueError("Недостаточно плавок")
        val.update(random.Random(73).sample(groups,max(1,round(len(groups)/4))))
    for r in rows:
        r["part"] = ("check" if r["heat_group"] in val else "fit") if r["label"] else "hold"


def prepare():
    rows = []
    for i,meta,a,b,j in reviewed():
        reason = PROBLEMS.get(a,"repeat" if a==b else "disagree")
        # Четыре изолированные цифры без кода и листа не дают уверенной привязки.
        if reason=="repeat" and a.isdigit() and len(a)==4:
            reason="unlinked_number"
        rows.append(dict(id=meta["id"],sha256=meta["sha256"],source=meta["source_sha256"],
                         heat_group=meta["heat_group"],format=meta["format"],split="train",
                         origin="assistant_visual_twice" if b else "assistant_visual",
                         expert=False,index1=i,index2=j,first=a if b else "",second=b if b!="?" else "",
                         reason=reason,label=a if reason=="repeat" else ""))
    split_rows(rows)
    return rows


def summary(rows):
    parts = {}
    seen = set()
    for group in ("fit","check"):
        data = [r for r in rows if r["part"]==group]
        heats = {r["heat_group"] for r in data}
        if seen & heats:
            raise ValueError("Пересечение плавок")
        seen.update(heats)
        parts[group] = dict(n=len(data),heats=len(heats),formats=Counter(r["format"] for r in data),
                            chars=Counter("".join(r["label"] for r in data)))
    return dict(total=len(rows),reasons=Counter(r["reason"] for r in rows),parts=parts,
                intersection=0,expert=False)


def queue(rows):
    order = {"repeat":0,"disagree":1,"unlinked_number":2,"uncertain":3,"rotated":4}
    return sorted(rows,key=lambda r:order.get(r["reason"],5))


def save(rows):
    for name,data in (("labels",rows),("review",queue(rows))):
        with (OUT/f"round3-{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
            fields = list(rows[0]) if name=="labels" else ["id","sha256","reason","index1"]
            writer = csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)
    text = json.dumps(summary(rows),ensure_ascii=False,indent=2)
    (OUT/"round3-balance.json").write_text(text,"utf8")
    print(text)


def manual_review(rows):
    from round2_dataset import viewer
    with zipfile.ZipFile(ARCHIVE) as z:
        items = {r["id"]:({"sha256":r["sha256"]},z.read(r["id"]+".png")) for r in queue(rows)}
    return viewer(items)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("prepare","review"))
    if parser.parse_args().step=="review":
        manual_review(prepare()).run(host="127.0.0.1",port=5004)
    else:
        save(prepare())

