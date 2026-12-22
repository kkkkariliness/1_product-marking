"""Второй вариант выбора. При разногласиях остаётся ответ рабочего конвейера."""
import re
from copy import deepcopy
from round5_route import parse,route,FIXED


def compact(t):
    return re.sub(r" +"," ",t.strip().replace("B","В"))


def fragment(passes):
    raw,source=route(passes,True)
    if source!="base" or parse(raw,True)[0]:
        return raw,source
    # Для изолированного Z требуем единственный вариант и два чтения тех же цифр.
    codes={parse(v,True)[0] for p in passes for v in p}-{""}
    if len(codes)==1:
        code=codes.pop()
        if code.startswith("Z") and passes[1][2]==code and all(
                re.fullmatch(r"[27]?"+code[1:],p[0]) for p in passes):
            return code,"p4"
    return raw,source


def guarded(base,rows):
    if not rows or base["heat"] and base["sheet"]:
        return base,[]
    lines=base["text"].splitlines()
    candidates={"heat":{},"sheet":{}}
    for r in rows:
        idx=r["index"]
        passes=[[compact(v) for v in group] for group in r["passes"]]
        origin=compact(lines[idx])
        codes={parse(v)[0] for p in passes for v in p}|{parse(origin)[0]}
        codes.discard("")
        if len(codes)>1:
            return base,[]
        text,source=route(passes)
        if "В" in base["heat"] and not codes:
            text,source=passes[0][1],"p3"
        if source=="base":
            continue
        heat,sheet=parse(text)
        second=passes[1][FIXED.index(source)]
        again,other=parse(second)
        proof=dict(row=idx,source=source,text=text)
        if heat:
            if base["heat"] and base["heat"].split("-")[-1]!=heat.split("-")[-1]:
                return base,[]
            if base["sheet"] and (len(base["sheet"])==9)!=("В" in heat):
                return base,[]
            # Не восстанавливаем изолированный год. Сверяем цифры с тем же участком строки.
            if "В" in heat:
                if heat!=again or heat not in origin:continue
            elif heat[1:] not in origin:
                continue
            candidates["heat"][heat]=proof
        if not sheet or other!=sheet or again!=heat:
            continue
        if (not heat and not ("В" in base["heat"] and len(sheet)==9)) or "В" in heat:
            continue
        alternatives={parse(v)[1] for p in passes for v in p}|{parse(origin)[1]}
        if len(alternatives-{""})!=1:continue
        # Номер листа повторяется при обоих фильтрах. Требуем также независимый
        # от выбранной проекции числовой суффикс или целую группу 5+4.
        suffix=re.sub(r"[ .:-]","",text)[-9 if len(sheet)==9 else -(9+len(sheet)):]
        if not any(re.sub(r"[ .:-]","",v).endswith(suffix)
                   for p in passes for j,v in enumerate(p) if j!=FIXED.index(source)):
            continue
        candidates["sheet"][sheet]=proof
    if any(len(v)>1 for v in candidates.values()):
        return base,[]
    result=deepcopy(base)
    changes=[]
    for field,values in candidates.items():
        if base[field] or not values:continue
        value,proof=next(iter(values.items()))
        result[field]=value
        result["field_confidence"][field]=0.
        result["needs_review"][field]=True
        result["status"]="partial"
        changes.append(dict(field=field,value=value,**proof))
    return (result,changes) if changes else (base,[])

