"""Правила эксперимента. Функции принятия решения не получают данные реестра."""
from copy import deepcopy
import re
from collections import defaultdict
from round5_read import FIXED

MODES=(*FIXED,"auto")
PREFERRED={"В":"p3","V":"p3","Z":"p4"}


def parse(text,fragment=False):
    # Полный год допустим лишь при буквальном распознавании вместе с дефисом.
    t=text.replace("B","В").strip()
    if fragment:
        return (t,"") if re.fullmatch(r"20[0-9]{2}-В[0-9]{6}|[VZ][0-9]{5}",t) else ("","")
    m=re.fullmatch(r"(20[0-9]{2}-В[0-9]{6})(?: *[123]00)?",t)
    if m:
        return m[1],""
    m=re.fullmatch(r"([0-9]{5})[- ]([0-9]{4})",t)
    if m:
        return "",m[1]+m[2]
    # Четыре служебные цифры после кода не являются годом.
    m=re.search(r"([VZ][0-9]{5})[ .:-]?[0-9]{4}(?:[ .:-]?([0-9]{1,2}))?$",t)
    return (m[1],m[2] or "") if m else ("","")


def fmt(code):
    return code.split("-")[-1][:1]


def route(passes,fragment=False):
    # Первый вариант фильтра совпадает с вариантом проверки этапа 4.
    original=passes[0][0]
    options=defaultdict(set)
    for k,outputs in enumerate(passes):
        for name,value in zip(FIXED,outputs,strict=True):
            heat,_=parse(value,fragment)
            if heat:
                options[heat].add((k,name))
    if len(options)!=1:
        return original,"base"
    code,votes=next(iter(options.items()))
    prefer=PREFERRED[fmt(code)]
    if (0,prefer) not in votes:
        return original,"base"
    # Два распознавания или подтверждение тех же цифр другим слоем.
    # Повторные слои имеют общую сеть и не являются независимыми экспертами.
    corroborated=len(votes)>=2
    if not corroborated:
        if fmt(code)=="В":
            corroborated=code.replace("В","8") in original
        else:
            corroborated=code[1:] in original and (fmt(code)=="V" and "V" in original or
                         fmt(code)=="Z" and any(c+code[1:] in original for c in "72"))
    if not corroborated:
        return original,"base"
    return passes[0][FIXED.index(prefer)],prefer


def decide(base,rows,mode="auto"):
    if mode not in MODES:raise ValueError(mode)
    if base["heat"] and base["sheet"] or not rows:
        return base,[]
    heats=defaultdict(list)
    sheets=defaultdict(list)
    lines=base["text"].splitlines()
    for r in rows:
        passes=r["passes"]
        if len(passes)!=2 or not 0<=r["index"]<len(lines):
            raise ValueError("Повреждённая строка")
        if mode=="auto":
            text,source=route(passes)
        else:
            text,source=passes[0][FIXED.index(mode)],mode
        heat,sheet=parse(text)
        if not heat and not sheet:continue
        origin=lines[r["index"]].replace("B","В")
        second=passes[1][FIXED.index(source)]
        again,other=parse(second)
        proof=dict(row=r["index"],source=source,text=text)
        if mode=="auto":
            codes={parse(v)[0] for p in passes for v in p}|{parse(origin)[0]}
            if len(codes-{""})>1:
                return base,[]
        if heat:
            if heat!=again and heat[1:] not in origin:
                continue
            if base["heat"] and base["heat"].split("-")[-1]!=heat.split("-")[-1]:
                continue
            if base["sheet"] and (len(base["sheet"])==9)!=("В" in heat):
                continue
            heats[heat].append(proof)
        if sheet and sheet==other and heat==again:
            if mode=="auto":
                alternatives={parse(v)[1] for p in passes for v in p}|{parse(origin)[1]}
                if len(alternatives-{""})!=1:continue
                if not any(parse(v)[1]==sheet for j,v in enumerate(passes[0]) if j!=FIXED.index(source)):
                    continue
            sheets[sheet].append((heat,proof))
    if len(heats)>1 or len(sheets)>1:
        return base,[]
    result=deepcopy(base)
    changes=[]
    def add(key,value,proof):
        result[key]=value
        result["field_confidence"][key]=0.
        result["needs_review"][key]=True
        result["status"]="partial"
        changes.append(dict(field=key,value=value,**proof))
    if not base["heat"] and heats:
        value=next(iter(heats))
        add("heat",value,heats[value][0])
    if not base["sheet"] and sheets and result["heat"]:
        sheet=next(iter(sheets))
        for code,proof in sheets[sheet]:
            if (not code and "В" in result["heat"] and len(sheet)==9 or
                code and result["heat"].split("-")[-1]==code and len(sheet)<=2):
                add("sheet",sheet,proof)
                break
    return (result,changes) if changes else (base,[])

