"""Аудит по журналам без чтения тестовых изображений. Ответы эксперта хранятся отдельно."""
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.metadata import parse_filename
from scripts.acceptance_rules import EXCLUDED

REPORTS = ROOT/"reports"
DATA = ROOT/"data"


def table(p):
    with p.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(p):
    rows = table(p)
    result = {r["filename"]:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError(f"Дубли в {p}")
    return result


def save(name, records):
    with (REPORTS/name).open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def eligible():
    return {n:r for n,r in indexed(DATA/"tz1/references.csv").items() if r["split"] in ("train","validation")}


def audit():
    refs = indexed(DATA/"tz1/references.csv")
    ledger = indexed(DATA/"tz1/split.csv")
    metadata = indexed(DATA/"metadata.csv")
    local = indexed(DATA/"references_local.csv")
    previous = indexed(DATA/"tz1/reference_changes.csv")
    original = indexed(DATA/"references.csv")
    visual = indexed(DATA/"tz1/visual_audit.csv")
    assert set(ledger)==set(refs)==set(metadata)==set(local)==set(original)==set(previous)
    def canon(s):
        return s.replace("B","В")
    groups = {}
    counts = Counter()
    diffs = Counter()
    for n,r in refs.items():
        parsed = parse_filename(n)
        heat, sheet = canon(r["ref_heat"]),r["ref_sheet"]
        assert (heat,sheet)==(canon(parsed.heat),parsed.sheet)
        assert ledger[n]["split"]==r["split"] and canon(ledger[n]["heat"])==heat
        assert r["marking_format"]==canon(parsed.marking_format)
        assert (canon(original[n]["ref_heat"]),original[n]["ref_sheet"])==(canon(previous[n]["old_heat"]),previous[n]["old_sheet"])
        for src in (metadata,local,previous):
            assert (canon(src[n]["heat"]),src[n]["sheet"])==(heat,sheet)
        if heat!=canon(original[n]["ref_heat"]):
            old=canon(original[n]["ref_heat"])
            if old==heat.replace("-",""):
                diffs["missing_dash"]+=1
            elif old==heat.split("-")[-1]:
                diffs["missing_year"]+=1
            else:
                diffs["other_heat"]+=1
        if original[n]["ref_sheet"]!=sheet:
            diffs["sheet"]+=1
        assert groups.setdefault(heat,r["split"])==r["split"]
        counts[r["split"]]+=1
    assert len(visual)==200 and set(visual)<=set(refs)
    for n,v in visual.items():
        assert (canon(v["expected_heat"]),v["expected_sheet"])==(canon(refs[n]["ref_heat"]),refs[n]["ref_sheet"])
    outside = {n:r for n,r in refs.items() if r["split"]!="test"}
    images=next(ROOT.parent.glob("Проект*"))
    missing = [n for n in outside if not (images/n).is_file()]
    # Для анализа пересечений используем лишь идентификаторы из старых журналов.
    holdout = {n:canon(r["heat"]) for n,r in ledger.items() if r["split"]=="test"}
    residual = {n:h for n,h in holdout.items() if h not in EXCLUDED}
    log = {}
    sources = {"audit":set(visual),"old_readability":set(indexed(DATA/"readability.csv")),
               "old_estimate":set(indexed(DATA/"readability_estimate_tune.csv")),
               "old_experiments":set().union(*(set(indexed(p)) for p in REPORTS.glob("[0-9][0-9]-*.csv"))),
               "blocked_pilot":set(indexed(REPORTS/"audit-pilot-selection.csv"))}
    sources["audit_and_experiments_union"]=sources["audit"]|sources["old_experiments"]
    sources["union_with_readability"]=sources["audit_and_experiments_union"]|sources["old_readability"]|sources["old_estimate"]
    for key,names in sources.items():
        left = names & residual.keys()
        exposed={residual[n] for n in left}
        log[key] = dict(total_overlap=len(names & holdout.keys()),remaining=len(left),
                        remaining_heats=len(exposed),
                        frames_if_whole_heats_removed=sum(h not in exposed for h in residual.values()))
    pilot=Counter(r["request_status"] for r in table(REPORTS/"audit-pilot.csv"))
    # Для повторной проверки сохраняем 174 допустимых кадра и добавляем 26 из train.
    rng=random.Random(72)
    population = [n for n in visual if n in outside]
    population.extend(rng.sample(sorted(n for n,v in outside.items() if v["split"]=="train" and n not in visual),200-len(population)))
    population.sort(key=lambda n: {"uncertain":0,"partial":1,"fields_confirmed":3}.get(visual.get(n,{}).get("visual_result"),2))
    save("round1-signatures.csv",[dict(outside[n], prior=visual.get(n,{}).get("visual_result","new")) for n in population])
    save("round1-readability.csv",[v for v in outside.values() if v["split"]=="validation"])
    summary = dict(tables=len(refs),delta=diffs,counts=counts,heats=Counter(groups.values()),
                   missing_non_test_files=len(missing),split_sha256=hashlib.sha256((DATA/"tz1/split.csv").read_bytes()).hexdigest(),
                   historical_audit=Counter(r["visual_result"] for r in visual.values()),
                   historical_non_test=Counter(r["visual_result"] for n,r in visual.items() if n in outside),
                   signatures=Counter(outside[n]["split"] for n in population),
                   excluded_frames=len(holdout)-len(residual),residual_heats=len(set(residual.values())),
                   residual_frames=len(residual),logs=log,pilot=pilot)
    body=json.dumps(summary,ensure_ascii=False,indent=2)
    (REPORTS/"round1-audit.json").write_text(body,"utf8")
    print(body)


if __name__=="__main__":
    audit()
