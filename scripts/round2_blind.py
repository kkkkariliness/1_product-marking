"""Воспроизводимая слепая проверка наличия года. Выбор только из обучения."""
import argparse
import csv
import hashlib
import random
from collections import Counter, defaultdict

from round1_audit import REPORTS, ROOT, eligible, table


def sample():
    groups = defaultdict(lambda: defaultdict(list))
    for n,r in eligible().items():
        if r["split"] == "train":
            groups[r["marking_format"]][r["ref_heat"]].append(r)
    rng = random.Random(6327)
    selected = []
    for fmt, count in (("V",10),("Z",10),("В",5)):
        for heat in rng.sample(sorted(groups[fmt]),count):
            selected.append(rng.choice(sorted(groups[fmt][heat],key=lambda r:r["filename"])))
    rng.shuffle(selected)
    # Отдельная серия. Оцениваем концентрацию ярких штрихов вдали от границ.
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    used = {r["ref_heat"] for r in selected}
    images = next(ROOT.parent.glob("Проект*"))
    extra = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))
    for fmt in ("V","Z"):
        ranked = []
        for heat in sorted(set(groups[fmt])-used):
            for r in rng.sample(groups[fmt][heat], min(3,len(groups[fmt][heat]))):
                gray = cv2.imdecode(np.fromfile(images/r["filename"],np.uint8),0)
                marks = cv2.morphologyEx(gray[:,145:-75],cv2.MORPH_TOPHAT,kernel)>65
                central = marks[40:-40].sum()
                edge = marks.sum()-central
                ranked.append((float(central)/(100+float(edge)),r))
        for _,r in sorted(ranked,key=lambda p:-p[0]):
            if r["ref_heat"] not in used:
                extra.append(r)
                used.add(r["ref_heat"])
            if sum(v["marking_format"]==fmt for v in extra)>=6:
                break
    assert len(extra)==12
    rng.shuffle(extra)
    selected.extend(extra)
    return {f"{i:02}":r for i,r in enumerate(selected,1)}


def stage():
    images = next(ROOT.parent.glob("Проект*"))
    for key,r in sample().items():
        dst = ROOT/".venv"/f"blind-r2-{key}.jpg"
        data = (images/r["filename"]).read_bytes()
        if dst.exists():
            if dst.read_bytes() != data:
                raise ValueError(f"Другая копия {key}")
        else:
            with dst.open("xb") as f:
                f.write(data)
    print("Копии готовы, исходные имена скрыты.")


def reveal():
    data = table(REPORTS/"round2-observations.csv")
    selection = sample()
    if [r["id"] for r in data] != list(selection):
        raise ValueError("Нужны наблюдения для всех снимков")
    totals = Counter()
    images = next(ROOT.parent.glob("Проект*"))
    for obs in data:
        if obs["year_status"] not in ("visible","absent","unknown"):
            raise ValueError(obs["id"])
        if (obs["year_status"] == "visible") != (len(obs["seen_year"]) == 4 and obs["seen_year"].isdigit()):
            raise ValueError(obs["id"])
        ref = selection[obs["id"]]
        photo = (ROOT/".venv"/f"blind-r2-{obs['id']}.jpg").read_bytes()
        assert photo == (images/ref["filename"]).read_bytes()
        obs.update(ref,sha256=hashlib.sha256(photo).hexdigest())
        totals[obs["marking_format"],obs["year_status"]] += 1
    assert len({r["ref_heat"] for r in data}) == len(data)
    path = REPORTS/"round2-year-audit.csv"
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["stage","reveal"])
    (stage if parser.parse_args().step == "stage" else reveal)()

