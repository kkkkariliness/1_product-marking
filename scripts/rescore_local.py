"""Пересчёт по сохранённому тексту без повторного распознавания."""
import csv
import json
from local_probe import rows
from local_validation import metrics, reports
from src.supplements import supplements
from src.app import FIELD_THRESHOLDS


def apply_fields(r):
    row = r.copy()
    heat, sheet = supplements(row["ocr_text"].replace(" | ", "\n"),row["heat"],row["sheet"])
    for key, value in (("heat",heat),("sheet",sheet)):
        if value != row[key]:
            row[key] = value
            row[key+"_score"] = "0.0"
    if row["status"] != "not_recognized":
        row["status"] = "ok" if all(float(row[k+"_score"])>=v for k,v in FIELD_THRESHOLDS.items()) else "partial"
    return row


def main():
    before = rows(reports/"validation-all.csv")
    if len(before)!=437 or len({r["filename"] for r in before if r["split"]=="validation"})!=437:
        raise SystemExit("Требуются все 437 кадров валидации.")
    after = list(map(apply_fields,before))
    base = json.loads((reports/"validation-all.json").read_text("utf8"))
    stats = {"thresholds":FIELD_THRESHOLDS, "original_threshold":base["threshold"], "original_fields":base["all"], "adjusted":metrics(after)}
    for fmt in ("В","V","Z"):
        group = [r for r in after if r["marking_format"]==fmt]
        stats[fmt] = metrics(group)
        stats[fmt]["code_only"] = sum(bool(r["heat"]) and r["heat"].split("-")[-1]==r["ref_heat"].split("-")[-1] for r in group)
    for t in (.7,.75,.8,.85,.9,.925,.94,.95,.96,.97,.98,.99):
        accepted = [(r,k) for r in after for k in ("heat","sheet") if r[k] and float(r[k+"_score"])>=t]
        wrong = sum(r[k].replace("B","В")!=r["ref_"+k].replace("B","В") for r,k in accepted)
        pairs = [r for r in after if min(float(r[k+"_score"]) for k in ("heat","sheet")) >= t]
        stats[str(t)] = dict(accepted=len(accepted), wrong=wrong, pairs=len(pairs),
                             wrong_pairs=sum(any(r[k]!=r["ref_"+k] for k in ("heat","sheet")) for r in pairs))
    for ht in (.94,.95,.96,.97,.98):
        for st in (.95,.97,.975,.98):
            thresholds = {"heat":ht,"sheet":st}
            accepted = [(r,k) for r in after for k,t in thresholds.items() if r[k] and float(r[k+"_score"])>=t]
            pairs = [r for r in after if all(float(r[k+"_score"])>=t for k,t in thresholds.items())]
            stats[f"{ht}/{st}"] = dict(accepted=len(accepted),
                wrong=sum(r[k].replace("B","В")!=r["ref_"+k].replace("B","В") for r,k in accepted),
                pairs=len(pairs),wrong_pairs=sum(any(r[k]!=r["ref_"+k] for k in thresholds) for r in pairs))
    with (reports/"validation-adjusted.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=after[0])
        writer.writeheader()
        writer.writerows(after)
    result = json.dumps(stats,ensure_ascii=False,indent=2)
    (reports/"validation-adjusted.json").write_text(result,"utf8")
    print(result)


if __name__=="__main__":
    main()
