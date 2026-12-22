"""Парные метрики. Экспертные оценки не выводятся из самих предсказаний."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from statistics import mean, median

from round1 import OUT, ROOT, choose
from evaluate import levenshtein
from src.app import FIELD_THRESHOLDS
from src.fragments import fragment_fields

KEYS = ("heat", "sheet")


def read_batch(mode, directory):
    path = directory / f"round1-{mode}.jsonl"
    batch = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    expected = choose(mode)
    if len(batch) != len(expected) or len({r["version"] for r in batch}) != 1:
        raise ValueError(f"Неполный прогон или разные версии в {path}")
    for r, ref in zip(batch, expected):
        if any(r[k] != v for k, v in ref.items()):
            raise ValueError("Различаются эталоны или порядок обработки")
    return batch


def final_fields(record):
    # Все три аргумента были сохранены после повторного чтения строк.
    first = record["after"]
    h, s = fragment_fields(first["text"], first["heat"], first["sheet"])
    result = dict(first, heat=h, sheet=s)
    for k in KEYS:
        if result[k] != first[k]:
            assert not first[k] and first["needs_review"][k]
            assert first["field_confidence"][k] == 0 and first["status"] == "partial"
    return result


def canon(value):
    return value.replace("B", "В")


def score(batch, stage):
    counts = Counter(n=len(batch))
    for row in batch:
        prediction = row[stage]
        matches = {}
        for k in KEYS:
            value = canon(prediction[k])
            ref = canon(row["ref_"+k])
            matches[k] = value == ref
            counts[k] += matches[k]
            counts["empty_"+k] += not value
            counts["edits"] += levenshtein(ref, value)
            counts["length"] += len(ref)
            counts["unflagged"] += not prediction["needs_review"][k]
            counts["wrong_unflagged"] += not matches[k] and not prediction["needs_review"][k]
        code = canon(prediction["heat"]).split("-")[-1] == canon(row["ref_heat"]).split("-")[-1]
        both = all(matches.values())
        counts["code"] += code
        counts["code_and_sheet"] += code and matches["sheet"]
        counts["both"] += both
        counts["empty_both"] += not prediction["heat"] and not prediction["sheet"]
        counts["review"] += prediction["status"] != "ok"
        counts["refusal"] += prediction["status"] == "not_recognized"
        counts["wrong_ok"] += prediction["status"] == "ok" and not both
        counts["correct_ok"] += prediction["status"] == "ok" and both
    return dict(counts, cer=counts["edits"]/counts["length"])


def changed(row):
    changes = {}
    for k in KEYS:
        prev, cur = row["before"][k], row["final"][k]
        if prev == cur:
            continue
        assert not prev and row["final"]["needs_review"][k]
        if k == "heat" and "-" not in cur:
            flag = "code" if canon(cur) == canon(row["ref_heat"].split("-")[-1]) else "wrong_code"
        else:
            flag = "match" if canon(cur) == canon(row["ref_"+k]) else "wrong"
        changes[k] = flag
    return changes


def diagnostics(batch):
    votes = Counter()
    for r in batch:
        for k, options in r["variants"].items():
            if not options:
                continue
            assert not r["before"][k]
            first = canon(options[0][0])
            ref = canon(r["ref_"+k])
            exact = first == ref or (k == "heat" and first == ref.split("-")[-1])
            votes[k+"_first_"+("right" if exact else "wrong")] += 1
            if r["after"][k]:
                chosen = canon(r["after"][k])
                exact = chosen == ref or (k == "heat" and chosen == ref.split("-")[-1])
                votes[k+"_vote_"+("right" if exact else "wrong")] += 1
            else:
                votes[k+"_abstain"] += 1
    angles = Counter()
    for r in batch:
        a = r["after"]["angle"]
        angles[str(a) if a in (0,90,270) else "slanted"] += 1
    return dict(votes=votes,angles=angles,no_regions=sum(not r["after"]["regions"] for r in batch))


def summarize(batch):
    for r in batch:
        r["final"] = final_fields(r)
        r["changes"] = changed(r)
    groups = {"all": batch, **{f: [r for r in batch if r["marking_format"] == f] for f in "ВVZ"}}
    return {
        "inference_version": batch[0]["version"],
        "diagnostics": diagnostics(batch),
        "scores": {name: {s: score(data, s) for s in ("before", "after", "final")}
                   for name, data in groups.items()},
        "by_heat": {h:score([r for r in batch if r["ref_heat"] == h],"final")
                    for h in sorted({r["ref_heat"] for r in batch})},
        "changed": Counter(k+"_"+v for r in batch for k,v in r["changes"].items()),
        "changed_frames": sum(bool(r["changes"]) for r in batch),
        "seconds": mean(r["seconds"] for r in batch),
        "ocr_before_seconds": mean(r["base_seconds"] for r in batch),
        "unflagged_errors": [
            [r["filename"], k, r["final"][k], r["ref_"+k]] for r in batch for k in KEYS
            if not r["final"]["needs_review"][k] and canon(r["final"][k]) != canon(r["ref_"+k])
        ]
    }


def export(batch, path):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename","ref_heat","ref_sheet","before_heat","before_sheet",
                         "retry_heat","retry_sheet","heat","sheet","review_heat","review_sheet",
                         "status","heat_change","sheet_change","ocr_text"])
        for r in batch:
            final = r["final"]
            writer.writerow([r["filename"],r["ref_heat"],r["ref_sheet"],
                             *(r[s][k] for s in ("before","after","final") for k in KEYS),
                             *(final["needs_review"][k] for k in KEYS),final["status"],
                             *(r["changes"].get(k,"") for k in KEYS),final["text"]])


def error_queue(batch, path):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename","split","ref_heat","ref_sheet","heat","sheet","reason"])
        for r in batch:
            final = r["final"]
            unflagged = any(not final["needs_review"][k] and canon(final[k]) != canon(r["ref_"+k])
                            for k in KEYS)
            if unflagged or any(v.startswith("wrong") for v in r["changes"].values()):
                writer.writerow([r["filename"],r["split"],r["ref_heat"],r["ref_sheet"],final["heat"],
                                 final["sheet"],"Без отметки поля" if unflagged else "Новая спорная подсказка"])


def main(directory):
    version = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT/"src").glob("*.py")))).hexdigest()
    stats = dict(thresholds=FIELD_THRESHOLDS, final_version=version, expert=None)
    valid = {}
    for mode in ("validation","train"):
        batch = read_batch(mode, directory)
        stats[mode] = summarize(batch)
        if mode == "validation":
            error_queue(batch, directory/"round1-errors.csv")
            valid = {r["filename"]:r["final"] for r in batch}
        export(batch, directory/f"round1-{mode}-fields.csv")
        print(mode, stats[mode]["scores"]["all"],stats[mode]["changed"])
    assert stats["validation"]["inference_version"] == stats["train"]["inference_version"]
    cpu = read_batch("cpu", directory)
    assert cpu[0]["version"] == version
    for r in cpu:
        for k in ("heat","sheet","status","text","needs_review"):
            assert valid[r["filename"]][k] == r["after"][k], (r["filename"],k)
    times = [r["seconds"] for r in cpu]
    stats["cpu"] = dict(n=len(cpu),mean=mean(times),median=median(times),maximum=max(times),
                        times=times, passed=mean(times)<=5)
    print(stats["cpu"])
    (directory/"round1-metrics.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),"utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=".")
    main(OUT / parser.parse_args().folder)