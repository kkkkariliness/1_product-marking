"""Парное сравнение с общим первым проходом. Только train и validation."""
import argparse
import hashlib
import io
import json
import random
import time

from local_probe import ROOT, rows
from src.local_ocr import LocalOCR
from src.app import create_app

OUT = ROOT / "reports"


def choose(mode):
    refs = rows(ROOT/"data/tz1/references.csv")
    valid = [r for r in refs if r["split"]=="validation"]
    if mode=="validation":
        assert len(valid)==len({r["filename"] for r in valid})==437
        return random.Random(72).sample(valid,len(valid))
    if mode=="cpu":
        names = [r["filename"] for r in rows(OUT/"control-ten.csv")]
        assert len(set(names))==len(names)==10
        return [{r["filename"]:r for r in valid}[n] for n in names]
    if mode=="train":
        return [r for f in "ВVZ" for r in random.Random(72).sample(
            [x for x in refs if x["split"]=="train" and x["marking_format"]==f],10)]
    raise ValueError(mode)


def main(mode, directory):
    selection = choose(mode)
    directory.mkdir(exist_ok=True)
    path = directory/f"round1-{mode}.jsonl"
    version = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT/"src").glob("*.py")))).hexdigest()
    prior = [json.loads(s) for s in path.read_text("utf8").splitlines()] if path.exists() else []
    if any(r["version"]!=version or r["filename"]!=selection[i]["filename"] for i,r in enumerate(prior)):
        raise ValueError("Изменилась версия или очередь. Сохраните новый прогон отдельно.")
    if mode=="cpu" and prior:
        raise ValueError("Для замера нужен непрерывный запуск.")
    images = next(ROOT.parent.glob("Проект*"))
    ocr = LocalOCR()
    def recognize(image):
        nonlocal base, options
        base, result, options = ocr.compare(image)
        return result
    base = options = None
    # В парном прогоне последний разбор выполняется в round1_metrics.py.
    current = create_app(recognize, complete_fragments=(mode=="cpu")).test_client()
    original = create_app(lambda _:base, complete_fragments=False).test_client()
    def post(client, payload):
        r = client.post("/recognize",data={"image":(io.BytesIO(payload),"input.jpg")})
        if r.status_code!=200:
            raise RuntimeError(r.status_code)
        data = r.get_json()
        return {k:data[k] for k in ("heat","sheet","text","field_confidence","needs_review","angle","status","regions")}
    with path.open("a",encoding="utf8") as file:
        for i,ref in enumerate(selection[len(prior):],len(prior)+1):
            payload = (images/ref["filename"]).read_bytes()
            start = time.perf_counter()
            after = post(current,payload)
            elapsed = time.perf_counter()-start
            before = post(original,payload) if mode!="cpu" else None
            row = dict(ref,version=version,before=before,after=after,seconds=round(elapsed,4),
                       base_seconds=round(base.elapsed_seconds,4),variants=options)
            print(json.dumps(row,ensure_ascii=False),file=file,flush=True)
            if i%25==0 or i==len(selection) or i==1:
                print(mode,i,len(selection),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("validation","train","cpu"))
    parser.add_argument("--folder", default=".")
    args = parser.parse_args()
    main(args.mode, OUT/args.folder)
