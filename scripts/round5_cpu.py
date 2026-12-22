"""Сквозная проверка изменённых кадров и парный замер на десяти фото валидации."""
from round5_live import Experiment,create_app,model
from round5_cache import inputs,payload,read,choose,OUT
from round5_compare import cached
from round5_guard import guarded
from round1_cpu import sample,load
import io
import time
import json
import statistics
import argparse
import os


def run(tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dest=OUT/f"round5-cpu-{tag}.json"
    if dest.exists():
        raise FileExistsError(dest)
    data=inputs()
    cache=cached()
    controls=[r["filename"] for r in choose("cpu")]
    control=[next(i for i,(r,_,_) in enumerate(data) if r["filename"]==n) for n in controls]
    extra=[r["i"] for r in read("round5-guard.json")["changes"] if r["i"] not in control]
    model.cv2.setNumThreads(1)
    exp=Experiment()
    if exp.reader is None:raise RuntimeError(exp.failure)
    captured=[]
    def capture(image):
        base=exp.work.recognize(image)
        captured[:]=[image,base]
        return base
    original=create_app(capture).test_client()
    experiment=create_app(exp.recognize).test_client()
    def post(client,raw):
        start=time.perf_counter()
        resp=client.post("/recognize",data={"image":(io.BytesIO(raw),"input.jpg")})
        got=resp.get_json()
        seconds=time.perf_counter()-start
        assert resp.status_code==200
        return got,seconds
    def verify(client,response,expected):
        for k in ("heat","sheet","text","status","needs_review","field_confidence"):
            assert response[k]==expected[k],(k,response[k],expected[k])
        saved=client.post("/save",json={k:response[k] for k in ("receipt","heat","sheet")})
        assert saved.status_code==200
        record=json.loads(saved.data)
        assert record["recognized"]==record["final"]=={k:expected[k] for k in ("heat","sheet")}
        assert record["ocr_text"]==expected["text"] and not any(record["manually_edited"].values())
        assert record["needs_review"]==expected["needs_review"]
    results=[]
    for i in control+extra:
        ref,work,_=data[i]
        raw=payload(ref)
        expected,trace=guarded(work,cache[i]["rows"])
        if not results:
            start=sample()
        if i in control:
            # По два полных запроса на кадр, порядок чередуется.
            if len(results)%2:
                got,auto=post(experiment,raw)
                baseline,before=post(original,raw)
            else:
                baseline,before=post(original,raw)
                got,auto=post(experiment,raw)
            verify(original,baseline,work)
        else:
            before=None
            got,auto=post(experiment,raw)
        assert exp.failure is None and exp.last==trace,(i,exp.last,trace)
        verify(experiment,got,expected)
        results.append(dict(i=i,work=before,auto=auto,changes=trace))
        print(i, before, auto,len(trace),flush=True)
        if len(results)==10:
            cpu=load(start,sample())
    def aggregate(key):
        values=[r[key] for r in results[:10]]
        return dict(n=len(values),mean=statistics.mean(values),median=statistics.median(values),
                    maximum=max(values),over5=sum(x>5 for x in values))
    report=dict(work=aggregate("work"),auto=aggregate("auto"),load=cpu,
                logical_processors=os.cpu_count(),controls=control,additional=extra,results=results)
    print(report["work"],report["auto"],cpu)
    with dest.open("x",encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    run(parser.parse_args().tag)

