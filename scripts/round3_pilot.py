"""Изолированный пилот. Изменяем только выбранные столбцы последнего слоя CTC."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"

import itertools
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import rapidocr_onnxruntime as rapid

if __package__:
    from .round3_labels import ARCHIVE, OUT, prepare, sha, summary
    from .round3_onnx import extract
else:
    from round3_labels import ARCHIVE, OUT, prepare, sha, summary
    from round3_onnx import extract

HASH = "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"
EPOCHS = 8
LR = .0015


def ctc(logp,target):
    # Прямой и обратный проходы для непустой строки. Ноль обозначает пропуск.
    T,C = logp.shape
    seq = np.zeros(2*len(target)+1,dtype=int)
    seq[1::2] = target
    emissions = logp[:,seq]
    jumps = (seq[2:]!=0) & (seq[2:]!=seq[:-2])
    f = np.full_like(emissions,-np.inf)
    f[0,:2] = emissions[0,:2]
    for i in range(1,T):
        v = f[i-1]
        a = v.copy()
        a[1:] = np.logaddexp(a[1:],v[:-1])
        a[2:] = np.logaddexp(a[2:],np.where(jumps,v[:-2],-np.inf))
        f[i] = a+emissions[i]
    z = np.logaddexp(*f[-1,-2:])
    if not np.isfinite(z):
        raise ValueError("Нет допустимого выравнивания")
    b = np.full_like(f,-np.inf)
    b[-1,-2:] = 0
    for i in range(T-2,-1,-1):
        v = b[i+1]+emissions[i+1]
        b[i] = v
        b[i,:-1] = np.logaddexp(b[i,:-1],v[1:])
        b[i,:-2] = np.logaddexp(b[i,:-2],np.where(jumps,v[2:],-np.inf))
    post = np.exp(f+b-z)
    if not np.allclose(post.sum(axis=1),1,atol=1e-6):
        raise ArithmeticError("Нарушена нормировка CTC")
    grad = np.exp(logp)
    for i,c in enumerate(seq):
        grad[:,c] -= post[:,i]
    return -z,grad


def distance(a,b):
    v = list(range(len(b)+1))
    for ch in a:
        u=[v[0]+1]
        for j,c in enumerate(b):
            u.append(min(u[-1]+1,v[j+1]+1,v[j]+int(ch!=c)))
        v=u
    return v[-1]


def decode(ids,chars):
    return "".join(chars[k] for k,_ in itertools.groupby(ids) if k).replace("B","В")


class Head:
    def __init__(self):
        self.path = Path(rapid.__file__).parent/"models/ch_PP-OCRv4_rec_infer.onnx"
        data = self.path.read_bytes()
        if sha(data)!=HASH:
            raise ValueError("Иные веса")
        self.rec = rapid.RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1).text_rec
        self.chars = self.rec.postprocess_op.character
        model,w,b = extract(data)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model,opts,providers=["CPUExecutionProvider"])
        self.indices = [0]+[self.chars.index(c) for c in "0123456789BVZ- "]
        self.symbols = [self.chars[i] for i in self.indices]
        self.base = np.vstack([w,b])[...,self.indices].astype(float)
        self.max_diff = 0.

    def features(self,png,k):
        gray = cv2.imdecode(np.frombuffer(png,np.uint8),0)
        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        image = cv2.cvtColor(cv2.dilate(gray,brush),cv2.COLOR_GRAY2BGR)
        h,w = image.shape[:2]
        norm = self.rec.resize_norm_img(image,max(w/h,320/48))[None]
        original,x = self.session.run(None,{self.session.get_inputs()[0].name:norm})
        reference = self.rec.session(norm)[0]
        np.testing.assert_allclose(original,reference,atol=1e-5,rtol=1e-4)
        prob = original[0].astype(float)
        x = np.column_stack([x[0],np.ones(len(x[0]))])
        # Неизменные классы сворачиваем в одну массу для градиента.
        # При декодировании сохраняем реальный лучший символ из всех 6625.
        logits = x @ self.base
        offsets = (logits - np.log(np.maximum(prob[:,self.indices],1e-300)))
        anchor = np.argmax(logits,axis=1)
        scale = offsets[np.arange(len(x)),anchor]
        prob[:,self.indices] = 0
        other = prob.argmax(axis=1)
        mass = np.log(np.maximum(prob.sum(axis=1),1e-300))+scale
        maximum = np.log(np.maximum(prob.max(axis=1),1e-300))+scale
        item = x,mass,maximum,other
        raw = decode(reference[0].argmax(axis=1),self.chars)
        if self.predict(item,self.base)!=raw:
            raise ValueError("Расхождение с исходной сетью")
        diff = abs(np.exp(self.logp(item,self.base)) - reference[0][:,self.indices]).max()
        self.max_diff=max(self.max_diff,float(diff))
        if diff>2e-5:
            raise ValueError(diff)
        return item

    def logp(self,item,weight):
        x,mass,_,_ = item
        z = x @ weight
        return z - np.logaddexp(np.logaddexp.reduce(z,axis=1),mass)[:,None]

    def predict(self,item,weight):
        x,_,maximum,other = item
        z = x @ weight
        ids = np.where(z.max(axis=1)>maximum,np.array(self.indices)[z.argmax(axis=1)],other)
        return decode(ids,self.chars)


def fit(head,training):
    weights = head.base.copy()
    mean = var = 0.
    losses = []
    for step in range(1,EPOCHS+1):
        total = 0.
        gradient = np.zeros_like(weights)
        for item,labels in training:
            loss,grad = ctc(head.logp(item,weights),labels)
            total += loss/len(labels)
            gradient += item[0].T @ grad /len(labels)
        losses.append(total/len(training))
        gradient /= len(training)
        mean = .9*mean+.1*gradient
        var = .999*var+.001*gradient**2
        weights -= LR*(mean/(1-.9**step))/(np.sqrt(var/(1-.999**step))+1e-8)
    return weights,losses


def metrics(rows,key):
    n = len(rows)
    length = sum(len(r["label"]) for r in rows)
    edits = sum(distance(r["label"],r[key]) for r in rows)
    return dict(n=n,exact=sum(r["label"]==r[key] for r in rows),edits=edits,length=length,
                cer=edits/length,empty=sum(not r[key] for r in rows))


def main():
    cv2.setNumThreads(1)
    rows = prepare()
    balance = summary(rows)
    head = Head()
    training = []
    items = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for r in rows:
            if r["part"]!="fit":
                continue
            png = archive.read(r["id"]+".png")
            y = [head.symbols.index(c) for c in r["label"].replace("В","B")]
            for k in (3,5):
                item = head.features(png,k)
                training.append((item,y))
                if k==3:
                    items[r["id"]] = item
        tuned,losses = fit(head,training)
        # Повторный запуск не перезаписывает экспериментальные веса.
        key = sha(tuned.tobytes())[:16]
        path = OUT/f"round3-head-{key}.npz"
        if not path.exists():
            with path.open("xb") as file:
                np.savez(file,weight=tuned,indices=head.indices,source=HASH)
        with np.load(path,allow_pickle=False) as pack:
            np.testing.assert_array_equal(tuned,pack["weight"])
            tuned = pack["weight"]
        predictions=[]
        for r in rows:
            if not r["label"]:
                continue
            if r["part"]=="check":
                items[r["id"]] = head.features(archive.read(r["id"]+".png"),3)
            item = items[r["id"]]
            predictions.append(dict(id=r["id"],part=r["part"],label=r["label"],format=r["format"],
                                    before=head.predict(item,head.base),after=head.predict(item,tuned)))
    assert sha(head.path.read_bytes())==HASH
    result = dict(epochs=EPOCHS,lr=LR,losses=losses,source=HASH,checkpoint=path.name,
                  balance=balance,alphabet=head.symbols,indices=head.indices,max_diff=head.max_diff,
                  n_classes=len(head.chars),predictions=predictions)
    for part in ("fit","check"):
        result[part]={}
        for fmt in ("all","В","V","Z"):
            subset = [r for r in predictions if r["part"]==part and fmt in ("all",r["format"])]
            result[part][fmt]={k:metrics(subset,k) for k in ("before","after")}
        print(part,result[part],flush=True)
    (OUT/"round3-pilot.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),"utf8")


if __name__=="__main__":
    main()

