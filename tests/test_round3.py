from itertools import product,groupby
import numpy as np
import pytest
from scripts.round3_pilot import ctc, decode, distance
from scripts.round3_labels import prepare, queue, summary
from scripts.round3_onnx import fields, block, varint


def test_model_fields():
    vals = [b"a",b"b"*256,b"c"*20000]
    assert [v for k,v,_ in fields(b"".join(block(12,v) for v in vals))]==vals


@pytest.mark.parametrize("target",[[1],[1,1],[1,2],[2,1,2]])
def test_ctc_enumeration_and_gradient(target):
    logits = np.random.default_rng(42).standard_normal((5,4))
    # Четвёртый класс заморожен, он всё равно участвует в нормировке.
    def logp(x):
        return (x - np.logaddexp.reduce(x,axis=1)[:,None])[:,:3]
    lp = logp(logits)
    loss,gradient = ctc(lp,target)
    p = sum(np.exp(sum(lp[t,c] for t,c in enumerate(seq)))
            for seq in product(range(3),repeat=5)
            if [x for x,_ in groupby(seq) if x]==target)
    assert loss==pytest.approx(-np.log(p))
    for ix in np.ndindex(gradient.shape):
        delta = np.zeros_like(logits)
        delta[ix]=1e-5
        a = ctc(logp(logits+delta),target)[0]
        b = ctc(logp(logits-delta),target)[0]
        assert gradient[ix]==pytest.approx((a-b)/2e-5,abs=1e-7)


def test_decoding():
    assert decode([1,1,0,1,2,2,0,3],["","0","B","-"])=="00В-"
    assert distance("00В-","0В-")==1


def test_experiment_scope():
    rows = prepare()
    assert len({r["id"] for r in rows})==308
    assert all(r["split"]=="train" and not r["expert"] for r in rows)
    assert all(r["first"]==r["second"]==r["label"] for r in rows if r["label"])
    assert all(bool(r["label"])==(i<38) for i,r in enumerate(queue(rows)))
    info = summary(rows)
    assert [info["parts"][k]["n"] for k in ("fit","check")]==[29,9]
    for key in ("heat_group","source","label","sha256"):
        assert not {r[key] for r in rows if r["part"]=="fit"} & {r[key] for r in rows if r["part"]=="check"}

