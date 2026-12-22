import json
import pytest
from scripts import acceptance_rules as rules


def test_freeze_check(tmp_path, monkeypatch):
    lock = tmp_path/"version.json"
    monkeypatch.setattr(rules,"LOCK",lock)
    monkeypatch.setattr(rules,"manifest",lambda: {"version":"1"})
    with pytest.raises(SystemExit):
        rules.check_lock()
    lock.write_text(json.dumps({"version":"1"}))
    rules.check_lock()
    lock.write_text(json.dumps({"version":"2"}))
    with pytest.raises(SystemExit):
        rules.check_lock()


def test_expert_coverage(tmp_path):
    path = tmp_path/"marks.csv"
    header = "filename,heat_readability,sheet_readability\n"
    path.write_text(header+"A,readable,readable\nB,partial,readable\n")
    assert rules.labels_for(["A","B"],path) == {"A":True, "B":False}
    with pytest.raises(ValueError):
        rules.labels_for(["A","B","C"],path)
    path.write_text(header+"A,readable,readable\nA,readable,readable\n")
    with pytest.raises(ValueError):
        rules.labels_for(["A"],path)


def test_acceptance_limits_inclusive():
    def score(group):
        assert len(group)==20
        return dict(correct=[14,14,12],edits=10,length=100,confident=1)
    records = [dict(filename=i,elapsed=5,status="partial" if 20<=i<24 else "ok") for i in range(25)]
    labels = {i:i<20 for i in range(25)}
    result = rules.summarize(records,labels,score)
    assert len(result["passed"])==7 and all(result["passed"].values())
    records[0]["elapsed"]=5.01
    records[22]["status"]="ok"
    checks = rules.summarize(records,labels,score)["passed"]
    assert not checks["review"] and not checks["seconds"]


def test_empty_subgroups_are_not_passing():
    assert set(rules.summarize([],{},None)["passed"].values()) == {None}

