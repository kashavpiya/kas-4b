import json
import numpy as np

from experiments.phase14.design import expand,messages,REPEAT,LAST_MAP_NOTE
from experiments.phase14.report import interval,compare


def test_unicode_and_literal_layout():
    item = dict(id="sample",expected={"q":"C"},questions={"q":dict(
        instructions="Which symbol is π?",criteria=dict(A="α",B="β",C="π",D="δ"))})
    rows = expand([item])
    for row in rows:
        text = messages(row)[1]["content"]
        assert "π" in text
        parts = text.removesuffix(LAST_MAP_NOTE).split(REPEAT)
        assert len(parts)==(2 if row["mode"]=="repeated" else 1)
        for part in parts:
            assert json.loads(part)["options"]["C"]=="π"
            assert part.count("\n")== (5 if row["layout"]=="lines" else 0)


def test_bootstrap_preserves_paired_seeds():
    delta = np.zeros((3,128))
    delta[0],delta[1] = 1,-1
    assert interval(delta)==[0.,0.]


def test_first_later_and_switch_counts():
    first = np.arange(128)<30
    acc = np.zeros((3,2,128))
    acc[:,1,first]=1
    acc[:,0,~first]=1
    result=compare(acc,np.ones_like(acc),np.ones_like(acc),first)["lines_minus_inline"]
    assert result["first"]["mean"]==1 and result["later"]["mean"]==-1
    assert result["repairs"]==90 and result["regressions"]==294
