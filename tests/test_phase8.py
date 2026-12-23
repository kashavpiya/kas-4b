import numpy as np
from experiments.phase8.report import paired_ci, arrays
from experiments.phase7.generate import generate


def test_interval_averages_seeds_before_resampling():
    effects = np.zeros((3,4,32))
    effects[0]=1
    effects[1]=-1
    assert paired_ci(effects)==[0.,0.]
    effects[2,0]=1
    np.testing.assert_allclose(paired_ci(effects),[1/12,1/12])


def test_grouped_accuracy_requires_both_in_shuffled_pairs():
    rows = generate()["dev"]
    for domain,n in [("test",312),("commonsense_qa",128)]:
        rows.extend(dict(domain=domain,id=f"{domain}-{i}",questions={"q":{"criteria":{"A":"a","B":"b"}}},
                         expected={"q":"A"}) for i in range(n))
    scores = []
    for r in rows:
        keys = list(r["questions"]["q"]["criteria"])
        gold = keys.index(r["expected"]["q"])
        wrong = r["domain"]=="phase7" and r["id"].endswith("-1")
        pred = (gold+int(wrong))%len(keys)
        probs = [float(i==pred) for i in range(len(keys))]
        scores.append(dict(id=r["id"],gold=gold,pred=pred,probs=probs))
    result = arrays(scores,rows)
    assert result["ordinary"].mean()==1
    assert result["both"].mean()==result["changed"].mean()==0
