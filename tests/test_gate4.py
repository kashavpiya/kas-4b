import tempfile
from pathlib import Path
import pytest


def test_resume_and_reset(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from experiments.gate4 import run
    config = ModelArgs.from_dict(dict(model_type="qwen3", hidden_size=64, intermediate_size=128,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=32,
        vocab_size=128,rope_theta=10000,rms_norm_eps=1e-6,max_position_embeddings=2048,tie_word_embeddings=True))
    model = Model(config)
    model.freeze()
    run.linear_to_lora_layers(model,1,run.CONFIG["lora_parameters"])
    init = dict(run.tree_flatten(model.trainable_parameters()))
    assert len(init)==4
    head = model.model.embed_tokens.weight[:3]
    data = [([1,2,3],0,3,False)]*32
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(run,"OUT",Path(tmp))
        run.fit("one",model,head,data,init)
        expected = run.checksum(Path(tmp)/"one/adapters.safetensors")
        run.fit("two",model,head,data,init)
        assert expected == run.checksum(Path(tmp)/"two/adapters.safetensors")
        (Path(tmp)/"one/adapters.safetensors").unlink()
        run.fit("one",model,head,data,init)
        assert expected == run.checksum(Path(tmp)/"one/adapters.safetensors")


def test_paired_report():
    from experiments.gate4.report import compare
    a = [dict(id=str(i), n=3, gold=0, old=1, e=i, r=i, o=0, k=0, stale=0,
              pp_r=0.01, nll_e=0.5, nll_r=0.5) for i in (0,1)]
    b = [dict(r, e=1) for r in a]
    report = compare(a,b)
    assert report["e"]["fixes"] == 1 and report["e"]["delta"] == .5
    assert report["r"]["ci95"] == [0,0]
    with pytest.raises(ValueError):
        compare(a,b[::-1])


def test_seed_average_keeps_question_pairing():
    from experiments.gate4.replication import effect
    a = [[0,1],[1,0],[1,0]]
    b = [[1,0],[0,1],[1,0]]
    assert effect(a,b)["question_ci95"]==[0,0]
    with pytest.raises(ValueError):
        effect(a,b[:2])
