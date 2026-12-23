"""Check differentiable Qwen3.5 training vs native inference on real synthetic inputs."""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx.utils import tree_flatten
from experiments.gate4.hybrid import enable_training
from experiments.gate4.run import CONFIG,ROOT,alphabet
from experiments.gate4.design import schedule


def main():
    enable_training()
    mx.set_cache_limit(512<<20)
    model,tok = load(str(ROOT/"base35"),lazy=True)
    nn.quantize(model,group_size=64,bits=4,class_predicate=lambda p,m:isinstance(m,nn.Linear))
    mx.eval(model.parameters())
    assert model.language_model.args.tie_word_embeddings
    model.freeze()
    mx.random.seed(2512)
    linear_to_lora_layers(model,32,CONFIG["lora_parameters"])
    init=dict(tree_flatten(model.trainable_parameters()))
    print("parameters",sum(t.size for t in init.values()),len(init),flush=True)
    labels,codes=alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes)]
    samples=schedule(tok,labels)[1]["mixed_pq"]
    grad_checkpoint(model.layers[0])
    for ids,y,n,_ in (samples[0],max(samples,key=lambda s:len(s[0]))):
        x=mx.array([ids])
        def loss(net):
            logits=(net.model(x)[:,-1,:]@head[:n].T).astype(mx.float32)
            return nn.losses.cross_entropy(logits,mx.array([y]),reduction="mean")
        model.eval()
        native=loss(model).item()
        model.train()
        val,grad=nn.value_and_grad(model,loss)(model)
        norm=mx.sqrt(sum(mx.sum(z*z) for _,z in tree_flatten(grad))).item()
        print(len(ids),native,val.item(),norm,mx.get_peak_memory()/1e9,flush=True)
        assert 0<norm<float("inf") and abs(native-val.item())<0.2


if __name__=="__main__":
    main()
