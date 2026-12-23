import pytest


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_training_recurrence(device):
    mx = pytest.importorskip("mlx.core")
    with mx.stream(getattr(mx,device)):
        check_recurrence(device)


def check_recurrence(device):
    mx = pytest.importorskip("mlx.core")
    from experiments.gate4.hybrid import chunked
    from mlx_lm.models.gated_delta import gated_delta_ops
    mx.random.seed(9)
    q,k,v = [mx.random.normal((1,141,h,d))*.2 for h,d in ((2,16),(2,16),(4,8))]
    g,b = [mx.random.uniform(low=low,high=1,shape=(1,141,4)) for low in (.8,.1)]
    inputs = (q,k,v,g,b,mx.random.normal((1,4,8,16))*.1)
    a = gated_delta_ops(*inputs)
    z = chunked(*inputs)
    for x,y in zip(a,z):
        if device == "cpu":
            assert mx.allclose(x,y,rtol=1e-4,atol=1e-5).item()
        else:
            # M5 matrix kernels round inputs even on nominal float32 matmuls.
            assert float(mx.linalg.norm(x-y)/mx.linalg.norm(x)) < .01
    def derivative(fn):
        def loss(*args):
            out,state=fn(*args)
            return mx.sum(out**2)+mx.sum(state**2)
        return mx.grad(loss,argnums=list(range(6)))(*inputs)
    for x,y in zip(derivative(gated_delta_ops),derivative(chunked)):
        if device == "cpu":
            assert mx.allclose(x,y,rtol=2e-4,atol=2e-5).item()
        else:
            # M5 matrix kernels round inputs even on nominal float32 matmuls.
            assert float(mx.linalg.norm(x-y)/mx.linalg.norm(x)) < .01
