"""Differentiable chunked scalar gated delta recurrence for MLX training only."""
import mlx.core as mx


def chunked(q,k,v,g,beta,state=None,mask=None,chunk=64):
    """Unroll strictly lower triangular interactions inside each block in float32."""
    if mask is not None or g.ndim != 3 or chunk <= 0 or chunk & (chunk-1):
        raise ValueError("Only unpadded scalar gates and power-of-two chunks supported")
    B,T,H,D = q.shape
    V,F = v.shape[-2:]
    N = (T+chunk-1)//chunk
    pad = N*chunk-T
    dtype = q.dtype
    if state is None:
        state = mx.zeros((B,V,F,D))
    def blocks(x):
        if x.shape[2]!=V:
            x = mx.repeat(x,V//H,axis=2)
        x = mx.pad(x.astype(mx.float32),[(0,0),(0,pad),(0,0),(0,0)])
        return x.reshape(B,N,chunk,V,-1).transpose(1,0,3,2,4)
    q,k,v,b = map(blocks,(q,k,v,beta[...,None]))
    # Decay entries are products of subsequent gates, excluding the source step.
    log_g = blocks(mx.log(mx.maximum(g.astype(mx.float32),1e-30))[...,None])
    prefix = mx.cumsum(log_g,axis=-2)
    index = mx.arange(chunk)
    lower = index[:,None]>index[None,:]
    decay = mx.exp(mx.minimum(prefix-prefix.swapaxes(-1,-2),0.0))
    decay = mx.where(index[:,None]>=index[None,:],decay,0.0)
    kt = k.swapaxes(-1,-2)
    power = mx.where(lower,-b*decay*(k@kt),0.0)
    # Triangular block substitution avoids huge cancelling powers for
    # long runs of nearly collinear keys. Invert diagonal blocks in parallel.
    inverse = mx.ones((*power.shape[:-2],chunk,1,1))
    width = 1
    while width < chunk:
        pairs = chunk//(2*width)
        idx = mx.arange(pairs)[:,None] * (2*width) + mx.arange(width)[None,:]
        c = power[...,idx[:,:,None]+width,idx[:,None,:]]
        a = inverse[...,::2,:,:]
        d = inverse[...,1::2,:,:]
        left = mx.concatenate([a,d@(c@a)],axis=-2)
        right = mx.concatenate([mx.zeros_like(a),d],axis=-2)
        inverse = mx.concatenate([left,right],axis=-1)
        width *= 2
    inverse = mx.squeeze(inverse,axis=-3)
    transform = inverse*b.swapaxes(-1,-2)
    base = transform@v
    cross = transform@(mx.exp(prefix)*k)
    projection = (q@kt)*decay
    initial = q*mx.exp(prefix)
    last = k.swapaxes(-1,-2)*decay[...,-1:,:]
    carry = mx.exp(prefix[...,-1:,:])
    state = state.swapaxes(-1,-2)
    ys = []
    for i in range(N):
        updates = base[i]-cross[i]@state
        ys.append(initial[i]@state + projection[i]@updates)
        state = carry[i]*state + last[i]@updates
    outputs = mx.concatenate(ys,axis=2).swapaxes(1,2)[:,:T]
    return outputs.astype(dtype),state.swapaxes(-1,-2)


def enable_training():
    # The installed MLX-LM reference implementation loops over every token during
    # differentiation. Keep its native Metal inference kernel unchanged.
    import mlx_lm.models.gated_delta as gd
    gd.gated_delta_ops = chunked
