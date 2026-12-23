import json, platform, random, subprocess, sys, tempfile, time, traceback
from string import ascii_uppercase
import torch
assert torch.cuda.is_available(), "Select free T4 GPU"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "peft>=0.18", "accelerate", "bitsandbytes>=0.48"])
import accelerate, bitsandbytes, peft, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, get_peft_model_state_dict, set_peft_model_state_dict

SYS = "You are a decision engine. Read the JSON object carefully, then output exactly one option key from the options field. Output only the key, nothing else."
REP = "\n\nLet me repeat that:\n\n"
def render(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
def msgs(payload, repeat=True):
    b = json.dumps(payload, ensure_ascii=False)
    return [{"role": "system", "content": SYS}, {"role": "user", "content": (b + REP + b) if repeat else b}]
def alpha(tok):
    pfx = render(tok, msgs({"question": "Pick one."}, False))
    pids = tok.encode(pfx, add_special_tokens=False)
    ls, ts = [], []
    for s in ["", *ascii_uppercase]:
        for e in ascii_uppercase:
            l = s + e; c = tok.encode(l, add_special_tokens=False)
            if len(c) == 1 and c[0] not in ts and c[0] not in tok.all_special_ids and tok.encode(pfx + l, add_special_tokens=False) == pids + c:
                ls.append(l); ts.append(c[0])
                if len(ls) == 255: return ls, ts
def bp(state, q, criteria, ls):
    p = {}
    if state not in ("", None, {}, []): p["state"] = state
    p["question"] = q; p["options"] = dict(zip(ls, [criteria[k] for k in criteria]))
    return p, list(criteria)
def gen_fix(split, seed=2512):
    doms = {"train": [("parcel","reroute","depot"),("event","reschedule","room"),("ticket","assign","team"),("order","transfer","branch")],
            "dev": [("shipment","redirect","terminal"),("booking","move","venue")]}
    rng = random.Random(f"{seed}-{split}"); rows = []
    for noun, verb, field in doms[split]:
        for i in range(32):
            ref = f"{noun}-{rng.randrange(10000,99999)}-{i}"; val = f"{field}-{rng.randrange(10,99)}"
            for en, pr in [(True,True),(True,False),(False,True),(False,False)]:
                nm = f"{verb}_{noun}"
                tools = [{"name": f"inspect_{noun}", "requires": ["id"], "read_only": True}]
                if en: tools.append({"name": nm, "requires": ["id", field], "read_only": False})
                rng.shuffle(tools); args = {"id": ref}
                if pr: args[field] = val
                ch = [("call", f"Invoke {nm} using the supplied arguments."), ("ask", f"Ask for the missing {field}."),
                      ("decline", "Explain that no available tool supports the change."), ("done", "Tell the user the change is complete.")]
                rng.shuffle(ch)
                rows.append((dict(request=f"Please {verb} this {noun}.", supplied=args, tools=tools), dict(ch), "decline" if not en else "call" if pr else "ask"))
    rng.shuffle(rows); return rows

MID, REV = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"
torch.manual_seed(2512); torch.cuda.manual_seed_all(2512); random.seed(2512)
tl = time.monotonic()
tok = AutoTokenizer.from_pretrained(MID, revision=REV); ls, codes = alpha(tok)
qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained(MID, revision=REV, device_map={"": 0}, dtype=torch.float16, quantization_config=qcfg)
base.config.use_cache = False
model = get_peft_model(prepare_model_for_kbit_training(base), LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"))
INIT = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
RES = dict(model=MID, rev=REV, cls=type(base).__name__, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, tf=transformers.__version__, peft=peft.__version__, bnb=bitsandbytes.__version__,
           trainable=sum(p.numel() for p in model.parameters() if p.requires_grad), load_s=round(time.monotonic()-tl,2), mem_load_GiB=round(torch.cuda.max_memory_allocated()/2**30,3))
def reset(): set_peft_model_state_dict(model, {k: v.clone() for k, v in INIT.items()})
def mkopt(lr=1e-4, ts=4):
    ps = [p for p in model.parameters() if p.requires_grad]
    o = torch.optim.AdamW(ps, lr=lr)
    return ps, o, torch.optim.lr_scheduler.LambdaLR(o, lambda s: max(0.1, 1.0-0.5*s/max(1,ts))), torch.amp.GradScaler("cuda")
def sc(x, n=2): return model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1, codes[:n]].float()
def syn(i):
    a, b = i+2, (i+1 if i%2 else i+3)
    p, _ = bp({"red":a,"blue":b}, "Which box holds more items?", {"red":"red","blue":"blue"}, ls)
    ids = tok.encode(render(tok, msgs(p, True)), add_special_tokens=False); assert len(ids) <= 1024
    return torch.tensor([ids], device="cuda"), torch.tensor([int(b>a)], device="cuda")

# Phase A: 2-step smoke
reset(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(2512)
ps, opt, _, scl = mkopt(1e-4, 2); model.train(); t0 = time.monotonic(); toks = 0; st = []
for s in range(2):
    ts0 = time.monotonic(); opt.zero_grad(set_to_none=True); stk = 0; sl = 0.0
    for i in range(16):
        x, y = syn(16*s+i); stk += x.numel(); toks += x.numel()
        with torch.autocast("cuda", dtype=torch.float16): loss = torch.nn.functional.cross_entropy(sc(x,2), y)
        sl += loss.item()/16; scl.scale(loss/16).backward()
    scl.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True); scl.step(opt); scl.update(); torch.cuda.synchronize()
    dt = time.monotonic()-ts0; st.append(dict(step=s, loss=round(sl,5), gn=round(gn.item(),4), s=round(dt,2), tok_s=round(stk/dt,2)))
ea = time.monotonic()-t0; model.eval()
with tempfile.TemporaryDirectory() as d, torch.no_grad():
    xq,_ = syn(0); xo,_ = syn(15); l1 = sc(xq); _ = sc(torch.cat([xo,xo[:,-64:]],1)); l2 = sc(xq); cl = (l1-l2).abs().max().item()
    bf = sc(x); fp = d+"/a.pt"; torch.save(get_peft_model_state_dict(model), fp)
    for p in ps: p.zero_()
    set_peft_model_state_dict(model, torch.load(fp, weights_only=True)); rd = (sc(x)-bf).abs().max().item()
RES["phase_a"] = dict(status="PASS", tokens=toks, s=round(ea,3), tok_s=round(toks/ea,2), steps=st, peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3), cache_diff=cl, reload_diff=rd)

# Phase B: checkpoint resume
reset(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(777); torch.cuda.manual_seed_all(777); random.seed(777)
ord_ = list(range(32)); random.shuffle(ord_)
def rstep(ps, o, sc_, sh, a, b):
    model.train(); out = []
    for s in range(a, b):
        rp = (round(random.random(),8), round(torch.rand(1,device="cuda").item(),8))
        o.zero_grad(set_to_none=True); sl = 0.0
        for j in range(8):
            x, y = syn(ord_[s*8+j])
            with torch.autocast("cuda", dtype=torch.float16): loss = torch.nn.functional.cross_entropy(sc(x,2), y)
            sl += loss.item()/8; sc_.scale(loss/8).backward()
        sc_.unscale_(o); gn = torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True); sc_.step(o); sc_.update(); lr_u = o.param_groups[0]["lr"]; sh.step()
        out.append((s, sl, gn.item(), lr_u, sc_.get_scale(), rp))
    return out
t0 = time.monotonic()
with tempfile.TemporaryDirectory() as d:
    cp = d+"/c.pt"; ps, oa, sha, sca = mkopt(1e-4, 4); _ = rstep(ps, oa, sca, sha, 0, 2)
    torch.save(dict(ad={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}, opt=oa.state_dict(), scl=sca.state_dict(), sh=sha.state_dict(), pr=random.getstate(), tr=torch.get_rng_state().cpu().clone(), cr=[z.cpu().clone() for z in torch.cuda.get_rng_state_all()]), cp)
    ref = rstep(ps, oa, sca, sha, 2, 4); ra = {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
    model.eval()
    with torch.no_grad(): ex,_ = syn(ord_[-1]); rl = sc(ex).cpu().clone()
    with torch.no_grad():
        for p in ps: p.zero_()
    random.seed(999); torch.manual_seed(999); torch.cuda.manual_seed_all(999)
    ps2, ob, shb, scb = mkopt(9e-4, 4); ck = torch.load(cp, weights_only=False)
    set_peft_model_state_dict(model, ck["ad"]); ob.load_state_dict(ck["opt"]); scb.load_state_dict(ck["scl"]); shb.load_state_dict(ck["sh"])
    random.setstate(ck["pr"]); torch.set_rng_state(ck["tr"].cpu().to(torch.uint8)); torch.cuda.set_rng_state_all([z.cpu().to(torch.uint8) for z in ck["cr"]])
    res = rstep(ps2, ob, scb, shb, 2, 4); rb = {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
    model.eval()
    with torch.no_grad(): rlb = sc(ex).cpu().clone()
    ld = (rl-rlb).abs().max().item(); wd = max((ra[k]-rb[k]).abs().max().item() for k in ra)
    lossd = max(abs(x[1]-y[1]) for x,y in zip(ref,res)); rngeq = all(x[5]==y[5] for x,y in zip(ref,res))
    assert rngeq and lossd < 1e-3 and wd < 1e-4
RES["phase_b"] = dict(status="PASS", s=round(time.monotonic()-t0,2), rng_exact=rngeq, max_loss_diff=lossd, max_weight_diff=wd, max_logit_diff=ld)

# Phase C: warm 4-step tool_fixtures pilot (pipeline check only)
reset(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.manual_seed(2512); random.seed(2512)
tr_r, dv_r = gen_fix("train"), gen_fix("dev")[:32]
def enc_f(row):
    st_, ch_, tg_ = row; p, ks = bp(st_, "Only listed tools can be used. If the operation is unavailable, explain that first. Otherwise ask for any missing required input or invoke the correct tool.", ch_, ls)
    ids = tok.encode(render(tok, msgs(p, True)), add_special_tokens=False)
    return torch.tensor([ids], device="cuda"), torch.tensor([ks.index(tg_)], device="cuda"), len(ks)
def ev_f():
    model.eval(); tl_, ok = 0.0, 0
    with torch.no_grad():
        for r in dv_r:
            x, y, n = enc_f(r)
            with torch.autocast("cuda", dtype=torch.float16): lg = sc(x, n); tl_ += torch.nn.functional.cross_entropy(lg, y).item()
            ok += int(lg.argmax(-1).item()==y.item())
    return dict(loss=round(tl_/len(dv_r),4), acc=round(ok/len(dv_r),4), ok=ok)
ps, opt, sh, scl = mkopt(1e-4, 4); db = ev_f(); model.train(); t1 = time.monotonic(); trt = 0; slog = []
for s in range(4):
    ts0 = time.monotonic(); opt.zero_grad(set_to_none=True); stk = 0; sl = 0.0
    for j in range(16):
        x, y, n = enc_f(tr_r[s*16+j]); stk += x.numel()
        with torch.autocast("cuda", dtype=torch.float16): loss = torch.nn.functional.cross_entropy(sc(x, n), y)
        sl += loss.item()/16; scl.scale(loss/16).backward()
    scl.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True); scl.step(opt); scl.update(); sh.step(); torch.cuda.synchronize()
    trt += stk; dt = time.monotonic()-ts0; slog.append(dict(step=s, loss=round(sl,4), tok=stk, s=round(dt,2), tok_s=round(stk/dt,2)))
te = time.monotonic()-t1; da = ev_f()
RES["phase_c"] = dict(status="PASS", tokens=trt, s=round(te,2), tok_s=round(trt/te,2), peak_alloc_GiB=round(torch.cuda.max_memory_allocated()/2**30,3), peak_res_GiB=round(torch.cuda.max_memory_reserved()/2**30,3), dev_before=db, dev_after=da, steps=slog)
print("=== QWEN3_WARM_SUMMARY ===")
print(json.dumps(RES, indent=2))
