"""Reimplementation of the team draft "Low-Rank Rotations for Quantized Speculative Decoding" (SpecDec.pdf), from the paper only.

Draft  = W4 weights + KV4 cache, with a low-rank orthogonal correction on the OUTPUT of q_proj, o_proj, gate_proj, up_proj,
         down_proj in every layer:  y <- y R,  R = I + B (O - I) B^T,  B in R^{d_out x k} orthonormal, O in SO(k), k = 96.
Verifier = W16 weights + KV8 cache (nested 4+4 QuantSpec cache).  Teacher-forced on WikiText-2; the cache is built by a
full-precision pass (shared cache, as QuantSpec's prefill/verifier do) and read at 4 / 8 bits (scripts/tf_baseline.py).
Metrics: rejection = 100 * mean TV(p_verify, q_draft) over positions; vocabulary KL = mean KL(p || q).

Step 1 (paper 3.1): per projection, verifier calibration inputs X (64 x 1024 train tokens); S = top right singular vectors of
  X (eigvecs of X^T X); B = orth([W4^T S, (W16 - W4)^T S]) (paper notation, W in R^{d_in x d_out}); O* = Procrustes solution
  of min ||(X W4 B) O - X W16 B||_F over SO(k).
Step 2 (paper 3.2): jointly train B (kept orthonormal by QR) and O = O* exp(A - A^T) (A = 0 init) on full-vocabulary
  KL(p_verify || q_draft); Adam lr 1.5e-4, betas (0.9, 0.99), 8-step warmup, cosine to 10%, grad-norm clip 1, 100 steps.

Unspecified in the paper (our choices, flags): W4 quantizer (--wq rtn_asym | rtn_sym, group 128 along d_in),
split of k between the two blocks of B (k/2 each), eval windows (--n-eval x --eval-len from the test split),
one 1024-token window per distillation step.
  python scripts/lowrank_rot.py --stage both --out results/lowrank
"""
import argparse, json, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf_baseline as tfb
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

WM = dict(mode="w16", corr=True, collect=False, vw8=False, gq=None, stop=None, skip=0)   # skip: unscored leading positions
W8Q = dict(scheme="rtn_asym", group=128)       # 8-bit verifier quantizer (--w8-quant); group 0 = per output channel


class _Stop(Exception):
    pass
TARGETS = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def quant_w4(W, scheme, group=128, bits=4):
    """W: (d_out, d_in). RTN per output row over groups of `group` input columns, `bits` bits."""
    do, di = W.shape
    x = W.float().reshape(do, di // group, group)
    if scheme == "rtn_sym":
        h = 2 ** (bits - 1)
        s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / (h - 1)
        q = (x / s).round().clamp(-h, h - 1) * s
    else:
        mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
        s = (mx - mn).clamp(min=1e-8) / (2 ** bits - 1)
        q = ((x - mn) / s).round().clamp(0, 2 ** bits - 1) * s + mn
    return q.reshape(do, di)


class QLinear(nn.Module):
    def __init__(self, lin, scheme, name, correct, w8=False, draft_fp=False):
        """draft_fp (--wq-scope mlp, attention modules): the draft keeps the full-precision weights here (no 4-bit), as
        QuantSpec's draft keeps FP16 attention, for both verifiers (canonical-setup v2); w4 holds an fp16 copy (--save-w4)."""
        super().__init__()
        self.name, self.lin, self.correct, self.draft_fp = name, lin, correct, draft_fp
        g8 = W8Q["group"] or lin.weight.shape[1]
        self.w8 = quant_w4(lin.weight.data, W8Q["scheme"], group=g8, bits=8).to(torch.float16) if w8 else None   # 8-bit verifier weights
        w4 = lin.weight.data.to(torch.float16) if draft_fp else quant_w4(lin.weight.data, scheme).to(torch.float16)
        self.register_buffer("w4", w4)
        self.Bp = self.A = None
        self.kind = "orth"           # correction parameterization (--corr-param); see set_corr_param
        self.M = self.Rd = self.D = None
        self.gram, self.n = None, 0
        self.use_w4 = False          # GPTQ: already-quantized modules run W4 during sequential calibration

    def set_corr(self, B, O0):
        k = B.shape[1]
        self.Bp = nn.Parameter(B.float().clone())
        self.register_buffer("O0", O0.float().clone())
        self.A = nn.Parameter(torch.zeros(k, k, device=B.device))

    def R_parts(self):
        B = torch.linalg.qr(self.Bp).Q
        O = self.O0 @ torch.linalg.matrix_exp(self.A - self.A.T)
        return B, O

    def set_corr_param(self, kind, B, O, R=None, D=None):
        """--corr-param, same module types and placement as the rotation; start = the correction R = I + B (O - I) B^T
        (B orthonormal, O any k x k), so O = I gives the identity (zero) start:
          orth          y <- y R, R = I + B (O - I) B^T, B kept orthonormal by QR, O = O0 exp(A - A^T) (the canonical method)
          lowrank_free  y <- y (I + B M B^T), B (d_out x k) and M (k x k) free: no QR, no exp map; start B, M = O - I
          dense_mul     y <- y Rd, Rd (d_out x d_out) dense; start Rd = R (or the given R)
          dense_add     y <- x (W4 + D)^T, D (d_out x d_in) dense; start D = (R - I)^T W4 (or the given D), so x (W4 + D)^T = y R
        """
        self.kind = kind
        if kind == "orth":
            return self.set_corr(B, O)
        I = torch.eye(O.shape[0], device=O.device, dtype=O.dtype)
        if kind == "lowrank_free":
            self.Bp = nn.Parameter(B.float().clone())
            self.M = nn.Parameter((O - I).float().clone())
            return
        if R is None and D is None:
            R = torch.eye(B.shape[0], device=B.device, dtype=B.dtype) + B @ (O - I).to(B.dtype) @ B.T
        if kind == "dense_mul":
            self.Rd = nn.Parameter(R.float().clone())
        elif kind == "dense_add":
            if D is None:
                W = self.lin.weight.data if self.draft_fp else self.w4
                D = (R - torch.eye(R.shape[0], device=R.device, dtype=R.dtype)).T @ W.to(R.dtype)
            self.D = nn.Parameter(D.float().clone())
        else:
            raise ValueError(kind)

    def corr_params(self):
        """Trainable correction tensors (orth: (Bp, A), the canonical order)."""
        if self.kind == "orth":
            return [self.Bp, self.A] if self.Bp is not None else []
        return [t for t in (self.Bp, self.M, self.Rd, self.D) if t is not None]

    def corr_state(self):
        """Tensors saved by --save-corr: orth (B, O) as before; lowrank_free (B, M); dense kinds: None (not saved, too large)."""
        if self.kind == "orth":
            return self.R_parts() if self.Bp is not None else None
        return (self.Bp, self.M) if self.kind == "lowrank_free" else None

    def forward(self, x):
        if WM["collect"] and self.correct and not self.name.endswith("up_proj"):   # up shares gate's input
            xf = x.reshape(-1, x.shape[-1]).float()
            self.gram = xf.T @ xf if self.gram is None else self.gram + xf.T @ xf
            self.n += xf.shape[0]
        if WM["gq"] is not None and self.name in WM["gq"]:                  # GPTQ Hessian of this module's input
            xf = x.reshape(-1, x.shape[-1]).float()
            self.gram = xf.T @ xf if self.gram is None else self.gram + xf.T @ xf
            self.n += xf.shape[0]
            if self.name == WM["stop"]:
                raise _Stop
        if WM["mode"] == "w16" and self.use_w4:
            return F.linear(x, self.w4.to(x.dtype), self.lin.bias)
        if WM["mode"] == "w16":
            return self.lin(x) if (self.w8 is None or not WM["vw8"]) else F.linear(x, self.w8.to(x.dtype), self.lin.bias)
        on = self.correct and WM["corr"]
        if on and self.kind == "dense_add":
            y = F.linear(x, (self.lin.weight if self.draft_fp else self.w4.to(x.dtype)) + self.D, self.lin.bias)
        elif self.draft_fp:
            y = self.lin(x)
        else:
            y = F.linear(x, self.w4.to(x.dtype), self.lin.bias)
        if on and self.kind == "orth" and self.Bp is not None:
            B, O = self.R_parts()
            yB = y @ B
            y = y + (yB @ O - yB) @ B.T                      # y R with R = I + B (O - I) B^T, never dense
        elif on and self.kind == "lowrank_free":
            y = y + (y @ self.Bp) @ self.M @ self.Bp.T       # y (I + B M B^T)
        elif on and self.kind == "dense_mul":
            y = y @ self.Rd
        return y


def wrap(model, scheme, w8=False, scope="all"):
    """scope: 'all' = 4-bit draft weights on every linear of every layer; 'mlp' = only gate/up/down (QuantSpec's draft),
    attention projections keep their full-precision weights in the draft (rotations still on TARGETS)."""
    mods = {}
    for L, layer in enumerate(model.model.layers):
        for parent in (layer.self_attn, layer.mlp):
            for nm, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    q = QLinear(child, scheme, f"{L}.{nm}", nm in TARGETS, w8, draft_fp=scope == "mlp" and parent is layer.self_attn)
                    setattr(parent, nm, q)
                    mods[f"{L}.{nm}"] = q
    return mods


def gptq_quantize(model, mods, calib, percdamp=0.01, group=128, scope="all"):
    """Marlin's official GPTQ (gptq/gptq.py) with the collaborator's QuantSpec recipe: 4-bit symmetric, group 128,
    percdamp 0.01, clip search, sequential over layers, true-sequential within a layer. Overwrites each module's w4."""
    sys.path.insert(0, os.environ.get("MARLIN_GPTQ_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "marlin", "gptq")))
    from gptq import GPTQ
    from quant import Quantizer
    set_mode("fp")
    WM["vw8"] = False     # modules not (yet) 4-bit run their FP weights, as the draft does; only matters for --wq-scope mlp
    for L in range(len(model.model.layers)):
        groups = (["q_proj", "k_proj", "v_proj"], ["o_proj"], ["gate_proj", "up_proj"], ["down_proj"])
        for grp in (groups[2:] if scope == "mlp" else groups):           # mlp: attention stays unquantized, as in QuantSpec
            names = [f"{L}.{g}" for g in grp]
            WM["gq"], WM["stop"] = set(names), names[-1]
            with torch.no_grad():
                for x in calib:
                    try:
                        model(x[None].cuda())
                    except _Stop:
                        pass
            WM["gq"] = WM["stop"] = None
            for nm in names:
                q = mods[nm]
                lin = nn.Linear(q.lin.in_features, q.lin.out_features, bias=False, device="cuda")
                lin.weight.data = q.lin.weight.data.clone().float()
                g = GPTQ(lin)
                g.H = (2 * q.gram / q.n).float(); g.nsamples = q.n
                g.quantizer = Quantizer(); g.quantizer.configure(4)          # sym=True default, as in llama2.py
                g.fasterquant(percdamp=percdamp, groupsize=group, clip=True)
                q.w4 = lin.weight.data.to(torch.float16); q.use_w4 = True
                q.gram, q.n = None, 0
        print(f"  GPTQ layer {L} done", flush=True)
    for q in mods.values():
        q.use_w4 = False


def set_mode(m):
    """'cap': FP weights + FP attention (records cache); 'verify': verifier weights (W16 or W8) + KV8;
    'draft': W4 (+corr) + KV4; 'fp': verifier weights + FP attention (Step 1 calibration inputs)."""
    WM["mode"] = "w4" if m == "draft" else "w16"
    WM["vw8"] = m in ("verify", "fp", "cap")       # the verifier also builds the cache
    tfb.ST["mode"] = m


def w4_content_hash(w4):
    """Canonical W4 hash: SHA-256 over w4[k] as int16 bytes, keys sorted by (layer, name)."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(w4, key=lambda k: (int(k.split(".")[0]), k.split(".")[1])):
        h.update(w4[k].detach().cpu().contiguous().view(torch.int16).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def load_w4(mods, path):
    """--load-w4: install saved 4-bit draft weights (w4_<tag>.pt from --save-w4) in every wrapped module; returns the content hash."""
    w4 = torch.load(path, map_location="cpu")
    assert set(w4) == set(mods), "w4 file keys must match the wrapped modules"
    for n, q in mods.items():
        assert w4[n].dtype == torch.float16 and w4[n].shape == q.w4.shape, n
        q.w4 = w4[n].to(q.w4.device)
    return w4_content_hash(w4)


@torch.no_grad()
def step1(mods, s_half, fit="procrustes", kind="orth", gram="act"):
    """Closed-form init for every target projection. Gram of the projection INPUT gives S; Procrustes gives O*.
    fit='lstsq' (--step1-fit, non-orth --corr-param only): unconstrained least squares in place of the orthogonal fit,
    min ||X W4^T R - X W16^T||_F over the kind's R: lowrank_free in the same subspace B (O = (B^T W4 G W4^T B)^-1 B^T W4 G W16^T B);
    dense_mul over all d_out x d_out (R = pinv(W4 G W4^T) W4 G W16^T); dense_add over all D (D = W16 - W4, the verifier weights).
    gram (--step1-gram) is the activation-weighting control: 'act' (canonical) uses G = X^T X / n of the calibration windows for the
    basis and the fit. 'identity' uses no activations: G = I in the fit, and S = top right singular vectors of W16 - W4 (the
    top eigenvectors of G are undefined for G = I). 'identity_fit' keeps the canonical activation basis S and puts G = I in the fit only."""
    assert kind != "orth" or fit == "procrustes"
    out = {}
    shared = {}
    for name, q in mods.items():
        if not q.correct:
            continue
        L, nm = name.split(".")
        key = f"{L}.mlp_in" if nm in ("gate_proj", "up_proj") else name     # gate/up share their input
        W16 = (q.w8 if q.w8 is not None else q.lin.weight.data).double()   # verifier weights (d_out, d_in) = paper W^T
        W4 = q.lin.weight.data.double() if q.draft_fp else q.w4.double()   # draft_fp: the draft runs the FP weights
        if gram == "identity":
            S = torch.linalg.eigh((W16 - W4).T @ (W16 - W4))[1][:, -s_half:]   # top right singular vectors of W16 - W4
        else:
            if q.gram is not None:
                shared[key] = (q.gram, q.n)
            G, n = shared[key]
            G = (G.double() / n).to(q.w4.device)
            evals, evecs = torch.linalg.eigh(G)
            S = evecs[:, -s_half:]                                        # leading right singular vectors of X
        if gram != "act":
            G = torch.eye(W4.shape[1], dtype=W4.dtype, device=W4.device)
        B = torch.linalg.qr(torch.cat([W4 @ S, (W16 - W4) @ S], 1)).Q  # (d_out, 2 s_half)
        M = B.T @ W4 @ G @ W16.T @ B                                  # (X W4 B)^T (X W16 B) / n
        if fit == "lstsq":
            O = torch.linalg.solve(B.T @ W4 @ G @ W4.T @ B, M)        # unconstrained k x k least squares in span(B)
        else:
            Lm, _, Hh = torch.linalg.svd(M)
            D = torch.ones(M.shape[0], dtype=M.dtype, device=M.device)
            D[-1] = torch.sign(torch.linalg.det(Lm @ Hh))
            O = Lm @ torch.diag(D) @ Hh
        if kind == "orth":
            q.set_corr(B, O)
        elif fit == "lstsq" and kind == "dense_mul":
            q.set_corr_param(kind, B, O, R=torch.linalg.pinv(W4 @ G @ W4.T, hermitian=True) @ (W4 @ G @ W16.T))
        elif fit == "lstsq" and kind == "dense_add":
            q.set_corr_param(kind, B, O, D=W16 - W4)
        else:
            q.set_corr_param(kind, B, O)
        out[name] = (B.float().cpu(), O.float().cpu())
    for q in mods.values():
        q.gram = None
    return out


def evaluate(model, evals, corr=True, keep=False):
    """keep=True also returns per-position acceptance probabilities 1 - TV (float16, n_windows x T) under '_alpha'."""
    WM["corr"] = corr
    tv_s, kl_s, mis_s, n = 0.0, 0.0, 0.0, 0
    per_win, alphas = [], []
    with torch.no_grad():
        for x in evals:
            x = x[None].cuda()
            set_mode("cap"); model(x)
            set_mode("verify"); lv = model(x).logits[0].float().log_softmax(-1)
            set_mode("draft"); ld = model(x).logits[0].float().log_softmax(-1)
            pv, pd = lv.exp(), ld.exp()
            s0 = WM["skip"]
            lv, ld, pv, pd = lv[s0:], ld[s0:], pv[s0:], pd[s0:]
            tv = 0.5 * (pv - pd).abs().sum(-1)
            tv_s += tv.sum().item(); per_win.append(100 * tv.mean().item())
            if keep:
                alphas.append((1 - tv).half().cpu())
            kl_s += (pv * (lv - ld)).sum(-1).sum().item()
            mis_s += (lv.argmax(-1) != ld.argmax(-1)).sum().item()
            n += x.shape[1] - s0
    WM["corr"] = True
    r = dict(rejection=100 * tv_s / n, vocab_kl=kl_s / n, greedy_mismatch=100 * mis_s / n, per_window=per_win)
    if keep:
        r["_alpha"] = torch.stack(alphas)
    return r


def lr_factor(t, steps, sched="cosine", warm=8, floor=0.1):
    """Multiplier on the base lr at update t (0-based): linear warmup over `warm` updates, then cosine / linear decay that
    would reach `floor` at t = steps (one past the last update; kept as in all earlier runs), or constant."""
    if t < warm:
        return (t + 1) / warm
    u = (t - warm) / max(steps - warm, 1)
    if sched == "constant":
        return 1.0
    if sched == "linear":
        return 1 - (1 - floor) * u
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * u))


def w8_quant_cfg(name):
    """--w8-quant name -> (scheme, group); group 0 = one group per output channel."""
    scheme, grp = {"g128_asym": ("rtn_asym", 128), "g128_sym": ("rtn_sym", 128),
                   "chan_asym": ("rtn_asym", 0), "chan_sym": ("rtn_sym", 0)}[name]
    return scheme, grp


def divergence(lv, ld, kind):
    """Per-position divergence between verifier (lv) and draft (ld) log-probs. fkl = KL(p||q) (paper), rkl = KL(q||p), tv."""
    if kind == "fkl":
        return (lv.exp() * (lv - ld)).sum(-1)
    if kind == "rkl":
        return (ld.exp() * (ld - lv)).sum(-1)
    return 0.5 * (lv.exp() - ld.exp()).abs().sum(-1)


@torch.no_grad()
def sample_draft(model, prefix, n_gen, gen, temp=1.0):
    """On-policy rollout: sample n_gen tokens from the current draft (W4 + corrections + KV4), full re-run per token."""
    ctx = prefix[None].cuda()
    for _ in range(n_gen):
        set_mode("cap"); model(ctx)
        set_mode("draft"); q = (model(ctx).logits[0, -1].float() / temp).softmax(-1)
        ctx = torch.cat([ctx, torch.multinomial(q, 1, generator=gen)[None]], 1)
    return ctx[0]


def step2(model, mods, train, steps, lr, log, heldout=None, eval_every=0, o=None):
    """o: batch (windows per update), sched (cosine | constant | linear), warmup, floor, clip (0 = off), loss (fkl | rkl | tv),
    onpolicy (fraction of windows replaced by draft rollouts), op_prefix, op_gen, op_temp, seed."""
    o = dict(dict(batch=1, sched="cosine", warmup=8, floor=0.1, clip=1.0, loss="fkl", onpolicy=0.0, op_prefix=512, op_gen=128,
                  op_temp=1.0, seed=0), **(o or {}))
    params = [p for q in mods.values() for p in q.corr_params()]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.empty_cache()
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.99))
    sched = lambda t: lr_factor(t, steps, o["sched"], o["warmup"], o["floor"])
    gen = torch.Generator(device="cuda").manual_seed(1234 + o["seed"])
    coin = torch.Generator().manual_seed(4321 + o["seed"])
    hist = []
    curve = []
    def checkpoint(t):
        if heldout is not None and eval_every:
            r = evaluate(model, heldout); r["step"] = t; curve.append(r)
            print(f"  [held-out @ step {t:3d}] rejection {r['rejection']:.3f}  KL {r['vocab_kl']:.5f}", flush=True)
            log.write(json.dumps(dict(heldout=r)) + "\n"); log.flush()
    checkpoint(0)
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * sched(t)
        opt.zero_grad()
        tot, n_op = 0.0, 0
        for b in range(o["batch"]):
            x = train[(t * o["batch"] + b) % len(train)]
            start = 0
            if o["onpolicy"] > 0 and torch.rand((), generator=coin).item() < o["onpolicy"]:
                x = sample_draft(model, x[:o["op_prefix"]], o["op_gen"], gen, o["op_temp"])
                start = o["op_prefix"] - 1                 # score only contexts that end in draft-sampled tokens (and the prefix end)
                n_op += 1
            x = x[None].cuda()
            with torch.no_grad():
                set_mode("cap"); model(x)
                set_mode("verify"); lv = model(x).logits[0, start:].float().log_softmax(-1)
            set_mode("draft")
            model.train()                                  # enables per-layer gradient checkpointing (no dropout in Qwen3)
            ld = model(x).logits[0, start:].float().log_softmax(-1)
            model.eval()
            loss = divergence(lv, ld, o["loss"]).mean() / o["batch"]
            loss.backward()
            tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(params, o["clip"] if o["clip"] > 0 else float("inf")).item()
        opt.step()
        hist.append(dict(step=t, kl=tot, lr=opt.param_groups[0]["lr"], grad_norm=gn, n_onpolicy=n_op))
        if t % 10 == 0 or t == steps - 1:
            print(f"  step {t:3d}  train {o['loss']} {tot:.5f}  lr {opt.param_groups[0]['lr']:.2e}  |g| {gn:.3f}  on-policy {n_op}", flush=True)
            log.write(json.dumps(hist[-1]) + "\n"); log.flush()
        if eval_every and ((t + 1) % eval_every == 0 or t == steps - 1):
            checkpoint(t + 1)
    return dict(train=hist, heldout=curve)


def main():
    global TARGETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/lowrank")
    ap.add_argument("--wq", default="rtn_asym", choices=["rtn_asym", "rtn_sym", "gptq"])
    ap.add_argument("--k", type=int, default=96)
    ap.add_argument("--n-calib", type=int, default=64); ap.add_argument("--calib-len", type=int, default=1024)
    ap.add_argument("--n-eval", type=int, default=32); ap.add_argument("--eval-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=100); ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--stage", default="both", choices=["base", "step1", "both", "step2only"],
                    help="step2only = distillation from identity (paper's 'Step 2 only' ablation)")
    ap.add_argument("--kv-bits", type=int, default=4)
    ap.add_argument("--verifier", default="w16", choices=["w16", "w8"], help="verifier weights: FP (W16KV8) or 8-bit RTN (W8KV8)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-every", type=int, default=0, help="held-out rejection/KL every n distillation steps (training curve)")
    ap.add_argument("--eval-curve-n", type=int, default=8, help="held-out windows used for the curve (first n eval windows)")
    ap.add_argument("--save-corr", action="store_true", help="save learned (B, O) per projection to corr_{tag}.pt")
    ap.add_argument("--save-alpha", action="store_true", help="save per-position acceptance 1-TV per stage to alpha_{tag}.pt")
    ap.add_argument("--wq-scope", default="all", choices=["all", "mlp"],
                    help="draft modules with 4-bit weights: all 7 linear types, or mlp = gate/up/down only (QuantSpec)")
    ap.add_argument("--save-w4", action="store_true", help="save every wrapped module's 4-bit draft weights (fp16) to w4_{tag}.pt")
    ap.add_argument("--curve-data", default="test", choices=["test", "validation"],
                    help="windows for the --eval-every curve: first --eval-curve-n test windows, or validation windows "
                         "from data/wikitext2_validation.txt")
    ap.add_argument("--targets", default=",".join(TARGETS), help="projections to correct (default all five; gate needed if up is)")
    ap.add_argument("--seed", type=int, default=None, help="shuffle the distillation window order (default: fixed order)")
    ap.add_argument("--batch", type=int, default=1, help="distillation windows per Adam update (gradient accumulation)")
    ap.add_argument("--sched", default="cosine", choices=["cosine", "constant", "linear"])
    ap.add_argument("--warmup", type=int, default=8); ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0, help="grad-norm clip (0 = off)")
    ap.add_argument("--loss", default="fkl", choices=["fkl", "rkl", "tv"])
    ap.add_argument("--distill-data", default="calib", choices=["calib", "separate"],
                    help="separate = distill on --n-distill train windows after the calibration windows")
    ap.add_argument("--n-distill", type=int, default=64)
    ap.add_argument("--w8-quant", default="g128_asym", choices=["g128_asym", "g128_sym", "chan_asym", "chan_sym"],
                    help="8-bit verifier weight quantizer (W8KV8 only)")
    ap.add_argument("--onpolicy", type=float, default=0.0, help="fraction of distillation windows replaced by draft rollouts")
    ap.add_argument("--op-prefix", type=int, default=512); ap.add_argument("--op-gen", type=int, default=128)
    ap.add_argument("--op-temp", type=float, default=1.0)
    ap.add_argument("--eval-skip", type=int, default=0, help="do not score the first n positions of each eval window")
    ap.add_argument("--corr-param", default="orth", choices=["orth", "lowrank_free", "dense_mul", "dense_add"],
                    help="correction parameterization (QLinear.set_corr_param); orth = the canonical rotation")
    ap.add_argument("--step1-fit", default="procrustes", choices=["procrustes", "lstsq"],
                    help="Step 1 fit: orthogonal Procrustes (canonical) or unconstrained least squares (non-orth --corr-param)")
    ap.add_argument("--step1-gram", default="act", choices=["act", "identity", "identity_fit"],
                    help="Step 1 weighting: calibration activation Gram (canonical), G = I with a weight-error basis (no "
                         "calibration activations), or G = I in the fit only (activation basis)")
    ap.add_argument("--load-w4", default=None, help="load the 4-bit draft weights from a w4_<tag>.pt file (skips GPTQ)")
    a = ap.parse_args()
    assert a.corr_param != "orth" or a.step1_fit == "procrustes", "--step1-fit lstsq needs a non-orth --corr-param"
    WM["skip"] = a.eval_skip
    W8Q["scheme"], W8Q["group"] = w8_quant_cfg(a.w8_quant)
    TARGETS = tuple(a.targets.split(","))
    assert set(TARGETS) <= {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"} and ("up_proj" not in TARGETS or "gate_proj" in TARGETS)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.wq}_v{a.verifier}_k{a.k}_{a.stage}{a.tag}" + ("" if a.corr_param == "orth" else f"_{a.corr_param}") + \
        ("_ls" if a.step1_fit == "lstsq" else "") + ("" if a.step1_gram == "act" else f"_g{a.step1_gram}")
    tfb.ST.update(vq=True, shared=True, kaxis="ch", window="qs", sym=False, kgroup=128, bits=a.kv_bits)
    AttentionInterface.register("kvq", tfb.kv_attention)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="kvq").cuda().eval()
    model.requires_grad_(False)
    cfg = model.config
    Lyr, Hkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    I = torch.eye(d, device="cuda")
    tfb.ST["R"] = {L: I.expand(Hkv, d, d).contiguous() for L in range(Lyr)}
    tfb.ST["RinvT"] = tfb.ST["R"]
    mods = wrap(model, "rtn_sym" if a.wq == "gptq" else a.wq, a.verifier == "w8", a.wq_scope)
    calib = tfb.windows(tok, f"{a.data}/wikitext2_train.txt", a.n_calib, a.calib_len)
    w4_hash = load_w4(mods, a.load_w4) if a.load_w4 else None
    if w4_hash:
        print("loaded W4", a.load_w4, "content sha256", w4_hash, flush=True)
    if a.wq == "gptq" and not a.load_w4:
        gptq_quantize(model, mods, calib, scope=a.wq_scope)
    if a.save_w4:
        torch.save({n: q.w4.detach().cpu() for n, q in mods.items()}, f"{a.out}/w4_{tag}.pt")
    evals = tfb.windows(tok, f"{a.data}/wikitext2_test.txt", a.n_eval, a.eval_len)
    res = dict(args=vars(a), w4_content_sha256=w4_hash)
    curve_windows = evals[:a.eval_curve_n] if a.curve_data == "test" else \
        tfb.windows(tok, f"{a.data}/wikitext2_validation.txt", a.eval_curve_n, a.eval_len)
    t0 = time.time()
    K = a.save_alpha
    res["no_rotation"] = evaluate(model, evals, corr=False, keep=K)
    print("no rotation:", res["no_rotation"], flush=True)
    if a.stage in ("step1", "both"):
        if a.step1_gram != "identity":                                 # identity: Step 1 reads no calibration activations
            set_mode("fp"); WM["collect"] = True
            with torch.no_grad():
                for x in calib:
                    model(x[None].cuda())
            WM["collect"] = False
        step1(mods, a.k // 2, a.step1_fit, a.corr_param, a.step1_gram)
        res["step1"] = evaluate(model, evals, keep=K)
        if a.save_corr and a.stage == "both" and a.corr_param in ("orth", "lowrank_free"):   # Step 1 corrections, before Step 2
            with torch.no_grad():
                torch.save({n: tuple(t.detach().float().cpu() for t in q.corr_state()) for n, q in mods.items() if q.correct and q.corr_state() is not None},
                           f"{a.out}/corr_{tag}_step1.pt")
        print("step 1:", res["step1"], flush=True)
    if a.stage == "step2only":
        for q in mods.values():
            if q.correct:
                do = q.w4.shape[0]
                B = torch.linalg.qr(torch.randn(do, a.k, device="cuda", generator=torch.Generator("cuda").manual_seed(0))).Q
                q.set_corr_param(a.corr_param, B, torch.eye(a.k, device="cuda"))   # identity (zero) start
    if a.stage in ("both", "step2only"):
        with open(f"{a.out}/train_{tag}.jsonl", "w") as log:
            pool = calib if a.distill_data == "calib" else \
                tfb.windows(tok, f"{a.data}/wikitext2_train.txt", a.n_calib + a.n_distill, a.calib_len)[a.n_calib:]
            train = pool if a.seed is None else [pool[i] for i in torch.randperm(len(pool), generator=torch.Generator().manual_seed(a.seed))]
            res["train_curve"] = step2(model, mods, train, a.steps, a.lr, log,
                                       heldout=curve_windows, eval_every=a.eval_every,
                                       o=dict(batch=a.batch, sched=a.sched, warmup=a.warmup, floor=a.floor, clip=a.clip, loss=a.loss,
                                              onpolicy=a.onpolicy, op_prefix=a.op_prefix, op_gen=a.op_gen, op_temp=a.op_temp,
                                              seed=a.seed or 0))
        res["step2" if a.stage == "step2only" else "steps1+2"] = evaluate(model, evals, keep=K)
        print("after step 2:", res.get("steps1+2", res.get("step2")), flush=True)
    res["sec"] = round(time.time() - t0)
    res["corr_param_count"] = sum(p.numel() for q in mods.values() if q.correct for p in q.corr_params())
    res["peak_gpu_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    if K:
        torch.save({k: v.pop("_alpha") for k, v in res.items() if isinstance(v, dict) and "_alpha" in v}, f"{a.out}/alpha_{tag}.pt")
    if a.save_corr and a.corr_param in ("orth", "lowrank_free"):     # dense corrections are not saved (GBs)
        with torch.no_grad():
            torch.save({n: tuple(t.detach().float().cpu() for t in q.corr_state()) for n, q in mods.items() if q.correct and q.corr_state() is not None},
                       f"{a.out}/corr_{tag}.pt")
    json.dump(res, open(f"{a.out}/result_{tag}.json", "w"), indent=1)
    print("saved", f"{a.out}/result_{tag}.json")


if __name__ == "__main__":
    main()
