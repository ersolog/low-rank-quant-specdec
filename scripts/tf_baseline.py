"""Independent reproduction of the teammate's closed-form KV-transform table (SpecDec draft, older version, Table 1):
Qwen3-1.7B, WikiText-2, 16 calibration windows x 1024 (train), 24 held-out windows x 2048 (test), b-bit draft vs
8-bit verifier, teacher-forced draft-token rejection = 100 * mean TV(p_verify, q_draft).

Transforms (per layer, per KV head; keys k -> k R, queries u -> u R^{-T}, so scores are unchanged before quantization):
  none      R = I                      ("QuantSpec baseline")
  had       R = H (normalized Hadamard)
  recon     R = T H with G = I
  query     R = T H with G = E[u^T u], u = post-RoPE query / sqrt(d), pooled over the KV head's query group
where Sigma = E[k^T k] (post-RoPE keys), Sigma = Ls Ls^T, G = Lg Lg^T (Cholesky), Lg^T Ls = P S V^T, T = Ls^{-T} V S^{1/2}.

Quantizer (our assumption where the draft is silent; QuantSpec-exact at b = 4): keys asymmetric min-max per channel over
128-token groups, values per token over head_dim; draft reads the upper b bits, verifier adds a (8-b)-bit residual
(nested, as QuantSpec's upper/lower). FP16 window: query at position t sees keys j < 128*floor((t+1)/128) - 128 quantized
and the rest full precision (QuantSpec's prefill rule, 128..255 FP tokens). --vbits-fp keeps values unquantized.
Teacher forcing (default "shared"): an FP pass builds each layer's K/V (as QuantSpec's prefill/verifier does); the draft
and verifier passes read that cache at their precision with their own queries. --self-stream instead lets each pass
compute its own K/V at every layer (errors compound across layers; first run, 2026-11-30).

  python scripts/tf_baseline.py --bits 4,3,2 --methods none,had,recon,query --out results/tf_baseline
"""
import argparse, json, math, os, time
import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

ST = dict(leaves={}, mode="fp", bits=4, R=None, RinvT=None, vq=True, stats=None, shared=True, cache={}, kaxis="ch", window="qs", sym=False, kgroup=128)


def hadamard(n, device=None, dtype=torch.float64):
    H = torch.ones(1, 1, dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(n)).to(device)


def hier(x, group, b, sym=False):
    """x [..., T, D], T % group == 0: groups along T, stats per D. Returns (draft, verify) reconstructions.
    b = 4 reproduces QuantSpec's quant_pack_int8toint8_upperlower exactly (upper 4 + lower 4 bits)."""
    *lead, T, D = x.shape
    xg = x.reshape(*lead, T // group, group, D)
    lo = 8 - b
    if sym:                                    # symmetric absmax: u in [-(2^(b-1)-1), 2^(b-1)-1], nested residual
        s = xg.abs().amax(-2, keepdim=True).clamp(min=1e-8) / (2 ** (b - 1) - 1)
        sl = s / (2 ** lo)
        u = (xg / s).round().clamp(-(2 ** (b - 1) - 1), 2 ** (b - 1) - 1)
        l = ((xg - u * s) / sl).clamp(-(2 ** (lo - 1)), 2 ** (lo - 1) - 1).round()
        return (u * s).reshape(*lead, T, D), (u * s + l * sl).reshape(*lead, T, D)
    mn, mx = xg.amin(-2, keepdim=True), xg.amax(-2, keepdim=True)
    s = (mx - mn) / (2 ** b - 1)
    sl = s / (2 ** lo)
    u = ((xg - mn) / s).clamp(0, 2 ** b - 1).round()
    l = ((xg - (u * s + mn)) / sl).clamp(-(2 ** (lo - 1)), 2 ** (lo - 1) - 1).round()
    d, v = u * s + mn, (u * s + l * sl) + mn
    return d.reshape(*lead, T, D), v.reshape(*lead, T, D)


def kv_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """query [1, Hq, T, d], key/value [1, Hkv, T, d] (post-RoPE, post q/k-norm)."""
    L = module.layer_idx
    q, k, v = query[0].float(), key[0].float(), value[0].float()
    Hq, T, d = q.shape
    Hkv = k.shape[0]
    g = Hq // Hkv
    sc = scaling if scaling is not None else d ** -0.5
    if ST["mode"] == "fisher":                    # keys as leaves; grads of the log-likelihood give the Fisher G
        k = key[0].float().detach().requires_grad_(True)
        ST["leaves"][L] = k
    if ST["mode"] == "cap":                       # FP pass: record this layer's K/V (the cache prefill/verifier builds)
        ST["cache"][L] = (k, v)
    elif ST["mode"] in ("draft", "verify") and ST["shared"]:
        k, v = ST["cache"][L]                     # shared cache: K/V from the FP stream, queries from this stream
    if ST["mode"] == "collect":
        u = (q * sc).reshape(Hkv, g * T, d)
        s = ST["stats"].setdefault(L, [torch.zeros(Hkv, d, d, dtype=torch.float64, device=q.device),
                                       torch.zeros(Hkv, d, d, dtype=torch.float64, device=q.device), 0, 0])
        s[0] += torch.einsum("htd,hte->hde", k.double(), k.double()); s[2] += T
        s[1] += torch.einsum("htd,hte->hde", u.double(), u.double()); s[3] += g * T
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    qg = q.reshape(Hkv, g, T, d)
    s_fp = torch.einsum("hgtd,hjd->hgtj", qg, k) * sc
    if ST["mode"] in ("draft", "verify") and T > 256:
        b = ST["bits"]
        n_full = (T // 128) * 128
        R, RiT = ST["R"][L], ST["RinvT"][L]                         # (Hkv, d, d) float32
        kt = torch.einsum("htd,hde->hte", k[:, :n_full], R)
        if ST["kaxis"] == "ch":
            kd, kv8 = hier(kt, ST["kgroup"], b, ST["sym"])          # QuantSpec: per channel over 128-token groups
        else:
            kd, kv8 = (z.transpose(-1, -2) for z in hier(kt.transpose(-1, -2).contiguous(), d, b))   # per token

        kq = kd if ST["mode"] == "draft" else kv8
        qt = torch.einsum("hgtd,hde->hgte", qg, RiT)
        s_q = torch.einsum("hgtd,hjd->hgtj", qt, kq) * sc
        t = torch.arange(T, device=q.device)
        if ST["window"] == "qs":
            nq = (128 * ((t + 1) // 128) - 128).clamp(min=0)        # keys j < nq[t] are quantized for query t
        else:
            nq = t + 1                                              # no FP window: every past key quantized
        M = torch.arange(n_full, device=q.device)[None, :] < nq[:, None]   # (T, n_full)
        s = s_fp.clone()
        s[..., :n_full] = torch.where(M, s_q, s_fp[..., :n_full])
        s = s.masked_fill(~causal, float("-inf"))
        P = torch.softmax(s, -1)
        if ST["vq"]:
            vd, vv8 = hier(v[:, :n_full].transpose(-1, -2).contiguous(), d, b)   # per token over head_dim
            vq = (vd if ST["mode"] == "draft" else vv8).transpose(-1, -2)
            Pq = P[..., :n_full] * M
            out = torch.einsum("hgtj,hjd->hgtd", P - torch.nn.functional.pad(Pq, (0, T - n_full)), v) \
                + torch.einsum("hgtj,hjd->hgtd", Pq, vq)
        else:
            out = torch.einsum("hgtj,hjd->hgtd", P, v)
    else:
        P = torch.softmax(s_fp.masked_fill(~causal, float("-inf")), -1)
        out = torch.einsum("hgtj,hjd->hgtd", P, v)
    out = out.reshape(Hq, T, d).transpose(0, 1).unsqueeze(0).to(query.dtype)   # [1, T, Hq, d]
    return out, None


def closed_form(S, G, eps=1e-6):
    """Balanced transform R = T H for one head: T^T S T = T^{-1} G T^{-T} = diag."""
    d = S.shape[0]
    I = torch.eye(d, dtype=S.dtype, device=S.device)
    Ls = torch.linalg.cholesky(S + eps * S.trace() / d * I)
    Lg = torch.linalg.cholesky(G + eps * G.trace() / d * I)
    P_, s_, Vh = torch.linalg.svd(Lg.T @ Ls)
    T = torch.linalg.solve_triangular(Ls.T, Vh.T, upper=True) @ torch.diag(s_.sqrt())
    return T @ hadamard(d, S.device)


def windows(tok, path, n, length):
    ids = tok(open(path).read(), return_tensors="pt").input_ids[0]
    return [ids[i * length:(i + 1) * length] for i in range(n)]


def J(R, S, G):
    Ri = torch.linalg.inv(R)
    return (torch.diagonal(R.T @ S @ R) * torch.diagonal(Ri @ G @ Ri.T)).sum().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/tf_baseline")
    ap.add_argument("--bits", default="4,3,2")
    ap.add_argument("--methods", default="none,had,recon,query")
    ap.add_argument("--n-calib", type=int, default=16); ap.add_argument("--calib-len", type=int, default=1024)
    ap.add_argument("--n-eval", type=int, default=24); ap.add_argument("--eval-len", type=int, default=2048)
    ap.add_argument("--vbits-fp", action="store_true", help="keep values unquantized (keys only)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dtype", default="float32", help="model weights dtype (float16 for 7B on a 24 GB GPU); attention math is fp32")
    ap.add_argument("--rotfiles", default="", help="extra methods name=path,... : e6_rot.py rotation files ({layer: (Hkv,d,d)}, HF layout)")
    ap.add_argument("--kaxis", default="ch", choices=["ch", "tok"], help="key quantization: per channel (QuantSpec) or per token")
    ap.add_argument("--sym", action="store_true", help="symmetric absmax key quantization (default asymmetric min-max)")
    ap.add_argument("--kgroup", type=int, default=128, help="tokens per key quantization group (divides 128)")
    ap.add_argument("--window", default="qs", choices=["qs", "none"], help="QuantSpec FP16 window or none")
    ap.add_argument("--self-stream", action="store_true",
                    help="draft/verify compute their own K/V at every layer (default: shared FP-built cache, as in QuantSpec)")
    a = ap.parse_args()
    ST["vq"] = not a.vbits_fp
    ST["shared"] = not a.self_stream
    ST["kaxis"], ST["window"], ST["sym"], ST["kgroup"] = a.kaxis, a.window, a.sym, a.kgroup
    os.makedirs(a.out, exist_ok=True)
    AttentionInterface.register("kvq", kv_attention)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), attn_implementation="kvq").cuda().eval()
    cfg = model.config
    Lyr, Hkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    calib = windows(tok, f"{a.data}/wikitext2_train.txt", a.n_calib, a.calib_len)
    evals = windows(tok, f"{a.data}/wikitext2_test.txt", a.n_eval, a.eval_len)
    # 1. calibration statistics
    ST["mode"], ST["stats"] = "collect", {}
    with torch.no_grad():
        for x in calib:
            model(x[None].cuda())
    Sig = {L: v[0] / v[2] for L, v in ST["stats"].items()}
    GF = {}
    if "fisher" in a.methods.split(","):          # G = E[g^T g], g = d log p(next token) / d cached key (teacher-forced)
        ST["mode"] = "fisher"
        model.requires_grad_(False)
        for x in calib:
            ST["leaves"] = {}
            x = x[None].cuda()
            logp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
            logp.gather(1, x[0, 1:, None]).sum().backward()
            for L, kl in ST["leaves"].items():
                g = kl.grad.double()                                   # (Hkv, T, d)
                acc = GF.setdefault(L, [0, 0]); acc[0] = acc[0] + torch.einsum("htd,hte->hde", g, g); acc[1] += g.shape[1]
        GF = {L: v[0] / v[1] for L, v in GF.items()}
        ST["mode"] = "fp"
    Gq = {L: v[1] / v[3] for L, v in ST["stats"].items()}
    # 2. transforms
    I = torch.eye(d, dtype=torch.float64, device="cuda")
    trans = {}
    for m in a.methods.split(","):
        Rs = {}
        for L in range(Lyr):
            if m == "none":
                Rs[L] = I.expand(Hkv, d, d)
            elif m == "had":
                Rs[L] = hadamard(d, "cuda").expand(Hkv, d, d)
            else:
                Gm = {"recon": lambda h: I, "query": lambda h: Gq[L][h], "fisher": lambda h: GF[L][h]}[m]
                Rs[L] = torch.stack([closed_form(Sig[L][h], Gm(h)) for h in range(Hkv)])
        trans[m] = Rs
    for spec in filter(None, a.rotfiles.split(",")):
        name, path = spec.split("=", 1)
        rots = torch.load(path)["rots"]
        trans[name] = {L: rots[L].to("cuda", torch.float64) for L in range(Lyr)}
    jrep = {m: sum(J(trans[m][L][h], Sig[L][h], Gq[L][h]) for L in range(Lyr) for h in range(Hkv)) for m in trans}
    print("J_query(R) summed over layers/heads:", {m: f"{v:.4g}" for m, v in jrep.items()}, flush=True)
    # 3. teacher-forced evaluation
    results = []
    for b in map(int, a.bits.split(",")):
        for m in trans:
            ST["bits"] = b
            ST["R"] = {L: trans[m][L].float().contiguous() for L in range(Lyr)}
            ST["RinvT"] = {L: torch.linalg.inv(trans[m][L]).transpose(-1, -2).float().contiguous() for L in range(Lyr)}
            tv_all, tv_late, mis_late, n_all, n_late = 0.0, 0.0, 0.0, 0, 0
            t0 = time.time()
            with torch.no_grad():
                for x in evals:
                    if ST["shared"]:
                        ST["mode"] = "cap"; model(x[None].cuda())
                    ST["mode"] = "verify"; lv = model(x[None].cuda()).logits[0].float()
                    ST["mode"] = "draft"; ld = model(x[None].cuda()).logits[0].float()
                    tv = 0.5 * (lv.softmax(-1) - ld.softmax(-1)).abs().sum(-1)        # (T,)
                    mis = (lv.argmax(-1) != ld.argmax(-1)).float()
                    tv_all += tv.sum().item(); n_all += tv.numel()
                    tv_late += tv[256:].sum().item(); mis_late += mis[256:].sum().item(); n_late += tv[256:].numel()
            r = dict(bits=b, method=m, vq=ST["vq"], rej_all=100 * tv_all / n_all, rej_late=100 * tv_late / n_late,
                     greedy_mismatch_late=100 * mis_late / n_late, J_query=jrep[m], sec=round(time.time() - t0, 1))
            results.append(r)
            print(json.dumps(r), flush=True)
    fn = f"{a.out}/table{'_vfp' if a.vbits_fp else ''}{'_self' if a.self_stream else '_shared'}_k{a.kaxis}{'_sym' if a.sym else ''}{'' if a.kgroup == 128 else f'_g{a.kgroup}'}_w{a.window}{a.tag}.json"
    json.dump(results, open(fn, "w"), indent=1)
    print("saved", fn)
    print(f"\n{'method':8s} " + " ".join(f"{b}-bit(all/late/greedy)".rjust(24) for b in a.bits.split(",")))
    for m in trans:
        row = [r for r in results if r["method"] == m]
        print(f"{m:8s} " + " ".join(f"{r['rej_all']:6.2f} /{r['rej_late']:6.2f} /{r['greedy_mismatch_late']:6.2f}".rjust(24) for r in row))


if __name__ == "__main__":
    main()
