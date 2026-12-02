"""Real speculative sampling (Leviathan et al. accept/resample) with the teacher-forced harness's QuantSpec cache emulation,
to check the tokens-per-round numbers from accept_len.py. Qwen3-1.7B, W4KV4 draft (optionally with saved low-rank corrections)
vs W16KV8 / W8KV8 verifier, temperature 1. Each step re-runs the full sequence (no incremental cache): a full-precision pass
writes K/V, then the draft (or verifier) reads them at 4 (or 8) bits, as in lowrank_rot.evaluate.

  python scripts/spec_mc.py --wq rtn_asym --verifier w16 --corr results/lowrank/corr_....pt --gamma 4 --n-win 8
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowrank_rot as L
import tf_baseline as tfb
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer


def build(a):
    tfb.ST.update(vq=True, shared=True, kaxis="ch", window="qs", sym=False, kgroup=128, bits=4)
    AttentionInterface.register("kvq", tfb.kv_attention)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="kvq").cuda().eval()
    model.requires_grad_(False)
    cfg = model.config
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    I = torch.eye(d, device="cuda")
    tfb.ST["R"] = {l: I.expand(cfg.num_key_value_heads, d, d).contiguous() for l in range(cfg.num_hidden_layers)}
    tfb.ST["RinvT"] = tfb.ST["R"]
    mods = L.wrap(model, "rtn_sym" if a.wq == "gptq" else a.wq, a.verifier == "w8")
    if a.wq == "gptq":
        L.gptq_quantize(model, mods, tfb.windows(tok, f"{a.data}/wikitext2_train.txt", getattr(a, "n_calib", 64), 1024))
    evals = tfb.windows(tok, f"{a.data}/wikitext2_test.txt", getattr(a, "n_eval", 32), 1024)
    return model, mods, evals


def load_corr(mods, path):
    C = torch.load(path)
    for n, (B, O) in C.items():
        B, O = B.cuda(), O.cuda()
        Q, R = torch.linalg.qr(B)                       # R_parts re-orthonormalizes B; QR of orthonormal B = B D, D = sign flips
        D = torch.sign(torch.diagonal(R))
        mods[n].set_corr(B, D[:, None] * O * D[None, :])   # so that (BD)(D O D)(BD)^T = B O B^T exactly
    return len(C)


@torch.no_grad()
def probs(model, x, mode, last):
    L.set_mode("cap"); model(x)
    L.set_mode(mode)
    return model(x).logits[0, -last:].float().softmax(-1)


@torch.no_grad()
def spec_decode(model, prefix, n_new, g, gen, corr):
    L.WM["corr"] = corr
    ctx = prefix[None].cuda()
    accepted, rounds, start = [], 0, ctx.shape[1]
    while ctx.shape[1] - start < n_new:
        drafts, qs = [], []
        for _ in range(g):
            x = torch.cat([ctx] + drafts, 1) if drafts else ctx
            q = probs(model, x, "draft", 1)[0]
            d = torch.multinomial(q, 1, generator=gen)
            drafts.append(d[None]); qs.append(q)
        x = torch.cat([ctx] + drafts, 1)
        p = probs(model, x, "verify", g + 1)
        n_acc, new = 0, []
        for j in range(g):
            dj = drafts[j][0, 0]
            if torch.rand((), device="cuda", generator=gen) < (p[j, dj] / qs[j][dj]).clamp(max=1):
                n_acc += 1; new.append(dj)
            else:
                r = (p[j] - qs[j]).clamp(min=0)
                new.append(torch.multinomial(r / r.sum(), 1, generator=gen)[0])
                break
        else:
            new.append(torch.multinomial(p[g], 1, generator=gen)[0])
        ctx = torch.cat([ctx, torch.stack(new)[None]], 1)
        accepted.append(n_acc); rounds += 1
    L.WM["corr"] = True
    return accepted


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B"); ap.add_argument("--data", default="data")
    ap.add_argument("--wq", default="rtn_asym", choices=["rtn_asym", "gptq"]); ap.add_argument("--verifier", default="w16")
    ap.add_argument("--corr", required=True); ap.add_argument("--gammas", default="4")
    ap.add_argument("--n-win", type=int, default=8); ap.add_argument("--prefix", type=int, default=384); ap.add_argument("--n-new", type=int, default=96)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-calib", type=int, default=64); ap.add_argument("--n-eval", type=int, default=32)
    a = ap.parse_args()
    model, mods, evals = build(a)
    print("loaded corrections:", load_corr(mods, a.corr), flush=True)
    res = dict(args=vars(a), runs={})
    for g in map(int, a.gammas.split(",")):
        for corr in (False, True):
            t0 = time.time(); per_win = []
            for w in range(a.n_win):
                gen = torch.Generator(device="cuda").manual_seed(1000 + w)      # common random numbers across configs
                acc = spec_decode(model, evals[w][:a.prefix], a.n_new, g, gen, corr)
                per_win.append(dict(accepted=acc))
            allacc = [x for r in per_win for x in r["accepted"]]
            tpr = sum(x + 1 for x in allacc) / len(allacc)
            key = f"g{g}_{'steps1+2' if corr else 'no_rotation'}"
            res["runs"][key] = dict(tokens_per_round=tpr, mean_accepted=tpr - 1, rounds=len(allacc),
                                    per_window_tpr=[sum(x + 1 for x in r["accepted"]) / len(r["accepted"]) for r in per_win],
                                    sec=round(time.time() - t0))
            print(key, f"tokens/round {tpr:.3f}  rounds {len(allacc)}  {time.time() - t0:.0f}s", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
