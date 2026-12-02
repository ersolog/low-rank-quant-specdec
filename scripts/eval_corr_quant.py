"""Can the low-rank corrections be stored compactly? Load saved (B, O), quantize B to int8 / int4 (symmetric, per output
column of B in groups of 128 rows) and O to fp16, and re-measure held-out rejection (32 WikiText windows, as lowrank_rot.py).
Inference-style: the quantized B is used as stored (no re-orthonormalization).
  python scripts/eval_corr_quant.py --wq rtn_asym --verifier w16 --corr results/lowrank/corr_....pt --out results/lowrank/corrq_....json
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lowrank_rot as L
from spec_mc import build


def qsym(B, bits, group=128):
    d, k = B.shape
    Bg = B.reshape(d // group, group, k)
    s = Bg.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return (torch.round(Bg / s).clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * s).reshape(d, k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B"); ap.add_argument("--data", default="data")
    ap.add_argument("--wq", default="rtn_asym", choices=["rtn_asym", "gptq"]); ap.add_argument("--verifier", default="w16")
    ap.add_argument("--corr", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-calib", type=int, default=64); ap.add_argument("--n-eval", type=int, default=32)
    a = ap.parse_args()
    model, mods, evals = build(a)
    C = torch.load(a.corr)
    for n in C:
        mods[n].Bp = torch.nn.Parameter(torch.zeros(1))         # mark as corrected; R_parts overridden below
    res = dict(args=vars(a))
    for label, bits in (("fp32", None), ("fp16", 16), ("int8", 8), ("int4", 4)):
        for n, (B, O) in C.items():
            B, O = B.cuda(), O.cuda()
            Bq = B if bits is None else (B.half().float() if bits == 16 else qsym(B, bits))
            Oq = O if bits is None else O.half().float()
            mods[n].R_parts = (lambda Bq=Bq, Oq=Oq: (Bq, Oq))
        r = L.evaluate(model, evals)
        res[label] = r
        print(label, f"rejection {r['rejection']:.4f}  KL {r['vocab_kl']:.5f}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
