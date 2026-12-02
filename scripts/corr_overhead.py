"""Cost of the low-rank output corrections in a Qwen3-1.7B draft decode step (batch 1, one token).

Analytic: extra bytes (B in fp16 + O) and FLOPs per token vs the 4-bit weights (Marlin, group 128) of all 7 projections x 28 layers.
Measured: the 196 W4 projections as real Marlin kernels, with and without the 140 corrections y + ((y B)(O - I)) B^T (3 fp16
matmuls each, B and O precomputed), captured in one CUDA graph so launch overhead does not hide the cost. Weight values are
random (speed does not depend on them). Attention, norms and the KV cache are not included, so the ratio is relative to the
projection (weight-read) time, which dominates a short-context draft step.
  python scripts/corr_overhead.py results/lowrank/corr_overhead.json   (needs the Marlin CUDA kernels: pip install third_party/marlin)
"""
import json, sys
import torch, marlin

H, I, Lyr, NQ, NKV, HD = 2048, 6144, 28, 16, 8, 128
PROJ = [("q_proj", H, NQ * HD, True), ("k_proj", H, NKV * HD, False), ("v_proj", H, NKV * HD, False),
        ("o_proj", NQ * HD, H, True), ("gate_proj", H, I, True), ("up_proj", H, I, True), ("down_proj", I, H, True)]


def analytic(k):
    w4 = sum(din * dout * 0.5 + (din // 128) * dout * 2 for _, din, dout, _ in PROJ) * Lyr          # packed int4 + fp16 scales
    cb = sum((dout * k * 2 + k * k * 2) for _, din, dout, c in PROJ if c) * Lyr                     # B fp16 + (O - I) fp16
    fw = sum(2 * din * dout for _, din, dout, _ in PROJ) * Lyr
    fc = sum(2 * dout * k * 2 + 2 * k * k for _, din, dout, c in PROJ if c) * Lyr
    return dict(w4_MB=w4 / 1e6, corr_MB=cb / 1e6, bytes_ratio=cb / w4, corr_MB_int8B=(cb / 2) / 1e6, flops_ratio=fc / fw)


def layer_mods(k):
    mods = []
    for _, din, dout, c in PROJ:
        lay = marlin.Layer(din, dout, groupsize=128).cuda()
        lay.B.random_(-2**31, 2**31 - 1); lay.s.copy_(torch.rand_like(lay.s) * 0.01)
        if c:
            B = torch.linalg.qr(torch.randn(dout, k, device="cuda")).Q.half(); OmI = (torch.eye(k, device="cuda") * 0.01).half()
            corr = (B, OmI, (OmI @ B.T).contiguous())             # M = (O - I) B^T precomputed for the 2-kernel form
        else:
            corr = None
        mods.append((lay, corr))
    return mods


def bench(k, use_corr, reps=200, fused=False):
    layers = [layer_mods(k) for _ in range(Lyr)]
    x = torch.randn(1, H, device="cuda", dtype=torch.half); xi = torch.randn(1, I, device="cuda", dtype=torch.half)

    def step():
        outs = []
        for mods in layers:
            for (lay, corr), (_, din, _, _) in zip(mods, PROJ):
                y = lay(x if din == H else xi)
                if use_corr and corr is not None:
                    B, OmI, M = corr
                    y = torch.addmm(y, y @ B, M) if fused else y + ((y @ B) @ OmI) @ B.T
                outs.append(y)
        return outs
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    for _ in range(20):
        g.replay()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); e0.record()
    for _ in range(reps):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


if __name__ == "__main__":
    res = {"gpu": torch.cuda.get_device_name()}
    base = bench(96, False)
    res["w4_projections_ms"] = base
    for k in (32, 64, 96, 128):
        t = bench(k, True); tf = bench(k, True, fused=True)
        res[f"k{k}"] = dict(analytic(k), measured_ms=t, measured_overhead=t / base - 1, two_kernel_ms=tf, two_kernel_overhead=tf / base - 1)
        print(f"k={k}: W4 projections {base:.3f} ms, +corrections {t:.3f} ms (+{100 * (t / base - 1):.1f}%), "
              f"2-kernel {tf:.3f} ms (+{100 * (tf / base - 1):.1f}%), bytes +{100 * res[f'k{k}']['bytes_ratio']:.1f}%, FLOPs +{100 * res[f'k{k}']['flops_ratio']:.1f}%", flush=True)
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "results/lowrank/corr_overhead.json", "w"), indent=1)
