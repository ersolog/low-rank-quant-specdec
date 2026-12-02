"""Expected tokens per speculative round from per-position acceptance probabilities (teacher-forced).

alpha_{tag}.pt (from lowrank_rot.py --save-alpha) holds, per stage, alpha[w, t] = 1 - TV(p_t, q_t) on held-out window w.
A round that starts at position t with draft length g accepts draft j only if drafts 1..j-1 were accepted, so
    E[accepted | t, g] = sum_{j=1..g} prod_{i=0..j-1} alpha[t+i],     tokens per round = E[accepted] + 1
(the +1 is the verifier's correction or bonus token). Averaged over all start positions. This is the teacher-forced
approximation (the prefix is the reference text, not the draft's own samples); spec_mc.py checks it by real sampling.
Also: paired bootstrap over windows for differences between stages / runs.

  python scripts/accept_len.py results/lowrank/alpha_rtn_asym_vw16_k96_both_lr1.5e-5.pt [...]
"""
import os, sys, json
import torch

GAMMAS = (1, 2, 3, 4, 5, 6, 7, 8)


def tokens_per_round(alpha, g):
    """alpha: (W, T) float. Returns per-window mean tokens per round for draft length g, shape (W,)."""
    a = alpha.double()
    W, T = a.shape
    n = T - g + 1
    acc = torch.zeros(W, n, dtype=torch.float64)
    run = torch.ones(W, n, dtype=torch.float64)
    for j in range(g):
        run = run * a[:, j:j + n]
        acc += run
    return (acc + 1).mean(1)


def boot_diff(x, y, n=10000, seed=0):
    """Paired bootstrap over windows: mean(x - y) and 95% CI."""
    d = (torch.as_tensor(x, dtype=torch.float64) - torch.as_tensor(y, dtype=torch.float64))
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(d), (n, len(d)), generator=g)
    m = d[idx].mean(1)
    return d.mean().item(), m.quantile(0.025).item(), m.quantile(0.975).item()


def summarize(path):
    A = torch.load(path)
    out = {}
    for stage, a in A.items():
        out[stage] = {g: tokens_per_round(a.float(), g) for g in GAMMAS}
    return A, out


if __name__ == "__main__":
    res = {}
    for p in sys.argv[1:]:
        A, out = summarize(p)
        name = p.split("alpha_")[-1].removesuffix(".pt")
        res[name] = {s: {g: v.mean().item() for g, v in d.items()} for s, d in out.items()}
        print(name)
        for s, d in out.items():
            print(f"  {s:12s} alpha {A[s].float().mean().item():.4f}  tokens/round " + " ".join(f"g{g}:{v.mean():.3f}" for g, v in d.items()))
        st = list(out)
        for a_, b_ in zip(st, st[1:]):
            for g in (4, 8):
                m, lo, hi = boot_diff(out[b_][g], out[a_][g])
                print(f"  {b_} - {a_} @g{g}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    json.dump(res, open(os.path.join(os.environ.get("LOWRANK_RESULTS", "results/lowrank"), "accept_len_summary.json"), "w"), indent=1)
