"""Draft-verifier and fidelity terms on next-token logits ([N, vocab])."""
import torch


def terms(names, zp, zq, zf=None, temp=1.0):
    """Per-position values of the requested terms.

    p = verifier (8-bit cache), q = drafter (4-bit cache), f = full precision.
    kl_pq   KL(p || q)                 kl_qp  KL(q || p)            js   Jensen-Shannon
    tv      total variation            logacc -log(1 - TV) = -log one-step acceptance
    bhat    -log sum sqrt(p q)         klt    temp * KL(p_temp || q_temp)
    margin  max_j zq_j - zq_a, a = argmax p (greedy zero-margin hinge)
    kl_fp   KL(f || p)                 kl_fq  KL(f || q)
    """
    out = {}
    lp = torch.log_softmax(zp, -1)
    lq = torch.log_softmax(zq, -1)
    p, q = lp.exp(), lq.exp()
    for name in names:
        if name == "kl_pq":
            out[name] = (p * (lp - lq)).sum(-1)
        elif name == "kl_qp":
            out[name] = (q * (lq - lp)).sum(-1)
        elif name == "js":
            mid = torch.log((p + q) / 2 + 1e-30)
            out[name] = 0.5 * (p * (lp - mid)).sum(-1) + 0.5 * (q * (lq - mid)).sum(-1)
        elif name == "tv":
            out[name] = 0.5 * (p - q).abs().sum(-1)
        elif name == "logacc":
            out[name] = -torch.log(torch.minimum(p, q).sum(-1).clamp_min(1e-6))
        elif name == "bhat":
            out[name] = -torch.log(torch.exp(0.5 * (lp + lq)).sum(-1).clamp_min(1e-6))
        elif name == "klt":
            lpt = torch.log_softmax(zp / temp, -1)
            lqt = torch.log_softmax(zq / temp, -1)
            out[name] = temp * (lpt.exp() * (lpt - lqt)).sum(-1)
        elif name == "margin":
            top = zp.argmax(-1, keepdim=True)
            out[name] = zq.max(-1).values - zq.gather(-1, top).squeeze(-1)
        elif name == "kl_fp":
            lf = torch.log_softmax(zf, -1)
            out[name] = (lf.exp() * (lf - lp)).sum(-1)
        elif name == "kl_fq":
            lf = torch.log_softmax(zf, -1)
            out[name] = (lf.exp() * (lf - lq)).sum(-1)
        elif name == "match":
            out[name] = (zp.argmax(-1) == zq.argmax(-1)).float()
        elif name == "match_fp":
            out[name] = (zp.argmax(-1) == zf.argmax(-1)).float()
        else:
            raise ValueError(name)
    return out
