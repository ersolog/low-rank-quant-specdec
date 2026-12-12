"""Run one spec: build the cache transform, fit it (optional), evaluate held-out acceptance.

Spec fields (defaults in DEFAULTS):
  tf      transform config (see transforms.py); {"kind": "none"} is plain QuantSpec
  loss    {term: weight}; logit terms from objectives.py, plus mse_k4/mse_k8/mse_v4/mse_v8
  steps, lr, batch, n_cal, t_train   fitting schedule on WikiText-2 train windows
  group, bits, sink_fp               quantizer / buffer
"""
import argparse
import json
import math
import os
import time

import torch

from . import data
from .objectives import terms
from .paths import CACHE, MODEL, RUNS
from .sim import Sim
from .transforms import Transforms

DEFAULTS = {
    "tf": {"kind": "none"}, "loss": {"kl_pq": 1.0, "kl_fp": 1.0}, "steps": 0, "lr": 1e-3,
    "lr_draft": None, "lr_clip": 1e-2, "batch": 1, "n_cal": 64, "t_train": 1024, "group": 128, "bits": [4, 4],
    "sink_fp": False, "k_axis": "channel", "v_axis": "token", "clip_k": None, "clip_v": None,
    "widen": 1.0, "draft_wbits": None, "soft_range": False, "tune": [], "lr_tune": 1e-4, "seed": 0, "temp": 1.0, "warmup": 0.05, "floor": 0.05,
    "eval": {"wt2": 24, "gen_sample": 16, "gen_greedy": 16}, "t_eval": 2048, "save": False,
}
LOCAL = ("mse_k4", "mse_k8", "mse_v4", "mse_v8", "attn", "attn_fp", "attn4_fp", "wk4", "wk8", "wv4", "wv8")


def load_model():
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, device_map="cuda").eval()
    model.requires_grad_(False)
    return model


def statistics(sim, count=16, length=1024, seed=1234):
    """Calibration statistics per layer and KV head, first (sink) token left out.

    K   covariance of the cached keys (centred: a per-channel range ignores the mean)
    V   second moment of the cached values; VC their centred covariance
    Q   second moment of the queries that read each KV head
    O   Gram of the output-projection block that reads each KV head
    FK, FV  Fisher of the full-precision model's output w.r.t. a cached key / value:
            E[g g^T], g = d sum_s log p(y_s) / d cache entry, labels y_s sampled from p.
    """
    path = CACHE / (f"stats2_n{count}_t{length}.pt" if seed == 1234 else f"stats2_n{count}_t{length}_s{seed}.pt")
    if path.exists():
        return torch.load(path)
    ids_all = data.windows("train", count, length, seed=seed)
    width, heads, layers = sim.width, sim.kv_heads, len(sim.layers)
    total = {name: torch.zeros(layers, heads, width, width, dtype=torch.float64, device="cuda")
             for name in ("K", "V", "Q", "FK", "FV")}
    mean_k = torch.zeros(layers, heads, width, dtype=torch.float64, device="cuda")
    mean_v = torch.zeros(layers, heads, width, dtype=torch.float64, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(0)
    for ids in ids_all:
        ids = ids[None].cuda()
        leaves = []
        out = sim.forward(ids, quant=False, leaves=leaves)
        logits = sim.logits(out["p"], torch.arange(length, device="cuda"))[0]
        with torch.no_grad():
            labels = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
        torch.log_softmax(logits, -1).gather(-1, labels).sum().backward()
        with torch.no_grad():
            hidden = sim.core.embed_tokens(ids)
            cos, sin = sim.core.rotary_emb(hidden, torch.arange(length, device="cuda")[None])
            causal = torch.full((length, length), float("-inf"), device="cuda").triu(1)
            for index, layer in enumerate(sim.layers):
                q, k, v = sim.qkv(layer, hidden, cos, sin)
                grouped = q.reshape(1, heads, sim.rep, length, width)[:, :, :, 1:].reshape(heads, -1, width)
                for name, x in (("K", k[0, :, 1:]), ("V", v[0, :, 1:]), ("Q", grouped),
                                ("FK", leaves[index][0].grad[0, :, 1:]), ("FV", leaves[index][1].grad[0, :, 1:])):
                    x = x.double()
                    total[name][index] += x.transpose(-1, -2) @ x / x.shape[1] / count
                mean_k[index] += k[0, :, 1:].double().mean(1) / count
                mean_v[index] += v[0, :, 1:].double().mean(1) / count
                hidden = sim.finish(layer, hidden, sim.attend(q, k, v, None, None, None, causal,
                                                               layer.self_attn.scaling))
        del leaves, out, logits
    total["K"] = total["K"] - mean_k[..., :, None] * mean_k[..., None, :]
    total["VC"] = total["V"] - mean_v[..., :, None] * mean_v[..., None, :]  # centred, for per-channel ranges
    stats = {name: value.float().cpu() for name, value in total.items()}
    grams = []
    for layer in sim.layers:
        weight = layer.self_attn.o_proj.weight.double()  # [hidden, heads * width]
        blocks = weight.reshape(weight.shape[0], heads, sim.rep * width)
        gram = torch.einsum("ohi,ohj->hij", blocks, blocks)
        gram = gram.reshape(heads, sim.rep, width, sim.rep, width)
        grams.append(sum(gram[:, r, :, r, :] for r in range(sim.rep)))
    stats["O"] = torch.stack(grams).float().cpu()
    temporary = CACHE / f".stats.{os.getpid()}.tmp"
    torch.save(stats, temporary)
    temporary.rename(path)
    return stats


def build(sim, cfg, seed):
    if cfg.get("kind", "none") == "none":
        return None
    inits = cfg.get("init", "identity")
    names = inits.values() if isinstance(inits, dict) else [inits]
    need = any(n.startswith(("pca", "bal", "btc")) for n in names) or cfg.get("weight") in ("r", "f")
    stats = statistics(sim, cfg.get("stats_count", 16), 1024, cfg.get("stats_seed", 1234)) if need else None
    tf = Transforms(len(sim.layers), sim.kv_heads, sim.width, cfg, stats=stats, seed=seed)
    return tf.cuda()


def fit(sim, tf, spec, log, reference_model=None):
    reference_model = sim.model if reference_model is None else reference_model
    weights = {k: v for k, v in spec["loss"].items() if v}
    logit_terms = [k for k in weights if k not in LOCAL]
    need_draft = any(k not in ("kl_fp",) for k in logit_terms)
    need_fp = any(k in ("kl_fp", "kl_fq") for k in logit_terms)
    need_stats = any(k in LOCAL for k in weights)
    layerwise = not logit_terms  # only layer-local terms: fit layer by layer, nothing through depth
    local = {k: v for k, v in weights.items() if k in LOCAL}
    cal = data.windows("train", spec["n_cal"], spec["t_train"], seed=spec["seed"] + 100)
    named = list(tf.named_parameters()) if tf is not None else []
    slow = [p for n, p in named if n.startswith("P.")]
    fast = [p for n, p in named if n.startswith(("M.", "b."))]
    clips = [p for n, p in named if n.startswith("C.")]
    groups = [{"params": slow, "lr": spec["lr"]}] if slow else []
    if sim.tuned:
        groups.append({"params": sim.tuned, "lr": spec["lr_tune"]})
    if fast:
        groups.append({"params": fast, "lr": spec["lr_draft"] or spec["lr"]})
    if clips:
        groups.append({"params": clips, "lr": spec["lr_clip"]})
    optimizer = torch.optim.Adam(groups, betas=(0.9, 0.99))
    steps, warm = spec["steps"], max(1, int(spec["warmup"] * spec["steps"]))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        progress = (step - warm) / max(1, steps - warm)
        return spec["floor"] + (1 - spec["floor"]) * 0.5 * (1 + math.cos(math.pi * progress))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    generator = torch.Generator().manual_seed(spec["seed"])
    order = torch.cat([torch.randperm(len(cal), generator=generator)
                       for _ in range(steps * spec["batch"] // len(cal) + 1)])
    positions = torch.arange(sim.first_scored(), spec["t_train"], device="cuda")
    history, started = [], time.time()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        record = {}
        for b in range(spec["batch"]):
            ids = cal[order[step * spec["batch"] + b]][None].cuda()
            if layerwise:
                tf.refresh(leaf=True)
                out = sim.forward(ids, tf, draft=False, local={k: v / spec["batch"] for k, v in local.items()})
                tf.push()
                for name in local:
                    key = name if name in out["stats"][0] else name[4:]
                    value = sum(s[key] for s in out["stats"]) / len(out["stats"])
                    record[name] = record.get(name, 0.0) + value / spec["batch"]
                continue
            if tf is not None:
                tf.refresh()
            out = sim.forward(ids, tf, draft=need_draft, stats=need_stats)
            loss = 0.0
            if logit_terms:
                zp = sim.logits(out["p"], positions)[0]
                zq = sim.logits(out["q"], positions, draft=True)[0] if need_draft else zp
                zf = None
                if need_fp:
                    with torch.no_grad():
                        zf = reference_model(ids).logits[0, positions].float()
                values = terms(logit_terms, zp, zq, zf, temp=spec["temp"])
                for name in logit_terms:
                    value = values[name].mean()
                    loss = loss + weights[name] * value
                    record[name] = record.get(name, 0.0) + float(value) / spec["batch"]
            for name in weights:
                if name in LOCAL:
                    value = torch.stack([s[name[4:]] for s in out["stats"]]).mean()
                    loss = loss + weights[name] * value
                    record[name] = record.get(name, 0.0) + float(value) / spec["batch"]
            (loss / spec["batch"]).backward()
        optimizer.step()
        schedule.step()
        record["step"] = step
        history.append(record)
        if step % 10 == 0 or step == steps - 1:
            recent = history[-10:]
            mean = {k: sum(r[k] for r in recent) / len(recent) for k in record if k != "step"}
            log(f"step {step} " + " ".join(f"{k}={v:.5f}" for k, v in mean.items())
                + f" t={time.time() - started:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G")
    if tf is not None:
        tf.refresh()
    return history


def accepted(flags, gamma):
    """Speculative rounds over a 0/1 acceptance sequence: (accepted draft tokens, rounds)."""
    total = rounds = i = 0
    count = len(flags)
    while i < count:
        n = 0
        while n < gamma and i + n < count and flags[i + n]:
            n += 1
        total += n
        rounds += 1
        i += n + 1
    return total, rounds


@torch.no_grad()
def evaluate(sim, tf, ids_all, start, tag, reference_model=None):
    reference_model = sim.model if reference_model is None else reference_model
    names = ["kl_pq", "tv", "match", "kl_fp", "kl_fq", "match_fp"]
    per_seq = {k: [] for k in names + ["nll_p", "nll_q", "nll_f", "k4", "k8", "v4", "v8"]}
    lengths = {f"len_{m}{g}": [0, 0] for m in "sg" for g in (4, 8)}
    if tf is not None:
        tf.refresh()
    for number, ids in enumerate(ids_all):
        ids = ids[None].cuda()
        length = ids.shape[1]
        first = max(start, sim.first_scored())
        out = sim.forward(ids, tf, stats=True)
        hidden_f = reference_model.model(ids).last_hidden_state
        rows = {k: [] for k in names + ["nll_p", "nll_q", "nll_f"]}
        for lo in range(first, length, 512):
            positions = torch.arange(lo, min(lo + 512, length), device=ids.device)
            zp = sim.logits(out["p"], positions)[0]
            zq = sim.logits(out["q"], positions, draft=True)[0]
            zf = reference_model.lm_head(hidden_f[0, positions]).float()
            values = terms(names, zp, zq, zf)
            for k in names:
                rows[k].append(values[k])
            target = ids[0, (positions + 1).clamp_max(length - 1)][:, None]
            for k, z in (("nll_p", zp), ("nll_q", zq), ("nll_f", zf)):
                rows[k].append(-torch.log_softmax(z, -1).gather(-1, target).squeeze(-1))
        rows = {k: torch.cat(v) for k, v in rows.items()}
        for k in names:
            per_seq[k].append(float(rows[k].mean()))
        for k in ("nll_p", "nll_q", "nll_f"):
            per_seq[k].append(float(rows[k][:-1].mean()))
        for k in ("k4", "k8", "v4", "v8"):
            per_seq[k].append(float(torch.stack([s[k] for s in out["stats"]]).mean()))
        generator = torch.Generator().manual_seed(7919 * (number + 1) + len(tag))
        uniform = torch.rand(len(rows["tv"]), generator=generator)
        sampled = (uniform < (1 - rows["tv"]).cpu()).tolist()
        greedy = (rows["match"] > 0.5).cpu().tolist()
        for g in (4, 8):
            for mode, flags in (("s", sampled), ("g", greedy)):
                a, r = accepted(flags, g)
                lengths[f"len_{mode}{g}"][0] += a
                lengths[f"len_{mode}{g}"][1] += r
    result = {k: sum(v) / len(v) for k, v in per_seq.items()}
    result.update({k: a / max(1, r) for k, (a, r) in lengths.items()})
    result["n"] = len(ids_all)
    result["per_seq"] = {k: per_seq[k] for k in ("tv", "match", "kl_pq", "kl_fp")}
    return result


def eval_sets(spec):
    sets = {}
    for name, count in spec["eval"].items():
        if not count:
            continue
        if name == "wt2":
            sets[name] = (data.windows("test", count, spec["t_eval"]), 0)
        else:
            pack = data.generated(name[4:])
            sets[name] = (pack["ids"][:count], pack["start"])
    return sets


def prep(log):
    """Tokenise WikiText-2 and write full-precision sampled / greedy continuations."""
    from transformers import AutoTokenizer
    for split in ("train", "validation", "test"):
        log(f"{split}: {len(data.stream(split))} tokens")
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    prompts = data.windows("validation", 16, 1024).cuda()
    for mode in ("sample", "greedy"):
        torch.manual_seed(0)
        rows = []
        for lo in range(0, len(prompts), 8):
            kwargs = dict(max_new_tokens=1024, min_new_tokens=1024, do_sample=mode == "sample",
                          pad_token_id=tokenizer.eos_token_id)
            kwargs.update(dict(temperature=1.0, top_k=0, top_p=1.0) if mode == "sample"
                          else dict(temperature=None, top_k=None, top_p=None))
            with torch.no_grad():
                rows.append(model.generate(prompts[lo:lo + 8], **kwargs).cpu())
        ids = torch.cat(rows)
        torch.save({"ids": ids, "start": 1024}, CACHE / f"gen_{mode}.pt")
        log(f"gen_{mode}: {tuple(ids.shape)}")
        log(repr(tokenizer.decode(ids[0, 1024:1150])))
        log(repr(tokenizer.decode(ids[0, -120:])))


def selftest(log):
    model = load_model()
    sim = Sim(model)
    ids = data.windows("test", 2, 1024)[:1].cuda()
    with torch.no_grad():
        reference = model(ids).logits[0]
        mine = sim.logits(sim.forward(ids, quant=False)["p"], torch.arange(1024, device="cuda"))[0]
    log(f"manual vs HF max |dlogit| = {float((reference - mine).abs().max()):.3e} "
        f"(logit scale {float(reference.abs().max()):.1f})")
    with torch.no_grad():
        base = evaluate(sim, None, ids.cpu(), 0, "x")
        fixed = Transforms(len(sim.layers), sim.kv_heads, sim.width, {"kind": "fixed", "init": "identity"}).cuda()
        same = evaluate(sim, fixed, ids.cpu(), 0, "x")
    log("plain   " + json.dumps({k: round(v, 6) for k, v in base.items() if isinstance(v, float)}))
    log("id-tf   " + json.dumps({k: round(v, 6) for k, v in same.items() if isinstance(v, float)}))
    for length in (1024, 1536, 2048):
        torch.cuda.reset_peak_memory_stats()
        tf = Transforms(len(sim.layers), sim.kv_heads, sim.width, {"kind": "orth", "init": "identity"}).cuda()
        ids = data.windows("train", 1, length, seed=3).cuda()
        positions = torch.arange(sim.first_scored(), length, device="cuda")
        started = time.time()
        try:
            for _ in range(2):
                tf.refresh()
                out = sim.forward(ids, tf)
                zp, zq = sim.logits(out["p"], positions)[0], sim.logits(out["q"], positions)[0]
                with torch.no_grad():
                    zf = model(ids).logits[0, positions]
                values = terms(["kl_pq", "kl_fp"], zp, zq, zf)
                (values["kl_pq"].mean() + values["kl_fp"].mean()).backward()
                torch.cuda.synchronize()
            grad = tf.P["K"].grad.abs().mean().item(), tf.P["V"].grad.abs().mean().item()
            log(f"T={length}: {(time.time() - started) / 2:.2f}s/step, peak "
                f"{torch.cuda.max_memory_allocated() / 2**30:.1f}G, |grad| K {grad[0]:.2e} V {grad[1]:.2e}")
        except torch.OutOfMemoryError:
            log(f"T={length}: OOM")
        del tf
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    spec = dict(DEFAULTS)
    spec.update(json.load(open(args.spec)))
    folder = RUNS / spec["name"]
    folder.mkdir(parents=True, exist_ok=True)

    def log(message):
        print(message, flush=True)
    result = {"name": spec["name"], "spec": spec, "status": "running"}
    (folder / "result.json").write_text(json.dumps(result))
    try:
        if spec.get("job") == "prep":
            prep(log)
        elif spec.get("job") == "selftest":
            selftest(log)
        else:
            torch.manual_seed(spec["seed"])
            model = load_model()
            sim = Sim(model, spec["group"], spec["bits"], spec["sink_fp"], spec["k_axis"], spec["v_axis"],
                      spec["clip_k"], spec["clip_v"], spec["widen"], spec["draft_wbits"], spec["soft_range"],
                      spec["tune"])
            tf = build(sim, spec["tf"], spec["seed"])
            started = time.time()
            trainable = sim.tuned or (tf is not None and any(p.requires_grad for p in tf.parameters()))
            if spec["steps"] > 0 and trainable:
                history = fit(sim, tf, spec, log)
                result["history"] = history[::max(1, len(history) // 60)]
            result["fit_seconds"] = time.time() - started
            result["fit_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
            if tf is not None and spec["save"]:
                torch.save({k: v.half() for k, v in tf.state_dict().items()}, folder / "tf.pt")
            result["draft_bits"] = (tf.draft_bits(spec["bits"][0]) if tf is not None
                                    else {"K": spec["bits"][0], "V": spec["bits"][0], "mean": spec["bits"][0]})
            log(f"draft bits per scalar: {json.dumps(result['draft_bits'])}")
            result["eval"] = {}
            for name, (ids_all, start) in eval_sets(spec).items():
                result["eval"][name] = evaluate(sim, tf, ids_all, start, name)
                short = {k: round(v, 5) for k, v in result["eval"][name].items() if isinstance(v, float)}
                log(f"eval {name}: {json.dumps(short)}")
        result["status"] = "complete"
    except Exception as error:  # record the failure for the queue table, then re-raise
        result["status"] = "failed"
        result["error"] = repr(error)
        (folder / "result.json").write_text(json.dumps(result))
        raise
    (folder / "result.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
