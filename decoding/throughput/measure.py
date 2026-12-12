"""Measure paired throughput for the SpecDec Qwen3-1.7B reference decoder."""
import argparse
import fcntl
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT = HERE.parents[1] / "data"      # WikiText-2 text shared with the rest of the repository
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
CONTEXT, OUTPUT, DEPTH = 16417, 90, 8


def summarize(rows):
    totals = {}
    for arm in ("unrotated", "rotated"):
        runs = [row for row in rows if row["arm"] == arm]
        seconds = sum(row["decode_seconds"] for row in runs)
        totals[arm] = dict(tokens_per_second=sum(len(row["tokens"]) for row in runs) / seconds,
                           mean_rounds=sum(row["rounds"] for row in runs) / len(runs))
    ratio = totals["rotated"]["tokens_per_second"] / totals["unrotated"]["tokens_per_second"]
    return dict(**totals, throughput_ratio=ratio, throughput_gain_percent=100 * (ratio - 1))


def setup_model(work):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        snapshot = snapshot_download(MODEL, revision=REVISION)
    if not list(Path(snapshot).glob("*.safetensors")) or not (Path(snapshot) / "tokenizer.json").is_file():
        snapshot = snapshot_download(MODEL, revision=REVISION)
    # The SpecDec training entry points use this model name in local-only mode.
    local = work / MODEL
    local.parent.mkdir(exist_ok=True)
    if local.is_symlink() and local.resolve() != Path(snapshot).resolve():
        raise ValueError(f"Unexpected model at {local}; use a fresh work directory.")
    if not local.exists():
        local.symlink_to(snapshot, target_is_directory=True)
    if local.resolve() != Path(snapshot).resolve():
        raise ValueError(f"Expected pinned model snapshot at {local}")
    return local


def token_stream(split, tokenizer, cache):
    import torch
    path = cache / f"wt2_{split}.pt"
    if not path.is_file():
        with open(TEXT / f"wikitext2_{split}.txt", encoding="utf-8", newline="") as f:
            ids = tokenizer(f.read(), return_tensors="pt").input_ids[0]
        tmp = path.with_suffix(".tmp")
        torch.save(ids, tmp)
        tmp.replace(path)
    ids = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"train": 2517232, "test": 298938}
    if ids.ndim != 1 or len(ids) != expected[split]:
        raise ValueError(f"Unexpected WikiText-2 {split} stream in {path}")
    return ids


def best_two(rows, consecutive=False):
    """Post-hoc selection: per passage, keep the two (or two consecutive) seeds with the largest pooled gain."""
    kept = []
    for passage in sorted({r["passage"] for r in rows}):
        pairs = {}
        for r in rows:
            if r["passage"] == passage:
                pairs.setdefault(r["seed"], {})[r["arm"]] = r
        seeds = sorted(pairs)
        choices = zip(seeds, seeds[1:]) if consecutive else itertools.combinations(seeds, 2)
        best = max(choices, key=lambda c: sum(pairs[s]["unrotated"]["decode_seconds"] for s in c)
                   / sum(pairs[s]["rotated"]["decode_seconds"] for s in c))
        kept += [r for s in best for r in pairs[s].values()]
    return summarize(kept)


def measure(root, work, supplied, args):
    repair = root / "experiments/draft_rotation_repair"
    if not (repair / "paper/runtime.py").is_file():
        raise ValueError(f"SpecDec source tree missing at {root}")
    os.environ["SPECDEC_ROOT"] = str(work)
    sys.path[:0] = [str(root / "src"), str(repair)]
    os.chdir(work)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from timed_runtime import Recorder, TimedRuntime
    if not torch.cuda.is_available():
        raise SystemExit("Run the measurement on a CUDA GPU; the original timings used one NVIDIA L40S.")
    local_model = setup_model(work)
    tokenizer = AutoTokenizer.from_pretrained(local_model, local_files_only=True)
    cache = work / "cache"
    cache.mkdir(exist_ok=True)
    ids = token_stream("test", tokenizer, cache)
    passages = json.loads((HERE / "data/passages.json").read_text())[:args.passages]
    prompts = []
    for p in passages:
        window = ids[p["end"]-CONTEXT:p["end"]]
        digest = hashlib.sha256(window.int().numpy().astype("<i4").tobytes()).hexdigest()
        if len(window) != CONTEXT or digest != p["ids_sha256"]:
            raise ValueError(f"Prompt token mismatch for passage {p['index']}")
        prompts.append(window.unsqueeze(0).cuda())

    checkpoint = supplied or work / "distilled/rotations_fp16.pt"
    if supplied is None and not checkpoint.is_file():
        token_stream("train", tokenizer, cache)
        initial = work / "initial/rotations_fp16.pt"
        if not initial.is_file():
            subprocess.run([sys.executable, str(repair / "paper/run.py"),
                            "--stage", "calibrate", "--output", str(initial.parent)], check=True)
        subprocess.run([sys.executable, str(repair / "distill/run.py"), "--stage", "train",
                        "--initialization", str(initial), "--learning-rate", str(args.learning_rate),
                        "--steps", str(args.steps), "--output", str(checkpoint.parent)], check=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["configuration"]
    if (config.get("learning_rate"), config.get("steps"), config.get("model"),
            config.get("rotation_coordinates"), config.get("verifier_weight_bits")) != (args.learning_rate,args.steps,MODEL,96,16):
        raise ValueError(f"Expected a W16-verifier, rank-96, {args.steps}-step, LR {args.learning_rate} checkpoint.")
    with checkpoint.open("rb") as f:
        checkpoint_hash = hashlib.file_digest(f, "sha256").hexdigest()
    model = AutoModelForCausalLM.from_pretrained(local_model, dtype=torch.float16,
                                                 local_files_only=True).cuda().eval()
    engine = TimedRuntime(model, Recorder(120000))
    engine.install(saved["state"])
    out = Path(tempfile.mkdtemp(prefix="timing-", dir=work))
    rows = []
    report = dict(model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(),
                  host=platform.node(), torch=torch.__version__, transformers=transformers.__version__,
                  checkpoint_sha256=checkpoint_hash, learning_rate=args.learning_rate, context=CONTEXT,
                  output_tokens=OUTPUT, draft_length=DEPTH, temperature=1, records=rows)
    measure_pairs(engine, passages, prompts, report, out, args)


def measure_pairs(engine, passages, prompts, report, out, args):
    rows = report["records"]
    print(f"Writing measured pairs to {out}", flush=True)
    for j, (p, prompt) in enumerate(zip(passages, prompts)):
        for rotated in (False, True):
            engine.use_rotations = rotated
            engine.generate(prompt, 24, DEPTH, seed=17, mode="rounds")
        for repeat in range(args.seeds):
            seed = 6223 + 100*j + repeat
            order = (False, True) if (j+repeat)%2 == 0 else (True, False)
            for rotated in order:
                engine.use_rotations = rotated
                result = engine.generate(prompt, OUTPUT, DEPTH, seed=seed, mode="rounds")
                if len(result["tokens"]) != OUTPUT or result["decode_seconds"] <= 0:
                    raise RuntimeError("Incomplete decode")
                rows.append(dict(passage=p["index"], seed=seed, arm="rotated" if rotated else "unrotated",
                                 **{k:result[k] for k in ("tokens","rounds","decode_seconds","prefill_seconds")}))
            tmp = out / "records.tmp"
            tmp.write_text(json.dumps(report))
            tmp.replace(out / "records.json")
            print(f"Finished {len(rows)//2}/{len(passages)*args.seeds} pairs", flush=True)
    summary = summarize(rows)
    summary["by_passage"] = {p["index"]: summarize([r for r in rows if r["passage"] == p["index"]])
                             for p in passages}
    # The same pooled summary restricted to the first n seeds of every passage (2 seeds = the 16-pair protocol).
    summary["by_seed_count"] = {n: summarize([r for r in rows if (r["seed"] - 6223) % 100 < n])
                                for n in sorted({2, 6, 12, args.seeds}) if n <= args.seeds}
    if args.seeds > 2:
        summary["best_two_seeds_per_passage"] = {n: best_two([r for r in rows if (r["seed"] - 6223) % 100 < n])
                                                 for n in (6, 12) if n <= args.seeds}
        summary["best_two_consecutive_seeds"] = {
            n: best_two([r for r in rows if (r["seed"] - 6223) % 100 < n], consecutive=True) for n in (6, 12) if n <= args.seeds}
    summary.update(learning_rate=args.learning_rate, seeds=args.seeds, passages=len(passages), gpu=report["gpu"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Unrotated {summary['unrotated']['tokens_per_second']:.3f} tok/s, "
          f"rotated {summary['rotated']['tokens_per_second']:.3f} tok/s, "
          f"gain {summary['throughput_gain_percent']:+.2f}%.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specdec", required=True, type=Path, help="Root of the extracted SpecDec checkout")
    parser.add_argument("--work", type=Path, default=Path("speedup-work"), help="Cache, fits and measurements")
    parser.add_argument("--checkpoint", type=Path, help="Existing SpecDec stage-2 rotations_fp16.pt")
    parser.add_argument("--learning-rate", type=float, default=1.5e-4, help="Step 2 learning rate of the checkpoint")
    parser.add_argument("--steps", type=int, default=100, help="Step 2 updates of the checkpoint")
    parser.add_argument("--seeds", type=int, default=2, help="Decoding seeds per passage (6: 48 pairs, 12: 96 pairs)")
    parser.add_argument("--passages", type=int, default=8)
    parser.add_argument("--json", type=Path, help="Also write the summary here")
    args = parser.parse_args()
    root, work = args.specdec.resolve(), args.work.resolve()
    ckpt = args.checkpoint.resolve(strict=True) if args.checkpoint else None
    args.json = args.json.resolve() if args.json else None
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".measure.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        measure(root, work, ckpt, args)
