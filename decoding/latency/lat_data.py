"""Build the latency-breakdown tables from lat_timing.py records.

Usage: python3 -I lat_data.py <raw dir> <out dir>

<raw dir> holds decodes_ctx<L>.jsonl[.gz], reference_ctx<L>.jsonl[.gz] and meta_ctx<L>.json.

Components, ms per speculative round (as figures/scripts/fig_runtime_data.py, Figure C):
  draft_model   phases "draft" - nested "rotation" (rotation runs inside the draft forward; counted once)
  rotation      nested "rotation" (0 for No rotation)
  verification  phases "verify": verifier forward on pending + proposals, lm_head, softmax
  kv_reject     phases "kv_draft_append" + "kv_commit" + "reject"
  other         phases "other": verify-input tensor, Python work between rounds
The five parts sum to the phases-mode round time.

Pooled value (plotted): per phases repeat, sum over prompts and rounds / number of rounds; mean over repeats.
Rotation: nested-mode rotation total / rounds, pooled over the nested repeats (subtracted from each phases repeat).
Spread:
  *_rep_min / *_rep_max  min and max over phases repeats of the pooled value
  *_prm_min / *_prm_max / *_prm_sd  min, max and standard deviation over prompts of the per-prompt value
                         (per prompt: its own sum / its own rounds, mean over repeats)
shortened_round_pct: share of rounds with fewer than gamma drafted tokens.
Throughput: rounds mode, tokens/s per decode = output tokens / decode wall time; median over prompts.
"""
import csv
import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METHODS = ("no_rotation", "step1", "steps12")
NAMES = {"no_rotation": "No rotation", "step1": "Step 1 only", "steps12": "Steps 1 and 2"}
PARTS = ("draft_model", "rotation", "verification", "kv_reject", "other")


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def files(raw, stem):
    out = {}
    for path in sorted(raw.glob(f"{stem}_ctx*.jsonl*")):
        out[path.name.split(".")[0]] = path      # prefer whichever exists; .gz and plain are the same data
    return list(out.values())


def summed(records, key):
    total = defaultdict(float)
    for r in records:
        for row in r["events"][key]:
            for label, value in row.items():
                total[label] += value
    return total


def parts_of(phases, nested_rot_per_round):
    """phases: list of records (one prompt or many); returns the five parts per round."""
    n = sum(r["rounds"] for r in phases)
    t = summed(phases, "phases_ms")
    rotation = nested_rot_per_round
    return {"draft_model": t["draft"] / n - rotation, "rotation": rotation, "verification": t["verify"] / n,
            "kv_reject": (t["kv_draft_append"] + t["kv_commit"] + t["reject"]) / n, "other": t["other"] / n,
            "round_phases_mode": sum(sum(r["events"]["round_ms"]) for r in phases) / n}


def main():
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    records = [r for p in files(raw, "decodes") for r in read_jsonl(p)]
    references = [r for p in files(raw, "reference") for r in read_jsonl(p)]
    metas = {json.loads(p.read_text())["context"]: json.loads(p.read_text()) for p in sorted(raw.glob("meta_ctx*.json"))}
    # Drop duplicates written by a requeued job (same key): keep the first.
    seen, unique = set(), []
    for r in records:
        key = (r["context"], r["repeat"], r["mode"], r["method"], r["depth"], r["prompt_id"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    duplicates = len(records) - len(unique)
    records = unique
    by = defaultdict(list)
    for r in records:
        by[(r["context"], r["depth"], r["method"], r["mode"])].append(r)
    contexts = sorted({r["context"] for r in records})
    depths = sorted({r["depth"] for r in records})

    sequences = defaultdict(set)
    for r in records:
        sequences[(r["context"], r["depth"], r["method"], r["prompt_id"])].add(r["tokens_sha256"])
    checks = {"records": len(records), "duplicates_dropped": duplicates,
              "sequences_with_more_than_one_token_list": sorted(list(map(str, k)) for k, v in sequences.items() if len(v) > 1),
              "hosts": {str(c): sorted({r["host"] for r in records if r["context"] == c}) for c in contexts},
              "gpus": {str(c): metas[c]["gpu"] for c in contexts if c in metas},
              "jobs": {str(c): sorted({str(r["slurm_job_id"]) for r in records if r["context"] == c}) for c in contexts},
              "restarts": sorted({str(r.get("slurm_restart_count", "0")) for r in records}),
              "checkpoint_sha256": {str(c): {"step1": metas[c]["step1_sha256"], "steps12": metas[c]["steps12_sha256"],
                                             "draft_weights": metas[c]["draft_weights"]} for c in contexts if c in metas}}

    rows, per_prompt_rows = [], []
    for context in contexts:
        for depth in depths:
            for method in METHODS:
                phases = by[(context, depth, method, "phases")]
                nested = by[(context, depth, method, "nested")]
                plain = by[(context, depth, method, "rounds")]
                if not phases or not nested:
                    raise ValueError(f"missing phases or nested records: {context} {depth} {method}")
                pids = sorted({r["prompt_id"] for r in phases})
                if {r["prompt_id"] for r in nested} != set(pids):
                    raise ValueError(f"nested prompts differ from phases prompts: {context} {depth} {method}")
                rounds_of = {r["prompt_id"]: r["rounds"] for r in nested}
                for r in phases + plain:
                    if r["rounds"] != rounds_of[r["prompt_id"]]:
                        raise AssertionError("modes produced different round counts")
                n_rounds = sum(rounds_of.values())
                nested_tot = summed(nested, "nested_ms")
                n_nested_rounds = sum(r["rounds"] for r in nested)
                rot = nested_tot["rotation"] / n_nested_rounds
                repeats = sorted({r["repeat"] for r in phases})
                per_rep = defaultdict(list)
                for rep in repeats:
                    group = [r for r in phases if r["repeat"] == rep]
                    if sorted(r["prompt_id"] for r in group) != pids:
                        raise ValueError(f"repeat {rep} incomplete: {context} {depth} {method}")
                    for k, v in parts_of(group, rot).items():
                        per_rep[k].append(v)
                    per_rep["total"].append(sum(per_rep[k][-1] for k in PARTS))
                # Per prompt: rotation from that prompt's nested decodes; parts averaged over repeats.
                per_prm = defaultdict(list)
                for pid in pids:
                    nest = [r for r in nested if r["prompt_id"] == pid]
                    rot_p = summed(nest, "nested_ms")["rotation"] / sum(r["rounds"] for r in nest)
                    reps = [parts_of([r], rot_p) for r in phases if r["prompt_id"] == pid]
                    vals = {k: statistics.mean(x[k] for x in reps) for k in reps[0]}
                    vals["total"] = sum(vals[k] for k in PARTS)
                    for k, v in vals.items():
                        per_prm[k].append(v)
                    per_prompt_rows.append({"context": context, "depth": depth, "method": method, "prompt_id": pid,
                                            "rounds": rounds_of[pid], **{k: round(v, 4) for k, v in vals.items()}})
                row = {"context": context, "depth": depth, "method": method, "name": NAMES[method],
                       "prompts": len(pids), "phases_repeats": len(repeats),
                       "nested_repeats": len({r["repeat"] for r in nested}),
                       "rounds_repeats": len({r["repeat"] for r in plain}), "rounds_per_repeat": n_rounds}
                for k in PARTS + ("total", "round_phases_mode"):
                    row[k] = statistics.mean(per_rep[k])
                    row[k + "_rep_min"], row[k + "_rep_max"] = min(per_rep[k]), max(per_rep[k])
                    row[k + "_prm_min"], row[k + "_prm_max"] = min(per_prm[k]), max(per_prm[k])
                    row[k + "_prm_sd"] = statistics.stdev(per_prm[k]) if len(per_prm[k]) > 1 else 0.0
                row["rotation_share_pct"] = 100 * row["rotation"] / row["total"]
                row["unexplained_ms"] = row["round_phases_mode"] - row["total"]
                row["round_nested_mode"] = sum(sum(r["events"]["round_ms"]) for r in nested) / n_nested_rounds
                row["kv_read_draft"] = nested_tot["kv_read_draft"] / n_nested_rounds
                row["kv_read_verify"] = nested_tot["kv_read_verify"] / n_nested_rounds
                row["accepted_per_round"] = sum(r["accepted"] for r in nested) / n_nested_rounds
                row["proposed_per_round"] = sum(r["proposed"] for r in nested) / n_nested_rounds
                # Rounds the runtime shortened below the nominal depth (end of the 90 tokens, or a full FP16 buffer).
                row["shortened_round_pct"] = 100 * sum(prop < depth for r in nested for _, prop in r["per_round"]) / n_nested_rounds
                row["rotation_per_draft_forward"] = row["rotation"] / row["proposed_per_round"]
                row["draft_phase_per_forward"] = (row["draft_model"] + row["rotation"]) / row["proposed_per_round"]
                if plain:
                    n_plain = sum(r["rounds"] for r in plain)
                    row["round_rounds_mode"] = sum(sum(r["events"]["round_ms"]) for r in plain) / n_plain
                    row["phase_overhead_pct"] = 100 * (row["round_phases_mode"] / row["round_rounds_mode"] - 1)
                    row["nested_overhead_pct"] = 100 * (row["round_nested_mode"] / row["round_rounds_mode"] - 1)
                    row["tps_median"] = statistics.median(r["tokens_per_second"] for r in plain)
                    row["prefill_s"] = statistics.mean(r["prefill_seconds"] for r in plain)
                    row["wall_minus_events_ms_per_decode"] = statistics.mean(
                        1000 * r["decode_seconds"] - r["events"]["decode_event_ms"] for r in plain)
                rows.append(row)
    base = {(r["context"], r["depth"]): r for r in rows if r["method"] == "no_rotation"}
    for r in rows:   # rotation cross-check without nested events
        r["draft_per_forward_minus_no_rotation"] = r["draft_phase_per_forward"] - \
            base[(r["context"], r["depth"])]["draft_phase_per_forward"]
        # The same, per round: rotation cost without per-hook events (phases-mode draft time only).
        r["rotation_xcheck_per_round"] = r["draft_per_forward_minus_no_rotation"] * r["proposed_per_round"]
    checks["max_abs_unexplained_ms"] = max(abs(r["unexplained_ms"]) for r in rows)
    ref = {}
    for context in contexts:
        for phase in ("start", "end"):
            values = [r["tokens_per_second"] for r in references if r["context"] == context and r["reference_phase"] == phase]
            if values:
                ref[f"{context}_{phase}"] = statistics.mean(values)
    checks["reference_tokens_per_second"] = ref

    out.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with (out / "latency-full.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    with (out / "latency-per-prompt.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_prompt_rows[0]))
        w.writeheader()
        w.writerows(per_prompt_rows)
    # Plot table in the format of figures/data/fig-runtime.csv (read by figures/fig-runtime-column-tall.tex).
    plot = ("panel", "context", "depth", "x", "method") + PARTS + ("total", "tps_median", "accepted_per_round")
    with (out / "fig-runtime.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(plot)
        for row in rows:
            w.writerow([f"d{row['depth']}c{row['context']}", row["context"], row["depth"], METHODS.index(row["method"]),
                        row["method"]] + [f"{row[k]:.2f}" for k in PARTS] +
                       [f"{row['total']:.1f}", f"{row.get('tps_median', float('nan')):.2f}", f"{row['accepted_per_round']:.3f}"])
    (out / "latency-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
