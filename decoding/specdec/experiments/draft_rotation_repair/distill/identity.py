"""Matched Step-2-only control: retain the bases, initialize rotations to identity."""
import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "src")]

import torch

from distill import run
from distill.evaluate import diagnostic
from distill.runtime import DistillRuntime
from paper.run import paired_interval, test_inputs, write


def identity_state(state):
    """Preserve every calibration basis, discarding only the Procrustes rotation."""
    return {"projections": {
        name: (basis.clone(), torch.eye(rotation.shape[-1], dtype=rotation.dtype,
                                       device=rotation.device).expand_as(rotation).clone())
        for name, (basis, rotation) in state["projections"].items()
    }}


def matched_configuration(reference, initialization):
    config = json.loads((reference / "configuration.json").read_text())
    completed = json.loads((reference / "completed.json").read_text())
    if (completed["configuration"] != config or completed["stage"] != "all"
            or not completed["verifier_unchanged"]):
        raise ValueError("Reference run must have completed with the same fixed verifier")
    args = SimpleNamespace(**{key: config[key] for key in
                           ("model", "calibration_windows", "steps", "learning_rate", "loss_scale")},
                           initialization=initialization)
    if run.configuration(args) != config:
        raise ValueError("Reference configuration differs from current code or initialization")
    control = dict(config)
    control.update({"ablation": "Step 2 only: same bases, O=I, train both B and O",
                    "identity_runner_sha256": run.sha256(Path(__file__)),
                    "reference_directory": str(reference.resolve()),
                    "reference_sha256": {name: run.sha256(reference / name) for name in
                        ("configuration.json", "completed.json", "evaluation_protocol.json",
                         "first_proposal.json")}})
    return args, control


def initialize(args, out, config):
    path = out / "initial_rotations_fp16.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["configuration"] != config:
            raise ValueError("Identity initialization configuration differs")
        return saved["state"]
    saved = torch.load(args.initialization, map_location="cpu", weights_only=True)
    if saved["configuration"] != run.initialization_configuration(args):
        raise ValueError("Source checkpoint does not match the reference calibration setup")
    initial = identity_state(saved["state"])
    run.save(path, {"configuration": config, "state": initial})
    return initial


def evaluate(runtime, out, reference, trained):
    windows, _, offsets = test_inputs()
    reference_protocol = json.loads((reference / "evaluation_protocol.json").read_text())
    if offsets["first_proposal_offsets"] != reference_protocol["first_proposal_offsets"]:
        raise ValueError("Held-out windows differ from the reference experiment")
    controls = json.loads((reference / "first_proposal.json").read_text())
    if any(len(controls[name]["per_window_tv"]) != len(windows)
           for name in ("baseline", "closed_form", "distilled")):
        raise ValueError("Reference diagnostic has a different number of windows")
    runtime.trainable = None
    runtime.use_rotations = True
    runtime.install(trained)
    result = diagnostic(runtime, windows)
    write(out / "first_proposal.json", {"identity_kl": result})
    write(out / "evaluation_protocol.json", {
        **offsets, "windows": len(windows), "window_length": windows.shape[1],
        "excluded_initial_positions": runtime.first_scored(),
        "teacher_distribution": "identical fixed canonical W16KV8 for every method",
        "evaluation": "teacher-forced first-proposal rejection and full-vocabulary KL",
        "reference_directory": str(reference.resolve()), "generation_timing": False})
    comparisons = {}
    for name in ("baseline", "closed_form", "distilled"):
        comparisons[f"identity_kl_minus_{name}_rejection_pp"] = paired_interval(
            [100*x for x in result["per_window_tv"]],
            [100*x for x in controls[name]["per_window_tv"]])
    write(out / "paired_comparisons.json", comparisons)
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "rejection_pct", "kl"])
        writer.writeheader()
        for name in ("baseline", "closed_form", "identity_kl", "distilled"):
            value = result if name == "identity_kl" else controls[name]
            writer.writerow({"method": name, "rejection_pct": value["rejection_pct"], "kl": value["kl"]})
    print("diagnostic identity_kl", result["rejection_pct"], result["kl"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=HERE / "results")
    parser.add_argument("--initialization", type=Path,
                        default=HERE.parent / "paper/results/rotations_fp16.pt")
    parser.add_argument("--output", type=Path, default=HERE / "identity_results")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    args, config = matched_configuration(cli.reference, cli.initialization)
    if cli.check_only:
        print("Matched reference code, checkpoint, and training configuration", flush=True)
        return
    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; submit distill/identity.sbatch")
    out = cli.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Output configuration differs; use a fresh output directory")
    write(manifest, config)
    initial = initialize(args, out, config)
    model = run.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True).to(cli.device)
    versions = {n: p._version for n, p in model.named_parameters()}
    runtime = DistillRuntime(model)
    trained = run.train(runtime, args, out, config, initial)
    evaluate(runtime, out, cli.reference, trained)
    if any(p._version != versions[n] for n, p in model.named_parameters()):
        raise AssertionError("Verifier parameters changed")
    write(out / "completed.json", {"stage": "train_and_diagnostic", "verifier_unchanged": True,
                                  "configuration": config})
    print("completed", out, flush=True)


if __name__ == "__main__":
    main()
