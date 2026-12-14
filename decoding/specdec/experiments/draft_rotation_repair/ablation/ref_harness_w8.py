"""Reference-harness rejection, W8KV8 rows (earlier result, not in the current report), with ablate.py's own functions.

  No rotation   baseline
  Step 1 only   cal16        Procrustes fit
  Step 2 only   identity_kl  KL from O = I in the calibrated bases
  Steps 1 + 2   kl           KL from the Procrustes fit

Settings of these four rows: 32 coordinates (two blocks of 16), all seven projection types, 180 KL steps at
lr 1.5e-4 -- unlike the W16KV8 rows (96 coordinates, five types, 100 steps).
  python ref_harness_w8.py --out <dir> [--quick]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2] / "src")]

import ablate

ROWS = (("No rotation", "baseline"), ("Step 1 only", "cal16"), ("Step 2 only", "identity_kl"), ("Steps 1 + 2", "kl"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quick", action="store_true", help="smoke test: 3 KL steps, 2 windows")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ablate.OUT = a.out.resolve()               # ablate.py writes next to itself by default
    if a.quick:
        fit, windows = ablate.fit, ablate.data.windows
        ablate.fit = lambda sim, steps, *args, **kw: fit(sim, 3, *args, **kw)
        ablate.data.windows = lambda split, count, length, seed=None: windows(split, min(count, 4), length, seed)
    sim = ablate.DraftSim(ablate.load_model())
    sim.quantize_verifier_weights()
    ablate.calibrated(sim, 16)
    ablate.distill(sim, "identity_kl")
    ablate.distill(sim, "kl")
    held_out = ablate.confirmation_windows()
    if a.quick:
        held_out = held_out[:2]
    rows = []
    for name, label in ROWS:
        m = ablate.check(sim, label, ablate.state_for(label), held_out, "test")
        rows.append({"method": name, "rejection_pct": 100 * m["tv"], "kl": m["kl_pq"]})
    with (a.out / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
