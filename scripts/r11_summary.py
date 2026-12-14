"""Summarize R11 distillation sweep: Step 1 -> Steps 1+2 held-out rejection per config, with paired bootstrap CI of the change.
Earlier report version (reference harness): W16KV8 6.627 -> 6.904 (+0.277), W8KV8 6.682 -> 6.450 (-0.232).
  python scripts/r11_summary.py results/lowrank
"""
import glob, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from accept_len import boot_diff
d = sys.argv[1] if len(sys.argv) > 1 else "results/lowrank"
rows = []
for f in sorted(glob.glob(f"{d}/result_*_r11_*.json")):
    r = json.load(open(f)); a = r["args"]
    if "steps1+2" not in r:
        continue
    s1, s2 = r["step1"], r["steps1+2"]
    m, lo, hi = boot_diff(s2["per_window"], s1["per_window"])
    rows.append(dict(wq=a["wq"], v=a["verifier"], tag=a["tag"], lr=a["lr"], none=r["no_rotation"]["rejection"], s1=s1["rejection"],
                     s2=s2["rejection"], d=m, lo=lo, hi=hi, sec=r["sec"]))
for x in sorted(rows, key=lambda x: (x["tag"], x["wq"], x["v"])):
    print(f"{x['wq']:8s} {x['v']:4s} {x['tag']:32s} lr {x['lr']:.1e}  none {x['none']:.3f}  step1 {x['s1']:.3f}  ->  {x['s2']:.3f}  "
          f"d {x['d']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}]  {x['sec']}s")
json.dump(rows, open(f"{d}/r11_summary.json", "w"), indent=1)
