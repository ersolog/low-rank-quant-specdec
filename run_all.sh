#!/usr/bin/env bash
# One-button reproduction of every low-rank-rotation result on the poster.
#
#   ./run_all.sh            main results (~2 h on one 24-48 GB GPU, ~30 min on four)
#   ./run_all.sh --quick    smoke test of the whole pipeline with tiny sizes (~15 min, numbers are meaningless)
#   ./run_all.sh --full     main results + ablations: seeds, rank k, projection subsets, distillation sweep (several GPU-hours)
#   GPUS=0,1 ./run_all.sh   choose GPUs (default: all visible). PYTHON=/path/to/python to pick an interpreter.
#
# Re-running skips every job whose result file already exists, so an interrupted run resumes.
# Outputs: results/lowrank/*.json, figures/*.pdf, results/SUMMARY.md (with a check against the poster's numbers).
set -euo pipefail
cd "$(dirname "$0")"
MODE=main
for a in "$@"; do case "$a" in --quick) MODE=quick;; --full) MODE=full;; -h|--help) sed -n 2,12p "$0"; exit 0;; *) echo "unknown option $a"; exit 1;; esac; done
PY=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false

if [ "$MODE" = quick ]; then
  export LOWRANK_RESULTS=$PWD/results/quick/lowrank FIG_DIR=$PWD/figures/quick
  SMALL="--n-calib 4 --n-eval 2 --eval-len 1024 --steps 3"; CURVE="--eval-every 1 --eval-curve-n 2"; MCSMALL="--n-win 1 --n-new 8 --n-calib 4 --n-eval 2"
else
  export LOWRANK_RESULTS=$PWD/results/lowrank FIG_DIR=$PWD/figures
  SMALL=""; CURVE="--eval-every 10 --eval-curve-n 32"; MCSMALL=""
fi
OUT=$LOWRANK_RESULTS; mkdir -p "$OUT" "$FIG_DIR" logs
log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- 0. environment
log "checking Python packages"
$PY - <<'E'
import importlib.util, sys
miss = [m for m in ("torch", "transformers", "reportlab") if importlib.util.find_spec(m) is None]
if miss: sys.exit(f"missing packages: {miss}. Install with: pip install -r requirements.txt")
import torch
if not torch.cuda.is_available(): sys.exit("no CUDA GPU visible")
print(f"  torch {torch.__version__}, {torch.cuda.device_count()} GPU(s): {torch.cuda.get_device_name(0)}")
E
if [ ! -f third_party/marlin/gptq/gptq.py ]; then        # GPTQ reference implementation (public, Apache-2.0), pinned commit
  log "fetching Marlin's GPTQ code (IST-DASLab/marlin)"
  git clone -q https://github.com/IST-DASLab/marlin third_party/marlin
  git -C third_party/marlin checkout -q 1f25790bdd49fba53106164a24666dade68d7c90
fi
export MARLIN_GPTQ_DIR=$PWD/third_party/marlin/gptq
if [ -z "${GPUS:-}" ]; then GPUS=$($PY -c "import torch; print(','.join(map(str, range(torch.cuda.device_count()))))"); fi
IFS=, read -ra GPU_LIST <<< "$GPUS"
log "using GPU(s) ${GPU_LIST[*]}, results in $OUT"

# ---------------------------------------------------------------- 1. unit tests
log "unit tests"
CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY -m unittest discover -s tests 2>&1 | tail -3

# ---------------------------------------------------------------- job queue (one worker per GPU, skips finished jobs)
run_queue() {   # $1 = file with lines "<result file>|<command>"
  local q=$1
  worker() {
    local gpu=$1
    while true; do
      local line; line=$(flock "$q.lock" sh -c "head -1 '$q'; sed -i 1d '$q'")
      [ -z "$line" ] && break
      local res=${line%%|*} cmd=${line#*|} name; name=$(basename "$res" .json)
      if [ -f "$res" ]; then log "  skip $name (exists)"; continue; fi
      log "  GPU$gpu start $name"
      if CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "logs/$name.log" 2>&1; then log "  GPU$gpu done  $name"
      else log "  GPU$gpu FAILED $name (see logs/$name.log)"; fi
    done
  }
  for g in "${GPU_LIST[@]}"; do worker "$g" & done
  wait
}
LR="$PY scripts/lowrank_rot.py --out $OUT $SMALL"
job() { echo "$OUT/$1|$2" >> "$Q"; }

# ---------------------------------------------------------------- 2. main experiments
log "phase 1: corrections (Step 1 + Step 2), GPTQ draft, distillation traces"
Q=$(mktemp); : > "$Q"
for v in w16 w8; do
  job result_rtn_asym_v${v}_k96_both_lr1.5e-5.json      "$LR --wq rtn_asym --verifier $v --stage both --lr 1.5e-5 --tag _lr1.5e-5 --save-corr --save-alpha"
  # the poster's GPTQ rows used a symmetric 8-bit verifier (RTN rows: asymmetric, the default); see README "Notes"
  job result_gptq_v${v}_k96_both_lr1.5e-5.json          "$LR --wq gptq --verifier $v $( [ $v = w8 ] && echo --w8-quant g128_sym ) --stage both --lr 1.5e-5 --tag _lr1.5e-5 --save-corr --save-alpha"
  job result_rtn_asym_v${v}_k96_step2only_lr1.5e-5.json "$LR --wq rtn_asym --verifier $v --stage step2only --lr 1.5e-5 --tag _lr1.5e-5"
  job result_rtn_asym_v${v}_k96_both_c32.json           "$LR --wq rtn_asym --verifier $v --stage both --lr 1.5e-4 $CURVE --tag _c32"
  job result_rtn_asym_v${v}_k96_both_lr1.5e-5_c32.json  "$LR --wq rtn_asym --verifier $v --stage both --lr 1.5e-5 $CURVE --tag _lr1.5e-5_c32"
done
run_queue "$Q"

log "phase 2: real speculative sampling, compact storage of the corrections"
: > "$Q"
for wq in rtn_asym gptq; do
  job spec_mc_${wq}_vw16.json "$PY scripts/spec_mc.py --wq $wq --verifier w16 --corr $OUT/corr_${wq}_vw16_k96_both_lr1.5e-5.pt --gammas 4,8 $MCSMALL --out $OUT/spec_mc_${wq}_vw16.json"
done
job corrq_rtn_asym_vw16.json "$PY scripts/eval_corr_quant.py --wq rtn_asym --verifier w16 --corr $OUT/corr_rtn_asym_vw16_k96_both_lr1.5e-5.pt $( [ $MODE = quick ] && echo --n-calib 4 --n-eval 2 ) --out $OUT/corrq_rtn_asym_vw16.json"
run_queue "$Q"

# ---------------------------------------------------------------- 3. ablations (--full)
if [ "$MODE" = full ]; then
  log "phase 3: ablations (seeds, rank, projection subsets, distillation sweep, team configuration)"
  : > "$Q"
  T7=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
  for v in w16 w8; do
    for lr in 1.5e-4 1.5e-5; do for s in 1 2 3; do
      job result_rtn_asym_v${v}_k96_both_x_lr${lr}_seed$s.json "$LR --verifier $v --stage both --lr $lr --seed $s --tag _x_lr${lr}_seed$s"; done; done
    for k in 32 64 128; do job result_rtn_asym_v${v}_k${k}_both_x_rank.json "$LR --verifier $v --stage both --lr 1.5e-5 --k $k --tag _x_rank"; done
    job result_rtn_asym_v${v}_k96_both_x_attn.json "$LR --verifier $v --stage both --lr 1.5e-5 --targets q_proj,o_proj --tag _x_attn"
    job result_rtn_asym_v${v}_k96_both_x_mlp.json  "$LR --verifier $v --stage both --lr 1.5e-5 --targets gate_proj,up_proj,down_proj --tag _x_mlp"
    job result_rtn_asym_v${v}_k96_both_x_b4.json   "$LR --verifier $v --stage both --lr 1.5e-4 --batch 4 --tag _x_b4"
    job result_rtn_asym_v${v}_k96_both_x_b8.json   "$LR --verifier $v --stage both --lr 1.5e-4 --batch 8 --tag _x_b8"
    job result_rtn_asym_v${v}_k96_both_x_rkl.json  "$LR --verifier $v --stage both --lr 1.5e-5 --loss rkl --tag _x_rkl"
    job result_rtn_asym_v${v}_k96_both_x_tv.json   "$LR --verifier $v --stage both --lr 1.5e-5 --loss tv --tag _x_tv"
    job result_rtn_asym_v${v}_k96_both_x_onpolicy0.5.json "$LR --verifier $v --stage both --lr 1.5e-5 --onpolicy 0.5 --tag _x_onpolicy0.5"
    job result_rtn_asym_v${v}_k32_both_x_teamcfg.json "$LR --verifier $v --stage both --lr 1.5e-4 --k 32 --targets $T7 --steps 180 --tag _x_teamcfg"
  done
  run_queue "$Q"
fi
rm -f "$Q" "$Q.lock"

# ---------------------------------------------------------------- 4. analysis, figures, summary
log "phase 4: tokens per round, figures, summary"
$PY scripts/accept_len.py $OUT/alpha_rtn_asym_vw16_k96_both_lr1.5e-5.pt $OUT/alpha_gptq_vw16_k96_both_lr1.5e-5.pt > logs/accept_len.log
if CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY -c "import marlin" 2>/dev/null; then
  CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY scripts/corr_overhead.py $OUT/corr_overhead.json > logs/corr_overhead.log 2>&1 || log "  corr_overhead failed (see logs)"
else
  log "  skipping the correction-cost benchmark (Marlin CUDA kernels not installed: pip install ./third_party/marlin)"
fi
: > logs/figures.log; nfail=0
for fig in plot_poster_gptq.py plot_poster_accept.py plot_poster_endpoints.py "-c import plot_poster_extra as P; P.distill_trace(full=True)" plot_poster_32k.py; do
  if [ "${fig:0:2}" = "-c" ]; then (cd scripts && $PY -c "${fig:3}") >> logs/figures.log 2>&1 || nfail=$((nfail + 1))
  else (cd scripts && $PY $fig) >> logs/figures.log 2>&1 || nfail=$((nfail + 1)); fi
done
if [ $nfail = 0 ]; then log "  figures in $FIG_DIR/"; else log "  $nfail figure script(s) failed (see logs/figures.log)"; fi
$PY scripts/summarize.py $OUT $( [ $MODE = quick ] && echo --no-check ) | tail -25
log "done. Summary: ${OUT%/lowrank}/SUMMARY.md"
