#!/usr/bin/env bash
# One-button reproduction of every low-rank-rotation result in the report.
#
#   ./run_all.sh            main results (~6.5 GPU-hours on RTX 6000 Ada; 24 GB is enough)
#   ./run_all.sh --quick    smoke test of the whole pipeline with tiny sizes (~45 min on four GPUs, numbers are meaningless)
#   ./run_all.sh --full     main results + ablations: seeds, rank k, projection subsets, distillation sweep, correction form
#                           (several GPU-hours; the dense correction-form rows need an 80 GB GPU and are skipped otherwise)
#   ./run_all.sh --decoding main results + real decoding: reference-harness rejection, acceptance, tokens/s, round times, throughput gain, demo
#                           (--full includes it; timings need otherwise idle GPUs)
#   GPUS=0,1 ./run_all.sh   choose GPUs (default: all visible). PYTHON=/path/to/python to pick an interpreter.
#
# Re-running skips every job whose result file already exists, so an interrupted run resumes.
# Outputs: results/lowrank/*.json, figures/*.pdf, results/SUMMARY.md (with a check against the report's numbers).
set -euo pipefail
cd "$(dirname "$0")"
MODE=main; DECODING=0
for a in "$@"; do case "$a" in --quick) MODE=quick; DECODING=1;; --full) MODE=full; DECODING=1;; --decoding) DECODING=1;; -h|--help) sed -n 2,15p "$0"; exit 0;; *) echo "unknown option $a"; exit 1;; esac; done
PY=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false

if [ "$MODE" = quick ]; then
  export LOWRANK_RESULTS=$PWD/results/quick/lowrank FIG_DIR=$PWD/figures/quick
  SMALL="--n-calib 4 --n-eval 2 --eval-len 1024 --steps 3"; CURVE="--eval-every 1 --eval-curve-n 2 --curve-data validation"; MCSMALL="--n-win 1 --n-new 8 --n-calib 4 --n-eval 2"
else
  export LOWRANK_RESULTS=$PWD/results/lowrank FIG_DIR=$PWD/figures
  SMALL=""; CURVE="--eval-every 10 --eval-curve-n 32 --curve-data validation"; MCSMALL=""
fi
OUT=$LOWRANK_RESULTS; mkdir -p "$OUT" "$FIG_DIR" logs
log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------- 0. environment
log "checking Python packages"
$PY - <<'E'
import importlib.util, sys
miss = [m for m in ("torch", "transformers", "accelerate", "reportlab", "PIL") if importlib.util.find_spec(m) is None]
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

# ---------------------------------------------------------------- 1. unit tests, data check
log "checking the token windows"
$PY scripts/check_windows.py || { echo "token windows differ from the reference (tokenizer version or data files)"; exit 1; }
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
      local res=${line%%|*} cmd=${line#*|} name; name=${res#"${OUT%/lowrank}"/}; name=${name#lowrank/}; name=${name%.*}; name=${name//\//_}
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
log "phase 1: main table (GPTQ and RTN drafts, all weights and MLP-only, W16KV8 and W8KV8), validation curves"
Q=$(mktemp); : > "$Q"
for v in w16 w8; do
  for wq in gptq rtn_asym; do
    for scope in all mlp; do
      T=_lr1.5e-5; SC=""; [ $scope = mlp ] && { T=_mlp_lr1.5e-5; SC="--wq-scope mlp"; }
      X=""; [ $scope = all ] && X="$CURVE"                            # validation curve on the all-weights runs
      [ $v = w16 ] && [ $wq$scope != rtn_asymmlp ] && X="$X --save-w4"   # 4-bit weights reused by the ablation and the decoder
      job result_${wq}_v${v}_k96_both${T}.json      "$LR --wq $wq --verifier $v $SC --stage both --lr 1.5e-5 --tag $T --save-corr --save-alpha $X"
      job result_${wq}_v${v}_k96_step2only${T}.json "$LR --wq $wq --verifier $v $SC --stage step2only --lr 1.5e-5 --tag $T"
    done
    job result_${wq}_v${v}_k96_both_lr1.5e-4.json "$LR --wq $wq --verifier $v --stage both --lr 1.5e-4 --tag _lr1.5e-4 $CURVE"   # validation curve, earlier lr
  done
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

  log "phase 3b: correction-form ablation (W16KV8, both drafts, same 4-bit weights as phase 1)"
  : > "$Q"
  CP() {   # <wq> <stage> <corr-param> <step1-fit> <lr> [<step1-gram>]
    local g=${6:-act} suf=""; [ "$3" != orth ] && suf="${suf}_$3"; [ "$4" = lstsq ] && suf="${suf}_ls"; [ "$g" != act ] && suf="${suf}_g$g"
    job result_$1_vw16_k96_$2_lr$5$suf.json "$LR --wq $1 --verifier w16 --stage $2 --lr $5 --corr-param $3 --step1-fit $4 --step1-gram $g --load-w4 $OUT/w4_$1_vw16_k96_both_lr1.5e-5.pt --tag _lr$5"
  }
  MEM=$($PY -c "import torch; print(min(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())) // 2**30)")
  for wq in gptq rtn_asym; do
    CP $wq both orth procrustes 1.5e-5 identity; CP $wq step1 orth procrustes 1.5e-5 identity_fit
    CP $wq both lowrank_free lstsq 1.5e-5; CP $wq step2only lowrank_free lstsq 1.5e-5
    CP $wq both lowrank_free lstsq 1.5e-5 identity; CP $wq step1 lowrank_free lstsq 1.5e-5 identity_fit
    if [ "$MEM" -ge 70 ]; then       # dense corrections: 1.3-2.5 B extra parameters plus Adam state
      for lr in 1.5e-5 1.5e-6; do CP $wq both dense_mul lstsq $lr; CP $wq step2only dense_mul lstsq $lr; CP $wq step2only dense_add lstsq $lr; done
      CP $wq step1 dense_add lstsq 1.5e-5
    fi
  done
  [ "$MEM" -ge 70 ] || log "  skipping the dense rows (need a GPU with >= 80 GB; this one has ${MEM} GB)"
  run_queue "$Q"
fi
if [ $DECODING = 1 ]; then . decoding/run_decoding.sh; fi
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
for fig in plot_valcurves.py plot_poster_gptq.py plot_poster_accept.py plot_poster_endpoints.py plot_poster_32k.py; do
  if [ "${fig:0:2}" = "-c" ]; then (cd scripts && $PY -c "${fig:3}") >> logs/figures.log 2>&1 || nfail=$((nfail + 1))
  else (cd scripts && $PY $fig) >> logs/figures.log 2>&1 || nfail=$((nfail + 1)); fi
done
if [ $nfail = 0 ]; then log "  figures in $FIG_DIR/"; else log "  $nfail figure script(s) failed (see logs/figures.log)"; fi
$PY scripts/summarize.py $OUT $( [ $MODE = quick ] && echo --no-check ) | tail -25
log "done. Summary: ${OUT%/lowrank}/SUMMARY.md"
