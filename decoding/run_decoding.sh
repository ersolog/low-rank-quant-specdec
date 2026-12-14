# Decoding experiments (reference-harness rejection, Figures 2 and 3, Tables 6 and 8, throughput gain, demo). Sourced by run_all.sh
# (--decoding or --full) after phase 1, whose 4-bit weights and corrections it decodes with. Uses run_all.sh's queue:
# one job per GPU, so timings are not disturbed by other jobs of this script; keep the GPUs free of other work.
DEC=${OUT%/lowrank}/decoding; WORK=$DEC/work; mkdir -p "$DEC" "$WORK"
SD=$PWD/decoding/specdec; DR=$SD/experiments/draft_rotation_repair
export SPECDEC_ROOT=$WORK
export PYTHONPATH=$SD/src:$DR:$PWD/decoding/latency:$PWD/decoding/throughput:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}
djob() { echo "$DEC/$1|$2" >> "$Q"; }
if [ "$MODE" = quick ]; then
  CAL="--calibration-windows 4"; DST="$CAL --steps 3"; SWEEP="--seeds 1 --passages 1 --steps 3"; W8Q=--quick
  ACCQ="--prompts 1"; TPSQ="--limit-prompts 1 --depths 2 8"; LATQ=--smoke; CTX="929"
else
  CAL=""; DST=""; SWEEP=""; W8Q=""; ACCQ=--diagnostic; TPSQ=""; LATQ=""; CTX="929 4001 16289 32673"
fi

log "decoding 1/4: token streams and prompts, decoder unit tests"
$PY decoding/prepare.py "$WORK" > logs/decoding_prepare.log 2>&1 || { echo "decoding/prepare.py failed (see logs/decoding_prepare.log)"; exit 1; }
for t in paper/test_runtime distill/test_distill distill/test_identity; do
  CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY $DR/$t.py > logs/decoding_$(basename $t).log 2>&1 || log "  $t FAILED (see logs)"
done

log "decoding 2/4: reference-harness rejection (W8KV8 rows), reference decoder's Step 1, accepted length (Figure 2, Table 6)"
: > "$Q"
ck() { echo "$OUT/$1_vw16_k96_both${2:-}_lr1.5e-5"; }                    # checkpoint path: ck <w4_gptq|corr_gptq|...> [_mlp]
djob ref_step1/completed.json "$PY $DR/paper/run.py --stage calibrate $CAL --output $DEC/ref_step1"
djob table2_w8/comparison.csv "$PY $DR/ablation/table2_w8.py --out $DEC/table2_w8 $W8Q"
for d in "gptq gptq " "gptqmlp gptq _mlp" "rtn rtn_asym "; do
  read -r name wq sc <<< "$d"
  djob acc_$name.json "$PY $DR/distill/acc_runtime.py --draft $name --w4 $(ck w4_$wq $sc).pt --corr step1=$(ck corr_$wq $sc)_step1.pt --corr full=$(ck corr_$wq $sc).pt --windows-json $WORK/prompts.json $ACCQ --out $DEC/acc_$name.json"
done
run_queue "$Q"

log "decoding 3/4: reference decoder's Step 2 at lr 1.5e-4 (reference-harness W16KV8 rows) and 1.5e-5"
: > "$Q"
# The decoder's own draft-length tuning is not used in the report, so it is cut to one prompt and one length.
djob ref_lr1.5e-4/completed.json "$PY $DR/distill/run.py --stage all $DST --learning-rate 1.5e-4 --initialization $DEC/ref_step1/rotations_fp16.pt --tuning-prompts 1 --tuning-repeats 1 --depths 8 --output $DEC/ref_lr1.5e-4"
djob ref_lr1.5e-5/completed.json "$PY $DR/distill/run.py --stage train $DST --learning-rate 1.5e-5 --initialization $DEC/ref_step1/rotations_fp16.pt --output $DEC/ref_lr1.5e-5"
run_queue "$Q"

log "decoding 4/4: Step 2 only (reference harness), throughput (Figure 3, rotated vs unrotated), round timing (Table 8)"
: > "$Q"
djob ref_step2only/completed.json "$PY $DR/distill/identity.py --reference $DEC/ref_lr1.5e-4 --initialization $DEC/ref_step1/rotations_fp16.pt --output $DEC/ref_step2only"
for lr in 1.5e-5 1.5e-4; do                                          # 8 passages x 12 (6) seeds; 2 and 6 seeds are subsets
  [ $lr = 1.5e-5 ] && n=12 || n=6
  djob speedup_lr$lr.json "$PY decoding/throughput/measure.py --specdec $SD --work $WORK/speedup_lr$lr --checkpoint $DEC/ref_lr$lr/rotations_fp16.pt --learning-rate $lr --seeds $n $SWEEP --json $DEC/speedup_lr$lr.json"
done
for c in $CTX; do
  djob latency/completed_ctx$c.json "$PY decoding/latency/lat_timing.py --prompt-file $WORK/latency_prompts.json --context $c --step1 $(ck corr_gptq)_step1.pt --steps12 $(ck corr_gptq).pt --draft-weights $(ck w4_gptq).pt --equivalence --output $DEC/latency $LATQ"
done
for d in "gptq gptq" "rtn rtn_asym"; do
  read -r name wq <<< "$d"; T=$DEC/tps_$name.json
  djob tps_$name.json "$PY $DR/distill/tps.py --draft $name=$(ck w4_$wq).pt --method none=$name:none --method step1=$name:$(ck corr_$wq)_step1.pt --method full=$name:$(ck corr_$wq).pt --lowrank $PWD --windows-json $WORK/prompts.json --test-text data/wikitext2_test.txt --autoregressive $TPSQ --resume --output $T.partial && mv $T.partial $T"
done
run_queue "$Q"

log "decoding: demo, figures, summary"
$PY decoding/throughput/render_demo.py --out "$FIG_DIR/specdec-demo.gif" > logs/demo.log 2>&1 || log "  demo FAILED (see logs/demo.log)"
$PY decoding/latency/lat_data.py "$DEC/latency" "$DEC/latency_tables" > logs/latency_tables.log 2>&1 || log "  latency tables FAILED (see logs/latency_tables.log)"
$PY decoding/plot.py "$DEC" "$FIG_DIR" > logs/decoding_figures.log 2>&1 || log "  decoding figures FAILED (see logs/decoding_figures.log)"
$PY decoding/summarize.py "$DEC" $( [ "$MODE" = quick ] && echo --no-check ) || log "  decoding summary FAILED"
unset SPECDEC_ROOT
