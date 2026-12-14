# Low-Rank Rotations for Quantized Speculative Decoding

Kevin Wen, Emily Sologuren, Ryan Lucas, Petros Prastakos · MIT 6.5940 TinyML and Efficient AI Computing (final project)

In self-speculative decoding with a QuantSpec-style cache, a cheap 4-bit **draft** (4-bit weights, 4-bit KV cache) proposes
tokens and a higher-precision **verifier** (16- or 8-bit weights, 8-bit KV cache) accepts or rejects them. A proposal is
rejected with probability TV(p, q), the total-variation distance between the verifier's and the draft's next-token
distributions. We lower that rejection rate by changing only the draft: each quantized projection output `z = x W4`
is multiplied by a low-rank orthogonal correction

```
R = I + B (O − I) Bᵀ,    Bᵀ B = I_k,  O ∈ SO(k),       z R = z + (z B)(O − I) Bᵀ
```

on the q, o, gate, up and down projections of all 28 layers of Qwen3-1.7B (140 corrections, k = 96). The verifier is
untouched, so speculative sampling stays exact.

1. **Step 1, closed form:** per projection, `B` spans the dominant draft outputs and quantization-error directions of
   calibration inputs, and `O` is the Procrustes rotation that best maps draft outputs onto verifier outputs.
2. **Step 2, distillation:** all `B` and `O` are trained jointly on full-vocabulary KL(p‖q) for 100 Adam steps
   (`B` kept orthonormal by QR, `O = O* exp(A − Aᵀ)`).

## Reproduce everything with one command

```bash
git clone https://github.com/ersolog/low-rank-quant-specdec && cd low-rank-quant-specdec
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 && pip install -r requirements.txt
./run_all.sh            # ~6.5 GPU-hours, 24 GB GPU; writes results/SUMMARY.md and figures/
./run_all.sh --decoding # the above + every real-decoding number; writes results/DECODING.md
./run_all.sh --full     # the above + all ablations
```

`results/SUMMARY.md` ends with a PASS/DIFF check of every number against the report's Tables 2 and 3 (and Table 7 after
`--full`). Setup details, smaller and larger runs, and how to run single experiments are under [Quick start](#quick-start).

| In the report | Produced by | Output |
|---|---|---|
| Table 2: teacher-forced rejection and KL, RTN draft (a separate training run of Table 3's RTN block) | `run_all.sh`, phase 1 | `results/SUMMARY.md` §1, RTN rows |
| Table 3: teacher-forced rejection and KL (GPTQ and RTN drafts, all weights and MLP only, W16KV8 and W8KV8; none, Step 1, Step 2 from identity, Steps 1 and 2) | `run_all.sh`, phase 1 | `results/SUMMARY.md` §1, `results/lowrank/result_*.json` |
| Figure 4: validation rejection during Step 2, lr 1.5e-5 vs 1.5e-4 | `run_all.sh`, phase 1 + figures | `figures/valcurves.pdf`, `results/SUMMARY.md` §2 |
| Tables 4 and 7: correction form (rotation, free low rank, dense multiplicative, dense additive) and the G = I control | `run_all.sh --full`, phase 3b (the dense rows need an 80 GB GPU) | `results/SUMMARY.md` §5 |
| Earlier result, Table 2 in report versions before 13 December: rejection in the reference decoder's harness (clip-searched RTN draft) | `run_all.sh --decoding` | `results/DECODING.md` |
| Figure 2 and Table 6: acceptance and accepted length in real decoding | `run_all.sh --decoding` | `figures/decoding_acceptance.pdf`, `results/DECODING.md` |
| Figure 3: tokens/s vs draft length | `run_all.sh --decoding` | `figures/decoding_tps.pdf`, `results/DECODING.md` |
| Table 8: time per speculative round | `run_all.sh --decoding` | `results/DECODING.md` |
| Throughput gain, rotated vs unrotated (16 / 48 / 96 pairs and best-two-seed selections) | `run_all.sh --decoding` | `results/DECODING.md` |
| Demo GIF (replays the recorded run, no GPU needed) | `python decoding/throughput/render_demo.py --out specdec-demo.gif` | `figures/specdec-demo.gif` |
| Contribution of each step (Section 4) | from Table 2 | `results/SUMMARY.md` §1 |

### What `run_all.sh` does not regenerate

Checked against the 13 December version of the report:

| In the report | Why |
|---|---|
| Dense rows of Tables 4 and 7 | need an 80 GB GPU; `--full` skips them on smaller ones |
| +22.61% throughput | a selection of the two best seeds per passage; the sweep reports this kind of selection and the all-seed average side by side |

## Compute and expected variation

Your numbers will differ slightly from the report's if your GPU differs. The report's runs used an RTX 3090 (Tables 3, 6 and 8,
Figures 2 to 4), an H100 (Tables 4 and 7) and an L40S (throughput gain and demo).

| Command | GPU memory | Time |
|---|---|---|
| `./run_all.sh` | 24 GB | about 6.5 GPU-hours on RTX 6000 Ada (measured: 2 h 11 min on three) |
| `./run_all.sh --full` | 24 GB or more; 80 GB for the dense rows of Tables 4 and 7 (skipped otherwise) | measured: 9.5 h on four RTX 6000 Ada, about 5.5 h of it decoding. Interrupted runs resume |

| Result | What to expect on other hardware |
|---|---|
| Rejection and KL, RTN draft | within ±0.02 pt (±0.05 pt for Step 2 from identity) |
| Rejection and KL, GPTQ draft | within ±0.08 pt uncorrected and ±0.06 pt corrected, because GPTQ's rounding depends on the GPU |
| Step 2 at lr 1.5 × 10⁻⁴ | same overshoot, different end point |
| Accepted length (Figure 2, Table 6) | sampled, so values move; compare with the 95% intervals |
| Tokens/s, round times (Figure 3, Table 8) | set by the GPU; compare methods within one run, not absolute values |
| Throughput gain from the rotations | varies with GPU, passage and seed. On an RTX 6000 Ada, averaged over all seeds (8 passages × 6): +10.2% at lr 1.5 × 10⁻⁵ and +8.5% at lr 1.5 × 10⁻⁴. Keeping the best two of six seeds per passage gives +26.6% and +25.5% |

`run_all.sh` applies the rejection tolerances automatically and prints PASS or DIFF. Timings need an otherwise idle GPU.

## Results

Held-out first-proposal rejection (%), 32 WikiText-2 test windows × 1,024 tokens, teacher-forced, W4KV4 draft
(report Table 3, one RTX 3090). Lower is better. `run_all.sh` checks every rejection value of Tables 2 and 3 against its
own runs (tolerances under [Notes](#notes)).

The report's Table 2 is a separate training run of the RTN, all-weights block, so its Step 2 rows differ slightly: Steps 1
and 2 give 6.420 (W16KV8) and 6.398 (W8KV8), and Step 2 from identity gives 9.221 and 9.229.

| Draft | Correction | W16KV8 verifier | W8KV8 verifier |
|---|---|---|---|
| GPTQ 4-bit, all weights | None | 6.369 | 6.375 |
| | Step 1 only | 6.180 | 6.175 |
| | Step 2 from identity | 6.254 | 6.269 |
| | **Steps 1 and 2** | **6.017** | **6.031** |
| RTN 4-bit, all weights | None | 10.443 | 10.465 |
| | Step 1 only | 6.601 | 6.602 |
| | Step 2 from identity | 9.190 | 9.200 |
| | **Steps 1 and 2** | **6.429** (−38.4%) | **6.390** (−38.9%) |
| GPTQ 4-bit, MLP only (QuantSpec scope) | None | 5.831 | 5.851 |
| | **Steps 1 and 2** | **5.591** | **5.601** |
| RTN 4-bit, MLP only | None | 9.689 | 9.698 |
| | **Steps 1 and 2** | **5.924** | **5.858** |

- **Learning rate.** Step 2 uses Adam at **1.5 × 10⁻⁵**. At 1.5 × 10⁻⁴, the rate of an earlier version, validation
  rejection first overshoots (GPTQ, W16KV8: 6.133 → 7.381 at update 20) and the run ends worse than Step 1 alone
  (Figure 4).
- **Correction form (Table 7).** A free low-rank map `I + B M Bᵀ` with the same basis matches the rotation on GPTQ
  (6.003 vs 6.015) and does better on RTN (6.239 vs 6.418). Dense maps fit far better at Step 1 but store 1.3–2.5 B extra
  parameters, more than the model itself, so they are reference points, not usable drafts.
- **Cost.** With fast Marlin INT4 kernels, unfused corrections add 41–46% to the draft's projection time, so a real
  speedup needs a fused kernel. Storing `B` in int8 loses nothing (6.4195 vs 6.4201).

`results/SUMMARY.md` (written by `run_all.sh`) has every number; `results/reference/` holds earlier result files from an
RTX 4090.

## Quick start

Tested with Python 3.12, PyTorch 2.8 (CUDA 12.8) and transformers 4.57.1 on RTX 4090 and RTX 6000 Ada GPUs; the report's
runs used an RTX 3090 and an H100. A 24 GB GPU is enough except for the dense rows of the correction-form ablation (80 GB). The model (`Qwen/Qwen3-1.7B`) downloads from Hugging Face on first use.

```bash
git clone https://github.com/ersolog/low-rank-quant-specdec && cd low-rank-quant-specdec
conda create -n lowrank python=3.12 -y && conda activate lowrank
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

./run_all.sh --quick     # smoke test of the whole pipeline with tiny sizes (~45 min on four GPUs)
./run_all.sh             # Tables 2 and 3, Figure 4: ~6.5 GPU-hours
./run_all.sh --full      # + Table 7 and further ablations (seeds, rank, projection subsets, batch / loss / on-policy)
```

`run_all.sh` checks that the tokenizer produces the reference token windows, runs the unit tests, fetches Marlin's public GPTQ code (pinned commit) for the GPTQ draft, spreads the runs
over all visible GPUs (`GPUS=0,1` to choose), skips runs whose results already exist (so it resumes after an
interruption), then draws the figures and writes `results/SUMMARY.md`, which ends with a PASS/DIFF check of the headline
numbers against the report (±0.02 pt; ±0.05 pt for runs that start Step 2 from identity or G = I; ±0.08 pt for the uncorrected GPTQ
draft and ±0.06 pt for the corrected GPTQ drafts, see Notes).

| Output | What |
|---|---|
| `results/lowrank/result_*.json` | every run: rejection, KL, greedy mismatch, per-window values, training and held-out curves |
| `results/lowrank/corr_*.pt`, `alpha_*.pt`, `w4_*.pt` | learned corrections (B, O), per-position acceptance, saved 4-bit draft weights (git-ignored, large) |
| `results/lowrank/spec_mc_*.json` | real speculative sampling, tokens per round |
| `figures/valcurves.pdf` | report Figure 4 |
| `figures/*.pdf` (other) | poster figures: Step 2 end points, GPTQ comparison, accepted length, QuantSpec reproduction |
| `results/SUMMARY.md` | all tables plus the check against the report |

## Running pieces by hand

```bash
# Steps 1 + 2, W16KV8 verifier, RTN 4-bit draft (≈5 min)
python scripts/lowrank_rot.py --wq rtn_asym --verifier w16 --stage both --lr 1.5e-5 --tag _lr1.5e-5 --save-corr --save-alpha
# QuantSpec's scope (4-bit MLP weights only), GPTQ draft, W8KV8 verifier
python scripts/lowrank_rot.py --wq gptq --wq-scope mlp --verifier w8 --stage both --lr 1.5e-5 --tag _mlp_lr1.5e-5
# validation curve every 10 Step 2 updates at the earlier learning rate (Figure 4)
python scripts/lowrank_rot.py --verifier w16 --stage both --lr 1.5e-4 --eval-every 10 --eval-curve-n 32 --curve-data validation --tag _lr1.5e-4
# correction-form ablation: free low-rank map, least-squares Step 1, on saved 4-bit weights (--save-w4 from an earlier run)
python scripts/lowrank_rot.py --stage both --lr 1.5e-5 --corr-param lowrank_free --step1-fit lstsq --load-w4 results/lowrank/w4_rtn_asym_vw16_k96_both_lr1.5e-5.pt --tag _lr1.5e-5
# tokens per round from per-position acceptance, and real speculative sampling with the saved corrections
python scripts/accept_len.py results/lowrank/alpha_rtn_asym_vw16_k96_both_lr1.5e-5.pt
python scripts/spec_mc.py --wq rtn_asym --verifier w16 --corr results/lowrank/corr_rtn_asym_vw16_k96_both_lr1.5e-5.pt --gammas 4,8 --out results/lowrank/spec_mc.json
```

Useful `lowrank_rot.py` options: `--stage {base,step1,both,step2only}`, `--wq {rtn_asym,gptq}`, `--wq-scope {all,mlp}`,
`--verifier {w16,w8}`, `--k`, `--corr-param {orth,lowrank_free,dense_mul,dense_add}`, `--step1-fit {procrustes,lstsq}`,
`--step1-gram {act,identity,identity_fit}`, `--save-w4` / `--load-w4`, `--curve-data {test,validation}`,
`--targets` (any of the 7 projection types), `--steps`, `--lr`, `--batch`, `--sched {cosine,constant,linear}`,
`--loss {fkl,rkl,tv}`, `--onpolicy f` (fraction of distillation windows replaced by the draft's own samples), `--seed`
(data order), `--w8-quant`, `--eval-skip`. Run `python scripts/lowrank_rot.py -h` for all of them.

## Real decoding

`decoding/` holds the team's PyTorch reference speculative decoder and the experiments run in it. `run_all.sh --decoding`
runs them after the main table, because most of them decode with the corrections and 4-bit weights trained there.

- The decoder stores 4-bit weights dequantized to FP16 and has no INT4 kernels. Its tokens/s compare methods with each
  other; they are not serving speeds.
- Timings depend on the GPU and need it to be otherwise idle. `results/DECODING.md` lists them next to the report's values
  (RTX 3090 and L40S) without a PASS/DIFF check. Rejection values are checked.
- **Throughput gain.** `measure.py` pools 8 passages × n seeds. `DECODING.md` gives the average over all seeds, and separately
  the gain after keeping the two best seeds of each passage. The second number is selected after measuring, so it
  overstates the average effect.
- **Earlier rejection results.** Report versions before 13 December used this decoder's own rejection results as Table 2
  (9.658 → 6.627 with W16KV8, 9.527 → 6.450 with W8KV8). They are still reproduced here. The W16KV8 rows use 96 coordinates on five projection types and 100 Step 2 updates. The W8KV8 rows
  use 32 coordinates on all seven types and 180 updates. Both use lr 1.5 × 10⁻⁴ and a clip-searched RTN draft, so they
  are not comparable with Tables 2 and 3 row by row.

```bash
# throughput with and without rotations only (fits the corrections first; 16 pairs)
python decoding/throughput/measure.py --specdec decoding/specdec --seeds 2 --learning-rate 1.5e-5
```

## Repository layout

| Path | What |
|---|---|
| `scripts/lowrank_rot.py` | the method: 4-bit draft weights (RTN or GPTQ), corrections, Step 1, Step 2, evaluation |
| `scripts/tf_baseline.py` | teacher-forced harness: QuantSpec's nested 4+4-bit KV cache emulated exactly (shared FP cache, 128-token FP window) |
| `scripts/accept_len.py` | expected tokens per round from per-position acceptance; paired bootstrap CIs |
| `scripts/spec_mc.py` | real speculative sampling (accept / resample) to check the formula |
| `scripts/eval_corr_quant.py` | rejection with the corrections stored in fp16 / int8 / int4 |
| `scripts/corr_overhead.py` | cost of the corrections next to Marlin INT4 kernels (needs `pip install ./third_party/marlin`) |
| `scripts/check_windows.py` | checks the tokenized data windows against reference hashes |
| `scripts/plot_*.py`, `scripts/summarize.py` | figures and `results/SUMMARY.md` |
| `tests/test_lowrank.py` | 40 unit tests: quantizers, rotation algebra, Procrustes optimality, correction forms, least-squares fits, the G = I control, losses, schedules, accepted-length formula, batching and on-policy gradients on a tiny model |
| `decoding/specdec/` | reference decoder (`paper/runtime.py`), its rotation fitting (`paper/run.py`, `distill/`), the W8KV8 runs of the earlier rejection results (`ablation/`), accepted length (`distill/acc_runtime.py`), tokens/s vs draft length (`distill/tps.py`) |
| `decoding/throughput/` | rotated vs unrotated throughput (`measure.py`), event timing (`timed_runtime.py`), demo (`render_demo.py`) |
| `decoding/latency/` | time per speculative round by component |
| `decoding/{prepare,plot,summarize}.py`, `run_decoding.sh` | prompts, figures, `results/DECODING.md`, job list |
| `data/` | WikiText-2 raw train / validation / test text (CC BY-SA, see `data/README.md`) |
| `results/quantspec/logs/` | numbers from our QuantSpec benchmark runs (acceptance, tokens/s, draft / verify time) |
| `results/reference/` | our result files behind the reported numbers |

## QuantSpec benchmark

The QuantSpec reproduction figures (acceptance vs draft length, speedup over autoregressive decoding at 8k and 32k
context) come from running the authors' code, [SqueezeAILab/QuantSpec](https://github.com/SqueezeAILab/QuantSpec), with
Llama-2-7B-32K-Instruct on PG-19 on an RTX 4090 (8k) and an RTX 6000 Ada (32k). That setup needs the upstream repository,
its Marlin kernels and the model, so it is not part of `run_all.sh`; `results/quantspec/logs/` keeps the measured numbers
the figures are drawn from. Our results: KV4-draft acceptance at draft length 6 of 92.6% (8k) and 94.3% (32k), published
91.2% (8k); W4+KV4 draft speedup 1.21× at 8k and 1.45× at 32k (published: 1.61× and 2.08× on Multi-LexSum, RTX A6000).

## Notes

- All draft quantization is simulated (quantize, then dequantize) in PyTorch, so rejection and KL are exact but wall-clock
  times from these scripts are not meaningful; `corr_overhead.py` measures cost with real INT4 kernels.
- At 1.5 × 10⁻⁴ the end point depends on the GPU; at 1.5 × 10⁻⁵ results agree to ~10⁻² across GPUs.
- GPTQ rounding depends on the GPU: the uncorrected GPTQ W16KV8 draft gives 6.369 on an RTX 3090 (report), 6.344 on an
  RTX 4090 and 6.299 on an RTX 6000 Ada. With Steps 1 and 2 all land at ~6.00–6.02. The check therefore allows ±0.08 pt
  for the uncorrected GPTQ rows and ±0.06 pt for the corrected ones. Step 2 from identity starts from a random basis and lands ~0.03 pt apart across GPUs (±0.05 pt).
- The W8KV8 verifier's 8-bit weights are round-to-nearest, group 128, asymmetric (`--w8-quant g128_asym`, the default).
- The correction-form ablation reuses the 4-bit weights saved by the main W16KV8 runs (`--save-w4` / `--load-w4`), so
  every row shares the same draft, as in the report.
- References: Leviathan et al., ICML 2023 (speculative decoding); Tiwari et al., *QuantSpec*, ICML 2025; Frantar et al.,
  GPTQ, and Frantar et al., Marlin (GPTQ code used for the GPTQ draft).

## Credits

`lowrank_rot.py` and the teacher-forced harness are Emily Sologuren's implementation of the team's method. Kevin Wen added the MLP-only scope, saved
4-bit weights, validation curves, the correction-form ablation and the G = I control (December runs), and the data
window check, as well as the decoding experiments on accepted length, tokens/s vs draft length and round timing. Ryan
Lucas wrote the reference decoder and its rotation fitting (`decoding/specdec`). Petros Prastakos wrote the throughput
measurement and the demo (`decoding/throughput`). Their code is included with small changes: paths, shared data files, and
options for the learning rate and number of seeds.

## License

Code: MIT (see `LICENSE`). Data: WikiText-2, CC BY-SA.
