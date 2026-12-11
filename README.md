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
./run_all.sh            # ~4 h on one 24 GB GPU (~1 h on four); writes results/SUMMARY.md and figures/
```

`results/SUMMARY.md` ends with a PASS/DIFF check of every number against the report's Table 3 (and Table 7 after
`--full`). Setup details, smaller and larger runs, and how to run single experiments are under [Quick start](#quick-start).

| In the report | Produced by | Output |
|---|---|---|
| Table 3: teacher-forced rejection and KL (GPTQ and RTN drafts, all weights and MLP only, W16KV8 and W8KV8; none, Step 1, Step 2 from identity, Steps 1 and 2) | `run_all.sh`, phase 1 | `results/SUMMARY.md` §1, `results/lowrank/result_*.json` |
| Figure 4: validation rejection during Step 2, lr 1.5e-5 vs 1.5e-4 | `run_all.sh`, phase 1 + figures | `figures/valcurves.pdf`, `results/SUMMARY.md` §2 |
| Tables 4 and 7: correction form (rotation, free low rank, dense multiplicative, dense additive) and the G = I control | `run_all.sh --full`, phase 3b (the dense rows need an 80 GB GPU) | `results/SUMMARY.md` §5 |
| Contribution of each step (Section 7.1) | from Table 3 | `results/SUMMARY.md` §1 |

## Results

Held-out first-proposal rejection (%), 32 WikiText-2 test windows × 1,024 tokens, teacher-forced, W4KV4 draft
(report Table 3, one RTX 3090). Lower is better. `run_all.sh` checks every value of Table 3 against its own runs
(tolerances under [Notes](#notes)).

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

./run_all.sh --quick     # ~15 min smoke test of the whole pipeline with tiny sizes
./run_all.sh             # Table 3 and Figure 4: ~4 h on one GPU, ~1 h on four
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
window check. Ryan Lucas's implementation and reference decoder, and Petros Prastakos's throughput measurements and
demo, are separate and not included.

## License

Code: MIT (see `LICENSE`). Data: WikiText-2, CC BY-SA.
