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
./run_all.sh            # ~2 h on one 24 GB GPU; writes results/SUMMARY.md and figures/
```

`results/SUMMARY.md` ends with a PASS/DIFF check of every headline number against the report. Setup details,
smaller and larger runs, and how to run single experiments are under [Quick start](#quick-start).

| In the report | Produced by | Output |
|---|---|---|
| Rejection table (W16KV8 and W8KV8 verifiers; none, Step 1, Step 2 only, Steps 1+2) | `run_all.sh`, phase 1 | `results/SUMMARY.md`, `results/lowrank/result_*.json` |
| GPTQ draft with and without corrections | `run_all.sh`, phase 1 + figures | `figures/gptq_baseline.pdf`, `results/SUMMARY.md` |
| Distillation trace (lr 1.5e-4 vs 1.5e-5) | `run_all.sh`, phase 1 + figures | `figures/distill_trace.pdf`, `figures/distill_endpoints.pdf` |
| Accepted length per round | `run_all.sh`, phases 2 and 4 | `figures/accept_len.pdf`, `results/lowrank/spec_mc_*.json` |
| Ablations (seeds, rank, projection subsets, loss, batch) | `run_all.sh --full`, phase 3 | `results/SUMMARY.md` |
| QuantSpec reproduction (Llama-2-7B-32K, PG-19) | upstream QuantSpec code, see [QuantSpec benchmark](#quantspec-benchmark) | `results/quantspec/logs/`, `figures/` |

The end-to-end decoding demo and the decoder throughput numbers in the report were produced with a separate decoder
implementation (Ryan Lucas) that is not included in this repository.

## Results

Held-out first-proposal rejection (%), 32 WikiText-2 test windows × 1,024 tokens, teacher-forced. Lower is better.

| Draft correction | W16KV8 verifier | W8KV8 verifier |
|---|---|---|
| None (4-bit RTN draft) | 10.443 | 10.465 |
| Step 1 only | 6.601 | 6.602 |
| Step 2 from identity | 9.221 | 9.229 |
| **Steps 1 and 2** | **6.420** (−38.5%) | **6.398** (−38.9%) |
| QuantSpec's GPTQ 4-bit draft, no correction | 6.344 | 6.378 |
| GPTQ draft + Steps 1 and 2 | **6.008** | **6.009** |

- **Learning rate.** Distillation uses Adam at **1.5 × 10⁻⁵**. At the 10× larger rate of our original setup (1.5 × 10⁻⁴,
  one 1,024-token window per update) the first updates overshoot (rejection ≈ 8.4) and the run ends worse than Step 1
  alone (7.79 / 7.36). Averaging 8 windows per update at 1.5 × 10⁻⁴ also fixes it (`--batch 8`).
- **Accepted length.** With RTN weights the corrections raise expected tokens per round by +8% at draft length 4 and
  +16% at draft length 8 (confirmed by real speculative sampling); with GPTQ weights by about 1%.
- **Cost.** With fast Marlin INT4 kernels the unfused corrections add 41–46% to the draft's projection time, so a real
  speedup needs a fused kernel. Storing `B` in int8 loses nothing (6.4195 vs 6.4201).

`results/SUMMARY.md` (written by `run_all.sh`) has every number; `results/reference/` holds our own result files.

## Quick start

Tested with Python 3.12, PyTorch 2.8 (CUDA 12.8) and transformers 4.57.1 on RTX 4090 and RTX 6000 Ada GPUs. A 24 GB GPU is
enough. The model (`Qwen/Qwen3-1.7B`) downloads from Hugging Face on first use.

```bash
git clone https://github.com/ersolog/low-rank-quant-specdec && cd low-rank-quant-specdec
conda create -n lowrank python=3.12 -y && conda activate lowrank
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

./run_all.sh --quick     # ~15 min smoke test of the whole pipeline with tiny sizes
./run_all.sh             # all report results: ~2 h on one GPU, ~30 min on four
./run_all.sh --full      # + ablations (seeds, rank, projection subsets, batch / loss / on-policy, team configuration)
```

`run_all.sh` runs the unit tests, fetches Marlin's public GPTQ code (pinned commit) for the GPTQ draft, spreads the runs
over all visible GPUs (`GPUS=0,1` to choose), skips runs whose results already exist (so it resumes after an
interruption), then draws the figures and writes `results/SUMMARY.md`, which ends with a PASS/DIFF check of the headline
numbers against the report (±0.02 pt; ±0.06 pt for the uncorrected GPTQ draft, see Notes).

| Output | What |
|---|---|
| `results/lowrank/result_*.json` | every run: rejection, KL, greedy mismatch, per-window values, training and held-out curves |
| `results/lowrank/corr_*.pt`, `alpha_*.pt` | learned corrections (B, O) and per-position acceptance (git-ignored, large) |
| `results/lowrank/spec_mc_*.json` | real speculative sampling, tokens per round |
| `figures/*.pdf` | figures: distillation trace, endpoints, GPTQ comparison, accepted length, QuantSpec reproduction |
| `results/SUMMARY.md` | all tables plus the check against the report |

## Running pieces by hand

```bash
# Steps 1 + 2, W16KV8 verifier, RTN 4-bit draft (≈5 min)
python scripts/lowrank_rot.py --wq rtn_asym --verifier w16 --stage both --lr 1.5e-5 --tag _lr1.5e-5 --save-corr --save-alpha
# held-out curve every 10 steps at the original learning rate
python scripts/lowrank_rot.py --verifier w8 --stage both --lr 1.5e-4 --eval-every 10 --eval-curve-n 32 --tag _c32
# tokens per round from per-position acceptance, and real speculative sampling with the saved corrections
python scripts/accept_len.py results/lowrank/alpha_rtn_asym_vw16_k96_both_lr1.5e-5.pt
python scripts/spec_mc.py --wq rtn_asym --verifier w16 --corr results/lowrank/corr_rtn_asym_vw16_k96_both_lr1.5e-5.pt --gammas 4,8 --out results/lowrank/spec_mc.json
```

Useful `lowrank_rot.py` options: `--stage {base,step1,both,step2only}`, `--wq {rtn_asym,gptq}`, `--verifier {w16,w8}`, `--k`,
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
| `scripts/plot_*.py`, `scripts/summarize.py` | figures and `results/SUMMARY.md` |
| `tests/test_lowrank.py` | 29 unit tests: quantizers, rotation algebra, Procrustes optimality, losses, schedules, accepted-length formula, batching and on-policy gradients on a tiny model |
| `data/` | WikiText-2 raw train / test text (CC BY-SA, see `data/README.md`) |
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
- At the original learning rate (1.5 × 10⁻⁴) the end point depends on the GPU (W16KV8: 7.79 on a 4090, 7.65 on an
  RTX 6000 Ada); at 1.5 × 10⁻⁵ results agree to ~10⁻² or better across GPUs.
- GPTQ rounding also depends a little on the GPU: the uncorrected GPTQ draft gives 6.344 (W16KV8) on a 4090 and 6.299 on
  an RTX 6000 Ada, while with Steps 1 and 2 both land at ~6.00 (6.008 / 5.998). The check therefore allows ±0.06 pt
  for the uncorrected GPTQ numbers and ±0.02 pt for everything else.
- The W8KV8 verifier's 8-bit weights are round-to-nearest, group 128, **asymmetric** in the RTN rows and **symmetric** in the
  GPTQ row (that is how the reported runs were made; `run_all.sh` passes `--w8-quant g128_sym` for that run). With an
  asymmetric verifier the GPTQ W8KV8 row reads 6.357 → 6.024 instead of 6.378 → 6.009 (RTX 4090); the gain is similar.
- References: Leviathan et al., ICML 2023 (speculative decoding); Tiwari et al., *QuantSpec*, ICML 2025; Frantar et al.,
  GPTQ, and Frantar et al., Marlin (GPTQ code used for the GPTQ draft).

## License

Code: MIT (see `LICENSE`). Data: WikiText-2, CC BY-SA.
