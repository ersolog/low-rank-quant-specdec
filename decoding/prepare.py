"""Token streams and prompt table for the decoding experiments, from the repository's data/ (no GPU needed).

  <work>/cache/wt2_{train,validation,test}.pt   token streams read by the SpecDec code
  <work>/prompts.json                           test windows and decoding prompts with SHA-256 hashes
  <work>/latency_prompts.json                   the same prompts as token ids, for latency/lat_timing.py

Prompt rule: the first 32,768 test tokens are split into blocks of 1,024 / 4,096 / 16,384 / 32,768 tokens, and
prompt j is the last 929 / 4,001 / 16,289 / 32,673 tokens of block j (32 / 8 / 2 / 1 prompts). Seed: 6223 + j.
The 929-token rule and seeds are documented in acc_runtime.py; the longer ones follow the same rule and give the
report's prompt counts (round timing).
  python decoding/prepare.py <work>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-1.7B"
LENGTHS = {"train": 2517232, "test": 298938}
TEST_SHA = "ca949342463d9739660d94243bbd156d7e1b0f29fa54d2cdd8b866e0b95e94ff"     # scripts/check_windows.py
BLOCKS = {929: 1024, 4001: 4096, 16289: 16384, 32673: 32768}


def sha(ids):
    return hashlib.sha256(ids.to(torch.int64).numpy().tobytes()).hexdigest()


def main():
    work = Path(sys.argv[1]).resolve()
    (work / "cache").mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"])      # later steps load it offline
    tok = AutoTokenizer.from_pretrained(MODEL)
    for split in ("train", "validation", "test"):
        path = work / "cache" / f"wt2_{split}.pt"
        if not path.exists():
            with open(REPO / "data" / f"wikitext2_{split}.txt", encoding="utf-8", newline="") as f:
                torch.save(tok(f.read(), return_tensors="pt").input_ids[0], path)
        n = len(torch.load(path))
        if n != LENGTHS.get(split, n):
            raise SystemExit(f"{split}: {n} tokens, expected {LENGTHS[split]} (tokenizer version?)")
    test = torch.load(work / "cache" / "wt2_test.pt")
    if sha(test[:32768]) != TEST_SHA:
        raise SystemExit("test windows differ from the reference")
    table = {"windows": {"test": {"sha256_int64": TEST_SHA}}, "prompts": {}}
    for length, block in BLOCKS.items():
        table["prompts"][str(length)] = {"items": [
            {"index": j, "start": block * (j + 1) - length, "end": block * (j + 1), "seed": 6223 + j,
             "sha256_int64": sha(test[block * (j + 1) - length: block * (j + 1)])} for j in range(32768 // block)]}
    (work / "prompts.json").write_text(json.dumps(table, indent=1) + "\n")
    subprocess.run([sys.executable, str(REPO / "decoding/latency/make_prompts.py"), str(work / "prompts.json"),
                    str(REPO / "data/wikitext2_test.txt"), str(work / "latency_prompts.json")], check=True)


if __name__ == "__main__":
    main()
