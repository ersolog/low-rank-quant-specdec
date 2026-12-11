"""Check that the installed tokenizer turns data/ into exactly the token windows behind the reported numbers.

Hashes of the 64 calibration (train), 32 validation and 32 test windows of 1,024 tokens (from Kevin Wen's
check_windows.py). A mismatch usually means a different tokenizer version or modified data files.
  python scripts/check_windows.py
"""
import hashlib
import os
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf_baseline as tfb

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
REF = {"train": (64, "22dc59aff4c1cec3b3cba551d41dee4d4ec3e75dfb26009ec4c5374c87dd32e0"),
       "validation": (32, "771725412900d5a24e977252c9bfa28844370c2a336b3627f180bf116d4b421d"),
       "test": (32, "ca949342463d9739660d94243bbd156d7e1b0f29fa54d2cdd8b866e0b95e94ff")}
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
ok = True
for split, (n, ref) in REF.items():
    w = torch.stack(tfb.windows(tok, os.path.join(DATA, f"wikitext2_{split}.txt"), n, 1024)).to(torch.int64)
    h = hashlib.sha256(w.numpy().tobytes()).hexdigest()
    print(f"  {split}: {tuple(w.shape)} {'OK' if h == ref else 'MISMATCH ' + h}")
    ok &= h == ref
sys.exit(0 if ok else 1)
