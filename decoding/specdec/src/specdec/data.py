"""Token windows: WikiText-2 (train = calibration, test = held-out) and model-generated text."""
import os

import torch

from .paths import CACHE, MODEL


def stream(split):
    path = CACHE / f"wt2_{split}.pt"
    if path.exists():
        return torch.load(path)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    ids = tokenizer("".join(r["text"] for r in rows), return_tensors="pt")["input_ids"][0]
    temporary = CACHE / f".wt2_{split}.{os.getpid()}.tmp"
    torch.save(ids, temporary)
    temporary.rename(path)
    return ids


def windows(split, count, length, seed=None):
    """count windows of `length` tokens: evenly spaced (seed None) or random offsets."""
    ids = stream(split)
    room = len(ids) - length
    if seed is None:
        offsets = [round(i * room / max(1, count - 1)) for i in range(count)]
    else:
        generator = torch.Generator().manual_seed(seed)
        offsets = torch.randint(0, room, (count,), generator=generator).tolist()
    return torch.stack([ids[o:o + length] for o in offsets])


def generated(mode):
    """Full-precision continuations: dict(ids [n, T], start = first generated position)."""
    return torch.load(CACHE / f"gen_{mode}.pt")
