"""Write the prompt file for lat_timing.py from the canonical prompt table.

Usage: python make_prompts.py <canonical-windows.json> <wikitext2_test.txt> <out.json> [--lengths 929 4001 ...]

The test text is tokenized as one stream with the Qwen3-1.7B tokenizer (tok(text).input_ids, as
lowrank-rotations tf_baseline.windows does). Prompt = stream[start:end] for each item of
canonical-windows.json["prompts"][<length>]["items"]; its SHA-256 (int64 little-endian bytes) must equal
the item's sha256_int64. Output: {"contexts": {"<L>": [{"id", "start", "end", "seed", "sha256_int64", "ids"}]}}.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("canonical", type=Path)
    p.add_argument("text", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--lengths", nargs="+", default=None)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    a = p.parse_args()
    table = json.loads(a.canonical.read_text())["prompts"]
    stream = AutoTokenizer.from_pretrained(a.model)(a.text.read_text()).input_ids
    out = {"canonical_windows_sha256": hashlib.sha256(a.canonical.read_bytes()).hexdigest(),
           "text_sha256": hashlib.sha256(a.text.read_bytes()).hexdigest(), "stream_tokens": len(stream), "contexts": {}}
    for length in a.lengths or list(table):
        entries = []
        for item in table[str(length)]["items"]:
            ids = stream[item["start"]:item["end"]]
            digest = hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
            if len(ids) != int(length) or digest != item["sha256_int64"]:
                raise SystemExit(f"prompt {length}/{item['index']}: length {len(ids)}, sha256 {digest} != {item['sha256_int64']}")
            entries.append({"id": str(item["index"]), "start": item["start"], "end": item["end"], "seed": item["seed"],
                            "sha256_int64": digest, "ids": ids})
        out["contexts"][str(length)] = entries
        print(length, len(entries), "prompts, sha256 OK")
    a.out.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
