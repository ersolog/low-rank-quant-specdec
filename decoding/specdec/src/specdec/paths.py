"""Shared locations for the SpecDec rotation-fitting harness."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("SPECDEC_ROOT", Path(__file__).resolve().parents[2]))
SRC = ROOT / "src"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"
CACHE = ROOT / "cache"
QUEUE = ROOT / "queue"
MODEL = "Qwen/Qwen3-1.7B"
