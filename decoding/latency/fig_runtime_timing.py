"""Names lat_timing.py imports: the CUDA-event runtime (decoding/throughput/timed_runtime.py) and a file hash."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "throughput"))
from timed_runtime import Recorder, TimedRuntime  # noqa: E402,F401


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
