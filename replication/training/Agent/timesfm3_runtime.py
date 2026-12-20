"""Load TimesFM 3.0 from the editable repository and local Agent model directory."""

import inspect
from pathlib import Path

import torch
import timesfm3
from timesfm3 import TimesFM3Forecaster

AGENT = Path(__file__).resolve().parent
SOURCE_ROOT = AGENT.parent / "TimesFM" / "timesfm" / "src"
CHECKPOINT = AGENT / "models" / "timesfm-3.0-pytorch"
MODEL_ID = "google/timesfm-3.0-pytorch"
REVISION = "43046b85ec22d584a13f8098c2ed39c889e129c2"


def load_model():
    for source in [timesfm3.__file__, inspect.getfile(TimesFM3Forecaster)]:
        if not Path(source).resolve().is_relative_to(SOURCE_ROOT):
            raise RuntimeError(f"Expected local repository source; loaded {source}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the TimesFM environment.")
    if not (CHECKPOINT / "model.safetensors").is_file():
        raise FileNotFoundError(f"Run Agent/download_timesfm3.py first: {CHECKPOINT}")
    torch.set_float32_matmul_precision("high")
    return TimesFM3Forecaster.from_pretrained(
        str(CHECKPOINT),
        device="cuda",
        per_core_batch_size=1,
        local_files_only=True,
    )
