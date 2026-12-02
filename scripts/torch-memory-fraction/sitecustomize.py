"""Cap the share of GPU memory Torch may allocate in a server started by a serve script.

Infinity has no flag for it, and on the G2 VM the reranker shares one GPU
with two vLLM servers that each reserve an explicit share. Python imports
this module at startup when its directory is on PYTHONPATH; the cap applies
only when TORCH_CUDA_MEMORY_FRACTION is set. It is applied when Torch
initializes CUDA rather than here, so importing this module never initializes
CUDA itself.

Python reports an ordinary exception from sitecustomize and carries on, which
would start the server without its cap, so every failure here is SystemExit.
"""

import os

_value = os.environ.get("TORCH_CUDA_MEMORY_FRACTION")
if _value:
    try:
        _fraction = float(_value)
    except ValueError:
        _fraction = 0.0
    if not 0 < _fraction <= 1:
        raise SystemExit(f"TORCH_CUDA_MEMORY_FRACTION must be in (0, 1], got {_value}")
    try:
        import torch.cuda
    except ImportError as error:
        raise SystemExit(f"TORCH_CUDA_MEMORY_FRACTION is set but Torch cannot be imported: {error}") from error

    torch.cuda._lazy_call(lambda: torch.cuda.set_per_process_memory_fraction(_fraction))
