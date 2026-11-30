"""Cap MLX's buffer cache in every process of a server started by a serve script.

vLLM-Metal sets this cap from a profiling pass for decoder models, but its
encoder pooling path skips the pass, so the cache grows with every new input
length. Python imports this module at startup when its directory is on
PYTHONPATH; the cap applies only when MLX_CACHE_LIMIT_MB is set.
"""

import os

_limit = os.environ.get("MLX_CACHE_LIMIT_MB")
if _limit:
    import mlx.core

    mlx.core.set_cache_limit(int(_limit) * 1024 * 1024)
