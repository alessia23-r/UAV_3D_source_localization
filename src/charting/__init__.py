"""Memory of the GPU: the row encoders see a different number of usable rows at every step, so the caching allocator
of torch cannot reuse its blocks and keeps asking for new ones (P30 of the power study on the spark: 30 GB needed,
98 GB reserved). Expandable segments grow the blocks instead; the numbers do not change. Set here, before any use of
CUDA; a value already in the environment is kept."""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
