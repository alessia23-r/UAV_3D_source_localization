"""src.charting sets the allocator of torch to expandable segments, and keeps a value already in the environment."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = "import torch, os, src.charting.common.train; print(os.environ['PYTORCH_CUDA_ALLOC_CONF'])"


def run(env):
    return subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, env=env, capture_output=True, text=True,
                          check=True).stdout.strip()


def test_alloc_conf():
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    assert run(env) == "expandable_segments:True"
    assert run(dict(env, PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128")) == "max_split_size_mb:128"
