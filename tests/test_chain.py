"""slurm/chain.sh with a fake sbatch: every link waits (afterany) for the previous one of its own study, the first
link of every study for nothing; 'all' gives the 24 studies."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE = """#!/bin/bash
n=$(( $(wc -l < "$CALLS" 2>/dev/null || echo 0) + 100 ))
echo "$n $*" >> "$CALLS"
echo "$n;cluster"
"""


def run(tmp_path, *args):
    (tmp_path / "sbatch").write_text(FAKE)
    (tmp_path / "sbatch").chmod(0o755)
    calls = tmp_path / "calls.txt"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", CALLS=str(calls), CHAIN_LIST=str(tmp_path / "list.txt"))
    subprocess.run(["bash", "slurm/chain.sh", *args], cwd=ROOT, env=env, check=True, capture_output=True)
    lines = calls.read_text().splitlines()
    assert len((tmp_path / "list.txt").read_text().splitlines()) == len(lines)
    return [l.split(" ", 1) for l in lines]


def test_one_study(tmp_path):
    c = run(tmp_path, "3", "slurm/tuning.sh", "rural_lawn", "feat", "gru")
    assert [a for _, a in c] == ["--parsable slurm/tuning.sh rural_lawn feat gru",
                                 "--parsable --dependency=afterany:100 slurm/tuning.sh rural_lawn feat gru",
                                 "--parsable --dependency=afterany:101 slurm/tuning.sh rural_lawn feat gru"]


def test_all(tmp_path):
    c = run(tmp_path, "2", "slurm/tuning.sh", "all")
    assert len(c) == 48
    firsts = [a for _, a in c[0::2]]
    assert all("--dependency" not in a for a in firsts) and len(set(firsts)) == 24
    for (i, a), (_, b) in zip(c[0::2], c[1::2]):
        assert b == a.replace("--parsable", f"--parsable --dependency=afterany:{i}")


def test_after(tmp_path, monkeypatch):
    """CHAIN_AFTER: the first link waits for that job, the others for the previous link as usual."""
    monkeypatch.setenv("CHAIN_AFTER", "777")
    c = run(tmp_path, "2", "slurm/validation.sh", "plain_lawn", "feat", "gru")
    assert [a for _, a in c] == ["--parsable --dependency=afterany:777 slurm/validation.sh plain_lawn feat gru",
                                 "--parsable --dependency=afterany:100 slurm/validation.sh plain_lawn feat gru"]
