"""slurm/tuning.sh with a fake python, squeue and scancel: a complete study ends its job at once and cancels the links of
its chain still waiting (not itself, not other studies); a study that becomes complete while the job runs ends the job
at the next check. slurm/tune_and_validate.sh with a fake sbatch: every validation waits for the last tuning link."""
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = """#!/bin/bash
for a in "$@"; do [ "$a" = --done ] && { [ -f "$MARK" ]; exit $?; }; done
echo started >> "$RUNS"; sleep 60
"""


def setup(tmp_path):
    for name, text in {"python_fake": PY, "squeue": "#!/bin/bash\necho UNLIMITED\n",
                       "scancel": "#!/bin/bash\necho \"$*\" >> \"$CANCELS\"\n"}.items():
        (tmp_path / name).write_text(text)
        (tmp_path / name).chmod(0o755)
    chain = tmp_path / "chain.txt"
    chain.write_text("10 slurm/tuning.sh rural_lawn feat gru link 1/3\n11 slurm/tuning.sh rural_lawn feat gru link 2/3\n"
                     "12 slurm/tuning.sh rural_lawn feat gru link 3/3\n13 slurm/tuning.sh rural_lawn csi gru link 1/3\n"
                     "14 slurm/validation.sh rural_lawn feat gru link 1/2\n")
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", TUNING_PYTHON=str(tmp_path / "python_fake"),
               MARK=str(tmp_path / "complete"), RUNS=str(tmp_path / "runs"), CANCELS=str(tmp_path / "cancels"),
               CHAIN_FILE=str(chain), SLURM_JOB_ID="11", WATCH_EVERY="1")
    return env


def start(env, log):
    """The job, its output in a file as in Slurm (the watcher may outlive it until Slurm ends the job)."""
    return subprocess.Popen(["bash", "slurm/tuning.sh", "rural_lawn", "feat", "gru"], cwd=ROOT, env=env,
                            stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)


def end(p):
    """What Slurm does at the end of a job: every process left is killed."""
    try:
        os.killpg(p.pid, 9)
    except ProcessLookupError:
        pass


def cancels(tmp_path):
    p = tmp_path / "cancels"
    return sorted(p.read_text().split("\n")[:-1]) if p.exists() else []


def test_complete_at_start(tmp_path):
    env = setup(tmp_path)
    (tmp_path / "complete").touch()
    p = start(env, tmp_path / "log")
    code = p.wait(timeout=30)
    end(p)
    assert code == 0 and "study complete" in (tmp_path / "log").read_text() and not (tmp_path / "runs").exists()
    assert cancels(tmp_path) == ["--state=PENDING 10", "--state=PENDING 12"]


def test_complete_while_running(tmp_path):
    env = setup(tmp_path)
    p = start(env, tmp_path / "log")
    time.sleep(3)
    assert p.poll() is None and (tmp_path / "runs").exists() and cancels(tmp_path) == []
    (tmp_path / "complete").touch()
    t = time.time()
    p.wait(timeout=30)
    end(p)
    assert time.time() - t < 10 and cancels(tmp_path) == ["--state=PENDING 10", "--state=PENDING 12"]
    assert "study complete: links still waiting cancelled" in (tmp_path / "log").read_text()


def test_tune_and_validate(tmp_path):
    fake = """#!/bin/bash
n=$(( $(wc -l < "$CALLS" 2>/dev/null || echo 0) + 100 ))
echo "$n $*" >> "$CALLS"
echo "$n;cluster"
"""
    (tmp_path / "sbatch").write_text(fake)
    (tmp_path / "sbatch").chmod(0o755)
    calls = tmp_path / "calls.txt"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", CALLS=str(calls))
    out = subprocess.run(["bash", "slurm/tune_and_validate.sh", "3", "2"], cwd=ROOT, env=env, check=True,
                         capture_output=True, text=True).stdout
    lines = [l.split(" ", 1) for l in calls.read_text().splitlines()]
    assert len(lines) == 24 * 5
    for s in range(24):
        study = lines[5 * s:5 * s + 5]
        assert all("tuning.sh" in a for _, a in study[:3]) and all("validation.sh" in a for _, a in study[3:])
        assert f"--dependency=afterany:{study[2][0]}" in study[3][1] and f"--dependency=afterany:{study[3][0]}" in study[4][1]
        assert study[0][1].split("tuning.sh")[1] == study[3][1].split("validation.sh")[1]
    listed = out.strip().split("-> ")[-1]
    assert len(Path(listed).read_text().splitlines()) == 120
    Path(listed).unlink()
