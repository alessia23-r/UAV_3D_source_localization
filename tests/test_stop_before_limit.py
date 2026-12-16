"""slurm/env.sh stops every process of a job STOP_MARGIN seconds before its time limit (fake squeue), so that Slurm never
has to kill a busy process at the limit ("Kill task failed" drains the node); a job that ends earlier is not touched."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOB = """set -euo pipefail
source slurm/env.sh
{body}
"""


def run(tmp_path, body, left="00:00:06", margin="3"):
    (tmp_path / "squeue").write_text(f"#!/bin/bash\necho {left}\n")
    (tmp_path / "squeue").chmod(0o755)
    job = tmp_path / "job.sh"
    job.write_text(JOB.format(body=body))
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", SLURM_JOB_ID="1", STOP_MARGIN=margin,
               VIRTUAL_ENV_DISABLE_PROMPT="1")
    out = tmp_path / "out.txt"
    t = time.time()
    with open(out, "w") as f:                                         # a file, as the log of a job: the timer may outlive it
        p = subprocess.Popen(["bash", str(job)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        code = p.wait(timeout=60)
    dt = time.time() - t
    try:
        os.killpg(p.pid, signal.SIGKILL)                              # what Slurm does at the end of a job
    except ProcessLookupError:
        pass
    return subprocess.CompletedProcess(p.args, code, out.read_text()), dt


def test_stops_all_the_processes(tmp_path):
    pidfile = tmp_path / "child"
    body = (f"{sys.executable} -c \"import subprocess, sys, time; "
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open('{pidfile}', 'w').write(str(p.pid)); time.sleep(60)\"\necho never")
    p, dt = run(tmp_path, body)
    assert 2 < dt < 20 and "never" not in p.stdout and "stopping the job 3 s before its time limit" in p.stdout
    time.sleep(1)
    pid = int(pidfile.read_text())
    stat = Path(f"/proc/{pid}/stat")
    assert not stat.exists() or stat.read_text().split()[2] == "Z"     # the grandchild is gone too


def test_early_end_and_no_slurm(tmp_path):
    p, dt = run(tmp_path, "echo done", left="1-00:00:00", margin="900")
    assert p.returncode == 0 and dt < 5 and "done" in p.stdout and "stop at" in p.stdout
    p, dt = run(tmp_path, "echo done", left="UNLIMITED")
    assert p.returncode == 0 and "stop at" not in p.stdout
