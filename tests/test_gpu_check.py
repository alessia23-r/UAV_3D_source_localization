"""GPU check of slurm/env.sh and slurm/nodes.sh, with fake squeue, scontrol and sbatch and a fake GPU probe: a job on a
node whose GPUs do not work excludes the node for the waiting jobs (not for jobs that ask for given nodes), queues a test
of the node and ends at once; a probe that works at the second try lets the job go on; GPUs lost during the job stop it;
slurm/nodecheck.sh puts a working node back and queues a new test for a broken one."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SQUEUE = """#!/usr/bin/env python3
import os, sys
a = sys.argv[1:]
if "-j" in a:                                                         # time left (stop timer of env.sh)
    print("UNLIMITED"); sys.exit()
d = os.environ["FAKE"]
if "nodecheck" in a:
    f = os.path.join(d, "nodechecks")
    print(open(f).read(), end="") if os.path.exists(f) else None
    sys.exit()
for line in open(os.path.join(d, "pending")):                         # id|excluded|requested
    print(line, end="")
"""

SCONTROL = """#!/usr/bin/env python3
import os, re, sys
d = os.environ["FAKE"]
a = sys.argv[1:]
if a[:2] == ["show", "hostnames"]:
    for part in re.findall(r"[a-z]+\\[[^]]*\\]|[a-z]+\\d+", a[2]):
        m = re.match(r"([a-z]+)\\[(.*)\\]", part)
        if not m:
            print(part); continue
        for r in m[2].split(","):
            lo, _, hi = r.partition("-")
            for i in range(int(lo), int(hi or lo) + 1):
                print(f"{m[1]}{i:0{len(lo)}d}")
elif a[0] == "update":
    ids = a[1].split("=")[1]
    if "," in ids and os.path.exists(os.path.join(d, "no_lists")):
        sys.exit(1)
    lst = a[2].split("=", 1)[1]
    with open(os.path.join(d, "updates"), "a") as f:
        for i in ids.split(","):
            f.write(f"{i} {lst}\\n")
"""

SBATCH = """#!/bin/bash
echo "$*" >> "$FAKE/sbatch.log"; echo 123
"""


def setup(tmp_path, pending="", probe_ok=(True,), nodechecks=""):
    fake = tmp_path / "fake"
    fake.mkdir()
    for name, text in {"squeue": SQUEUE, "scontrol": SCONTROL, "sbatch": SBATCH}.items():
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    (fake / "pending").write_text(pending)
    if nodechecks:
        (fake / "nodechecks").write_text(nodechecks)
    # the probe answers in turn from probe_ok, the last answer for ever after
    (fake / "answers").write_text("".join("0\n" if ok else "1\n" for ok in probe_ok))
    probe = fake / "probe"
    probe.write_text('#!/bin/bash\nf="$FAKE/answers"; a=$(head -n 1 "$f"); [ "$(wc -l < "$f")" -gt 1 ] && '
                     'sed -i 1d "$f"; [ "$a" = 1 ] && echo "CUDA unknown error"; exit $a\n')
    probe.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}", FAKE=str(fake), USER="me", SLURM_JOB_ID="7",
               SLURMD_NODENAME="gpu99", CUDA_VISIBLE_DEVICES="0,1,2,3", GPU_PROBE=str(probe), GPU_WAIT="0",
               NODES_LOG=str(tmp_path / "bad_nodes.txt"), VIRTUAL_ENV_DISABLE_PROMPT="1")
    return fake, env


def run(env, body, tmp_path, timeout=60):
    job = tmp_path / "job.sh"
    job.write_text(f"set -euo pipefail\nsource slurm/env.sh\n{body}\n")
    out = tmp_path / "out.txt"
    t = time.time()
    with open(out, "w") as f:
        p = subprocess.Popen(["bash", str(job)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            code = p.wait(timeout=timeout)
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)                      # what Slurm does at the end of a job
            except ProcessLookupError:
                pass
    return code, out.read_text(), time.time() - t


def updates(fake):
    f = fake / "updates"
    return sorted(f.read_text().split("\n")[:-1]) if f.exists() else []


def test_broken_node_is_excluded_and_the_job_ends(tmp_path):
    pending = "10|gpu[13-14]|\n11|gpu[13-14]|\n12||\n13|(null)|gpu15\n"
    fake, env = setup(tmp_path, pending, probe_ok=(False,))
    code, out, _ = run(env, "echo never", tmp_path)
    assert code == 3 and "never" not in out and out.count("GPU check") == 3 and "CUDA unknown error" in out
    assert updates(fake) == ["10 gpu13,gpu14,gpu99", "11 gpu13,gpu14,gpu99", "12 gpu99"]    # not 13 (-w gpu15)
    assert "gpu99 excluded" in (tmp_path / "bad_nodes.txt").read_text()
    assert "-w gpu99" in (fake / "sbatch.log").read_text() and "slurm/nodecheck.sh gpu99" in (fake / "sbatch.log").read_text()


def test_only_the_jobs_that_can_start_now(tmp_path):
    pending = ("10|gpu13||Priority|\n11|gpu13||Dependency|afterany:7(unfulfilled)\n"
               "12|gpu13||Dependency|afterany:70(unfulfilled)\n13|gpu13||Dependency|afterany:5(unfulfilled)\n")
    fake, env = setup(tmp_path, pending, probe_ok=(False,))
    code, _, _ = run(env, "echo never", tmp_path)
    assert code == 3 and updates(fake) == ["10 gpu13,gpu99", "11 gpu13,gpu99"]    # not 12, 13: waiting for others


def test_one_job_per_call_when_lists_are_refused(tmp_path):
    fake, env = setup(tmp_path, "10||\n11||\n", probe_ok=(False,))
    (fake / "no_lists").write_text("")
    code, _, _ = run(env, "echo never", tmp_path)
    assert code == 3 and updates(fake) == ["10 gpu99", "11 gpu99"]


def test_second_try_works(tmp_path):
    fake, env = setup(tmp_path, "10||\n", probe_ok=(False, True), )
    env["GPU_WATCH_FIRST"] = "1000"
    code, out, _ = run(env, "echo done", tmp_path)
    assert code == 0 and "done" in out and "GPU check ok" in out and updates(fake) == []


def test_no_check_without_gpus(tmp_path):
    fake, env = setup(tmp_path, "10||\n", probe_ok=(False,))
    env["CUDA_VISIBLE_DEVICES"] = ""
    code, out, _ = run(env, "echo done", tmp_path)
    assert code == 0 and "GPU check" not in out and updates(fake) == []


def test_gpus_lost_during_the_job(tmp_path):
    fake, env = setup(tmp_path, "10|gpu13|\n", probe_ok=(True, True, False))
    env.update(GPU_WATCH_FIRST="0", GPU_WATCH_EVERY="1")
    body = f"{sys.executable} -c 'import time; time.sleep(40)'\necho never"
    code, out, dt = run(env, body, tmp_path)
    assert code != 0 and "never" not in out and "GPUs of gpu99 lost" in out and dt < 30
    assert updates(fake) == ["10 gpu13,gpu99"]


def test_one_failure_during_the_job_is_not_enough(tmp_path):
    fake, env = setup(tmp_path, "10||\n", probe_ok=(True, False, True))
    env.update(GPU_WATCH_FIRST="0", GPU_WATCH_EVERY="1")
    code, out, _ = run(env, "sleep 5; echo done", tmp_path)
    assert code == 0 and "done" in out and "(1/2)" in out and "lost" not in out and updates(fake) == []


def nodecheck(env, tmp_path):
    out = tmp_path / "out.txt"
    p = subprocess.run(["bash", "slurm/nodecheck.sh", "gpu35"], cwd=ROOT, env=env, stdout=open(out, "w"),
                       stderr=subprocess.STDOUT, timeout=60)
    return p.returncode, out.read_text()


def test_nodecheck_puts_back_a_working_node(tmp_path):
    fake, env = setup(tmp_path, "10|gpu[13,35]|\n11|gpu35|\n12|gpu35|gpu35\n", probe_ok=(True,))
    code, out = nodecheck(env, tmp_path)
    assert code == 0 and "back in use" in out
    assert updates(fake) == ["10 gpu13", "11 "]
    assert not (fake / "sbatch.log").exists()


def test_nodecheck_tests_again_a_broken_node(tmp_path):
    fake, env = setup(tmp_path, "10|gpu35|\n", probe_ok=(False,))
    code, out = nodecheck(env, tmp_path)
    assert code == 0 and "new test later" in out and updates(fake) == []
    assert "-w gpu35 --begin=now+7200" in (fake / "sbatch.log").read_text()


def test_one_retest_per_node_in_the_queue(tmp_path):
    fake, env = setup(tmp_path, "10||\n", probe_ok=(False,), nodechecks="gpu99\n")
    code, _, _ = run(env, "echo never", tmp_path)
    assert code == 3 and not (fake / "sbatch.log").exists()
