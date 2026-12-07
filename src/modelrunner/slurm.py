"""Render and submit the download (CPU, or a login-node background process) and run (GPU) jobs.

Never resubmits blindly: sbatch on SeaWulf can print "Socket timed out" and still create the job, so a
failed submit is followed by a look at the queue, not a retry.
"""
import os
import shlex
import string
import subprocess
import sys
from dataclasses import dataclass

from . import __version__, clusters
from .paths import repo


def home():
    """Where runs, logs and the model cache live: $MODELRUNNER_HOME, else the cluster's default
    (SeaWulf: /gpfs/scratch/$USER/model-runner; NVwulf: the group's project space)."""
    return os.environ.get("MODELRUNNER_HOME") or clusters.current().home()


def python_for(model):
    """The interpreter the GPU job runs: envs/<python_env> under home() if the model names one, else this one."""
    if getattr(model, "python_env", None):
        return os.path.join(home(), "envs", model.python_env, "bin", "python")
    return sys.executable


@dataclass
class Job:
    name: str
    script: str
    path: str
    log: str
    on_login: bool = False        # a login-node background script, not a Slurm job


def render(template, **values):
    with open(repo("slurm", template), encoding="utf-8") as f:
        return string.Template(f.read()).substitute(version=__version__, **values)


def _resources(cluster, gpus):
    """The #SBATCH lines for GPUs, CPUs and memory."""
    return "\n".join([f"#SBATCH --gres=gpu:{gpus}", f"#SBATCH -c {cluster.cpus_per_gpu * gpus}",
                      f"#SBATCH --mem={cluster.mem_per_gpu_gb * gpus}G"])


def _exports(env):
    return "\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in sorted((env or {}).items()))


def run_job(model, out, run_args, time_limit="04:00:00", cpu_test=False, cluster=None, partition=None):
    """The GPU job; with cpu_test, a CPU-only job on a CPU partition (to test the path without a GPU)."""
    cluster = cluster or clusters.current()
    h = home()
    stem = os.path.splitext(os.path.basename(out))[0]
    name = f"mr-{stem}"[:40]
    log = os.path.join(h, "logs", f"{name}-%j.log")
    if cpu_test:
        if not cluster.cpu_test_partition:
            raise ValueError(f"--cpu-test needs a CPU partition, and {cluster.name} has none")
        partition = cluster.cpu_test_partition
        resources = "# CPU-only test job (--cpu-test): no GPU\n#SBATCH -c 8\n#SBATCH --mem=32G"
    else:
        partition, resources = partition or cluster.partition_for(model.gpus), _resources(cluster, model.gpus)
    script = render("run.sbatch.tmpl", account=cluster.account, partition=partition, resources=resources,
                    time=time_limit, job_name=name, log=log, hf_home=hf_home(), tmpdir=os.path.join(h, "tmp"),
                    job_env=_exports(getattr(model, "job_env", None)) or "# (no model-specific variables)",
                    python=python_for(model), run_args=" ".join(shlex.quote(a) for a in run_args), out=out,
                    results=out[:-5] + ".results.jsonl" if out.endswith(".json") else out + ".results.jsonl")
    return Job(name, script, os.path.join(h, "jobs", f"{name}.sbatch"), log)


LOGIN_ATTEMPT_LIMIT = "1h"   # per attempt of a login-node download: a stalled file is retried


def download_job(model, cluster=None):
    """The download as a CPU job, or, on a cluster without a CPU partition, a script for the login node."""
    cluster = cluster or clusters.current()
    h = home()
    name = f"mr-dl-{model.hf_id.split('/')[-1]}"[:40]
    common = dict(hf_home=hf_home(), tmpdir=os.path.join(h, "tmp"), python=sys.executable,
                  hf_id=model.hf_id, revision=model.revision)
    if not cluster.download_partition:
        log = os.path.join(h, "logs", f"{name}-login.log")
        script = render("download_login.sh.tmpl", attempt_limit=LOGIN_ATTEMPT_LIMIT, **common)
        return Job(name, script, os.path.join(h, "jobs", f"{name}.sh"), log, on_login=True)
    log = os.path.join(h, "logs", f"{name}-%j.log")
    gres = f"#SBATCH --gres={cluster.download_gres}" if cluster.download_gres else "# (no GPU needed)"
    script = render("download.sbatch.tmpl", account=cluster.account, partition=cluster.download_partition,
                    gres_line=gres, time=cluster.download_time, job_name=name, log=log, **common)
    return Job(name, script, os.path.join(h, "jobs", f"{name}.sbatch"), log)


def start_on_login(job):
    """Write the script and start it in the background, detached so it outlives the ssh session.
    Returns its pid. Refuses if the same download is already running."""
    for d in (os.path.dirname(job.path), os.path.dirname(job.log), os.path.join(home(), "tmp")):
        os.makedirs(d, exist_ok=True)
    running = subprocess.run(["pgrep", "-f", job.path], capture_output=True, text=True).stdout.split()
    if running:
        raise RuntimeError(f"{job.path} is already running (pid {', '.join(running)}); see {job.log}")
    with open(job.path, "w", encoding="utf-8", newline="\n") as f:
        f.write(job.script)
    os.chmod(job.path, 0o775)
    with open(job.log, "a", encoding="utf-8") as log:
        p = subprocess.Popen(["/bin/bash", job.path], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             start_new_session=True)
    return p.pid


def hf_home():
    return os.environ.get("HF_HOME") or os.path.join(home(), "hf")


def submit(job, after=None):
    """Write the script and sbatch it. Returns the job id. On an unclear failure, show the queue."""
    for d in (os.path.dirname(job.path), os.path.dirname(job.log), os.path.join(home(), "tmp")):
        os.makedirs(d, exist_ok=True)
    with open(job.path, "w", encoding="utf-8", newline="\n") as f:
        f.write(job.script)
    cmd = ["sbatch", "--parsable"] + ([f"--dependency=afterok:{after}"] if after else []) + [job.path]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not p.stdout.strip():
        queue = subprocess.run(["squeue", "--me", "-n", job.name], capture_output=True, text=True).stdout
        raise RuntimeError(f"sbatch failed: {p.stderr.strip()}\nIt may still have created the job; queue for "
                           f"{job.name}:\n{queue}\nCheck before submitting again.")
    return p.stdout.strip().split(";")[0]
