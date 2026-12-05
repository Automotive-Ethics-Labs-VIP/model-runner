"""The two SBU clusters model-runner submits to, and how to tell which one this is.

SeaWulf: A100 80 GB, at most 4 per node, shared nodes (ask for CPUs and memory per GPU).
NVwulf:  H200 141 GB, 4 or 8 per node, whole-node jobs; the 20 GB per-user quota covers all of /lustre,
         so runs, logs, envs and the model cache live in the group's project space instead.
"""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Cluster:
    name: str
    account: str
    gpu_bytes: float                 # memory of one GPU
    gpu_partitions: tuple            # ((max GPUs per node, partition), ...) smallest first
    download_partition: str
    download_gres: str               # "" when the download partition has no GPUs
    download_time: str
    cpu_test_partition: str          # "" when the cluster has no CPU partition
    whole_node: bool                 # True: --exclusive --mem=0; False: CPUs and memory per GPU
    default_home: str                # where runs, logs, envs and the model cache live ({user} filled in)
    cpus_per_gpu: int = 8
    mem_per_gpu_gb: int = 60

    @property
    def max_gpus(self):
        return self.gpu_partitions[-1][0]

    def partition_for(self, gpus):
        for size, name in self.gpu_partitions:
            if gpus <= size:
                return name
        raise ValueError(f"{gpus} GPUs: no {self.name} partition has that many per node")

    def home(self):
        return self.default_home.format(user=os.environ.get("USER", "user"))


SEAWULF = Cluster(
    name="seawulf", account="pn_wosc091525s", gpu_bytes=80e9, gpu_partitions=((4, "a100"),),
    download_partition="short-40core-shared", download_gres="", download_time="04:00:00",
    cpu_test_partition="short-40core-shared", whole_node=False,
    default_home="/gpfs/scratch/{user}/model-runner")

NVWULF = Cluster(
    name="nvwulf", account="pn_wosc091525n", gpu_bytes=141e9, gpu_partitions=((4, "h200x4"), (8, "h200x8")),
    # NVwulf has only GPU partitions; downloads take one GPU on b40x4 (12 nodes) rather than an H200.
    download_partition="b40x4", download_gres="gpu:1", download_time="08:00:00",
    cpu_test_partition="", whole_node=True,
    default_home="/lustre/nvwulf/projects/SchaferGroup-nvwulf/model-runner")

CLUSTERS = {c.name: c for c in (SEAWULF, NVWULF)}


def current():
    """$MODELRUNNER_CLUSTER if set, else NVwulf when /lustre/nvwulf exists, else SeaWulf."""
    name = os.environ.get("MODELRUNNER_CLUSTER")
    if name:
        if name not in CLUSTERS:
            raise ValueError(f"MODELRUNNER_CLUSTER={name!r}: expected one of {', '.join(CLUSTERS)}")
        return CLUSTERS[name]
    return NVWULF if os.path.isdir("/lustre/nvwulf") else SEAWULF
