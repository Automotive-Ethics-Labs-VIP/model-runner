"""The two SBU clusters model-runner submits to, and how to tell which one this is.

SeaWulf: A100 80 GB, at most 4 per node.
NVwulf:  H200 141 GB, 4 or 8 per node. Jobs ask for CPUs and memory per GPU: --mem=0 (whole node) breaks
         the partition's QOS memory limit, and at most 62 CPUs per node are allowed. The 20 GB per-user
         quota covers all of /lustre, so runs, logs, envs and the model cache live in the project space.
         h200x4 is the most contended partition: a 4-GPU job often starts sooner on h200x8 (--partition).
"""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Cluster:
    name: str
    account: str
    gpu_bytes: float                 # memory of one GPU
    gpu_partitions: tuple            # ((max GPUs per node, partition), ...) smallest first
    download_partition: str          # "" downloads on the login node, in the background (no job)
    download_gres: str               # "" asks for no GPU (a download never needs one)
    download_time: str
    cpu_test_partition: str          # "" when the cluster has no CPU partition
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
    cpu_test_partition="short-40core-shared",
    default_home="/gpfs/scratch/{user}/model-runner")

NVWULF = Cluster(
    name="nvwulf", account="pn_wosc091525n", gpu_bytes=141e9, gpu_partitions=((4, "h200x4"), (8, "h200x8")),
    # NVwulf has only GPU partitions, but the b40 ones take jobs with no GPU (RCI, ticket #163988). A download
    # job that asked for a GPU held it at 0% for hours, and RCI flags GPUs under 20% for an hour (Dec 5: five
    # emails; it lowers priority), so the download job asks for none. 8 h is b40x4's limit.
    download_partition="b40x4", download_gres="", download_time="08:00:00",
    cpu_test_partition="", cpus_per_gpu=7, mem_per_gpu_gb=160,     # 8 GPUs: 56 CPUs, 1280 GB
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
