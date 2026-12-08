"""Which GPU this machine has, for the server and the workers: NVIDIA (cuda) or Apple Silicon (mps).

On a Mac the GPU shares the system memory, so "GPU memory" here is the whole machine's: used is
what macOS can't hand out right now (psutil's available), by every process, the workers too.
Needs torch, and psutil on a Mac only.
"""
import subprocess
import sys

import torch


def device() -> str:
    """"cuda:0", "mps" or "cpu"."""
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def available() -> bool:
    return device() != "cpu"


def empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


def name() -> str | None:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            chip = ""
        return f"{chip or 'Apple GPU'} (shared memory)"
    return None


def memory() -> tuple[int, int]:
    """(used, total) bytes of GPU memory, by every process."""
    if torch.cuda.is_available():
        # torch's own figure covers only this process on Windows and under WSL/Docker
        try:
            uuid = str(torch.cuda.get_device_properties(0).uuid)
            out = subprocess.run(["nvidia-smi", f"--id=GPU-{uuid}", "--query-gpu=memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            used, total = (int(float(x)) * 2**20 for x in out.strip().split(","))
            return used, total
        except (OSError, ValueError, subprocess.SubprocessError):
            free, total = torch.cuda.mem_get_info()
            return total - free, total
    if sys.platform == "darwin":
        import psutil

        mem = psutil.virtual_memory()
        return mem.total - mem.available, mem.total
    return 0, 0
