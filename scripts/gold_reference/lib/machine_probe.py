"""Collect machine, driver, and software metadata for gold reference capture."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return f"error: {exc}"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _nvidia_smi_query() -> dict[str, Any]:
    csv = _run(
        [
            "nvidia-smi",
            "--query-gpu="
            "index,name,uuid,driver_version,memory.total,memory.free,"
            "compute_cap,pcie.link.gen.max,pcie.link.width.max,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
    )
    gpus: list[dict[str, str]] = []
    if csv and not csv.startswith("error:"):
        for line in csv.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 10:
                gpus.append(
                    {
                        "index": parts[0],
                        "name": parts[1],
                        "uuid": parts[2],
                        "driver_version": parts[3],
                        "memory_total_mib": parts[4],
                        "memory_free_mib": parts[5],
                        "compute_capability": parts[6],
                        "pcie_link_gen_max": parts[7],
                        "pcie_link_width_max": parts[8],
                        "temperature_gpu_c": parts[9],
                    },
                )
    return {
        "gpus": gpus,
        "full_query": _run(["nvidia-smi", "-q"]),
    }


def _disk_free_gb(path: Path) -> float:
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize / (1024**3)


def _git_info(repo_root: Path) -> dict[str, str]:
    commit = _run(["git", "-C", str(repo_root), "rev-parse", "HEAD"])
    branch = _run(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"])
    dirty = _run(["git", "-C", str(repo_root), "status", "--porcelain"])
    return {
        "commit": commit,
        "branch": branch,
        "dirty": "yes" if dirty else "no",
        "status_porcelain": dirty if dirty else "",
    }


def _relevant_env() -> dict[str, str]:
    keys = (
        "DIVINEIMAGE_SD15_CHECKPOINT",
        "DIVINEIMAGE_REPO_ROOT",
        "DIVINEIMAGE_ATTENTION_QUERY_CHUNK",
        "HF_MODEL_ID",
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_CUDA_ALLOC_CONF",
    )
    return {key: os.environ[key] for key in keys if key in os.environ}


def collect_machine_probe(*, repo_root: Path, script_dir: Path) -> dict[str, Any]:
    import torch

    return {
        "probe_version": 1,
        "role": "gold_reference_machine_probe",
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "disk_free_gb_at_script_dir": round(_disk_free_gb(script_dir), 2),
        "git": _git_info(repo_root),
        "packages": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda or "unknown",
            "cudnn": str(torch.backends.cudnn.version() or "unknown"),
            "diffusers": _pkg_version("diffusers"),
            "transformers": _pkg_version("transformers"),
            "huggingface_hub": _pkg_version("huggingface-hub"),
            "safetensors": _pkg_version("safetensors"),
            "pillow": _pkg_version("pillow"),
            "divineimage (OOM Must Die)": _pkg_version("divineimage"),
        },
        "cuda": {
            "available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": (
                ".".join(str(x) for x in torch.cuda.get_device_capability(0))
                if torch.cuda.is_available()
                else None
            ),
        },
        "nvidia_smi": _nvidia_smi_query(),
        "env": _relevant_env(),
        "uname": _run(["uname", "-a"]),
    }


def write_machine_probe(path: Path, *, repo_root: Path, script_dir: Path) -> Path:
    payload = collect_machine_probe(repo_root=repo_root, script_dir=script_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
