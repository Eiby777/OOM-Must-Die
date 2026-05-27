"""Machine and software metadata for SD 1.5 forensic reference capture."""

from __future__ import annotations

import contextlib
import importlib.metadata
import io
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any


SECRET_KEYS = {
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GITHUB_TOKEN",
    "WANDB_API_KEY",
}


def _run(cmd: list[str], *, cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(
            cmd,
            cwd=str(cwd) if cwd else None,
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return f"error: {exc}"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _disk_free_gb(path: Path) -> float:
    stat = os.statvfs(path)
    return round(stat.f_bavail * stat.f_frsize / (1024**3), 2)


def _git_info(repo_root: Path) -> dict[str, str]:
    return {
        "commit": _run(["git", "rev-parse", "HEAD"], cwd=repo_root),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root),
        "status_porcelain": _run(["git", "status", "--porcelain"], cwd=repo_root),
        "diff_stat": _run(["git", "diff", "--stat"], cwd=repo_root),
        "log_20": _run(["git", "log", "--oneline", "-20"], cwd=repo_root),
    }


def _nvidia_smi() -> dict[str, Any]:
    csv = _run(
        [
            "nvidia-smi",
            "--query-gpu="
            "index,name,uuid,driver_version,memory.total,memory.free,"
            "compute_cap,pcie.link.gen.max,pcie.link.width.max,temperature.gpu,power.limit",
            "--format=csv,noheader,nounits",
        ],
    )
    gpus: list[dict[str, str]] = []
    if csv and not csv.startswith("error:"):
        for line in csv.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 11:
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
                        "power_limit_w": parts[10],
                    },
                )
    return {
        "gpus": gpus,
        "full_query": _run(["nvidia-smi", "-q"]),
        "topology": _run(["nvidia-smi", "topo", "-m"]),
        "compute_apps": _run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
        ),
    }


def _sanitized_env() -> dict[str, Any]:
    tracked = (
        "DIVINEIMAGE_SD15_CHECKPOINT",
        "DIVINEIMAGE_REPO_ROOT",
        "DIVINEIMAGE_ATTENTION_QUERY_CHUNK",
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_CUDA_ALLOC_CONF",
        "CUBLAS_WORKSPACE_CONFIG",
        "NVIDIA_TF32_OVERRIDE",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "DIFFUSERS_CACHE",
    )
    return {
        "values": {key: os.environ[key] for key in tracked if key in os.environ},
        "secret_presence": {key: key in os.environ for key in sorted(SECRET_KEYS)},
    }


def _torch_config() -> dict[str, Any]:
    import torch

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        torch.__config__.show()
    payload: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda or "unknown",
        "cudnn": str(torch.backends.cudnn.version() or "unknown"),
        "config_show": buf.getvalue(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
    }
    if torch.cuda.is_available():
        payload["device_name"] = torch.cuda.get_device_name(0)
        payload["device_capability"] = ".".join(str(x) for x in torch.cuda.get_device_capability(0))
        payload["arch_list"] = torch.cuda.get_arch_list()
    return payload


def collect_machine_probe(*, repo_root: Path, script_dir: Path) -> dict[str, Any]:
    import torch

    return {
        "probe_version": 2,
        "role": "sd15_forensic_machine_probe",
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "disk_free_gb_at_repo": _disk_free_gb(repo_root),
        "disk_free_gb_at_script_dir": _disk_free_gb(script_dir),
        "git": _git_info(repo_root),
        "packages": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda or "unknown",
            "cudnn": str(torch.backends.cudnn.version() or "unknown"),
            "diffusers": _pkg_version("diffusers"),
            "transformers": _pkg_version("transformers"),
            "accelerate": _pkg_version("accelerate"),
            "huggingface_hub": _pkg_version("huggingface-hub"),
            "safetensors": _pkg_version("safetensors"),
            "numpy": _pkg_version("numpy"),
            "pillow": _pkg_version("pillow"),
            "tqdm": _pkg_version("tqdm"),
            "divineimage (OOM Must Die)": _pkg_version("divineimage"),
        },
        "torch_config": _torch_config(),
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
        "nvidia_smi": _nvidia_smi(),
        "env": _sanitized_env(),
        "uname": _run(["uname", "-a"]),
        "os_release": Path("/etc/os-release").read_text(encoding="utf-8") if Path("/etc/os-release").is_file() else "",
        "lscpu": _run(["lscpu"]),
        "free_h": _run(["free", "-h"]),
        "df_h": _run(["df", "-h", str(repo_root)]),
    }


def write_machine_probe(path: Path, *, repo_root: Path, script_dir: Path) -> dict[str, Any]:
    payload = collect_machine_probe(repo_root=repo_root, script_dir=script_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
