"""Hardware discovery and advisory memory-budget selection for PSHE Studio."""

from __future__ import annotations

import os
from typing import Any

import psutil

from stability_guardian import DEFAULT_SYSTEM_MEMORY_RESERVE_MB


def recommended_mode(available_ram_gb: float) -> tuple[str, str]:
    if available_ram_gb < 4:
        return "ultra-low", "Ultra-Low RAM Mode"
    if available_ram_gb <= 16:
        return "balanced", "Balanced Adaptive Mode"
    return "high-performance", "High-Performance Mode"


def profile_hardware(max_ram_limit_gb: float | None = None) -> dict[str, Any]:
    memory = psutil.virtual_memory()
    total_ram_gb = memory.total / (1024**3)
    available_ram_gb = memory.available / (1024**3)
    safe_budget_gb = max(
        0.25,
        available_ram_gb - DEFAULT_SYSTEM_MEMORY_RESERVE_MB / 1024,
    )
    mode, mode_label = recommended_mode(available_ram_gb)

    try:
        import torch

        gpu_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
    except (ImportError, OSError, RuntimeError) as exc:
        gpu_available = False
        gpu_name = None
        gpu_error = str(exc)
    else:
        gpu_error = None

    try:
        from llama_cpp import llama_supports_gpu_offload

        llama_gpu_backend = bool(llama_supports_gpu_offload())
    except (ImportError, OSError):
        llama_gpu_backend = False

    if max_ram_limit_gb is None:
        selected_limit_gb = safe_budget_gb
    else:
        selected_limit_gb = float(max_ram_limit_gb)
        if not 0 < selected_limit_gb <= total_ram_gb:
            raise ValueError(
                f"RAM limit must be greater than 0 and no more than "
                f"{total_ram_gb:.2f} GiB"
            )

    return {
        "total_ram_gb": round(total_ram_gb, 2),
        "available_ram_gb": round(available_ram_gb, 2),
        "safe_budget_gb": round(safe_budget_gb, 2),
        "max_ram_limit_gb": round(selected_limit_gb, 2),
        "cpu_cores": os.cpu_count() or 1,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "gpu_detection_error": gpu_error,
        "llama_gpu_backend": llama_gpu_backend,
        "mode": mode,
        "mode_label": mode_label,
        "budget_is_advisory": True,
        "system_memory_reserve_mb": DEFAULT_SYSTEM_MEMORY_RESERVE_MB,
        "memory_strategy": (
            "mmap-backed loading where supported; no hard process-memory cap "
            "or layer-pinning guarantee"
        ),
    }
