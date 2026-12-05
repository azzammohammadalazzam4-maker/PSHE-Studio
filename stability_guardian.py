"""Best-effort process safeguards for memory-mapped PSHE inference."""

from __future__ import annotations

import gc
import ctypes
import os
import sys
import time

import psutil

DEFAULT_SYSTEM_MEMORY_RESERVE_MB = 200


class StabilityLimitExceeded(RuntimeError):
    """Raised when configured memory or layer-time limits remain exceeded."""


class StabilityGuardian:
    def __init__(
        self,
        memory_budget_gb: float | None = None,
        *,
        process_memory_fraction: float = 1.0,
        system_memory_reserve_mb: float = DEFAULT_SYSTEM_MEMORY_RESERVE_MB,
        layer_timeout_seconds: float = 300.0,
    ):
        if not 0 < process_memory_fraction <= 1:
            raise ValueError("process memory fraction must be in (0, 1]")
        if system_memory_reserve_mb < 0:
            raise ValueError("system memory reserve must be non-negative")
        if layer_timeout_seconds <= 0:
            raise ValueError("layer timeout must be positive")

        self.system_memory_reserve_mb = float(system_memory_reserve_mb)
        self.system_memory_reserve_bytes = int(
            self.system_memory_reserve_mb * 1024**2
        )
        if memory_budget_gb is None:
            available_gb = psutil.virtual_memory().available / (1024**3)
            memory_budget_gb = max(
                0.25,
                available_gb - self.system_memory_reserve_mb / 1024,
            )
        if memory_budget_gb <= 0:
            raise ValueError("memory budget must be positive")

        self.process = psutil.Process()
        self.memory_budget_gb = float(memory_budget_gb)
        self.process_memory_fraction = process_memory_fraction
        self.layer_timeout_seconds = layer_timeout_seconds
        self.baseline_rss_bytes = self.process.memory_info().rss
        self.warnings = []

    def apply_process_limits(self, *, reserve_cpu_core: bool = True) -> dict:
        priority_set = False
        affinity_set = False
        try:
            if os.name == "nt":
                self.process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            else:
                self.process.nice(5)
            priority_set = True
        except (psutil.AccessDenied, psutil.Error) as exc:
            self.warnings.append(f"Could not lower process priority: {exc}")

        if reserve_cpu_core:
            try:
                available_cpus = self.process.cpu_affinity()
                if len(available_cpus) > 1:
                    self.process.cpu_affinity(available_cpus[:-1])
                    affinity_set = True
            except (psutil.AccessDenied, psutil.Error, NotImplementedError) as exc:
                self.warnings.append(f"Could not reserve a CPU core: {exc}")
        return {
            "priority_lowered": priority_set,
            "cpu_core_reserved": affinity_set,
        }

    def set_memory_budget(self, memory_budget_gb: float) -> None:
        if memory_budget_gb <= 0:
            raise ValueError("memory budget must be positive")
        self.memory_budget_gb = float(memory_budget_gb)

    def _release_caches(self) -> None:
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def release_memory(self) -> dict:
        gc.collect()
        trimmed = False
        if os.name == "nt":
            try:
                process_handle = ctypes.windll.kernel32.GetCurrentProcess()
                trimmed = bool(
                    ctypes.windll.psapi.EmptyWorkingSet(process_handle)
                )
            except (AttributeError, OSError):
                trimmed = False
        self._release_caches()
        return {"gc_collect": True, "working_set_trimmed": trimmed}

    def _pressure(self) -> tuple[int, float, int, bool, bool]:
        rss_bytes = self.process.memory_info().rss
        memory = psutil.virtual_memory()
        system_percent = memory.percent
        available_bytes = memory.available
        added_rss_gb = max(0, rss_bytes - self.baseline_rss_bytes) / (1024**3)
        process_exceeded = (
            added_rss_gb
            >= self.memory_budget_gb * self.process_memory_fraction
        )
        system_exceeded = available_bytes <= self.system_memory_reserve_bytes
        return (
            rss_bytes,
            system_percent,
            available_bytes,
            process_exceeded,
            system_exceeded,
        )

    def check_memory(self) -> None:
        (
            rss_bytes,
            system_percent,
            available_bytes,
            process_exceeded,
            system_exceeded,
        ) = self._pressure()
        if not process_exceeded and not system_exceeded:
            return
        self._release_caches()
        (
            rss_bytes,
            system_percent,
            available_bytes,
            process_exceeded,
            system_exceeded,
        ) = self._pressure()
        if process_exceeded or system_exceeded:
            available_mb = available_bytes / 1024**2
            reason = (
                f"process added RSS is {max(0, rss_bytes - self.baseline_rss_bytes) / (1024**3):.2f} GiB "
                f"(budget {self.memory_budget_gb:.2f} GiB), system RAM is "
                f"{system_percent:.1f}% with {available_mb:.0f} MiB available "
                f"(reserve {self.system_memory_reserve_mb:.0f} MiB)"
            )
            raise StabilityLimitExceeded(
                f"Inference stopped by the RAM safety guard: {reason}"
            )

    def begin_layer(self, layer_name: str) -> float:
        self.check_memory()
        return time.monotonic()

    def end_layer(self, layer_name: str, started_at: float) -> None:
        elapsed = time.monotonic() - started_at
        if elapsed > self.layer_timeout_seconds:
            raise TimeoutError(
                f"Layer {layer_name} exceeded the "
                f"{self.layer_timeout_seconds:.0f}-second watchdog."
            )
        self.check_memory()

    def assert_response_time(self, started_at: float, timeout_seconds: float) -> None:
        elapsed = time.monotonic() - started_at
        if elapsed > timeout_seconds:
            raise TimeoutError(
                f"Inference exceeded the {timeout_seconds:.0f}-second response watchdog."
            )

    def pace_io(self) -> None:
        if psutil.virtual_memory().percent >= 85:
            time.sleep(0.002)

    def snapshot(self, *, cooldown_remaining: float = 0.0) -> dict:
        rss_bytes, system_percent, available_bytes, _, _ = self._pressure()
        return {
            "process_rss_gb": round(rss_bytes / (1024**3), 3),
            "process_added_rss_gb": round(
                max(0, rss_bytes - self.baseline_rss_bytes) / (1024**3), 3
            ),
            "memory_budget_gb": round(self.memory_budget_gb, 3),
            "system_memory_percent": round(system_percent, 1),
            "system_memory_available_mb": round(available_bytes / 1024**2),
            "system_memory_reserve_mb": round(self.system_memory_reserve_mb),
            "cooldown_remaining_seconds": round(max(0.0, cooldown_remaining), 1),
            "warnings": list(self.warnings),
        }
