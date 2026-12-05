#!/usr/bin/env python3
"""Bounded background reads for model shards and tensor ranges."""

import asyncio
import collections
import concurrent.futures
import os
import threading
from pathlib import Path

import psutil

from stability_guardian import DEFAULT_SYSTEM_MEMORY_RESERVE_MB


class AsyncPrefetcher:
    def __init__(
        self,
        model_dir: str,
        max_slots: int = 8,
        rows_per_slot: int = 256,
        *,
        chunk_bytes: int = 1024 * 1024,
        max_prefetch_bytes: int = 64 * 1024 * 1024,
        system_memory_reserve_mb: float = DEFAULT_SYSTEM_MEMORY_RESERVE_MB,
    ):
        if chunk_bytes < 1:
            raise ValueError("chunk_bytes must be positive")
        if max_prefetch_bytes < 1:
            raise ValueError("max_prefetch_bytes must be positive")
        if system_memory_reserve_mb < 0:
            raise ValueError("system memory reserve must be non-negative")
        self.model_dir = Path(model_dir)
        self.max_slots = max_slots
        self.rows_per_slot = rows_per_slot
        self.chunk_bytes = chunk_bytes
        self.max_prefetch_bytes = max_prefetch_bytes
        self.system_memory_reserve_mb = float(system_memory_reserve_mb)
        self.system_memory_reserve_bytes = int(
            self.system_memory_reserve_mb * 1024**2
        )
        self.ring = collections.OrderedDict()
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(4, os.cpu_count() or 1)),
            thread_name_prefix="pshe-prefetch",
        )
        self._futures: set[concurrent.futures.Future] = set()
        self._bytes_prefetched = 0
        self._ranges_prefetched = 0
        self._errors: list[str] = []

    def predict_candidates(self, text: str) -> list[str]:
        text_lower = text.lower()
        if any(w in text_lower for w in ("python", "def ", "numpy", "code")):
            domain = "python"
        elif any(w in text_lower for w in ("math", "equation", "solve", "proof")):
            domain = "math"
        else:
            domain = "general"
        # The benchmark manifest is uniform; domain is recorded as a routing hint.
        return [f"{domain}:{i:02d}" for i in range(min(self.max_slots, 8))]

    async def prefetch_text(self, text: str) -> None:
        candidates = self.predict_candidates(text)
        model_files = self._model_files()
        if not model_files:
            for candidate in candidates:
                await asyncio.sleep(0)
                self._record(candidate, text[:32])
            return

        loop = asyncio.get_running_loop()
        submitted = []
        for path in model_files[: self.max_slots]:
            if self._stop.is_set():
                return
            future = self._executor.submit(self._read_ahead, path)
            self._track(future)
            submitted.append(future)
            await asyncio.sleep(0)

        await asyncio.gather(
            *(loop.run_in_executor(None, future.result) for future in submitted),
        )

    def prefetch_paths(self, paths: list[str | Path]) -> None:
        for raw_path in paths[: self.max_slots]:
            path = Path(raw_path)
            if self._stop.is_set():
                return
            future = self._executor.submit(self._read_ahead, path)
            self._track(future)

    def prefetch_ranges(self, ranges: list[tuple[str | Path, int, int]]) -> None:
        remaining_bytes = self.max_prefetch_bytes
        with self.lock:
            if self._futures:
                return
            for raw_path, offset, length in ranges:
                if self._stop.is_set() or remaining_bytes == 0:
                    return
                if offset < 0 or length < 0:
                    raise ValueError(
                        "prefetch range offset and length must be non-negative"
                    )
                scheduled_length = min(length, remaining_bytes)
                if scheduled_length == 0:
                    continue
                future = self._executor.submit(
                    self._read_range,
                    Path(raw_path),
                    offset,
                    scheduled_length,
                )
                self._track(future)
                remaining_bytes -= scheduled_length

    def _track(self, future: concurrent.futures.Future) -> None:
        with self.lock:
            self._futures.add(future)
            future.add_done_callback(self._future_done)

    def wait(self, timeout: float | None = None) -> bool:
        with self.lock:
            futures = tuple(self._futures)
        if not futures:
            return True
        _, pending = concurrent.futures.wait(
            futures,
            timeout=timeout,
        )
        return not pending

    def _model_files(self) -> list[Path]:
        if self.model_dir.is_file():
            return [self.model_dir]
        patterns = ("*.safetensors", "*.gguf")
        return sorted(
            path
            for pattern in patterns
            for path in self.model_dir.glob(pattern)
            if path.is_file()
        )

    def _read_ahead(self, path: Path) -> int:
        read_bytes = 0
        with path.open("rb", buffering=0) as file_obj:
            while not self._stop.is_set():
                if psutil.virtual_memory().available <= self.system_memory_reserve_bytes:
                    break
                chunk = file_obj.read(min(self.chunk_bytes, self.rows_per_slot * 1024))
                if not chunk:
                    break
                read_bytes += len(chunk)
                if read_bytes >= 16 * 1024 * 1024:
                    break
        with self.lock:
            self._bytes_prefetched += read_bytes
            self.ring[path.name] = f"{read_bytes} bytes"
            while len(self.ring) > self.max_slots:
                self.ring.popitem(last=False)
        return read_bytes

    def _read_range(self, path: Path, offset: int, length: int) -> int:
        bytes_read = 0
        memory_limited = False
        with path.open("rb", buffering=0) as file_obj:
            file_obj.seek(offset)
            while bytes_read < length and not self._stop.is_set():
                if psutil.virtual_memory().available <= self.system_memory_reserve_bytes:
                    memory_limited = True
                    break
                chunk = file_obj.read(min(self.chunk_bytes, length - bytes_read))
                if not chunk:
                    break
                bytes_read += len(chunk)
        if bytes_read != length and not self._stop.is_set() and not memory_limited:
            raise OSError(
                f"prefetch range ended early for {path.name}: "
                f"{bytes_read} of {length} bytes"
            )
        with self.lock:
            self._bytes_prefetched += bytes_read
            if bytes_read == length:
                self._ranges_prefetched += 1
            self.ring[f"{path.name}:{offset}"] = f"{bytes_read} bytes"
            while len(self.ring) > self.max_slots:
                self.ring.popitem(last=False)
        return bytes_read

    def _record(self, key: str, value: str) -> None:
        with self.lock:
            self.ring[key] = value
            if len(self.ring) > self.max_slots:
                self.ring.popitem(last=False)

    def _future_done(self, future: concurrent.futures.Future) -> None:
        try:
            future.result()
        except concurrent.futures.CancelledError:
            pass
        except Exception as exc:
            with self.lock:
                self._errors.append(str(exc))
        finally:
            with self.lock:
                self._futures.discard(future)

    def stop(self) -> None:
        self._stop.set()
        self.wait(timeout=0.5)
        self._executor.shutdown(wait=False, cancel_futures=True)

    def snapshot(self) -> list[str]:
        with self.lock:
            return list(self.ring)

    def bytes_prefetched(self) -> int:
        with self.lock:
            return self._bytes_prefetched

    def ranges_prefetched(self) -> int:
        with self.lock:
            return self._ranges_prefetched

    def errors(self) -> list[str]:
        with self.lock:
            return list(self._errors)
