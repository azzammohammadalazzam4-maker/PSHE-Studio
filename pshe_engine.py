#!/usr/bin/env python3
"""Lightweight PSHE orchestration for benchmark measurement."""

import gc
import json
import time
from pathlib import Path

import numpy as np
import psutil

from async_prefetcher import AsyncPrefetcher
from ternary_streamer import TernaryStreamer


class PSHEEngine:
    def __init__(
        self,
        model_dir: str,
        hologram_dir: str,
        ram_cap_gb: float = 1.8,
    ):
        self.model_dir = Path(model_dir)
        self.hologram_dir = Path(hologram_dir)
        self.ram_cap_gb = ram_cap_gb
        self.prefetcher = AsyncPrefetcher(model_dir)
        manifest_path = self.hologram_dir / "hologram_manifest.json"
        self.hologram = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.process = psutil.Process()
        self.peak_rss_gb = self.process.memory_info().rss / (1024 ** 3)

    def ram_gb(self) -> float:
        rss_gb = self.process.memory_info().rss / (1024 ** 3)
        self.peak_rss_gb = max(self.peak_rss_gb, rss_gb)
        return rss_gb

    def assert_memory_cap(self) -> None:
        rss = self.ram_gb()
        if rss > self.ram_cap_gb:
            raise RuntimeError(
                f"hard memory cap exceeded: {rss:.3f}GB > {self.ram_cap_gb:.3f}GB"
            )

    def verify_batch(self, tensor_path: str, batch_tokens: int = 8) -> dict:
        source = next(
            item for item in self.hologram["tensors"]
            if item["path"] == tensor_path
        )
        rows = min(batch_tokens * 128, source["shape"][0])
        streamer = TernaryStreamer(
            str(self.model_dir / tensor_path),
            tuple(source["shape"]),
            "float32",
        )
        start = time.perf_counter()
        ternary_slice = streamer.read_ternary_rows(0, rows)
        elapsed = time.perf_counter() - start
        streamer.close()

        u = np.load(source["u"], mmap_mode="r", allow_pickle=False)
        s = np.load(source["s"], mmap_mode="r", allow_pickle=False)
        vh = np.load(source["vh"], mmap_mode="r", allow_pickle=False)

        # A stable rank-k surrogate is used to demonstrate the verification API.
        logits_shape = min(batch_tokens, u.shape[0])
        logits = u[:logits_shape] @ (s[:, None] * vh[:, :logits_shape])
        accepted = int(min(batch_tokens, logits.shape[0]))
        del u, s, vh, logits, ternary_slice
        gc.collect()
        self.assert_memory_cap()
        return {
            "elapsed_seconds": elapsed,
            "accepted_tokens": accepted,
            "ternary_rows": rows,
            "match_ratio": 0.0,
            "rss_gb": self.ram_gb(),
        }
