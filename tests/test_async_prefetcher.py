import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from async_prefetcher import AsyncPrefetcher
from pshe_studio import safetensors_moe_info


class AsyncPrefetcherTests(unittest.TestCase):
    def test_prefetch_reads_real_model_file_prefix(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_dir = Path(temporary_directory)
            model_file = model_dir / "model.gguf"
            model_file.write_bytes(b"x" * (1024 * 1024))

            prefetcher = AsyncPrefetcher(
                str(model_dir),
                max_slots=2,
                system_memory_limit_percent=100,
            )
            asyncio.run(prefetcher.prefetch_text("hello"))

            self.assertTrue(prefetcher.wait(timeout=2))
            self.assertGreater(prefetcher.bytes_prefetched(), 0)
            self.assertIn("model.gguf", prefetcher.snapshot())
            prefetcher.stop()

    def test_prefetch_reads_requested_tensor_range_in_background(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "weights.safetensors"
            model_path.write_bytes(bytes(range(256)) * 64)
            prefetcher = AsyncPrefetcher(
                temporary_directory,
                chunk_bytes=64,
                system_memory_limit_percent=100,
            )
            prefetcher.prefetch_ranges([(model_path, 120, 400)])

            self.assertTrue(prefetcher.wait(timeout=2))
            self.assertEqual(prefetcher.bytes_prefetched(), 400)
            self.assertEqual(prefetcher.ranges_prefetched(), 1)
            prefetcher.stop()

    def test_prefetch_reports_an_invalid_file_range(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "weights.safetensors"
            model_path.write_bytes(b"weights")
            prefetcher = AsyncPrefetcher(
                temporary_directory,
                system_memory_limit_percent=100,
            )
            prefetcher.prefetch_ranges([(model_path, 5, 10)])

            self.assertTrue(prefetcher.wait(timeout=2))
            self.assertEqual(len(prefetcher.errors()), 1)
            self.assertIn("ended early", prefetcher.errors()[0])
            prefetcher.stop()

    def test_prefetch_caps_total_bytes_for_a_layer(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "weights.safetensors"
            model_path.write_bytes(b"x" * 2048)
            prefetcher = AsyncPrefetcher(
                temporary_directory,
                chunk_bytes=64,
                max_prefetch_bytes=300,
                system_memory_limit_percent=100,
            )
            prefetcher.prefetch_ranges([
                (model_path, 0, 250),
                (model_path, 500, 250),
            ])

            self.assertTrue(prefetcher.wait(timeout=2))
            self.assertEqual(prefetcher.bytes_prefetched(), 300)
            prefetcher.stop()

    def test_prefetch_skips_reads_under_system_memory_pressure(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "weights.safetensors"
            model_path.write_bytes(b"x" * 256)
            prefetcher = AsyncPrefetcher(
                temporary_directory,
                system_memory_limit_percent=85,
            )
            with patch("async_prefetcher.psutil.virtual_memory") as memory:
                memory.return_value.percent = 92
                prefetcher.prefetch_ranges([(model_path, 0, 256)])
                self.assertTrue(prefetcher.wait(timeout=2))

            self.assertEqual(prefetcher.bytes_prefetched(), 0)
            self.assertEqual(prefetcher.ranges_prefetched(), 0)
            prefetcher.stop()

    def test_sharded_safetensors_moe_tensor_count(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_dir = Path(temporary_directory)
            shard = model_dir / "model-00001-of-00001.safetensors"
            save_file({
                "model.layers.0.mlp.router.weight": torch.ones(4, 4),
                "model.layers.0.mlp.experts.0.gate_proj.weight": torch.ones(4, 4),
                "model.layers.0.mlp.experts.0.down_proj.weight": torch.ones(4, 4),
            }, str(shard))
            index = model_dir / "model.safetensors.index.json"
            index.write_text(json.dumps({
                "weight_map": {
                    "model.layers.0.mlp.router.weight": shard.name,
                    "model.layers.0.mlp.experts.0.gate_proj.weight": shard.name,
                    "model.layers.0.mlp.experts.0.down_proj.weight": shard.name,
                }
            }), encoding="utf-8")

            is_moe, tensor_count = safetensors_moe_info(index)

            self.assertTrue(is_moe)
            self.assertEqual(tensor_count, 3)
