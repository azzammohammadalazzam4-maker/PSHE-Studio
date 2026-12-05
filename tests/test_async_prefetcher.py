import asyncio
import json
import tempfile
import unittest
from pathlib import Path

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

            prefetcher = AsyncPrefetcher(str(model_dir), max_slots=2)
            asyncio.run(prefetcher.prefetch_text("hello"))

            self.assertTrue(prefetcher.wait(timeout=2))
            self.assertGreater(prefetcher.bytes_prefetched(), 0)
            self.assertIn("model.gguf", prefetcher.snapshot())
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
