import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
from gguf import GGUFWriter
from gguf.quants import quantize

from gguf_surgical_loader import GGUFSurgicalLoader
from tree_cell_index import TreeCellIndex


class GGUFSurgicalLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.model_path = self.root / "fixture.gguf"

        values = np.linspace(-1, 1, 96, dtype=np.float32)
        packed = quantize(values, gguf.GGMLQuantizationType.Q4_0)
        writer = GGUFWriter(self.model_path, "llama")
        writer.add_name("PSHE GGUF test fixture")
        writer.add_tensor(
            "blk.0.attn_q.weight",
            packed,
            raw_shape=packed.shape,
            raw_dtype=gguf.GGMLQuantizationType.Q4_0,
        )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_q4_tensor_is_dequantized_in_bounded_chunks(self):
        with GGUFSurgicalLoader(self.model_path, max_chunk_bytes=128) as loader:
            chunks = list(
                loader.iter_dequantized_chunks("blk.0.attn_q.weight")
            )
            decoded = np.concatenate(chunks)
            self.assertEqual(loader.architecture, "llama")
            self.assertEqual(loader.weight_format, "GGUF Q4_0")
            self.assertEqual(decoded.size, 96)
            self.assertEqual(len(chunks), 3)
            self.assertTrue(np.isfinite(decoded).all())

    def test_tree_index_keeps_gguf_source_offset_and_length(self):
        database = self.root / "index.sqlite"
        with GGUFSurgicalLoader(self.model_path) as loader:
            expected = loader.tensor_info("blk.0.attn_q.weight")

        index = TreeCellIndex(str(database))
        try:
            self.assertEqual(index.index_model(str(self.model_path)), 1)
            cell_id = "fixture.gguf::blk.0.attn_q.weight"
            cell = index.lookup(cell_id)
            self.assertEqual(cell["source"], str(self.model_path.resolve()))
            self.assertEqual(cell["byte_offset"], expected["data_offset"])
            self.assertEqual(cell["byte_length"], expected["byte_size"])
            self.assertEqual(
                len(index.read_cell_prefix(cell_id, 8)),
                8,
            )
        finally:
            index.close()

    def test_discovers_complete_numbered_shard_set(self):
        shard_dir = self.root / "shards"
        shard_dir.mkdir()
        writer = GGUFWriter(
            shard_dir / "toy.gguf",
            "llama",
            split_max_tensors=1,
        )
        writer.add_name("PSHE split fixture")
        for index in range(2):
            writer.add_tensor(
                f"blk.{index}.weight",
                np.arange(32, dtype=np.float16),
            )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        first_shard = shard_dir / "toy-00001-of-00002.gguf"
        with GGUFSurgicalLoader(first_shard) as loader:
            self.assertEqual(len(loader.paths), 2)
            self.assertEqual(set(loader.tensors), {"blk.0.weight", "blk.1.weight"})

    def test_supported_ggml_types_dequantize(self):
        fixture_path = self.root / "types.gguf"
        writer = GGUFWriter(fixture_path, "llama")
        writer.add_name("PSHE GGML type fixture")
        expected_sizes = {}
        for name in ("Q4_0", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"):
            qtype = gguf.GGMLQuantizationType[name]
            block_size, byte_size = gguf.GGML_QUANT_SIZES[qtype]
            raw = np.zeros(byte_size, dtype=np.uint8)
            writer.add_tensor(name, raw, raw_shape=raw.shape, raw_dtype=qtype)
            expected_sizes[name] = block_size

        writer.add_tensor("F16", np.ones(32, dtype=np.float16))
        writer.add_tensor("F32", np.ones(32, dtype=np.float32))
        expected_sizes["F16"] = 32
        expected_sizes["F32"] = 32

        bf16_bytes = np.zeros(32 * 2, dtype=np.uint8)
        writer.add_tensor(
            "BF16",
            bf16_bytes,
            raw_shape=bf16_bytes.shape,
            raw_dtype=gguf.GGMLQuantizationType.BF16,
        )
        expected_sizes["BF16"] = 32

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        with GGUFSurgicalLoader(fixture_path) as loader:
            for name, expected_size in expected_sizes.items():
                decoded = np.concatenate(list(loader.iter_dequantized_chunks(name)))
                self.assertEqual(decoded.size, expected_size, name)
                self.assertTrue(np.isfinite(decoded).all(), name)


if __name__ == "__main__":
    unittest.main()
