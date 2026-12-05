import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from exact_streamer import (
    active_column_indices,
    hidden_state_cosine_delta,
    should_skip_next_layer,
    _sparse_linear_forward,
    suppress_repeated_output,
)
from real_model_adapter import SafetensorsAdapter


class TurboSparseTests(unittest.TestCase):
    def test_suppress_repeated_output_collapses_repeated_suffixes(self):
        self.assertEqual(
            suppress_repeated_output("Hello Hello Hello"),
            "Hello",
        )
        self.assertEqual(
            suppress_repeated_output("Hello there Hello there"),
            "Hello there",
        )

    def test_selects_top_magnitude_columns_and_cosine_delta(self):
        hidden = torch.tensor([[0.1, -3.0, 0.2, 2.0]], dtype=torch.float32)
        columns = active_column_indices(hidden, 0.5)
        self.assertEqual(columns.tolist(), [1, 3])
        self.assertAlmostEqual(
            hidden_state_cosine_delta(hidden, hidden), 0.0, delta=1e-6
        )

    def test_skipping_is_limited_to_middle_layers(self):
        self.assertTrue(should_skip_next_layer(2, 8, 0.01, 0.015))
        self.assertFalse(should_skip_next_layer(1, 8, 0.01, 0.015))
        self.assertFalse(should_skip_next_layer(5, 8, 0.01, 0.015))
        self.assertFalse(should_skip_next_layer(2, 8, 0.02, 0.015))

    def test_sparse_mmap_linear_matches_selected_column_calculation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "sparse.safetensors"
            weight = torch.arange(20, dtype=torch.float32).reshape(4, 5) / 10
            bias = torch.arange(4, dtype=torch.float32) / 5
            save_file({"layer.down_proj.weight": weight,
                       "layer.down_proj.bias": bias}, str(path))
            adapter = SafetensorsAdapter(str(path))
            weight_location = adapter.tensors["layer.down_proj.weight"]
            bias_location = adapter.tensors["layer.down_proj.bias"]
            adapter.close()
            hidden = torch.tensor([
                [[0.1, 3.0, 0.2, 2.0, 0.4]],
                [[0.2, 2.5, 0.1, 3.5, 0.3]],
            ], dtype=torch.float32)
            columns = active_column_indices(hidden, 0.4)
            stats = {
                "calls": 0,
                "active_columns_per_call": 0,
                "total_columns_per_call": 0,
            }
            with path.open("rb") as file_obj:
                actual = _sparse_linear_forward(
                    hidden,
                    weight_location=weight_location,
                    weight_offset=weight_location.data_offset,
                    bias_info=(bias_location, bias_location.data_offset),
                    file_handles={str(path): file_obj},
                    active_fraction=0.4,
                    stats=stats,
                )
            expected = F.linear(
                hidden.index_select(-1, columns),
                weight.index_select(1, columns),
                bias,
            )
            torch.testing.assert_close(actual, expected)
            self.assertEqual(stats["calls"], 1)
            self.assertEqual(stats["active_columns_per_call"], 2)


if __name__ == "__main__":
    unittest.main()
