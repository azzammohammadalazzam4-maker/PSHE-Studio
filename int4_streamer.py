#!/usr/bin/env python3
"""Symmetric per-output-channel INT4 quantization for streamed matrices."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Int4Slice:
    packed: np.ndarray
    scales: np.ndarray
    error_bias: np.ndarray
    shape: tuple[int, int]

    def unpack(self) -> np.ndarray:
        low = self.packed & 0x0F
        high = (self.packed >> 4) & 0x0F
        values = np.empty((self.shape[0], self.packed.shape[1] * 2), dtype=np.int8)
        values[:, 0::2] = low.astype(np.int8)
        values[:, 1::2] = high.astype(np.int8)
        values[values >= 8] -= 16
        return values[:, : self.shape[1]]

    def dequantize(self) -> np.ndarray:
        q = self.unpack().astype(np.float32)
        return q * self.scales[:, None] + self.error_bias[:, None]


def quantize_int4_per_channel(weights: np.ndarray) -> Int4Slice:
    """Quantize each output row to signed INT4 and retain row-wise mean error."""
    matrix = np.asarray(weights, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("INT4 per-channel quantization expects a 2D matrix")
    rows, cols = matrix.shape
    scales = np.maximum(np.max(np.abs(matrix), axis=1) / 7.0, 1e-12)
    quantized = np.clip(np.rint(matrix / scales[:, None]), -7, 7).astype(np.int8)
    reconstructed = quantized.astype(np.float32) * scales[:, None]
    error_bias = np.mean(matrix - reconstructed, axis=1, dtype=np.float32)

    padded = np.zeros((rows, cols + cols % 2), dtype=np.int8)
    padded[:, :cols] = quantized
    nibbles = (padded.astype(np.uint8) & 0x0F)
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    return Int4Slice(packed, scales.astype(np.float32), error_bias, (rows, cols))


class Int4Streamer:
    """Memory-map a row-major matrix and quantize requested row chunks."""

    def __init__(self, path: str, shape: tuple[int, int], dtype: str = "float32"):
        self.path = path
        self.shape = shape
        self.mm = np.memmap(path, dtype=dtype, mode="r", shape=shape)

    def read_rows(self, start: int, count: int) -> Int4Slice:
        stop = min(start + count, self.shape[0])
        if start < 0 or count < 0 or start >= stop:
            raise ValueError("row range must select at least one valid row")
        return quantize_int4_per_channel(self.mm[start:stop])

    def close(self) -> None:
        del self.mm
