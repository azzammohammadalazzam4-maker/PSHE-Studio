#!/usr/bin/env python3
"""Streaming abs-mean ternary quantization for on-disk tensors."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TernarySlice:
    values: np.ndarray
    scale: float


def absmean_quantize(values: np.ndarray) -> TernarySlice:
    """Quantize float values to {-1, 0, +1} using abs-mean thresholding."""
    flat = np.asarray(values, dtype=np.float32).ravel()
    scale = float(np.mean(np.abs(flat))) if flat.size else 1.0
    if scale <= 0:
        return TernarySlice(np.zeros(flat.shape, dtype=np.int8), 0.0)

    threshold = scale
    ternary = np.zeros(flat.shape, dtype=np.int8)
    ternary[flat > threshold] = 1
    ternary[flat < -threshold] = -1
    return TernarySlice(ternary.reshape(values.shape), scale)


class TernaryStreamer:
    def __init__(self, path: str, shape: tuple[int, int], dtype: str = "float32"):
        self.path = path
        self.shape = shape
        self.mm = np.memmap(path, dtype=dtype, mode="r", shape=shape)

    def read_ternary_rows(self, start: int, count: int) -> TernarySlice:
        stop = min(start + count, self.shape[0])
        if start >= stop:
            return TernarySlice(np.empty((0, self.shape[1]), dtype=np.int8), 0.0)
        return absmean_quantize(self.mm[start:stop])

    def close(self) -> None:
        del self.mm


def ternary_linear_forward(weight: np.ndarray, activations: np.ndarray) -> np.ndarray:
    """Approximate a weight matrix multiplication with ternary {-1,0,+1} weights."""
    q = absmean_quantize(weight)
    flat_weight = q.values.reshape(weight.shape)
    return activations @ flat_weight.T * q.scale
