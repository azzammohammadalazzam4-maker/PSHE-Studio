#!/usr/bin/env python3
"""Generate a disk-backed 32-layer benchmark model."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np


def write_tensor(path: Path, shape: tuple[int, int]) -> None:
    """Stream a float32 tensor to disk as a memory-mapped array."""
    rows, cols = shape
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(rows, cols))
    chunk_rows = max(1, 8 * 1024 * 1024 // (cols * np.dtype(np.float32).itemsize))
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        rng = np.random.default_rng(12345 + start)
        mm[start:stop] = rng.standard_normal((stop - start, cols), dtype=np.float32) * 0.02
    mm.flush()
    del mm
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmark_model")
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=4096)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "pshe-stream-v1", "layers": [], "hidden": args.hidden}

    # The benchmark uses two 2048x2048 matrices per block to keep generation
    # practical while retaining 32 independently streamed transformer blocks.
    shape = (args.hidden, args.hidden)
    offset = 0
    for layer in range(args.layers):
        layer_data = {}
        for name in ("attention", "projection"):
            relative = f"layer_{layer:02d}/{name}.bin"
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            write_tensor(path, shape)
            size = path.stat().st_size
            layer_data[name] = {
                "shape": list(shape),
                "dtype": "float32",
                "size_bytes": size,
                "byte_offset": offset,
                "path": str(relative).replace("\\", "/"),
            }
            offset += size
        manifest["layers"].append(layer_data)
        print(f"created layer {layer + 1}/{args.layers}", flush=True)

    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    total = sum(
        tensor["size_bytes"]
        for layer in manifest["layers"]
        for tensor in layer.values()
    )
    print(f"model_size_bytes={total}")
    print(f"model_size_gb={total / (1024 ** 3):.2f}")


if __name__ == "__main__":
    main()
