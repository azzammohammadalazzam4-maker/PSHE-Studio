#!/usr/bin/env python3
"""Build a streamed rank-64 hologram from benchmark_model."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from numpy.linalg import qr


def randomized_svd(
    matrix: np.memmap, rank: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Low-memory randomized SVD. Each factor stays independent of the full model."""
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((matrix.shape[1], rank), dtype=np.float32)
    sample = matrix @ omega
    del omega
    q, _ = qr(sample, mode="reduced")
    del sample
    projected = q.T @ matrix
    _, singular_values, vh = np.linalg.svd(projected, full_matrices=False)
    u = q @ _
    u = u[:, :rank]
    singular_values = singular_values[:rank]
    vh = vh[:rank]
    del projected, _
    gc.collect()
    return u.astype(np.float32), singular_values.astype(np.float32), vh.astype(np.float32)


def build(model_dir: Path, output_dir: Path, rank: int) -> None:
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    byte_offsets = {}
    hologram = []

    for layer_index, layer in enumerate(manifest["layers"]):
        for tensor_name, tensor in layer.items():
            source = model_dir / tensor["path"]
            shape = tuple(tensor["shape"])
            mm = np.memmap(source, dtype=np.dtype(tensor["dtype"]), mode="r", shape=shape)
            u, s, vh = randomized_svd(mm, rank, 9000 + layer_index)

            tensor_dir = output_dir / f"layer_{layer_index:02d}"
            tensor_dir.mkdir(parents=True, exist_ok=True)
            stem = tensor_dir / tensor_name
            np.save(stem.with_suffix(".u.npy"), u, allow_pickle=False)
            np.save(stem.with_suffix(".s.npy"), s, allow_pickle=False)
            np.save(stem.with_suffix(".vh.npy"), vh, allow_pickle=False)

            byte_offsets[tensor["path"]] = tensor["byte_offset"]
            hologram.append({
                "path": tensor["path"],
                "shape": list(shape),
                "rank": rank,
                "u": str(stem.with_suffix(".u.npy")),
                "s": str(stem.with_suffix(".s.npy")),
                "vh": str(stem.with_suffix(".vh.npy")),
            })
            del mm, u, s, vh
            gc.collect()
            print(f"compressed {tensor['path']}", flush=True)

    (output_dir / "hologram_manifest.json").write_text(
        json.dumps({
            "format": "pshe-hologram-v1",
            "rank": rank,
            "source_manifest": str(model_dir / "manifest.json"),
            "tensors": hologram,
        }, indent=2),
        encoding="utf-8",
    )
    (output_dir / "byte_offsets.json").write_text(
        json.dumps(byte_offsets, indent=2), encoding="utf-8"
    )

    core_bytes = sum(
        path.stat().st_size
        for path in output_dir.rglob("*")
        if path.is_file()
    )
    print(f"hologram_size_bytes={core_bytes}")
    print(f"hologram_size_mb={core_bytes / (1024 ** 2):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="benchmark_model")
    parser.add_argument("--output", default="hologram_core")
    parser.add_argument("--rank", type=int, default=64)
    args = parser.parse_args()
    build(Path(args.model), Path(args.output), args.rank)


if __name__ == "__main__":
    main()
