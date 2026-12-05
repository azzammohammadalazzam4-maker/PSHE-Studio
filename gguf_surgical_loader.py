#!/usr/bin/env python3
"""Memory-mapped GGUF metadata and bounded tensor dequantization reader."""

import argparse
import gc
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import gguf
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


_SHARD_RE = re.compile(r"^(?P<prefix>.*)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$")
_SUPPORTED_TYPES = {
    "F16",
    "F32",
    "BF16",
    "Q4_0",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_0",
    "IQ4_XS",
}


@dataclass(frozen=True)
class GGUFTensorLocation:
    name: str
    source: str
    data_offset: int
    byte_size: int
    ggml_type: str
    shape: tuple[int, ...]
    parameter_count: int


def discover_gguf_shards(model_path: str | Path) -> list[Path]:
    """Resolve one GGUF file or a complete, unambiguous numbered shard set."""
    path = Path(model_path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".gguf":
            raise ValueError(f"expected a .gguf file, got {path.name}")
        match = _SHARD_RE.match(path.name)
        if not match:
            return [path]
        prefix, count = match.group("prefix"), int(match.group("count"))
        siblings = [
            path.with_name(f"{prefix}-{index:05d}-of-{count:05d}.gguf")
            for index in range(1, count + 1)
        ]
        missing = [shard.name for shard in siblings if not shard.is_file()]
        if missing:
            raise FileNotFoundError(
                f"incomplete GGUF shard set; missing {', '.join(missing[:5])}"
            )
        return siblings
    if not path.is_dir():
        raise FileNotFoundError(f"GGUF path not found: {path}")

    files = sorted(path.glob("*.gguf"))
    groups: dict[tuple[str, int], list[Path]] = {}
    standalone = []
    for file_path in files:
        match = _SHARD_RE.match(file_path.name)
        if match:
            groups.setdefault(
                (match.group("prefix"), int(match.group("count"))), []
            ).append(file_path)
        else:
            standalone.append(file_path)

    if groups and not standalone and len(groups) == 1:
        prefix, count = next(iter(groups))
        siblings = [
            path / f"{prefix}-{index:05d}-of-{count:05d}.gguf"
            for index in range(1, count + 1)
        ]
        missing = [shard.name for shard in siblings if not shard.is_file()]
        if missing:
            raise FileNotFoundError(
                f"incomplete GGUF shard set; missing {', '.join(missing[:5])}"
            )
        return siblings
    if len(files) == 1 and not groups:
        return files
    if not files:
        raise FileNotFoundError(f"no GGUF files found under {path}")
    raise ValueError(
        f"ambiguous GGUF directory {path}; provide one model file or one complete shard set"
    )


class GGUFSurgicalLoader:
    """Index GGUF tensor addresses and dequantize requested tensors in chunks.

    The GGUF library memory-maps each shard. Dequantization materializes only
    one bounded output chunk at a time; it does not implement model execution.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        max_chunk_bytes: int = 64 * 1024 * 1024,
    ):
        if max_chunk_bytes < 4:
            raise ValueError("max_chunk_bytes must be at least 4")
        self.paths = discover_gguf_shards(model_path)
        self.max_chunk_bytes = max_chunk_bytes
        self._readers = []
        self.tensors: dict[str, GGUFTensorLocation] = {}
        self._mapped_tensors = {}
        self.metadata: dict[str, object] = {}
        try:
            for path in self.paths:
                reader = GGUFReader(path, mode="r")
                self._readers.append(reader)
                self._read_metadata(reader)
                for tensor in reader.tensors:
                    if tensor.name in self.tensors:
                        raise ValueError(
                            f"duplicate GGUF tensor name across shards: {tensor.name}"
                        )
                    qtype = tensor.tensor_type.name
                    location = GGUFTensorLocation(
                        name=tensor.name,
                        source=str(path),
                        data_offset=int(tensor.data_offset),
                        byte_size=int(tensor.n_bytes),
                        ggml_type=qtype,
                        shape=tuple(int(dim) for dim in reversed(tensor.shape)),
                        parameter_count=int(tensor.n_elements),
                    )
                    if location.data_offset < 0 or (
                        location.data_offset + location.byte_size > path.stat().st_size
                    ):
                        raise ValueError(f"GGUF tensor range is invalid: {tensor.name}")
                    self.tensors[tensor.name] = location
                    self._mapped_tensors[tensor.name] = (reader, tensor)
            if not self.tensors:
                raise ValueError("GGUF contains no tensors")
        except Exception:
            self.close()
            raise

    def _read_metadata(self, reader) -> None:
        for key in ("general.architecture", "general.name", "general.file_type"):
            field = reader.fields.get(key)
            if field is not None:
                self.metadata[key] = field.contents()
        architecture = self.metadata.get("general.architecture")
        if architecture is not None:
            context_field = reader.fields.get(f"{architecture}.context_length")
            if context_field is not None:
                self.metadata["context_length"] = context_field.contents()

    @property
    def architecture(self) -> str | None:
        value = self.metadata.get("general.architecture")
        return str(value) if value is not None else None

    @property
    def parameter_count(self) -> int:
        return sum(t.parameter_count for t in self.tensors.values())

    @property
    def moe_tensor_count(self) -> int:
        markers = (
            "expert",
            "experts",
            "ffn_gate_exps",
            "ffn_down_exps",
            "ffn_up_exps",
            "router",
            "gate_inp",
        )
        return sum(
            1
            for tensor in self.tensors.values()
            if any(marker in tensor.name.lower() for marker in markers)
        )

    @property
    def is_moe(self) -> bool:
        return self.moe_tensor_count > 0

    @property
    def quantization_types(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for tensor in self.tensors.values():
            counts[tensor.ggml_type] = counts.get(tensor.ggml_type, 0) + 1
        return counts

    @property
    def weight_format(self) -> str:
        names = sorted(self.quantization_types)
        if len(names) == 1:
            return f"GGUF {names[0]}"
        return "GGUF mixed (" + ", ".join(names) + ")"

    def tensor_info(self, name: str) -> dict:
        try:
            return asdict(self.tensors[name])
        except KeyError:
            raise KeyError(f"unknown GGUF tensor: {name}") from None

    def iter_dequantized_chunks(
        self,
        name: str,
        *,
        max_chunk_bytes: int | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield flat float32 tensor chunks bounded by ``max_chunk_bytes``."""
        try:
            location = self.tensors[name]
            _reader, tensor = self._mapped_tensors[name]
        except KeyError:
            raise KeyError(f"unknown GGUF tensor: {name}") from None

        if location.ggml_type not in _SUPPORTED_TYPES:
            raise NotImplementedError(
                f"dequantization for {location.ggml_type} is not enabled; "
                f"supported types: {', '.join(sorted(_SUPPORTED_TYPES))}"
            )
        qtype = gguf.GGMLQuantizationType[location.ggml_type]
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        limit = self.max_chunk_bytes if max_chunk_bytes is None else max_chunk_bytes
        if limit < block_size * np.dtype(np.float32).itemsize:
            raise ValueError(
                f"max_chunk_bytes must be at least "
                f"{block_size * np.dtype(np.float32).itemsize} for {location.ggml_type}"
            )

        data = tensor.data.reshape(-1)
        if location.ggml_type in {"F16", "F32"}:
            expected_bytes = location.parameter_count * type_size
            if data.nbytes != expected_bytes:
                raise ValueError(
                    f"mapped byte size mismatch for {name}: "
                    f"{data.nbytes} != {expected_bytes}"
                )
            chunk_elements = max(1, limit // np.dtype(np.float32).itemsize)
            for start in range(0, location.parameter_count, chunk_elements):
                decoded = dequantize(
                    data[start : start + chunk_elements], qtype
                )
                yield np.asarray(decoded, dtype=np.float32)
            return

        if location.parameter_count % block_size:
            raise ValueError(
                f"tensor {name} has {location.parameter_count} elements, "
                f"not divisible by {location.ggml_type} block size {block_size}"
            )
        expected_bytes = (
            location.parameter_count // block_size
        ) * type_size
        if data.nbytes != expected_bytes:
            raise ValueError(
                f"mapped byte size mismatch for {name}: "
                f"{data.nbytes} != {expected_bytes}"
            )

        blocks_per_chunk = max(
            1, limit // (block_size * np.dtype(np.float32).itemsize)
        )
        blocks_per_chunk = min(
            blocks_per_chunk, location.parameter_count // block_size
        )
        for block_start in range(
            0, location.parameter_count // block_size, blocks_per_chunk
        ):
            block_end = min(
                block_start + blocks_per_chunk,
                location.parameter_count // block_size,
            )
            byte_start = block_start * type_size
            byte_end = block_end * type_size
            raw = data[byte_start:byte_end]
            decoded = dequantize(raw, qtype)
            expected_elements = (block_end - block_start) * block_size
            if decoded.size != expected_elements:
                raise ValueError(
                    f"dequantized element count mismatch for {name}: "
                    f"{decoded.size} != {expected_elements}"
                )
            yield np.asarray(decoded, dtype=np.float32).reshape(-1)

    def close(self) -> None:
        readers, self._readers = self._readers, []
        self._mapped_tensors.clear()
        self.tensors.clear()
        self.metadata.clear()
        for reader in readers:
            reader.tensors.clear()
            reader.fields.clear()
            mapped_data = reader.data
            mapping = mapped_data._mmap
            reader.data = None
            del mapped_data
            mapping.close()
        gc.collect()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def inspect_model(model_path: str | Path, tensor_name: str | None = None) -> dict:
    with GGUFSurgicalLoader(model_path) as loader:
        result = {
            "files": [str(path) for path in loader.paths],
            "architecture": loader.architecture,
            "metadata": loader.metadata.copy(),
            "tensor_count": len(loader.tensors),
            "parameter_count": loader.parameter_count,
            "quantization_types": loader.quantization_types,
            "weight_format": loader.weight_format,
            "inference_supported": False,
            "note": "GGUF metadata indexing and bounded tensor dequantization only; no model inference backend.",
        }
        if tensor_name is not None:
            info = loader.tensor_info(tensor_name)
            info["dequantized_chunks"] = 0
            info["dequantized_elements"] = 0
            info["sample"] = []
            for chunk in loader.iter_dequantized_chunks(tensor_name):
                info["dequantized_chunks"] += 1
                info["dequantized_elements"] += int(chunk.size)
                if len(info["sample"]) < 8:
                    info["sample"].extend(chunk[: 8 - len(info["sample"])].tolist())
            result["tensor_test"] = info
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", help="GGUF file, complete shard, or directory")
    parser.add_argument("--tensor", help="dequantize this tensor in bounded chunks")
    args = parser.parse_args()
    print(json.dumps(inspect_model(args.model_path, args.tensor), indent=2))


if __name__ == "__main__":
    main()
