#!/usr/bin/env python3
"""Header and mmap adapter for Safetensors and GGUF model files."""

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from gguf_surgical_loader import GGUFSurgicalLoader


@dataclass(frozen=True)
class TensorLocation:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offset: int
    data_length: int
    source: str


class SafetensorsAdapter:
    _DTYPES = {
        "BF16": "bfloat16",
        "F16": "float16",
        "F32": "float32",
        "F64": "float64",
        "I64": "int64",
        "I32": "int32",
        "I16": "int16",
        "I8": "int8",
        "U8": "uint8",
        "BOOL": "bool",
    }

    def __init__(self, path: str):
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        header_length = struct.unpack("<Q", self._map[:8])[0]
        header_end = 8 + header_length
        header = json.loads(self._map[8:header_end].decode("utf-8"))
        self.header = header
        self.data_start = header_end
        self.tensors = self._parse(header)

    def _parse(self, header: dict) -> dict[str, TensorLocation]:
        parsed = {}
        for name, metadata in header.items():
            if name == "__metadata__":
                continue
            dtype = metadata["dtype"]
            shape = tuple(metadata["shape"])
            start, end = metadata["data_offsets"]
            parsed[name] = TensorLocation(
                name=name,
                dtype=self._DTYPES.get(dtype, dtype),
                shape=shape,
                data_offset=self.data_start + start,
                data_length=end - start,
                source=str(self.path),
            )
        return parsed

    def iter_attention_mlp(
        self,
    ) -> Iterator[TensorLocation]:
        markers = ("embed_tokens", "lm_head", "q_proj", "k_proj", "v_proj",
                    "o_proj", "gate_proj", "up_proj", "down_proj",
                    "query_key_value", "dense", "dense_h_to_4h",
                    "dense_4h_to_h")
        for name, tensor in self.tensors.items():
            if any(marker in name for marker in markers):
                yield tensor

    def close(self) -> None:
        self._map.close()
        self._file.close()


class GGUFAdapter:
    def __init__(self, path: str):
        self.path = Path(path)
        self._loader = GGUFSurgicalLoader(self.path)
        first_reader = self._loader._readers[0]
        self.version = first_reader.fields["GGUF.version"].contents()
        self.tensor_count = len(self._loader.tensors)
        self.metadata_count = len(self._loader.metadata)
        self.metadata = self._loader.metadata
        self.tensors = {
            name: TensorLocation(
                name=name,
                dtype=location.ggml_type,
                shape=location.shape,
                data_offset=location.data_offset,
                data_length=location.byte_size,
                source=location.source,
            )
            for name, location in self._loader.tensors.items()
        }
        self.weight_format = self._loader.weight_format

    def iter_dequantized_chunks(self, name: str, *, max_chunk_bytes=None):
        return self._loader.iter_dequantized_chunks(
            name,
            max_chunk_bytes=max_chunk_bytes,
        )

    def close(self) -> None:
        self._loader.close()


def open_model(path: str):
    suffix = Path(path).suffix.lower()
    if suffix == ".safetensors":
        return SafetensorsAdapter(path)
    if suffix == ".gguf":
        return GGUFAdapter(path)
    raise ValueError(f"unsupported model format: {suffix}")
