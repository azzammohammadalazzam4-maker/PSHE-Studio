#!/usr/bin/env python3
"""Direct-mmap CPU inference with optional approximate turbo-sparse execution.

The model structure starts on the meta device. Each parameterized module maps
its Safetensors ranges directly from the byte offsets held in the tree index,
then returns to meta after its forward call. BLOOM embeddings and the output
projection are read by row/chunk to avoid materializing those full matrices.
"""

import argparse
import gc
import json
import math
import mmap
import re
import sys
import threading
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from async_prefetcher import AsyncPrefetcher
from real_model_adapter import SafetensorsAdapter
from stability_guardian import (
    DEFAULT_SYSTEM_MEMORY_RESERVE_MB,
    StabilityGuardian,
)
from tree_cell_index import TreeCellIndex


class PeakRSS:
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stopped.is_set():
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                pass
            self.stopped.wait(0.01)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}

_LAYER_NAME = re.compile(r"(?:^|\.)(?:h|layers)\.(\d+)$")
_LAYER_TENSOR_NAME = re.compile(r"(?:^|\.)(?:h|layers)\.(\d+)(?:\.|$)")
_SPARSE_MLP_NAMES = {"down_proj", "dense_4h_to_h"}


def active_column_indices(hidden_states, fraction: float) -> torch.Tensor:
    if not 0 < fraction <= 1:
        raise ValueError("active column fraction must be in (0, 1]")
    flat = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
    count = max(1, math.ceil(flat.shape[-1] * fraction))
    if count == flat.shape[-1]:
        return torch.arange(flat.shape[-1], device=flat.device)
    scores = flat.float().abs().mean(dim=0)
    return torch.topk(scores, count, sorted=False).indices.sort().values


def hidden_state_cosine_delta(before, after) -> float:
    if before.shape != after.shape:
        raise ValueError("hidden-state tensors must have the same shape")
    left = before.detach().float().reshape(-1, before.shape[-1])
    right = after.detach().float().reshape(-1, after.shape[-1])
    similarity = F.cosine_similarity(left, right, dim=-1).mean().item()
    return max(0.0, min(2.0, 1.0 - similarity))


def suppress_repeated_output(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return text

    words = text.strip().split()
    collapsed = []
    index = 0
    while index < len(words):
        matched = False
        for period in range(min(8, (len(words) - index) // 2), 0, -1):
            unit = words[index:index + period]
            next_unit = words[index + period:index + 2 * period]
            if unit == next_unit:
                collapsed.extend(unit)
                index += period
                while (
                    index + period <= len(words)
                    and words[index:index + period] == unit
                ):
                    index += period
                matched = True
                break
        if not matched:
            collapsed.append(words[index])
            index += 1
    return " ".join(collapsed).strip()


def should_skip_next_layer(
    layer_index: int, layer_count: int, cosine_delta: float, threshold: float
) -> bool:
    start = math.floor(layer_count * 0.25)
    stop = math.ceil(layer_count * 0.75)
    return (
        start <= layer_index < stop
        and start <= layer_index + 1 < stop
        and cosine_delta < threshold
    )


class MMapEmbedding(torch.nn.Module):
    def __init__(self, tensor, data_offset, file_obj, guardian=None):
        super().__init__()
        self.tensor = tensor
        self.data_offset = data_offset
        self.file_obj = file_obj
        self.guardian = guardian

    def forward(self, input_ids):
        started_at = (
            self.guardian.begin_layer("input_embedding")
            if self.guardian else None
        )
        width = self.tensor.shape[1]
        itemsize = self.tensor.data_length // (
            self.tensor.shape[0] * width
        )
        dtype = _TORCH_DTYPES[self.tensor.dtype]
        mapping = mmap.mmap(self.file_obj.fileno(), 0, access=mmap.ACCESS_COPY)
        rows = []
        try:
            for token_id in input_ids.reshape(-1).tolist():
                start = self.data_offset + token_id * width * itemsize
                end = start + width * itemsize
                rows.append(torch.frombuffer(
                    memoryview(mapping)[start:end], dtype=dtype
                ))
            result = torch.stack(rows).reshape(*input_ids.shape, width)
            del rows
            return result
        finally:
            mapping.close()
            if self.guardian:
                self.guardian.end_layer("input_embedding", started_at)


class MMapProjection(torch.nn.Module):
    def __init__(
        self, tensor, data_offset, file_obj, bias=None,
        chunk_bytes=4 * 1024 * 1024, guardian=None,
    ):
        super().__init__()
        self.tensor = tensor
        self.data_offset = data_offset
        self.file_obj = file_obj
        self.bias = bias
        self.chunk_bytes = chunk_bytes
        self.guardian = guardian

    def forward(self, hidden_states):
        started_at = (
            self.guardian.begin_layer("output_projection")
            if self.guardian else None
        )
        vocab_size, width = self.tensor.shape
        itemsize = self.tensor.data_length // (vocab_size * width)
        rows_per_chunk = max(1, self.chunk_bytes // (width * itemsize))
        dtype = _TORCH_DTYPES[self.tensor.dtype]
        flat = hidden_states.reshape(-1, width)
        logits = []
        mapping = mmap.mmap(self.file_obj.fileno(), 0, access=mmap.ACCESS_COPY)
        bias_mapping = None
        try:
            bias_tensor = None
            if self.bias is not None:
                location, file_obj, offset = self.bias
                bias_map = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_COPY)
                bias_mapping = bias_map
                start = offset
                end = start + location.data_length
                bias_tensor = torch.frombuffer(
                    memoryview(bias_map)[start:end],
                    dtype=_TORCH_DTYPES[location.dtype],
                )
            for start in range(0, vocab_size, rows_per_chunk):
                if self.guardian:
                    self.guardian.check_memory()
                stop = min(start + rows_per_chunk, vocab_size)
                byte_start = self.data_offset + start * width * itemsize
                byte_end = self.data_offset + stop * width * itemsize
                weight = torch.frombuffer(
                    memoryview(mapping)[byte_start:byte_end], dtype=dtype
                ).reshape(stop - start, width)
                bias = bias_tensor[start:stop] if bias_tensor is not None else None
                logits.append(F.linear(flat, weight, bias))
                del weight
                if self.guardian:
                    self.guardian.pace_io()
            if bias_tensor is not None:
                del bias_tensor
                bias_mapping.close()
                bias_mapping = None
            return torch.cat(logits, dim=-1).reshape(
                *hidden_states.shape[:-1], vocab_size
            )
        finally:
            del logits
            if bias_mapping is not None:
                bias_mapping.close()
            mapping.close()
            if self.guardian:
                self.guardian.end_layer("output_projection", started_at)


def _parameter_key_candidates(module_name: str, parameter_name: str) -> list[str]:
    key = f"{module_name}.{parameter_name}" if module_name else parameter_name
    candidates = [key]
    if module_name.startswith("transformer."):
        candidates.append(f"{module_name[len('transformer.'): ]}.{parameter_name}")
    return candidates


def _model_files(model_dir: Path, checkpoint: Path) -> list[Path]:
    path = checkpoint
    if path.is_dir():
        path = path / "model.safetensors.index.json"
        if not path.exists():
            shards = sorted(checkpoint.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"no Safetensors files in {checkpoint}")
            return shards
    if path.name.endswith(".safetensors.index.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        mapping = data.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"invalid Safetensors index: {path}")
        return sorted({(path.parent / name).resolve() for name in mapping.values()})
    if path.suffix == ".safetensors":
        return [path.resolve()]
    raise ValueError("model path must be a Safetensors file, shard index, or directory")


def _sparse_linear_forward(
    hidden_states,
    *,
    weight_location,
    weight_offset,
    bias_info,
    file_handles,
    active_fraction,
    stats,
    guardian=None,
    chunk_bytes=4 * 1024 * 1024,
):
    started_at = (
        guardian.begin_layer(f"sparse projection {weight_location.name}")
        if guardian else None
    )
    output_features, input_features = weight_location.shape
    columns = active_column_indices(hidden_states, active_fraction)
    flat = hidden_states.reshape(-1, input_features)
    selected_input = flat.index_select(1, columns)
    itemsize = weight_location.data_length // (output_features * input_features)
    rows_per_chunk = max(1, chunk_bytes // (columns.numel() * itemsize))
    weight_path = str(Path(weight_location.source))
    weight_map = mmap.mmap(
        file_handles[weight_path].fileno(), 0, access=mmap.ACCESS_COPY
    )
    bias_map = None
    bias_values = None
    weight_view = None
    selected_weight = None
    bias_chunk = None
    output_chunks = []
    try:
        if bias_info is not None:
            bias_location, bias_offset = bias_info
            bias_path = str(Path(bias_location.source))
            bias_map = mmap.mmap(
                file_handles[bias_path].fileno(), 0, access=mmap.ACCESS_COPY
            )
            bias_values = torch.frombuffer(
                memoryview(bias_map)[
                    bias_offset:bias_offset + bias_location.data_length
                ],
                dtype=_TORCH_DTYPES[bias_location.dtype],
            )

        dtype = _TORCH_DTYPES[weight_location.dtype]
        for row_start in range(0, output_features, rows_per_chunk):
            if guardian:
                guardian.check_memory()
            row_stop = min(row_start + rows_per_chunk, output_features)
            byte_start = (
                weight_offset + row_start * input_features * itemsize
            )
            byte_stop = weight_offset + row_stop * input_features * itemsize
            weight_view = torch.frombuffer(
                memoryview(weight_map)[byte_start:byte_stop],
                dtype=dtype,
            ).reshape(row_stop - row_start, input_features)
            selected_weight = weight_view.index_select(1, columns)
            bias_chunk = (
                bias_values[row_start:row_stop]
                if bias_values is not None else None
            )
            output_chunks.append(F.linear(selected_input, selected_weight, bias_chunk))
            del weight_view, selected_weight, bias_chunk
            if guardian:
                guardian.pace_io()

        output = torch.cat(output_chunks, dim=-1).reshape(
            *hidden_states.shape[:-1], output_features
        )
        stats["calls"] += 1
        stats["active_columns_per_call"] += int(columns.numel())
        stats["total_columns_per_call"] += input_features
        return output
    finally:
        weight_view = None
        selected_weight = None
        bias_chunk = None
        del output_chunks, selected_input, flat, columns
        if bias_values is not None:
            del bias_values
        if bias_map is not None:
            bias_map.close()
        weight_map.close()
        if guardian:
            guardian.end_layer(
                f"sparse projection {weight_location.name}", started_at
            )


def make_model(
    model_dir: Path,
    checkpoint: Path,
    index_path: Path,
    *,
    turbo_sparse: bool = False,
    skip_threshold: float = 0.015,
    active_column_fraction: float = 0.35,
    guardian: StabilityGuardian | None = None,
    prefetcher: AsyncPrefetcher | None = None,
):
    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    supported_types = {"bloom", "llama", "qwen2", "qwen2_moe", "mistral"}
    if config.model_type not in supported_types:
        raise NotImplementedError(
            f"unsupported architecture {config.model_type!r}; "
            f"supported model types: {', '.join(sorted(supported_types))}"
        )
    shards = _model_files(model_dir, checkpoint)
    adapters = [SafetensorsAdapter(str(shard)) for shard in shards]
    tensor_catalog = {}
    for adapter in adapters:
        for name, location in adapter.tensors.items():
            if name in tensor_catalog:
                raise ValueError(f"duplicate tensor name across shards: {name}")
            tensor_catalog[name] = location
    floating = next(
        (location.dtype for location in tensor_catalog.values()
         if location.dtype in _TORCH_DTYPES),
        None,
    )
    if floating is None:
        raise ValueError("checkpoint has no supported floating-point tensor dtype")
    model_dtype = _TORCH_DTYPES[floating]
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
        model.to(dtype=model_dtype)
        model.tie_weights()

    tree = TreeCellIndex(str(index_path))
    file_handles = {str(shard): shard.open("rb") for shard in shards}

    def indexed_location(tensor):
        shard_name = Path(tensor.source).name
        cell_id = f"{shard_name}::{tensor.name}"
        cell = tree.lookup(cell_id)
        if cell is None or cell["kind"] != "leaf":
            raise KeyError(f"tensor cell is missing from tree index: {cell_id}")
        if cell["byte_length"] != tensor.data_length:
            raise ValueError(f"tensor byte length mismatch: {cell_id}")
        return cell["byte_offset"]

    def tensor_for_module(module_name, parameter_name):
        for key in _parameter_key_candidates(module_name, parameter_name):
            if key in tensor_catalog:
                return tensor_catalog[key]
        raise KeyError(
            f"no checkpoint tensor maps to model parameter "
            f"{module_name}.{parameter_name}"
        )

    sparse_stats = {
        "calls": 0,
        "active_columns_per_call": 0,
        "total_columns_per_call": 0,
    }
    skip_stats = {"skipped_layers": [], "cosine_deltas": []}
    layer_ranges = {}
    input_embedding = model.get_input_embeddings()
    input_embedding_name = next(
        name for name, module in model.named_modules()
        if module is input_embedding
    )
    embedding = tensor_for_module(input_embedding_name, "weight")
    model.set_input_embeddings(MMapEmbedding(
        embedding,
        indexed_location(embedding),
        file_handles[str(Path(embedding.source))],
        guardian=guardian,
    ))

    output_module = model.get_output_embeddings()
    output_name = next(
        (name for name, module in model.named_modules() if module is output_module),
        None,
    )
    output_weight = None
    if output_name is not None:
        for key in _parameter_key_candidates(output_name, "weight"):
            if key in tensor_catalog:
                output_weight = tensor_catalog[key]
                break
    if output_weight is None:
        output_weight = embedding
    output_bias = None
    if output_name is not None:
        for key in _parameter_key_candidates(output_name, "bias"):
            if key in tensor_catalog:
                bias_location = tensor_catalog[key]
                output_bias = (
                    bias_location,
                    file_handles[str(Path(bias_location.source))],
                    indexed_location(bias_location),
                )
                break
    output_projection = MMapProjection(
        output_weight,
        indexed_location(output_weight),
        file_handles[str(Path(output_weight.source))],
        bias=output_bias,
        guardian=guardian,
    )
    if not hasattr(model, "set_output_embeddings"):
        raise NotImplementedError("model does not expose set_output_embeddings")
    model.set_output_embeddings(output_projection)

    modules = list(model.named_modules())
    for module_name, module in modules:
        if module is input_embedding or module is output_module:
            continue
        params = [(name, value) for name, value in module._parameters.items()
                  if value is not None]
        if not params:
            continue
        locations = {}
        for parameter_name, parameter in params:
            location = tensor_for_module(module_name, parameter_name)
            if tuple(parameter.shape) != location.shape:
                raise ValueError(f"shape mismatch for {location.name}")
            data_offset = indexed_location(location)
            locations[parameter_name] = (location, data_offset)
            layer_match = _LAYER_TENSOR_NAME.search(module_name)
            if layer_match:
                layer_ranges.setdefault(int(layer_match.group(1)), []).append(
                    (location.source, data_offset, location.data_length)
                )

        if (
            turbo_sparse
            and isinstance(module, torch.nn.Linear)
            and module_name.rsplit(".", 1)[-1] in _SPARSE_MLP_NAMES
            and "weight" in locations
        ):
            weight_location, weight_offset = locations["weight"]
            bias_location = locations.get("bias")
            bias_info = (
                (bias_location[0], bias_location[1])
                if bias_location is not None else None
            )

            def sparse_forward(
                hidden_states,
                _weight=weight_location,
                _offset=weight_offset,
                _bias=bias_info,
                _fraction=active_column_fraction,
                _stats=sparse_stats,
            ):
                return _sparse_linear_forward(
                    hidden_states,
                    weight_location=_weight,
                    weight_offset=_offset,
                    bias_info=_bias,
                    file_handles=file_handles,
                    active_fraction=_fraction,
                    stats=_stats,
                    guardian=guardian,
                )

            module.forward = sparse_forward
            continue

        def load_parameters(
            current_module, _inputs, locations=locations, _name=module_name
        ):
            if guardian:
                guardian.check_memory()
            mappings = {}
            for parameter_name, (location, data_offset) in locations.items():
                source_path = str(Path(location.source))
                mapping = mappings.get(source_path)
                if mapping is None:
                    mapping = mmap.mmap(
                        file_handles[source_path].fileno(),
                        0,
                        access=mmap.ACCESS_COPY,
                    )
                    mappings[source_path] = mapping
                start = data_offset
                end = start + location.data_length
                data = torch.frombuffer(
                    memoryview(mapping)[start:end],
                    dtype=_TORCH_DTYPES[location.dtype],
                ).reshape(location.shape)
                current_module._parameters[parameter_name] = torch.nn.Parameter(
                    data, requires_grad=False
                )
            current_module._pshe_mappings = mappings

        def release_parameters(
            current_module, _inputs, output, locations=locations, _name=module_name
        ):
            current_module.to(device="meta")
            mappings = current_module._pshe_mappings
            del current_module._pshe_mappings
            for mapping in mappings.values():
                mapping.close()
            return output

        module.register_forward_pre_hook(load_parameters)
        module.register_forward_hook(release_parameters)

    if prefetcher is not None and layer_ranges:
        layer_modules = {}
        for module_name, module in model.named_modules():
            match = _LAYER_NAME.search(module_name)
            if match:
                layer_modules[int(match.group(1))] = module
        ordered_layers = sorted(layer_ranges)
        for current_layer, next_layer in zip(ordered_layers, ordered_layers[1:]):
            module = layer_modules.get(current_layer)
            if module is None:
                continue
            next_ranges = layer_ranges[next_layer]

            def prefetch_next_layer(_module, _inputs, ranges=next_ranges):
                prefetcher.prefetch_ranges(ranges)

            module.register_forward_pre_hook(prefetch_next_layer)

    if guardian:
        for module_name, module in model.named_modules():
            if not _LAYER_NAME.search(module_name):
                continue

            def guard_layer_start(current_module, _inputs, _name=module_name):
                current_module._pshe_guard_started = guardian.begin_layer(_name)

            def guard_layer_end(
                current_module, _inputs, output, _name=module_name
            ):
                started_at = current_module._pshe_guard_started
                del current_module._pshe_guard_started
                guardian.end_layer(_name, started_at)
                return output

            module.register_forward_pre_hook(guard_layer_start)
            module.register_forward_hook(guard_layer_end)

    if turbo_sparse:
        layer_modules = []
        for module_name, module in model.named_modules():
            match = _LAYER_NAME.search(module_name)
            if match:
                layer_modules.append((int(match.group(1)), module))
        layer_modules.sort(key=lambda item: item[0])
        layer_count = max((index for index, _ in layer_modules), default=-1) + 1
        skip_state = {"pending_layer": None}

        def reset_skip_state(_model, _inputs):
            skip_state["pending_layer"] = None

        model.register_forward_pre_hook(reset_skip_state)
        for layer_index, layer in layer_modules:
            original_forward = layer.forward

            def turbo_layer_forward(
                *args,
                _forward=original_forward,
                _index=layer_index,
                **kwargs,
            ):
                hidden_before = kwargs.get("hidden_states")
                if hidden_before is None and args:
                    hidden_before = args[0]
                if skip_state["pending_layer"] == _index:
                    skip_state["pending_layer"] = None
                    skip_stats["skipped_layers"].append(_index)
                    return (hidden_before,)

                output = _forward(*args, **kwargs)
                hidden_after = output[0] if isinstance(output, (tuple, list)) else output
                middle_start = math.floor(layer_count * 0.25)
                middle_stop = math.ceil(layer_count * 0.75)
                if middle_start <= _index < middle_stop:
                    delta = hidden_state_cosine_delta(hidden_before, hidden_after)
                    skip_stats["cosine_deltas"].append(delta)
                    if should_skip_next_layer(
                        _index, layer_count, delta, skip_threshold
                    ):
                        skip_state["pending_layer"] = _index + 1
                return output

            layer.forward = turbo_layer_forward

    model._pshe_adapters = adapters
    model._pshe_tree = tree
    model._pshe_files = file_handles
    model._pshe_prefetcher = prefetcher
    model._pshe_turbo_stats = {
        "skip": skip_stats,
        "sparse": sparse_stats,
        "skip_threshold": skip_threshold,
        "active_column_fraction": active_column_fraction,
        "transformer_layer_count": layer_count if turbo_sparse else 0,
    }
    model.eval()
    return model


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="السلام عليكم ورحمة الله")
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--reference-logits")
    parser.add_argument("--report-file", default=".pshe_exact_report.json")
    parser.add_argument("--index-path", default=".pshe_tree.sqlite")
    parser.add_argument(
        "--turbo-sparse",
        action="store_true",
        help="enable approximate adaptive layer skipping and active-column MLP reads",
    )
    parser.add_argument("--skip-threshold", type=float, default=0.015)
    parser.add_argument("--active-column-fraction", type=float, default=0.35)
    parser.add_argument("--memory-budget-gb", type=float)
    parser.add_argument("--layer-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--response-timeout-seconds", type=float, default=300.0)
    args = parser.parse_args()
    if not 0 <= args.skip_threshold <= 1:
        parser.error("--skip-threshold must be between 0 and 1")
    if not 0 < args.active_column_fraction <= 1:
        parser.error("--active-column-fraction must be in (0, 1]")
    if args.memory_budget_gb is not None and args.memory_budget_gb <= 0:
        parser.error("--memory-budget-gb must be positive")
    if args.layer_timeout_seconds <= 0 or args.response_timeout_seconds <= 0:
        parser.error("watchdog timeouts must be positive")

    model_dir = Path(args.model_dir)
    guardian = StabilityGuardian(
        args.memory_budget_gb,
        layer_timeout_seconds=args.layer_timeout_seconds,
    )
    guardian.apply_process_limits()
    prefetcher = AsyncPrefetcher(
        str(model_dir),
        system_memory_reserve_mb=DEFAULT_SYSTEM_MEMORY_RESERVE_MB,
    )
    with PeakRSS() as memory:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = make_model(
            model_dir,
            Path(args.checkpoint),
            Path(args.index_path),
            turbo_sparse=args.turbo_sparse,
            skip_threshold=args.skip_threshold,
            active_column_fraction=args.active_column_fraction,
            guardian=guardian,
            prefetcher=prefetcher,
        )
        inputs = tokenizer(args.prompt, return_tensors="pt")
        turbo_call_options = {"use_cache": False} if args.turbo_sparse else {}

        with torch.inference_mode():
            logits = model(**inputs, **turbo_call_options).logits[:, -1, :].float().cpu()
            cosine = None
            if args.reference_logits:
                reference = torch.load(
                    args.reference_logits, map_location="cpu", weights_only=True
                ).float().reshape(-1)
                cosine = F.cosine_similarity(reference, logits.reshape(-1), dim=0).item()
                del reference

            start = time.perf_counter()
            ids = model.generate(
                **inputs,
                max_new_tokens=args.new_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                eos_token_id=(
                    tokenizer.eos_token_id
                    if tokenizer.eos_token_id is not None else None
                ),
                **turbo_call_options,
            )
            elapsed = time.perf_counter() - start
            guardian.assert_response_time(start, args.response_timeout_seconds)
            text = tokenizer.decode(ids[0], skip_special_tokens=True)
            text = suppress_repeated_output(text)
            generated = max(1, ids.shape[1] - inputs["input_ids"].shape[1])

        turbo_stats = model._pshe_turbo_stats
        prefetch_complete = prefetcher.wait(timeout=5)
        sparse_stats = turbo_stats["sparse"]
        report = {
            "model": str(model_dir),
            "text": text,
            "logits_cosine_similarity": cosine,
            "generated_tokens": generated,
            "tokens_per_second": generated / elapsed if elapsed else 0.0,
            "peak_rss_gb": memory.peak / (1024 ** 3),
            "stability": guardian.snapshot(),
            "async_prefetch": {
                "prefetched_bytes": prefetcher.bytes_prefetched(),
                "prefetched_ranges": prefetcher.ranges_prefetched(),
                "max_prefetch_bytes_per_layer": prefetcher.max_prefetch_bytes,
                "system_memory_reserve_mb": prefetcher.system_memory_reserve_mb,
                "completed_within_wait": prefetch_complete,
                "errors": prefetcher.errors(),
            },
            "loader": (
                "direct mmap tensor hooks; meta device; FP16 checkpoint"
                + ("; approximate turbo sparse mode enabled" if args.turbo_sparse else "")
            ),
            "turbo_sparse_mode": args.turbo_sparse,
            "turbo_sparse": {
                "approximate": args.turbo_sparse,
                "skip_threshold": args.skip_threshold,
                "active_column_fraction": args.active_column_fraction,
                "transformer_layer_count": turbo_stats["transformer_layer_count"],
                "skipped_layer_indices": turbo_stats["skip"]["skipped_layers"],
                "skipped_layer_count": len(turbo_stats["skip"]["skipped_layers"]),
                "mean_hidden_state_cosine_delta": (
                    sum(turbo_stats["skip"]["cosine_deltas"])
                    / len(turbo_stats["skip"]["cosine_deltas"])
                    if turbo_stats["skip"]["cosine_deltas"] else None
                ),
                "sparse_projection_calls": sparse_stats["calls"],
                "mean_active_column_fraction": (
                    sparse_stats["active_columns_per_call"]
                    / sparse_stats["total_columns_per_call"]
                    if sparse_stats["total_columns_per_call"] else None
                ),
                "accuracy_warning": (
                    "Layer skipping and column pruning approximate the original "
                    "model and can change its logits and generated text."
                    if args.turbo_sparse else None
                ),
            },
        }

    del model, inputs, logits, ids, tokenizer
    prefetcher.stop()
    gc.collect()
    report_path = Path(args.report_file)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
