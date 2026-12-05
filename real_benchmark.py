#!/usr/bin/env python3
"""Isolated reference and per-channel INT4 benchmarks for a real HF model."""

import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class PeakRSS:
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                pass
            self.stop_event.wait(0.01)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


class Int4Linear(nn.Module):
    """Linear layer backed by packed signed INT4 weights plus row error bias."""

    def __init__(self, packed, scales, error_bias, shape, bias, dtype):
        super().__init__()
        self.in_features = shape[1]
        self.out_features = shape[0]
        self.register_buffer("packed_weight", packed, persistent=True)
        self.register_buffer("scales", scales, persistent=True)
        self.register_buffer("error_bias", error_bias, persistent=True)
        self.register_buffer("layer_bias", bias, persistent=True)
        self.weight_dtype = dtype

    @classmethod
    def from_linear(cls, source: nn.Linear, chunk_rows: int = 128):
        weight = source.weight.detach()
        rows, cols = weight.shape
        packed = torch.empty((rows, (cols + 1) // 2), dtype=torch.uint8)
        scales = torch.empty(rows, dtype=torch.float32)
        error_bias = torch.empty(rows, dtype=torch.float32)

        # Chunk by output channel so quantization does not create a full-size
        # FP32 copy of the layer in RAM.
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            chunk = weight[start:stop].float()
            chunk_scales = (chunk.abs().amax(dim=1) / 7.0).clamp_min(1e-12)
            q = torch.round(chunk / chunk_scales[:, None]).clamp(-7, 7).to(torch.int8)
            reconstructed = q.float() * chunk_scales[:, None]
            scales[start:stop] = chunk_scales
            error_bias[start:stop] = (chunk - reconstructed).mean(dim=1)

            if cols % 2:
                q = F.pad(q, (0, 1))
            nibbles = q.to(torch.uint8) & 0x0F
            packed[start:stop] = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
            del chunk, chunk_scales, q, reconstructed, nibbles

        bias = source.bias.detach().clone() if source.bias is not None else None
        return cls(packed, scales, error_bias, (rows, cols), bias, weight.dtype)

    def unpack_weight(self, dtype: torch.dtype) -> torch.Tensor:
        low = self.packed_weight & 0x0F
        high = (self.packed_weight >> 4) & 0x0F
        q = torch.empty(
            (self.out_features, self.in_features + self.in_features % 2),
            dtype=torch.int8,
        )
        q[:, 0::2] = low.to(torch.int8)
        q[:, 1::2] = high.to(torch.int8)
        q[q >= 8] -= 16
        q = q[:, : self.in_features]
        dequantized = q.float() * self.scales[:, None] + self.error_bias[:, None]
        return dequantized.to(dtype=dtype)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.unpack_weight(inputs.dtype)
        bias = self.layer_bias.to(inputs.dtype) if self.layer_bias is not None else None
        return F.linear(inputs, weight, bias)


def replace_linears_with_int4(model: nn.Module) -> int:
    """Replace all internal Linear modules; embeddings/LM head stay unmodified."""
    names = [
        name for name, module in model.named_modules()
        if name and isinstance(module, nn.Linear)
        and not name.endswith("lm_head")
        and "embed" not in name.lower()
    ]
    for name in names:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        source = getattr(parent, child_name)
        quantized = Int4Linear.from_linear(source)
        setattr(parent, child_name, quantized)
        del source, quantized
    gc.collect()
    return len(names)


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 3)


def load_model(model_name: str):
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).eval()


def reference_phase(args) -> dict:
    with PeakRSS() as memory:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = load_model(args.model)
        inputs = tokenizer(args.prompt, return_tensors="pt")

        with torch.inference_mode():
            logits = model(**inputs).logits[:, -1, :].float().cpu()
            start = time.perf_counter()
            ids = model.generate(
                **inputs,
                max_new_tokens=args.new_tokens,
                do_sample=False,
            )
            elapsed = time.perf_counter() - start
            text = tokenizer.decode(ids[0], skip_special_tokens=True)
            generated = max(1, ids.shape[1] - inputs["input_ids"].shape[1])
            report = {
                "text": text,
                "logits_path": str(Path(args.work_dir) / "reference_logits.pt"),
                "tokens_per_second": generated / elapsed if elapsed else 0.0,
            }
            torch.save(logits, report["logits_path"])
        report["peak_rss_gb"] = memory.peak / (1024 ** 3)

    del model, inputs, logits, ids
    gc.collect()
    return report


def int4_phase(args) -> dict:
    with PeakRSS() as memory:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = load_model(args.model)
        converted = replace_linears_with_int4(model)
        inputs = tokenizer(args.prompt, return_tensors="pt")
        reference_logits = torch.load(
            Path(args.work_dir) / "reference_logits.pt",
            map_location="cpu",
            weights_only=True,
        )

        with torch.inference_mode():
            logits = model(**inputs).logits[:, -1, :].float().cpu()
            cosine = F.cosine_similarity(
                reference_logits.reshape(-1), logits.reshape(-1), dim=0
            ).item()
            start = time.perf_counter()
            ids = model.generate(
                **inputs,
                max_new_tokens=args.new_tokens,
                do_sample=False,
            )
            elapsed = time.perf_counter() - start
            text = tokenizer.decode(ids[0], skip_special_tokens=True)
            generated = max(1, ids.shape[1] - inputs["input_ids"].shape[1])
            report = {
                "text": text,
                "logits_cosine_similarity": cosine,
                "tokens_per_second": generated / elapsed if elapsed else 0.0,
                "quantized_linear_layers": converted,
            }
        report["peak_rss_gb"] = memory.peak / (1024 ** 3)

    del model, inputs, reference_logits, logits, ids
    gc.collect()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--local-model")
    parser.add_argument("--prompt", default="السلام عليكم ورحمة الله")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--work-dir", default=".pshe_benchmark")
    parser.add_argument("--phase", choices=("all", "reference", "int4"), default="all")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.local_model:
        args.model = args.local_model

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.child:
        report = reference_phase(args) if args.phase == "reference" else int4_phase(args)
        print(json.dumps(report, ensure_ascii=False))
        return

    results = {}
    phases = ("reference", "int4") if args.phase == "all" else (args.phase,)
    for phase in phases:
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--child", "--phase", phase, "--model", args.model,
            "--prompt", args.prompt, "--new-tokens", str(args.new_tokens),
            "--work-dir", str(work_dir.resolve()),
        ]
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        results[phase] = json.loads(completed.stdout.strip().splitlines()[-1])

    report = {
        "model": args.model,
        "prompt": args.prompt,
        "measurement": "each phase ran in a separate process",
        "reference": results.get("reference"),
        "int4_per_channel_error_compensated": results.get("int4"),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
