#!/usr/bin/env python3
"""Unified PSHE routing, tensor index lookup, prefetch hints, and exact runner."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from async_prefetcher import AsyncPrefetcher
from integrity_guard import verify_integrity
from tree_cell_index import TreeCellIndex, run_stress_test


def resolve_model(model_path: Path) -> tuple[Path, Path]:
    if model_path.is_file():
        checkpoint = model_path
        model_dir = model_path.parent
        if model_path.name.endswith(".safetensors.index.json"):
            checkpoint = model_path
        elif model_path.suffix.lower() == ".gguf":
            return model_dir, checkpoint
        elif model_path.suffix.lower() != ".safetensors":
            raise ValueError(
                "model path file must be Safetensors, GGUF, or its index JSON"
            )
    elif model_path.is_dir():
        model_dir = model_path
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            checkpoint = index_path
        else:
            candidates = sorted(model_dir.glob("*.safetensors"))
            if len(candidates) > 1:
                raise ValueError(
                    "multiple Safetensors files require model.safetensors.index.json"
                )
            if candidates:
                checkpoint = candidates[0]
            elif list(model_dir.glob("*.gguf")):
                return model_dir, model_dir
            else:
                raise ValueError(
                    f"no Safetensors or GGUF weights found in {model_dir}"
                )
    else:
        raise FileNotFoundError(f"model path not found: {model_path}")

    if checkpoint.suffix.lower() == ".gguf":
        return model_dir, checkpoint
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"missing config.json under {model_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return model_dir, checkpoint


async def prefetch_prompt_hints(model_dir: Path, prompt: str) -> list[str]:
    prefetcher = AsyncPrefetcher(str(model_dir))
    try:
        await prefetcher.prefetch_text(prompt)
        return prefetcher.snapshot()
    finally:
        prefetcher.stop()


def main() -> None:
    verify_integrity(Path(__file__).parent)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", "--model-path", required=True)
    parser.add_argument("--prompt", default="السلام عليكم ورحمة الله")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--index-path", default=".pshe_unified_tree.sqlite")
    parser.add_argument("--reference-logits")
    parser.add_argument("--report-file", default=".pshe_unified_report.json")
    parser.add_argument("--stress-nodes", type=int, default=0)
    parser.add_argument("--stress-db", default=".pshe_tree_stress.sqlite")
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

    model_dir, checkpoint = resolve_model(Path(args.model_path))
    if checkpoint.suffix.lower() == ".gguf" or (
        checkpoint.is_dir() and list(checkpoint.glob("*.gguf"))
    ):
        raise SystemExit(
            "GGUF metadata indexing and bounded tensor dequantization are available "
            "via gguf_surgical_loader.py; PSHE inference for GGUF is not implemented."
        )
    index = TreeCellIndex(args.index_path)
    indexed_count = index.index_model(str(checkpoint))
    leaf = index.first_leaf()
    if leaf is None:
        raise RuntimeError("tree index contains no tensor leaf cells")
    cell_id = leaf["cell_id"]

    leaf, lookup_us = index.timed_lookup(cell_id, repeats=5000)
    prefix = index.read_cell_prefix(cell_id, 64)
    prefetch_hints = asyncio.run(prefetch_prompt_hints(model_dir, args.prompt))

    report_path = Path(args.report_file).resolve()
    exact_report_path = report_path.with_name(report_path.stem + "_exact.json")
    command = [
        sys.executable,
        str(Path(__file__).with_name("exact_streamer.py")),
        "--model-dir",
        str(model_dir),
        "--checkpoint",
        str(checkpoint),
        "--prompt",
        args.prompt,
        "--new-tokens",
        str(args.new_tokens),
        "--report-file",
        str(exact_report_path),
        "--index-path",
        str(Path(args.index_path).resolve()),
        "--layer-timeout-seconds",
        str(args.layer_timeout_seconds),
        "--response-timeout-seconds",
        str(args.response_timeout_seconds),
    ]
    if args.memory_budget_gb is not None:
        command.extend(["--memory-budget-gb", str(args.memory_budget_gb)])
    if args.reference_logits:
        command.extend(["--reference-logits", args.reference_logits])
    if args.turbo_sparse:
        command.extend([
            "--turbo-sparse",
            "--skip-threshold", str(args.skip_threshold),
            "--active-column-fraction", str(args.active_column_fraction),
        ])
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=args.response_timeout_seconds + 5,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        exact_report = json.loads(exact_report_path.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(
            f"Inference exceeded the {args.response_timeout_seconds}-second response watchdog."
        ) from exc
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or "").strip()
        raise SystemExit(
            details or f"Inference subprocess failed with exit code {exc.returncode}."
        ) from exc
    finally:
        exact_report_path.unlink(missing_ok=True)
        args.prompt = ""

    report = {
        "pipeline": (
            "tree byte offsets -> direct mmap tensor hooks -> approximate turbo sparse inference"
            if args.turbo_sparse else
            "tree byte offsets -> direct mmap tensor hooks -> exact inference"
        ),
        "model_dir": str(model_dir),
        "indexed_tensor_cells": indexed_count,
        "selected_cell": cell_id,
        "selected_cell_offset": leaf["byte_offset"],
        "selected_cell_bytes_read": len(prefix),
        "tree_lookup_latency_us": lookup_us,
        "prefetch_hints": prefetch_hints,
        "prefetch_note": "Model shard prefixes are read into the OS page cache in background threads.",
        "inference": exact_report,
        "turbo_sparse_mode": args.turbo_sparse,
        "turbo_sparse_accuracy_warning": (
            "Approximate mode may change logits and generated text; benchmark the target model."
            if args.turbo_sparse else None
        ),
        "scalability_stress": (
            run_stress_test(args.stress_db, args.stress_nodes)
            if args.stress_nodes else None
        ),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    index.close()


if __name__ == "__main__":
    main()
