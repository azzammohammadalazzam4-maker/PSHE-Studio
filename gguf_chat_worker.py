#!/usr/bin/env python3
"""Run one GGUF chat completion in a disposable, watchdog-controlled process."""

import argparse
import gc
import json
import sys
import time

import psutil

from stability_guardian import StabilityGuardian


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--new-tokens", type=int, required=True)
    parser.add_argument("--memory-budget-gb", type=float, required=True)
    parser.add_argument("--layer-timeout-seconds", type=float, default=300.0)
    args = parser.parse_args()

    guardian = StabilityGuardian(
        args.memory_budget_gb,
        layer_timeout_seconds=args.layer_timeout_seconds,
    )
    guardian.apply_process_limits()
    guardian.check_memory()

    try:
        from llama_cpp import Llama
    except (ImportError, OSError) as exc:
        raise SystemExit(f"llama-cpp-python is unavailable: {exc}") from exc

    request = json.load(sys.stdin)
    prompt = request.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("worker input must include a non-empty prompt")

    affinity_count = len(psutil.Process().cpu_affinity())
    model = Llama(
        model_path=args.model_path,
        n_ctx=args.context_length,
        n_threads=max(1, affinity_count),
        n_batch=min(256, args.context_length),
        n_gpu_layers=0,
        use_mmap=True,
        use_mlock=False,
        verbose=False,
    )
    started = time.perf_counter()
    try:
        guardian.check_memory()
        result = model.create_completion(
            prompt=prompt,
            max_tokens=args.new_tokens,
            temperature=0.7,
            echo=False,
            stop=[
                "\nUser:",
                "\n\nUser:",
                "\nAssistant:",
                "\n\nAssistant:",
            ],
            repeat_penalty=1.15,
            repeat_last_n=256,
        )
        elapsed = max(time.perf_counter() - started, 1e-9)
        guardian.assert_response_time(started, args.layer_timeout_seconds)
        guardian.check_memory()
        process_memory = psutil.Process().memory_info()
        peak_rss_bytes = getattr(process_memory, "peak_wset", process_memory.rss)
        generated_tokens = int(result.get("usage", {}).get("completion_tokens", 0))
        response = {
            "answer": result["choices"][0]["text"].strip(),
            "generated_tokens": generated_tokens,
            "elapsed_seconds": elapsed,
            "tokens_per_second": generated_tokens / elapsed,
            "peak_rss_bytes": peak_rss_bytes,
        }
        print(json.dumps(response, ensure_ascii=False))
    finally:
        model.close()
        model = None
        gc.collect()


if __name__ == "__main__":
    main()
