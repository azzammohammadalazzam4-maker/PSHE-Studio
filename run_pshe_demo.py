#!/usr/bin/env python3
"""Interactive demo for the PSHE prototype."""

import asyncio
import argparse
import json

from pshe_engine import PSHEEngine


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="")
    args = parser.parse_args()
    model_dir = "benchmark_model"
    hologram_dir = "hologram_core"

    engine = PSHEEngine(model_dir, hologram_dir, ram_cap_gb=1.8)
    print("PSHE prototype ready.")
    if args.prompt:
        prompt = args.prompt
        await engine.prefetcher.prefetch_text(prompt)
        print("prefetched:", ", ".join(engine.prefetcher.snapshot()))
        tensor_path = engine.hologram["tensors"][0]["path"]
        telemetry = engine.verify_batch(tensor_path, batch_tokens=8)
        print(json.dumps({
            "ram_gb": round(telemetry["rss_gb"], 3),
            "peak_rss_gb": round(engine.peak_rss_gb, 3),
            "verification_seconds": round(telemetry["elapsed_seconds"], 4),
            "tokens_per_second": round(
                telemetry["accepted_tokens"] / max(telemetry["elapsed_seconds"], 1e-9), 2
            ),
            "tokens": telemetry["accepted_tokens"],
            "match_ratio": telemetry["match_ratio"],
            "status": "MEASURED PROTOTYPE - not 400B equivalence",
        }, ensure_ascii=False))
        engine.prefetcher.stop()
        return

    print("Type an input and press Enter. Type 'exit' to quit.")
    while True:
        prompt = input("\nQuestion> ").strip()
        if prompt.lower() in {"exit", "quit"}:
            break
        await engine.prefetcher.prefetch_text(prompt)

        print("prefetched:", ", ".join(engine.prefetcher.snapshot()))
        print("hologram tensors:", len(engine.hologram["tensors"]))

        tensor_path = engine.hologram["tensors"][0]["path"]
        telemetry = engine.verify_batch(tensor_path, batch_tokens=8)
        print(json.dumps({
            "ram_gb": round(telemetry["rss_gb"], 3),
            "verification_seconds": round(telemetry["elapsed_seconds"], 4),
            "tokens": telemetry["accepted_tokens"],
            "match_ratio": telemetry["match_ratio"],
            "status": "MEASURED PROTOTYPE - not 400B equivalence",
        }, ensure_ascii=False))

    engine.prefetcher.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
