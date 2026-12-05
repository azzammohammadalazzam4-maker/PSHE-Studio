#!/usr/bin/env python3
"""Disk-backed hierarchical index of tensor/data cells and byte ranges."""

import argparse
import json
import math
import os
import sqlite3
import threading
import time
from pathlib import Path

import psutil

from real_model_adapter import SafetensorsAdapter
from gguf_surgical_loader import GGUFSurgicalLoader


class TreeCellIndex:
    def __init__(self, path: str):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS cells (
                cell_id TEXT PRIMARY KEY,
                parent_id TEXT,
                kind TEXT NOT NULL,
                summary TEXT NOT NULL,
                source TEXT,
                byte_offset INTEGER,
                byte_length INTEGER
            );
            CREATE INDEX IF NOT EXISTS cells_parent_idx ON cells(parent_id);
            """
        )
        self.db.commit()

    def add_cell(
        self,
        cell_id: str,
        parent_id: str | None,
        kind: str,
        summary: str,
        source: str | None = None,
        byte_offset: int | None = None,
        byte_length: int | None = None,
    ) -> None:
        self.db.execute(
            """INSERT OR REPLACE INTO cells
               (cell_id, parent_id, kind, summary, source, byte_offset, byte_length)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (cell_id, parent_id, kind, summary, source, byte_offset, byte_length),
        )

    def index_safetensors(self, source_path: str) -> int:
        source = str(Path(source_path).resolve())
        adapter = SafetensorsAdapter(source)
        try:
            tensors = list(adapter.tensors.values())
            root = Path(source).name
            self.add_cell(root, None, "root", f"{len(tensors)} tensor cells")
            for tensor in tensors:
                parts = tensor.name.split(".")
                parent = root
                branch_parts = []
                for part in parts[:-1]:
                    branch_parts.append(part)
                    node_id = root + "::" + ".".join(branch_parts)
                    self.add_cell(node_id, parent, "branch", part)
                    parent = node_id
                cell_id = root + "::" + tensor.name
                self.add_cell(
                    cell_id,
                    parent,
                    "leaf",
                    f"{tensor.dtype} {tensor.shape}",
                    source,
                    tensor.data_offset,
                    tensor.data_length,
                )
            self.db.commit()
            return len(tensors)
        finally:
            adapter.close()

    def index_model(self, model_path: str) -> int:
        """Index Safetensors or GGUF files, model directories, or shard sets."""
        path = Path(model_path).resolve()
        if path.is_dir():
            index_path = path / "model.safetensors.index.json"
            if index_path.exists():
                path = index_path
            else:
                files = sorted(path.glob("*.safetensors"))
                if files:
                    return sum(self.index_safetensors(str(file)) for file in files)
                return self.index_gguf(str(path))

        if path.name.endswith(".safetensors.index.json"):
            index = json.loads(path.read_text(encoding="utf-8"))
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"invalid Safetensors index: {path}")
            shard_names = sorted(set(weight_map.values()))
            count = 0
            for shard_name in shard_names:
                shard = (path.parent / shard_name).resolve()
                if not shard.is_file():
                    raise FileNotFoundError(f"missing Safetensors shard: {shard}")
                count += self.index_safetensors(str(shard))
            return count
        if path.suffix == ".safetensors":
            return self.index_safetensors(str(path))
        if path.suffix.lower() == ".gguf":
            return self.index_gguf(str(path))
        raise ValueError(
            "expected a Safetensors file, GGUF file, model directory, or "
            "model.safetensors.index.json"
        )

    def index_gguf(self, model_path: str) -> int:
        """Index GGUF tensor offsets, including a complete numbered shard set."""
        count = 0
        with GGUFSurgicalLoader(model_path) as loader:
            roots = {}
            for tensor in loader.tensors.values():
                root = Path(tensor.source).name
                if root not in roots:
                    roots[root] = 0
                roots[root] += 1

            for root, tensor_count in roots.items():
                self.add_cell(
                    root,
                    None,
                    "root",
                    f"GGUF shard with {tensor_count} tensors",
                )

            for tensor in loader.tensors.values():
                root = Path(tensor.source).name
                parts = tensor.name.split(".")
                parent = root
                branch_parts = []
                for part in parts[:-1]:
                    branch_parts.append(part)
                    node_id = root + "::" + ".".join(branch_parts)
                    self.add_cell(node_id, parent, "branch", part)
                    parent = node_id
                cell_id = root + "::" + tensor.name
                self.add_cell(
                    cell_id,
                    parent,
                    "leaf",
                    f"GGUF {tensor.ggml_type} {tensor.shape}",
                    tensor.source,
                    tensor.data_offset,
                    tensor.byte_size,
                )
                count += 1

        self.db.commit()
        return count

    def lookup(self, cell_id: str) -> dict | None:
        row = self.db.execute(
            """SELECT cell_id, parent_id, kind, summary, source,
                      byte_offset, byte_length
               FROM cells WHERE cell_id = ?""",
            (cell_id,),
        ).fetchone()
        if row is None:
            return None
        names = ("cell_id", "parent_id", "kind", "summary", "source",
                 "byte_offset", "byte_length")
        return dict(zip(names, row))

    def first_leaf(self) -> dict | None:
        row = self.db.execute(
            """SELECT cell_id, parent_id, kind, summary, source,
                      byte_offset, byte_length
               FROM cells WHERE kind = 'leaf' ORDER BY cell_id LIMIT 1"""
        ).fetchone()
        if row is None:
            return None
        names = ("cell_id", "parent_id", "kind", "summary", "source",
                 "byte_offset", "byte_length")
        return dict(zip(names, row))

    def timed_lookup(self, cell_id: str, repeats: int = 1000) -> tuple[dict | None, float]:
        start = time.perf_counter_ns()
        result = None
        for _ in range(repeats):
            result = self.lookup(cell_id)
        elapsed_us = (time.perf_counter_ns() - start) / repeats / 1000.0
        return result, elapsed_us

    def read_cell_prefix(self, cell_id: str, limit: int = 64) -> bytes:
        cell = self.lookup(cell_id)
        if cell is None or cell["kind"] != "leaf":
            raise KeyError(f"unknown leaf cell: {cell_id}")
        if not cell["source"] or cell["byte_offset"] is None:
            raise ValueError(f"leaf has no byte address: {cell_id}")
        with open(cell["source"], "rb") as source:
            source.seek(cell["byte_offset"])
            return source.read(min(limit, cell["byte_length"]))

    def close(self) -> None:
        self.db.close()


class RSSSampler:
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
            self.stop_event.wait(0.02)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def run_stress_test(database: str, leaf_count: int, batch_size: int = 20_000) -> dict:
    path = Path(database)
    if path.exists():
        path.unlink()
    branches = max(1, math.ceil(leaf_count / 1000))
    leaves_per_branch = math.ceil(leaf_count / branches)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-8192")
    connection.execute(
        "CREATE TABLE stress_cells "
        "(cell_id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL, kind INTEGER NOT NULL)"
    )
    connection.execute("INSERT INTO stress_cells VALUES (0, 0, 0)")
    connection.executemany(
        "INSERT INTO stress_cells VALUES (?, 0, 1)",
        ((branch_id, ) for branch_id in range(1, branches + 1)),
    )

    rss_before = psutil.Process().memory_info().rss
    with RSSSampler() as sampler:
        start = time.perf_counter()
        for batch_start in range(0, leaf_count, batch_size):
            batch_end = min(batch_start + batch_size, leaf_count)
            values = (
                (
                    branches + 1 + leaf,
                    1 + leaf // leaves_per_branch,
                    2,
                )
                for leaf in range(batch_start, batch_end)
            )
            connection.executemany(
                "INSERT INTO stress_cells VALUES (?, ?, ?)", values
            )
        connection.commit()
        build_seconds = time.perf_counter() - start

        target_id = branches + leaf_count
        repeats = 5000
        start = time.perf_counter()
        for _ in range(repeats):
            row = connection.execute(
                "SELECT cell_id, parent_id FROM stress_cells WHERE cell_id = ?",
                (target_id,),
            ).fetchone()
        lookup_us = (time.perf_counter() - start) * 1_000_000 / repeats
        peak_rss = sampler.peak

    node_count = connection.execute(
        "SELECT COUNT(*) FROM stress_cells"
    ).fetchone()[0]
    connection.close()
    return {
        "leaf_count": leaf_count,
        "branch_count": branches,
        "node_count": node_count,
        "target_leaf": row[0],
        "target_parent": row[1],
        "lookup_latency_us": lookup_us,
        "build_seconds": build_seconds,
        "peak_rss_mb": peak_rss / (1024 ** 2),
        "rss_delta_mb": (peak_rss - rss_before) / (1024 ** 2),
        "database_size_mb": path.stat().st_size / (1024 ** 2),
        "database": str(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="tree_cells.sqlite")
    parser.add_argument("--safetensors")
    parser.add_argument("--lookup")
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--stress-nodes", type=int, default=0)
    parser.add_argument("--stress-db", default=".pshe_tree_stress.sqlite")
    args = parser.parse_args()
    index = TreeCellIndex(args.db)
    if args.safetensors:
        count = index.index_model(args.safetensors)
        print(json.dumps({"indexed_tensor_cells": count, "database": args.db}))
    if args.lookup:
        result, latency = index.timed_lookup(args.lookup, args.repeats)
        print(json.dumps(
            {"cell": result, "lookup_latency_us": latency},
            ensure_ascii=False,
        ))
    if args.stress_nodes:
        print(json.dumps(
            {"stress": run_stress_test(args.stress_db, args.stress_nodes)},
            ensure_ascii=False,
        ))
    index.close()


if __name__ == "__main__":
    main()
