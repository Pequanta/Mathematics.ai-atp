#!/usr/bin/env python3
"""Convert a scored DAG JSON file into node and edge CSV files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export DAG nodes and edges from a scored JSON file to CSV."
    )
    parser.add_argument("input_json", type=Path, help="Path to the scored DAG JSON file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for the generated CSV files. Defaults to a folder beside the input JSON.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_output_dir(input_json: Path, output_dir: Path | None) -> Path:
    if output_dir is None:
        output_dir = input_json.with_suffix("")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def feature_columns(items: list[dict[str, Any]], key: str) -> list[str]:
    max_len = max((len(item.get(key, [])) for item in items), default=0)
    return [f"{key}_{idx}" for idx in range(max_len)]


def build_metadata_columns(data: dict[str, Any]) -> dict[str, Any]:
    metadata = data.get("metadata", {})
    return {
        "goal_index": data.get("goal_index"),
        "example_index": metadata.get("example_index"),
        "full_name": metadata.get("full_name"),
        "tactic": metadata.get("tactic"),
        "source_json_path": metadata.get("source_json_path"),
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_node_rows(data: dict[str, Any], metadata_cols: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    nodes = data.get("nodes", [])
    node_feature_cols = feature_columns(nodes, "dense_features")

    rows: list[dict[str, Any]] = []
    for node in nodes:
        row = {
            **metadata_cols,
            "id": node.get("id"),
            "label": node.get("label"),
            "is_goal": node.get("is_goal"),
            "type_id": node.get("type_id"),
            "contribution_target": node.get("contribution_target"),
            "predicted_probability": node.get("predicted_probability"),
            "stv": (node.get("predicted_probability_stv"), 0.0),
        }
        for idx, col in enumerate(node_feature_cols):
            row[col] = node.get("dense_features", [None] * len(node_feature_cols))[idx]
        rows.append(row)

    fieldnames = [
        *metadata_cols.keys(),
        "id",
        "label",
        "is_goal",
        "type_id",
        "contribution_target",
        "predicted_probability",
        *node_feature_cols,
    ]
    return fieldnames, rows


def build_edge_rows(data: dict[str, Any], metadata_cols: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    edges = data.get("edges", [])
    edge_feature_cols = feature_columns(edges, "dense_features")
    node_lookup = {node.get("id"): node.get("label") for node in data.get("nodes", [])}

    rows: list[dict[str, Any]] = []
    for edge in edges:
        row = {
            **metadata_cols,
            "id": edge.get("id"),
            "parent": edge.get("parent"),
            "parent_label": node_lookup.get(edge.get("parent")),
            "child": edge.get("child"),
            "child_label": node_lookup.get(edge.get("child")),
            "type_id": edge.get("type_id"),
        }
        for idx, col in enumerate(edge_feature_cols):
            row[col] = edge.get("dense_features", [None] * len(edge_feature_cols))[idx]
        rows.append(row)

    fieldnames = [
        *metadata_cols.keys(),
        "id",
        "parent",
        "parent_label",
        "child",
        "child_label",
        "type_id",
        *edge_feature_cols,
    ]
    return fieldnames, rows


def main() -> None:
    args = parse_args()
    data = load_json(args.input_json)
    output_dir = ensure_output_dir(args.input_json, args.output_dir)
    metadata_cols = build_metadata_columns(data)

    node_fields, node_rows = build_node_rows(data, metadata_cols)
    edge_fields, edge_rows = build_edge_rows(data, metadata_cols)

    write_csv(output_dir / "nodes.csv", node_fields, node_rows)
    write_csv(output_dir / "edges.csv", edge_fields, edge_rows)

    print(f"Wrote {len(node_rows)} nodes to {output_dir / 'nodes.csv'}")
    print(f"Wrote {len(edge_rows)} edges to {output_dir / 'edges.csv'}")


if __name__ == "__main__":
    main()
