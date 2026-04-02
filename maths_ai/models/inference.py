from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from maths_ai.models.gnn_model.gnn_ import (
    dag_batch_to_dict,
    example_to_lowdim_dag_batch,
    load_dag_batch,
    load_raw_lean_json_dataset,
    load_trained_model,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "artifacts" / "gnn_runs" / "train_split_run" / "final_model.pt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "inference"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a trained DAG model and predict node probabilities on test data."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to a trained model .pt file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to either a saved DAG JSON file or a raw JSON dataset file.",
    )
    parser.add_argument(
        "--input-format",
        choices=["auto", "saved-dag", "raw-json"],
        default="auto",
        help="Interpret --input automatically, as a saved DAG JSON, or as a raw JSON dataset.",
    )
    parser.add_argument(
        "--example-index",
        type=int,
        default=0,
        help="Example index to score when --input is a raw JSON dataset.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device to use, for example 'cpu' or 'cuda'. Auto-detects when omitted.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional scored DAG JSON output path.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="How many top-scoring nodes to print.",
    )
    return parser.parse_args()


def resolve_device(device_name: str | None) -> torch.device:
    if device_name:
        return torch.device(device_name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infer_input_format(input_path: Path, input_format: str) -> str:
    if input_format != "auto":
        return input_format
    if input_path.suffix.lower() == ".json" and "tensor_data" in input_path.read_text(encoding="utf-8")[:4096]:
        return "saved-dag"
    return "raw-json"


def build_batch_from_raw_json(
    json_path: Path,
    example_index: int,
    token_vocab: dict[str, int],
    device: torch.device,
) -> tuple[object, dict]:
    examples = load_raw_lean_json_dataset(json_path)
    if example_index < 0 or example_index >= len(examples):
        raise IndexError(f"Example index {example_index} is out of range for {len(examples)} examples.")

    example = examples[example_index]
    batch = example_to_lowdim_dag_batch(
        example,
        token_vocab=token_vocab,
        device=device,
    )
    payload = dag_batch_to_dict(
        batch,
        metadata={
            "example_index": example_index,
            "full_name": example.get("full_name"),
            "state": example.get("state"),
            "target_state": example.get("target_state"),
            "tactic": example.get("tactic"),
            "source_json_path": str(json_path),
        },
    )
    return batch, payload


def attach_probabilities(dag_payload: dict, probabilities: list[float]) -> dict:
    scored_payload = dict(dag_payload)
    scored_payload["prediction_metadata"] = {
        "num_nodes_scored": len(probabilities),
    }
    scored_nodes = []
    for node, probability in zip(dag_payload["nodes"], probabilities):
        node_payload = dict(node)
        node_payload["stv"] = (probability , 0.0)
        scored_nodes.append(node_payload)
    scored_payload["nodes"] = scored_nodes
    return scored_payload


def default_output_path(model_path: Path, input_path: Path, example_index: int, input_format: str) -> Path:
    stem = input_path.stem
    if input_format == "raw-json":
        stem = f"{stem}_example_{example_index:06d}"
    return DEFAULT_OUTPUT_DIR / f"{model_path.stem}_{stem}_scored.json"


def print_top_predictions(scored_payload: dict, top_k: int) -> None:
    nodes = scored_payload["nodes"]
    ranked = sorted(
        nodes,
        key=lambda node: node.get("stv", (0.0, 0.0))[0],
        reverse=True,
    )[:top_k]
    print("Top predicted DAG nodes:")
    for node in ranked:
        label = node.get("label") or f"node_{node['id']}"
        print(f"  node={node['id']} prob={node['stv'][0]:.4f} label={label}")


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    input_path = args.input.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    device = resolve_device(args.device)
    input_format = infer_input_format(input_path, args.input_format)

    model, model_payload = load_trained_model(model_path, device=device)
    token_vocab = model_payload.get("token_vocab", {})

    if input_format == "saved-dag":
        batch, dag_payload = load_dag_batch(input_path, device=device)
    else:
        batch, dag_payload = build_batch_from_raw_json(
            json_path=input_path,
            example_index=args.example_index,
            token_vocab=token_vocab,
            device=device,
        )

    with torch.no_grad():
        probabilities = model.predict_contributions(batch).detach().cpu().tolist()

    scored_payload = attach_probabilities(dag_payload, probabilities)
    scored_payload["prediction_metadata"].update(
        {
            "model_path": str(model_path),
            "input_path": str(input_path),
            "input_format": input_format,
            "device": str(device),
            "example_index": args.example_index if input_format == "raw-json" else None,
        }
    )

    output_path = args.output.resolve() if args.output is not None else default_output_path(
        model_path=model_path,
        input_path=input_path,
        example_index=args.example_index,
        input_format=input_format,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scored_payload, indent=2), encoding="utf-8")

    print(f"Model: {model_path}")
    print(f"Input: {input_path}")
    print(f"Input format: {input_format}")
    print(f"Nodes scored: {len(probabilities)}")
    print(f"Output: {output_path}")
    print_top_predictions(scored_payload, top_k=args.top_k)


if __name__ == "__main__":
    main()
