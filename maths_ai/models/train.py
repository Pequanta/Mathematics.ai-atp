from __future__ import annotations

import argparse
from pathlib import Path

import torch

from maths_ai.models.gnn_model.gnn_ import (
    RawLeanDagDataset,
    SavedDagDataset,
    export_raw_json_to_dag_dataset,
    train_on_raw_test_json,
    train_on_saved_dag_dataset,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXAMPLE_DATASET = REPO_ROOT / "maths_ai" / "data" / "raw_data" / "datasets" / "data.json"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "gnn_runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Lean DAG contribution network on the example dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_EXAMPLE_DATASET,
        help="Path to a raw JSON dataset or a saved DAG dataset directory.",
    )
    parser.add_argument(
        "--dataset-format",
        choices=["auto", "raw", "saved-dag"],
        default="auto",
        help="Interpret --dataset automatically, as raw JSON, or as a saved DAG dataset.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of examples to train on. Defaults to the full dataset size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device to use, for example 'cpu' or 'cuda'. Auto-detects when omitted.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="example_data_run",
        help="Artifact subdirectory name for checkpoints and logs.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory where logs, checkpoints, and plots will be written.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Save a checkpoint every N optimization steps.",
    )
    parser.add_argument(
        "--export-dag-dataset-dir",
        type=Path,
        default=None,
        help="Optional directory where the full DAG dataset should be exported before training.",
    )
    return parser.parse_args()


def resolve_device(device_name: str | None) -> torch.device:
    if device_name:
        return torch.device(device_name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_batch(dataset: RawLeanDagDataset | SavedDagDataset, index: int = 0) -> list[str]:
    batch = dataset[index]
    summary = [
        f"DAG preview index: {index}",
        f"Nodes: {batch.num_nodes}",
        f"Edges: {batch.num_edges}",
        f"Goal node index: {int(batch.goal_index)}",
    ]
    if batch.node_labels:
        summary.append(f"Goal label: {batch.node_labels[int(batch.goal_index)]}")
    return summary


def infer_dataset_format(dataset_path: Path, dataset_format: str) -> str:
    if dataset_format != "auto":
        return dataset_format
    if dataset_path.is_dir() and (dataset_path / "manifest.json").exists():
        return "saved-dag"
    return "raw"


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset.resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    device = resolve_device(args.device)
    dataset_format = infer_dataset_format(dataset_path, args.dataset_format)
    exported_dag_dataset_dir = None

    if args.export_dag_dataset_dir is not None:
        export_dir = args.export_dag_dataset_dir.resolve()
        export_results = export_raw_json_to_dag_dataset(
            json_path=dataset_path,
            output_dir=export_dir,
            limit=args.limit,
            device=device,
        )
        exported_dag_dataset_dir = export_results["dataset_dir"]
        dataset_path = Path(exported_dag_dataset_dir)
        dataset_format = "saved-dag"

    if dataset_format == "saved-dag":
        dataset = SavedDagDataset(dag_dir=dataset_path, device=device)
    else:
        dataset = RawLeanDagDataset(json_path=dataset_path, device=device)
    limit = args.limit if args.limit is not None else len(dataset)

    print(f"Dataset: {dataset_path}")
    print(f"Dataset format: {dataset_format}")
    print(f"Device: {device}")
    print(f"Examples available: {len(dataset)}")
    if exported_dag_dataset_dir is not None:
        print(f"Exported DAG dataset: {exported_dag_dataset_dir}")
    for line in describe_batch(dataset):
        print(line)

    if dataset_format == "saved-dag":
        results = train_on_saved_dag_dataset(
            dag_dir=dataset_path,
            limit=limit,
            epochs=args.epochs,
            device=device,
            run_name=args.run_name,
            artifacts_dir=args.artifacts_dir,
            checkpoint_every=args.checkpoint_every,
        )
    else:
        results = train_on_raw_test_json(
            json_path=dataset_path,
            limit=limit,
            epochs=args.epochs,
            device=device,
            run_name=args.run_name,
            artifacts_dir=args.artifacts_dir,
            checkpoint_every=args.checkpoint_every,
        )

    print(f"Examples available: {results['dataset_size']}")
    print(f"Examples trained: {results['trained_examples']}")
    print(f"Final loss: {float(results['last_loss']):.6f}")
    print(f"Run directory: {results['run_dir']}")
    print(f"Training log: {results['log_path']}")
    print(f"Loss curve text: {results['loss_curve_text_path']}")
    print(f"Saved model: {results['final_model_path']}")
    print(f"Saved DAG: {results['sample_dag_path']}")
    if results["loss_plot_path"]:
        print(f"Loss plot: {results['loss_plot_path']}")
    if results["contribution_plot_path"]:
        print(f"Contribution plot: {results['contribution_plot_path']}")
    if results["checkpoints"]:
        print(f"Last checkpoint: {results['checkpoints'][-1]}")


if __name__ == "__main__":
    main()
