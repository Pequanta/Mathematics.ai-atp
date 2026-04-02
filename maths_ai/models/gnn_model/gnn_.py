from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass
class LeanDagBatch:
    """Container for a single DAG or a disconnected batch of DAGs.

    The graph is expected to use child -> parent edges so information flows from
    sub-expressions into the expressions that contain them.
    """

    edge_index: Tensor
    goal_index: Tensor
    node_dense_features: Optional[Tensor] = None
    node_type_ids: Optional[Tensor] = None
    node_token_ids: Optional[Tensor] = None
    node_token_offsets: Optional[Tensor] = None
    edge_dense_features: Optional[Tensor] = None
    edge_type_ids: Optional[Tensor] = None
    contribution_targets: Optional[Tensor] = None
    node_mask: Optional[Tensor] = None
    node_labels: Optional[list[str]] = None

    @property
    def num_nodes(self) -> int:
        if self.node_dense_features is not None:
            return int(self.node_dense_features.size(0))
        if self.node_type_ids is not None:
            return int(self.node_type_ids.size(0))
        if self.node_token_offsets is not None:
            return int(self.node_token_offsets.size(0))
        raise ValueError("Unable to infer node count from the provided batch.")

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.size(1))


def _tensor_to_serializable(value: Optional[Tensor]) -> Optional[list]:
    if value is None:
        return None
    return value.detach().cpu().tolist()


def _tensor_from_serializable(
    value: Optional[list],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[Tensor]:
    if value is None:
        return None
    return torch.tensor(value, dtype=dtype, device=device)


def _strip_html_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def tokenize_lean_text(text: str) -> list[str]:
    """Small tokenizer for Lean proof-state text.

    This is intentionally lightweight because the raw dataset does not provide a
    parsed AST. We keep symbolic operators and alphanumeric identifiers so shared
    subterms can still create shared token nodes in the graph.
    """

    normalized = _strip_html_tags(text).replace("\n", " ")
    return re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|[0-9]+|⊢|→|↔|≤|≥|≠|:=|::|[^\s]", normalized)


def split_state_and_goal(state_text: str) -> tuple[list[str], str]:
    """Split a Lean state string into premise lines and the goal line."""

    lines = [line.strip() for line in state_text.splitlines() if line.strip()]
    premises: list[str] = []
    goals: list[str] = []
    for line in lines:
        if "⊢" in line:
            _, goal = line.split("⊢", 1)
            goals.append(goal.strip())
        else:
            premises.append(line)
    return premises, "\n".join(goals).strip()


def normalize_expression_text(text: str) -> str:
    normalized = _strip_html_tags(text).replace("\n", " ").strip()
    return re.sub(r"\s+", " ", normalized)


def strip_matching_outer_delimiters(text: str) -> str:
    pairs = {"(": ")", "[": "]", "{": "}"}
    expression = normalize_expression_text(text)
    changed = True
    while changed and len(expression) >= 2 and expression[0] in pairs:
        changed = False
        closing = pairs[expression[0]]
        depth = 0
        balanced = True
        for index, char in enumerate(expression):
            if char == expression[0]:
                depth += 1
            elif char == closing:
                depth -= 1
                if depth == 0 and index != len(expression) - 1:
                    balanced = False
                    break
            elif char in pairs and char != expression[0]:
                # Nested groups are fine; they just do not affect the outer pair.
                continue
            if depth < 0:
                balanced = False
                break
        if balanced and depth == 0:
            expression = normalize_expression_text(expression[1:-1])
            changed = True
    return expression


def split_top_level(text: str, delimiters: list[str]) -> list[str]:
    expression = normalize_expression_text(text)
    if not expression:
        return []

    open_to_close = {"(": ")", "[": "]", "{": "}"}
    close_to_open = {value: key for key, value in open_to_close.items()}
    stack: list[str] = []
    pieces: list[str] = []
    start = 0
    index = 0
    ordered_delimiters = sorted(delimiters, key=len, reverse=True)

    while index < len(expression):
        char = expression[index]
        if char in open_to_close:
            stack.append(char)
            index += 1
            continue
        if char in close_to_open:
            if stack and stack[-1] == close_to_open[char]:
                stack.pop()
            index += 1
            continue
        if not stack:
            matched = None
            for delimiter in ordered_delimiters:
                if expression.startswith(delimiter, index):
                    matched = delimiter
                    break
            if matched is not None:
                piece = normalize_expression_text(expression[start:index])
                if piece:
                    pieces.append(piece)
                index += len(matched)
                start = index
                continue
        index += 1

    tail = normalize_expression_text(expression[start:])
    if tail:
        pieces.append(tail)
    return pieces


def split_top_level_application(text: str) -> list[str]:
    expression = normalize_expression_text(text)
    if not expression:
        return []

    open_to_close = {"(": ")", "[": "]", "{": "}"}
    close_to_open = {value: key for key, value in open_to_close.items()}
    stack: list[str] = []
    pieces: list[str] = []
    start = 0
    index = 0

    while index < len(expression):
        char = expression[index]
        if char in open_to_close:
            stack.append(char)
        elif char in close_to_open:
            if stack and stack[-1] == close_to_open[char]:
                stack.pop()
        elif char.isspace() and not stack:
            piece = normalize_expression_text(expression[start:index])
            if piece:
                pieces.append(piece)
            while index < len(expression) and expression[index].isspace():
                index += 1
            start = index
            continue
        index += 1

    tail = normalize_expression_text(expression[start:])
    if tail:
        pieces.append(tail)
    return pieces


def split_premise_expression(text: str) -> list[str]:
    expression = normalize_expression_text(text)
    if not expression:
        return []

    pieces = split_top_level(expression, [":"])
    if len(pieces) == 2 and ":=" not in expression:
        return pieces
    return extract_expression_children(expression)


def extract_expression_children(text: str) -> list[str]:
    expression = strip_matching_outer_delimiters(text)
    if not expression:
        return []

    operator_groups = [
        ["↔", "→", "⟶", "⟹", "=>", "⊣", "⊢"],
        ["=", "≠", "≤", "≥", "<", ">", "≃", "≌", "∈", "⊆", "⊂"],
        ["∧", "∨"],
        ["≪", "≫", "⊗", "×", "+", "-", "*", "/", "•"],
        [","],
    ]
    for delimiters in operator_groups:
        pieces = split_top_level(expression, delimiters)
        if len(pieces) > 1:
            return list(dict.fromkeys(piece for piece in pieces if piece != expression))

    application_pieces = split_top_level_application(expression)
    if len(application_pieces) > 1:
        return list(dict.fromkeys(piece for piece in application_pieces if piece != expression))

    return []


def collect_expression_descendants(root_text: str, *, premise_mode: bool = False) -> list[tuple[str, str]]:
    root_expression = normalize_expression_text(root_text)
    if not root_expression:
        return []

    pending = [root_expression]
    seen: set[str] = set()
    edges: list[tuple[str, str]] = []

    while pending:
        parent = pending.pop()
        if parent in seen:
            continue
        seen.add(parent)

        children = (
            split_premise_expression(parent)
            if premise_mode and parent == root_expression
            else extract_expression_children(parent)
        )
        for child in children:
            canonical_child = strip_matching_outer_delimiters(child)
            if not canonical_child or canonical_child == parent:
                continue
            edges.append((canonical_child, parent))
            pending.append(canonical_child)

    return edges


def overlap_score(source_tokens: set[str], reference_tokens: set[str]) -> float:
    if not source_tokens or not reference_tokens:
        return 0.0
    intersection = len(source_tokens & reference_tokens)
    return intersection / max(1, len(source_tokens))


def build_token_vocabulary(
    examples: list[dict],
    min_freq: int = 1,
    max_size: Optional[int] = None,
) -> dict[str, int]:
    """Build a token vocabulary from raw proof-state examples."""

    counts: dict[str, int] = {}
    for example in examples:
        text = "\n".join(
            [
                example.get("state", ""),
                example.get("target_state", ""),
                example.get("tactic", ""),
            ]
        )
        for token in tokenize_lean_text(text):
            counts[token] = counts.get(token, 0) + 1

    sorted_items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    vocab = {"<unk>": 0}
    for token, freq in sorted_items:
        if freq < min_freq:
            continue
        if max_size is not None and len(vocab) >= max_size:
            break
        vocab[token] = len(vocab)
    return vocab


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        dims = [input_dim]
        if num_layers == 1:
            dims.append(output_dim)
        else:
            dims.extend([hidden_dim] * (num_layers - 1))
            dims.append(output_dim)

        layers = []
        for idx in range(len(dims) - 1):
            layers.append(nn.Linear(dims[idx], dims[idx + 1]))
            if idx < len(dims) - 2:
                layers.append(nn.GELU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.net(inputs)


class LeanExpressionEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        token_vocab_size: int,
        token_dim: int,
        node_dense_dim: int,
        num_node_types: int,
        type_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.token_embedding = (
            nn.EmbeddingBag(token_vocab_size, token_dim, mode="mean")
            if token_vocab_size > 0 and token_dim > 0
            else None
        )
        self.type_embedding = (
            nn.Embedding(num_node_types, type_dim)
            if num_node_types > 0 and type_dim > 0
            else None
        )
        self.node_dense_proj = (
            nn.Linear(node_dense_dim, hidden_dim) if node_dense_dim > 0 else None
        )

        combined_dim = 0
        if self.token_embedding is not None:
            combined_dim += token_dim
        if self.type_embedding is not None:
            combined_dim += type_dim
        if self.node_dense_proj is not None:
            combined_dim += hidden_dim
        if combined_dim == 0:
            raise ValueError("At least one node feature source must be configured.")

        self.output = MLP(
            input_dim=combined_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, batch: LeanDagBatch) -> Tensor:
        pieces = []
        num_nodes = batch.num_nodes
        device = batch.edge_index.device

        if self.token_embedding is not None:
            if batch.node_token_ids is None or batch.node_token_offsets is None:
                raise ValueError("Token encoder is enabled, but node tokens are missing.")
            token_repr = self.token_embedding(batch.node_token_ids, batch.node_token_offsets)
            pieces.append(token_repr)

        if self.type_embedding is not None:
            if batch.node_type_ids is None:
                raise ValueError("Node type embedding is enabled, but node_type_ids is missing.")
            pieces.append(self.type_embedding(batch.node_type_ids))

        if self.node_dense_proj is not None:
            if batch.node_dense_features is None:
                raise ValueError(
                    "Dense node projection is enabled, but node_dense_features is missing."
                )
            pieces.append(self.node_dense_proj(batch.node_dense_features))

        if not pieces:
            return torch.zeros(num_nodes, self.hidden_dim, device=device)
        return self.output(torch.cat(pieces, dim=-1))


class EdgeEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        edge_dense_dim: int,
        num_edge_types: int,
        edge_type_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_dense_proj = (
            nn.Linear(edge_dense_dim, hidden_dim) if edge_dense_dim > 0 else None
        )
        self.edge_type_embedding = (
            nn.Embedding(num_edge_types, edge_type_dim)
            if num_edge_types > 0 and edge_type_dim > 0
            else None
        )

        combined_dim = 0
        if self.edge_dense_proj is not None:
            combined_dim += hidden_dim
        if self.edge_type_embedding is not None:
            combined_dim += edge_type_dim

        if combined_dim == 0:
            self.output = None
        else:
            self.output = MLP(
                input_dim=combined_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                dropout=dropout,
            )

    def forward(self, batch: LeanDagBatch) -> Tensor:
        device = batch.edge_index.device
        num_edges = batch.num_edges
        if self.output is None:
            return torch.zeros(num_edges, self.hidden_dim, device=device)

        pieces = []
        if self.edge_dense_proj is not None:
            if batch.edge_dense_features is None:
                raise ValueError(
                    "Dense edge projection is enabled, but edge_dense_features is missing."
                )
            pieces.append(self.edge_dense_proj(batch.edge_dense_features))

        if self.edge_type_embedding is not None:
            if batch.edge_type_ids is None:
                raise ValueError("Edge type embedding is enabled, but edge_type_ids is missing.")
            pieces.append(self.edge_type_embedding(batch.edge_type_ids))

        return self.output(torch.cat(pieces, dim=-1))


class DagMessagePassingLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.message_mlp = MLP(hidden_dim * 3, hidden_dim, hidden_dim, dropout=dropout)
        self.update_mlp = MLP(hidden_dim * 2, hidden_dim, hidden_dim, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_states: Tensor, edge_index: Tensor, edge_states: Tensor) -> Tensor:
        child_index, parent_index = edge_index
        messages = self.message_mlp(
            torch.cat(
                [node_states[child_index], edge_states, node_states[parent_index]],
                dim=-1,
            )
        )

        aggregated = torch.zeros_like(node_states)
        aggregated.index_add_(0, parent_index, messages)

        updates = self.update_mlp(torch.cat([node_states, aggregated], dim=-1))
        return self.norm(node_states + self.dropout(updates))


class GoalConditionedScorer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.scorer = MLP(hidden_dim * 4, hidden_dim, 1, num_layers=3, dropout=dropout)

    def forward(self, node_states: Tensor, goal_state: Tensor) -> Tensor:
        expanded_goal = goal_state.expand_as(node_states)
        pair_features = torch.cat(
            [
                node_states,
                expanded_goal,
                node_states * expanded_goal,
                torch.abs(node_states - expanded_goal),
            ],
            dim=-1,
        )
        return self.scorer(pair_features).squeeze(-1)


class LeanDagContributionNetwork(nn.Module):
    """Goal-conditioned DAG network for Lean expression graphs.

    Expected graph convention:
    - each node represents a Lean expression or shared sub-expression
    - edges are directed child -> parent so sub-expression information flows upward
    - a goal node is identified by ``goal_index``

    The model returns a contribution probability for every node, indicating how
    strongly that premise/sub-expression correlates with the selected goal.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_message_passing_steps: int = 4,
        token_vocab_size: int = 0,
        token_dim: int = 64,
        node_dense_dim: int = 0,
        num_node_types: int = 0,
        node_type_dim: int = 32,
        edge_dense_dim: int = 0,
        num_edge_types: int = 0,
        edge_type_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_encoder = LeanExpressionEncoder(
            hidden_dim=hidden_dim,
            token_vocab_size=token_vocab_size,
            token_dim=token_dim,
            node_dense_dim=node_dense_dim,
            num_node_types=num_node_types,
            type_dim=node_type_dim,
            dropout=dropout,
        )
        self.edge_encoder = EdgeEncoder(
            hidden_dim=hidden_dim,
            edge_dense_dim=edge_dense_dim,
            num_edge_types=num_edge_types,
            edge_type_dim=edge_type_dim,
            dropout=dropout,
        )
        self.layers = nn.ModuleList(
            [DagMessagePassingLayer(hidden_dim, dropout) for _ in range(num_message_passing_steps)]
        )
        self.scorer = GoalConditionedScorer(hidden_dim, dropout)

    def encode(self, batch: LeanDagBatch) -> tuple[Tensor, Tensor]:
        node_states = self.node_encoder(batch)
        edge_states = self.edge_encoder(batch)
        for layer in self.layers:
            node_states = layer(node_states, batch.edge_index, edge_states)
        return node_states, edge_states

    def forward(self, batch: LeanDagBatch) -> dict[str, Tensor]:
        node_states, edge_states = self.encode(batch)
        goal_state = node_states[batch.goal_index]
        logits = self.scorer(node_states, goal_state)
        probabilities = torch.sigmoid(logits)

        if batch.node_mask is not None:
            probabilities = probabilities * batch.node_mask.float()

        return {
            "logits": logits,
            "probabilities": probabilities,
            "node_embeddings": node_states,
            "edge_embeddings": edge_states,
            "goal_embedding": goal_state,
        }

    def contribution_loss(
        self,
        batch: LeanDagBatch,
        pos_weight: Optional[Tensor] = None,
    ) -> Tensor:
        if batch.contribution_targets is None:
            raise ValueError("contribution_targets must be provided for training.")

        outputs = self.forward(batch)
        targets = batch.contribution_targets.float()
        logits = outputs["logits"]

        if batch.node_mask is not None:
            mask = batch.node_mask.bool()
            logits = logits[mask]
            targets = targets[mask]

        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)

    @torch.no_grad()
    def predict_contributions(self, batch: LeanDagBatch) -> Tensor:
        return self.forward(batch)["probabilities"]

    @torch.no_grad()
    def premise_goal_correlation(self, batch: LeanDagBatch, premise_index: int | Tensor) -> Tensor:
        outputs = self.forward(batch)
        return outputs["probabilities"][premise_index]


def build_example_lean_dag_batch(device: Optional[torch.device] = None) -> LeanDagBatch:
    """Build a tiny DAG with shared sub-expressions for smoke testing.

    Node layout:
    0: x
    1: y
    2: add(x, y)
    3: mul(add(x, y), y)
    4: goal := eq(mul(add(x, y), y), y)

    Shared sub-expression behavior comes from node 2 being reused by node 3.
    Edges follow the child -> parent convention used by the network.
    """

    device = device or torch.device("cpu")
    edge_index = torch.tensor(
        [
            [0, 1, 2, 1, 3, 1],
            [2, 2, 3, 3, 4, 4],
        ],
        dtype=torch.long,
        device=device,
    )

    node_type_ids = torch.tensor([0, 0, 1, 2, 3], dtype=torch.long, device=device)
    node_dense_features = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=torch.float,
        device=device,
    )

    edge_type_ids = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long, device=device)
    edge_dense_features = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=torch.float,
        device=device,
    )

    contribution_targets = torch.tensor(
        [0.15, 0.55, 0.9, 0.95, 1.0],
        dtype=torch.float,
        device=device,
    )

    return LeanDagBatch(
        edge_index=edge_index,
        goal_index=torch.tensor(4, dtype=torch.long, device=device),
        node_dense_features=node_dense_features,
        node_type_ids=node_type_ids,
        edge_dense_features=edge_dense_features,
        edge_type_ids=edge_type_ids,
        contribution_targets=contribution_targets,
    )


def training_example(device: Optional[torch.device] = None) -> dict[str, Tensor]:
    """Run a minimal optimization loop on a toy Lean-expression DAG batch."""

    device = device or torch.device("cpu")
    batch = build_example_lean_dag_batch(device=device)
    model = LeanDagContributionNetwork(
        hidden_dim=64,
        num_message_passing_steps=3,
        node_dense_dim=3,
        num_node_types=4,
        edge_dense_dim=2,
        num_edge_types=3,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for _ in range(200):
        optimizer.zero_grad()
        loss = model.contribution_loss(batch)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        outputs = model(batch)

    return {
        "loss": loss.detach(),
        "probabilities": outputs["probabilities"],
        "goal_embedding": outputs["goal_embedding"],
        "node_embeddings": outputs["node_embeddings"],
        "edge_embeddings": outputs["edge_embeddings"],
    }


def load_raw_lean_json_dataset(json_path: str | Path) -> list[dict]:
    path = Path(json_path)
    with path.open() as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Expected the raw dataset JSON to be a list of examples.")
    return data


def dag_batch_to_dict(
    batch: LeanDagBatch,
    metadata: Optional[dict] = None,
) -> dict[str, object]:
    edge_pairs = batch.edge_index.detach().cpu().t().tolist()
    nodes = []
    for node_index in range(batch.num_nodes):
        node_payload = {
            "id": node_index,
            "label": (
                batch.node_labels[node_index]
                if batch.node_labels is not None and node_index < len(batch.node_labels)
                else None
            ),
            "is_goal": node_index == int(batch.goal_index),
        }
        if batch.node_type_ids is not None:
            node_payload["type_id"] = int(batch.node_type_ids[node_index].item())
        if batch.node_dense_features is not None:
            node_payload["dense_features"] = batch.node_dense_features[node_index].detach().cpu().tolist()
        if batch.contribution_targets is not None:
            node_payload["contribution_target"] = float(batch.contribution_targets[node_index].item())
        nodes.append(node_payload)

    edges = []
    for edge_index, (child_index, parent_index) in enumerate(edge_pairs):
        edge_payload = {
            "id": edge_index,
            "child": child_index,
            "parent": parent_index,
        }
        if batch.edge_type_ids is not None:
            edge_payload["type_id"] = int(batch.edge_type_ids[edge_index].item())
        if batch.edge_dense_features is not None:
            edge_payload["dense_features"] = batch.edge_dense_features[edge_index].detach().cpu().tolist()
        edges.append(edge_payload)

    return {
        "metadata": metadata or {},
        "goal_index": int(batch.goal_index),
        "num_nodes": batch.num_nodes,
        "num_edges": batch.num_edges,
        "nodes": nodes,
        "edges": edges,
        "tensor_data": {
            "edge_index": _tensor_to_serializable(batch.edge_index),
            "goal_index": int(batch.goal_index),
            "node_dense_features": _tensor_to_serializable(batch.node_dense_features),
            "node_type_ids": _tensor_to_serializable(batch.node_type_ids),
            "node_token_ids": _tensor_to_serializable(batch.node_token_ids),
            "node_token_offsets": _tensor_to_serializable(batch.node_token_offsets),
            "edge_dense_features": _tensor_to_serializable(batch.edge_dense_features),
            "edge_type_ids": _tensor_to_serializable(batch.edge_type_ids),
            "contribution_targets": _tensor_to_serializable(batch.contribution_targets),
            "node_mask": _tensor_to_serializable(batch.node_mask),
            "node_labels": batch.node_labels,
        },
    }


def save_dag_batch(
    batch: LeanDagBatch,
    output_path: str | Path,
    metadata: Optional[dict] = None,
) -> Path:
    path = Path(output_path)
    ensure_directory(path.parent)
    path.write_text(json.dumps(dag_batch_to_dict(batch, metadata=metadata), indent=2), encoding="utf-8")
    return path


def load_dag_batch(
    dag_path: str | Path,
    device: Optional[torch.device] = None,
) -> tuple[LeanDagBatch, dict]:
    device = device or torch.device("cpu")
    payload = json.loads(Path(dag_path).read_text(encoding="utf-8"))
    tensor_data = payload["tensor_data"]
    batch = LeanDagBatch(
        edge_index=_tensor_from_serializable(
            tensor_data["edge_index"], dtype=torch.long, device=device
        ),
        goal_index=torch.tensor(tensor_data["goal_index"], dtype=torch.long, device=device),
        node_dense_features=_tensor_from_serializable(
            tensor_data["node_dense_features"], dtype=torch.float, device=device
        ),
        node_type_ids=_tensor_from_serializable(
            tensor_data["node_type_ids"], dtype=torch.long, device=device
        ),
        node_token_ids=_tensor_from_serializable(
            tensor_data["node_token_ids"], dtype=torch.long, device=device
        ),
        node_token_offsets=_tensor_from_serializable(
            tensor_data["node_token_offsets"], dtype=torch.long, device=device
        ),
        edge_dense_features=_tensor_from_serializable(
            tensor_data["edge_dense_features"], dtype=torch.float, device=device
        ),
        edge_type_ids=_tensor_from_serializable(
            tensor_data["edge_type_ids"], dtype=torch.long, device=device
        ),
        contribution_targets=_tensor_from_serializable(
            tensor_data["contribution_targets"], dtype=torch.float, device=device
        ),
        node_mask=_tensor_from_serializable(
            tensor_data["node_mask"], dtype=torch.bool, device=device
        ),
        node_labels=tensor_data.get("node_labels"),
    )
    return batch, payload


def export_raw_json_to_dag_dataset(
    json_path: str | Path,
    output_dir: str | Path,
    *,
    limit: Optional[int] = None,
    vocab_min_freq: int = 2,
    vocab_max_size: int = 4096,
    device: Optional[torch.device] = None,
) -> dict[str, object]:
    device = device or torch.device("cpu")
    examples = load_raw_lean_json_dataset(json_path)
    token_vocab = build_token_vocabulary(
        examples,
        min_freq=vocab_min_freq,
        max_size=vocab_max_size,
    )
    dataset_dir = ensure_directory(output_dir)
    dag_files: list[str] = []
    export_count = min(limit, len(examples)) if limit is not None else len(examples)

    for index in range(export_count):
        example = examples[index]
        batch = example_to_lowdim_dag_batch(example, token_vocab=token_vocab, device=device)
        dag_path = save_dag_batch(
            batch,
            dataset_dir / f"dag_{index:06d}.json",
            metadata={
                "example_index": index,
                "full_name": example.get("full_name"),
                "state": example.get("state"),
                "target_state": example.get("target_state"),
                "tactic": example.get("tactic"),
                "source_json_path": str(json_path),
            },
        )
        dag_files.append(str(dag_path))

    manifest = {
        "source_json_path": str(json_path),
        "num_graphs": export_count,
        "token_vocab": token_vocab,
        "vocab_min_freq": vocab_min_freq,
        "vocab_max_size": vocab_max_size,
        "dag_files": [Path(path).name for path in dag_files],
    }
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "dataset_dir": str(dataset_dir),
        "manifest_path": str(manifest_path),
        "num_graphs": export_count,
        "token_vocab": token_vocab,
        "dag_files": dag_files,
    }


class SavedDagDataset(Dataset):
    def __init__(
        self,
        dag_dir: str | Path,
        device: Optional[torch.device] = None,
    ) -> None:
        self.dag_dir = Path(dag_dir)
        manifest_path = self.dag_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Saved DAG dataset manifest not found: {manifest_path}")

        self.device = device or torch.device("cpu")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dag_file_names = self.manifest.get("dag_files", [])
        if dag_file_names:
            self.dag_paths = [self.dag_dir / name for name in dag_file_names]
        else:
            self.dag_paths = sorted(path for path in self.dag_dir.glob("dag_*.json"))
        self.token_vocab = self.manifest.get("token_vocab", {})

    def __len__(self) -> int:
        return len(self.dag_paths)

    def __getitem__(self, index: int) -> LeanDagBatch:
        batch, _ = load_dag_batch(self.dag_paths[index], device=self.device)
        return batch


def example_to_lowdim_dag_batch(
    example: dict,
    token_vocab: dict[str, int],
    device: Optional[torch.device] = None,
) -> LeanDagBatch:
    """Convert one raw `test.json` example into a heuristic expression DAG batch.

    The raw dataset only stores proof-state text, so we build a proxy graph from
    full premises, tactic text, and the goal expression. Shared descendants are
    expression/sub-expression nodes rather than token nodes.
    """

    device = device or torch.device("cpu")
    state_text = example.get("state", "")
    target_state_text = example.get("target_state", "")
    tactic_text = _strip_html_tags(example.get("tactic", ""))

    premises, state_goal = split_state_and_goal(state_text)
    _, target_goal = split_state_and_goal(target_state_text)
    goal_text = target_goal or state_goal

    node_labels: list[str] = []
    node_texts: list[str] = []
    node_type_ids: list[int] = []
    contribution_targets: list[float] = []
    edges: list[tuple[int, int, int]] = []
    edge_keys: set[tuple[int, int, int]] = set()
    expression_node_index: dict[str, int] = {}

    def add_edge(child_index: int, parent_index: int, edge_type: int) -> None:
        edge_key = (child_index, parent_index, edge_type)
        if edge_key not in edge_keys:
            edge_keys.add(edge_key)
            edges.append(edge_key)

    def add_root_node(label: str, expression_text: str, node_type: int, target: float) -> int:
        node_labels.append(label)
        node_texts.append(normalize_expression_text(expression_text))
        node_type_ids.append(node_type)
        contribution_targets.append(target)
        return len(node_texts) - 1

    def get_expression_node(expression_text: str) -> int:
        canonical = strip_matching_outer_delimiters(expression_text)
        if canonical not in expression_node_index:
            expression_node_index[canonical] = len(node_texts)
            node_labels.append(f"expr: {canonical}")
            node_texts.append(canonical)
            node_type_ids.append(0)
            contribution_targets.append(0.0)
        return expression_node_index[canonical]

    def attach_expression_tree(
        root_index: int,
        root_text: str,
        edge_type: int,
        *,
        premise_mode: bool = False,
    ) -> None:
        for child_text, parent_text in collect_expression_descendants(
            root_text,
            premise_mode=premise_mode,
        ):
            child_index = get_expression_node(child_text)
            if normalize_expression_text(parent_text) == normalize_expression_text(root_text):
                parent_index = root_index
            else:
                parent_index = get_expression_node(parent_text)
            add_edge(child_index, parent_index, edge_type)

    goal_tokens = set(tokenize_lean_text(goal_text))
    tactic_tokens = set(tokenize_lean_text(tactic_text))

    for premise in premises:
        tokens = tokenize_lean_text(premise)
        premise_index = add_root_node(
            label=f"premise: {normalize_expression_text(premise)}",
            expression_text=premise,
            node_type=1,
            target=0.0,
        )
        premise_token_set = set(tokens)
        target = 0.7 * overlap_score(premise_token_set,  ) + 0.3 * overlap_score(
            premise_token_set, tactic_tokens
        )
        contribution_targets[premise_index] = min(1.0, target)
        attach_expression_tree(premise_index, premise, edge_type=0, premise_mode=True)

    tactic_index = add_root_node(
        label=f"tactic: {normalize_expression_text(tactic_text)}",
        expression_text=tactic_text,
        node_type=2,
        target=0.5,
    )
    attach_expression_tree(tactic_index, tactic_text, edge_type=1)

    goal_index = add_root_node(
        label=f"goal: {normalize_expression_text(goal_text)}",
        expression_text=goal_text,
        node_type=3,
        target=1.0,
    )
    attach_expression_tree(goal_index, goal_text, edge_type=2)

    for premise_index in range(len(premises)):
        add_edge(premise_index, goal_index, 3)
    add_edge(tactic_index, goal_index, 4)

    edge_index = torch.tensor(
        [
            [child for child, _, _ in edges],
            [parent for _, parent, _ in edges],
        ],
        dtype=torch.long,
        device=device,
    )
    edge_type_ids = torch.tensor([edge_type for _, _, edge_type in edges], dtype=torch.long, device=device)

    edge_dense_features = []
    all_node_tokens = [tokenize_lean_text(text) for text in node_texts]
    for child, parent, edge_type in edges:
        child_tokens = set(all_node_tokens[child])
        parent_tokens = set(all_node_tokens[parent])
        edge_dense_features.append(
            [
                float(edge_type),
                overlap_score(child_tokens, parent_tokens),
            ]
        )

    node_dense_features = []
    flattened_token_ids: list[int] = []
    offsets = [0]
    for index, tokens in enumerate(all_node_tokens):
        token_set = set(tokens)
        dense_features = [
            float(len(tokens)),
            float(len(token_set)),
            overlap_score(token_set, goal_tokens),
            overlap_score(token_set, tactic_tokens),
            float(index == goal_index),
        ]
        node_dense_features.append(dense_features)
        token_sequence = tokens or ["<unk>"]
        for token in token_sequence:
            flattened_token_ids.append(token_vocab.get(token, 0))
        offsets.append(len(flattened_token_ids))

    node_token_ids = torch.tensor(flattened_token_ids, dtype=torch.long, device=device)
    node_token_offsets = torch.tensor(offsets[:-1], dtype=torch.long, device=device)

    return LeanDagBatch(
        edge_index=edge_index,
        goal_index=torch.tensor(goal_index, dtype=torch.long, device=device),
        node_dense_features=torch.tensor(node_dense_features, dtype=torch.float, device=device),
        node_type_ids=torch.tensor(node_type_ids, dtype=torch.long, device=device),
        node_token_ids=node_token_ids,
        node_token_offsets=node_token_offsets,
        edge_dense_features=torch.tensor(edge_dense_features, dtype=torch.float, device=device),
        edge_type_ids=edge_type_ids,
        contribution_targets=torch.tensor(contribution_targets, dtype=torch.float, device=device),
        node_mask=torch.ones(len(all_node_tokens), dtype=torch.bool, device=device),
        node_labels=node_labels,
    )


class RawLeanDagDataset(Dataset):
    """Dataset wrapper over the raw `test.json` file using the low-dim DAG adapter."""

    def __init__(
        self,
        json_path: str | Path,
        token_vocab: Optional[dict[str, int]] = None,
        vocab_min_freq: int = 2,
        vocab_max_size: int = 4096,
        device: Optional[torch.device] = None,
    ) -> None:
        self.examples = load_raw_lean_json_dataset(json_path)
        self.device = device or torch.device("cpu")
        self.token_vocab = token_vocab or build_token_vocabulary(
            self.examples,
            min_freq=vocab_min_freq,
            max_size=vocab_max_size,
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> LeanDagBatch:
        return example_to_lowdim_dag_batch(
            self.examples[index],
            token_vocab=self.token_vocab,
            device=self.device,
        )


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def append_jsonl(log_path: str | Path, payload: dict) -> None:
    path = Path(log_path)
    ensure_directory(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def save_model_checkpoint(
    model: LeanDagContributionNetwork,
    output_dir: str | Path,
    epoch: int,
    step: int,
    token_vocab: Optional[dict[str, int]] = None,
    extra_metadata: Optional[dict] = None,
) -> Path:
    directory = ensure_directory(output_dir)
    checkpoint_path = directory / f"lean_dag_gnn_epoch_{epoch:03d}_step_{step:05d}.pt"
    payload = {
        "epoch": epoch,
        "step": step,
        "model_state_dict": model.state_dict(),
        "token_vocab": token_vocab,
        "metadata": extra_metadata or {},
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def save_trained_model(
    model: LeanDagContributionNetwork,
    output_path: str | Path,
    token_vocab: Optional[dict[str, int]] = None,
    config: Optional[dict] = None,
    metadata: Optional[dict] = None,
) -> Path:
    path = Path(output_path)
    ensure_directory(path.parent)
    payload = {
        "model_state_dict": model.state_dict(),
        "token_vocab": token_vocab or {},
        "config": config or {},
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return path


def load_trained_model(
    model_path: str | Path,
    device: Optional[torch.device] = None,
) -> tuple[LeanDagContributionNetwork, dict]:
    device = device or torch.device("cpu")
    payload = torch.load(Path(model_path), map_location=device)
    config = payload.get("config", {})
    model = LeanDagContributionNetwork(**config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def render_ascii_loss_curve(losses: list[float], width: int = 48, height: int = 10) -> str:
    if not losses:
        return "No loss values recorded."

    width = max(2, width)
    height = max(2, height)
    if len(losses) > width:
        stride = (len(losses) - 1) / (width - 1)
        sampled = [losses[round(index * stride)] for index in range(width)]
    else:
        sampled = list(losses)
        while len(sampled) < width:
            sampled.append(sampled[-1])

    min_loss = min(sampled)
    max_loss = max(sampled)
    span = max(max_loss - min_loss, 1e-8)
    canvas = [[" " for _ in range(width)] for _ in range(height)]

    for x, loss in enumerate(sampled):
        normalized = (loss - min_loss) / span
        y = height - 1 - int(round(normalized * (height - 1)))
        canvas[y][x] = "*"

    rows = ["".join(row) for row in canvas]
    rows.append(f"min={min_loss:.4f} max={max_loss:.4f}")
    return "\n".join(rows)


def save_loss_plot(losses: list[float], output_path: str | Path) -> Optional[Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    path = Path(output_path)
    ensure_directory(path.parent)
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(losses) + 1), losses, linewidth=2)
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("Lean DAG GNN Training Loss")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def save_contribution_bar_plot(
    labels: list[str],
    probabilities: Tensor,
    output_path: str | Path,
    top_k: int = 12,
) -> Optional[Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    if not labels:
        return None

    scores = probabilities.detach().cpu().tolist()
    pairs = sorted(zip(labels, scores), key=lambda item: item[1], reverse=True)[:top_k]
    if not pairs:
        return None

    plot_labels = [label if len(label) <= 48 else label[:45] + "..." for label, _ in pairs]
    plot_scores = [score for _, score in pairs]
    path = Path(output_path)
    ensure_directory(path.parent)

    plt.figure(figsize=(10, 5))
    plt.barh(range(len(plot_labels)), plot_scores)
    plt.yticks(range(len(plot_labels)), plot_labels)
    plt.gca().invert_yaxis()
    plt.xlabel("Predicted contribution probability")
    plt.title("Top premise/goal contribution scores")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def train_on_raw_test_json(
    json_path: str | Path,
    limit: int = 128,
    epochs: int = 3,
    device: Optional[torch.device] = None,
    run_name: str = "default_run",
    artifacts_dir: str | Path = "artifacts/gnn_runs",
    checkpoint_every: int = 50,
) -> dict[str, object]:
    """Train on the raw dataset using heuristic graph construction and soft labels."""
    return train_on_dag_dataset(
        dataset=RawLeanDagDataset(json_path=json_path, device=device or torch.device("cpu")),
        dataset_name=str(json_path),
        epochs=epochs,
        limit=limit,
        device=device,
        run_name=run_name,
        artifacts_dir=artifacts_dir,
        checkpoint_every=checkpoint_every,
    )


def train_on_saved_dag_dataset(
    dag_dir: str | Path,
    limit: int = 128,
    epochs: int = 3,
    device: Optional[torch.device] = None,
    run_name: str = "default_run",
    artifacts_dir: str | Path = "artifacts/gnn_runs",
    checkpoint_every: int = 50,
) -> dict[str, object]:
    return train_on_dag_dataset(
        dataset=SavedDagDataset(dag_dir=dag_dir, device=device or torch.device("cpu")),
        dataset_name=str(dag_dir),
        epochs=epochs,
        limit=limit,
        device=device,
        run_name=run_name,
        artifacts_dir=artifacts_dir,
        checkpoint_every=checkpoint_every,
    )


def train_on_dag_dataset(
    dataset: Dataset,
    dataset_name: str,
    *,
    limit: int = 128,
    epochs: int = 3,
    device: Optional[torch.device] = None,
    run_name: str = "default_run",
    artifacts_dir: str | Path = "artifacts/gnn_runs",
    checkpoint_every: int = 50,
) -> dict[str, object]:
    device = device or torch.device("cpu")
    if len(dataset) == 0:
        raise ValueError("Cannot train on an empty DAG dataset.")

    token_vocab = getattr(dataset, "token_vocab", {}) or {}
    sample_batch = dataset[0]
    token_vocab_size = max(token_vocab.values(), default=0) + 1
    if sample_batch.node_token_ids is not None and sample_batch.node_token_ids.numel() > 0:
        token_vocab_size = max(
            token_vocab_size,
            int(sample_batch.node_token_ids.max().item()) + 1,
        )

    num_node_types = 0
    if sample_batch.node_type_ids is not None and sample_batch.node_type_ids.numel() > 0:
        num_node_types = int(sample_batch.node_type_ids.max().item()) + 1

    num_edge_types = 0
    if sample_batch.edge_type_ids is not None and sample_batch.edge_type_ids.numel() > 0:
        num_edge_types = int(sample_batch.edge_type_ids.max().item()) + 1

    node_dense_dim = (
        int(sample_batch.node_dense_features.size(-1))
        if sample_batch.node_dense_features is not None
        else 0
    )
    edge_dense_dim = (
        int(sample_batch.edge_dense_features.size(-1))
        if sample_batch.edge_dense_features is not None
        else 0
    )

    model_config = {
        "hidden_dim": 96,
        "num_message_passing_steps": 4,
        "token_vocab_size": token_vocab_size,
        "token_dim": 48,
        "node_dense_dim": node_dense_dim,
        "num_node_types": num_node_types,
        "node_type_dim": 16,
        "edge_dense_dim": edge_dense_dim,
        "num_edge_types": num_edge_types,
        "edge_type_dim": 12,
        "dropout": 0.1,
    }
    model = LeanDagContributionNetwork(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    run_dir = ensure_directory(Path(artifacts_dir) / run_name)
    checkpoints_dir = ensure_directory(run_dir / "checkpoints")
    dags_dir = ensure_directory(run_dir / "dags")
    visualizations_dir = ensure_directory(run_dir / "visualizations")
    log_path = run_dir / "training_log.jsonl"

    train_count = min(limit, len(dataset))
    last_loss = torch.tensor(0.0, device=device)
    loss_history: list[float] = []
    saved_checkpoints: list[str] = []
    global_step = 0
    model.train()
    for epoch in range(1, epochs + 1):
        for index in range(train_count):
            batch = dataset[index]
            optimizer.zero_grad()
            loss = model.contribution_loss(batch)
            loss.backward()
            optimizer.step()
            last_loss = loss.detach()
            global_step += 1
            loss_value = float(last_loss)
            loss_history.append(loss_value)
            log_record = {
                "epoch": epoch,
                "step": global_step,
                "example_index": index,
                "loss": loss_value,
            }
            append_jsonl(log_path, log_record)

            if global_step % checkpoint_every == 0:
                checkpoint_path = save_model_checkpoint(
                    model=model,
                    output_dir=checkpoints_dir,
                    epoch=epoch,
                    step=global_step,
                    token_vocab=token_vocab,
                    extra_metadata={
                        "dataset_name": dataset_name,
                        "run_name": run_name,
                    },
                )
                saved_checkpoints.append(str(checkpoint_path))

    model.eval()
    sample_dag_path = save_dag_batch(
        sample_batch,
        dags_dir / "sample_dag.json",
        metadata={
            "example_index": 0,
            "dataset_name": dataset_name,
            "run_name": run_name,
        },
    )
    with torch.no_grad():
        sample_outputs = model(sample_batch)

    final_checkpoint = save_model_checkpoint(
        model=model,
        output_dir=checkpoints_dir,
        epoch=epochs,
        step=global_step,
        token_vocab=token_vocab,
        extra_metadata={
            "dataset_name": dataset_name,
            "run_name": run_name,
            "final_loss": float(last_loss),
        },
    )
    saved_checkpoints.append(str(final_checkpoint))

    final_model_path = save_trained_model(
        model=model,
        output_path=run_dir / "final_model.pt",
        token_vocab=token_vocab,
        config=model_config,
        metadata={
            "dataset_name": dataset_name,
            "run_name": run_name,
            "epochs": epochs,
            "trained_examples": train_count,
            "final_loss": float(last_loss),
        },
    )

    loss_curve_text = render_ascii_loss_curve(loss_history)
    loss_curve_path = run_dir / "loss_curve.txt"
    loss_curve_path.write_text(loss_curve_text, encoding="utf-8")

    loss_plot_path = save_loss_plot(loss_history, visualizations_dir / "loss_curve.png")
    contribution_plot_path = save_contribution_bar_plot(
        labels=sample_batch.node_labels or [],
        probabilities=sample_outputs["probabilities"],
        output_path=visualizations_dir / "sample_contributions.png",
    )

    return {
        "model": model,
        "token_vocab": token_vocab,
        "dataset_size": len(dataset),
        "trained_examples": train_count,
        "last_loss": last_loss,
        "loss_history": loss_history,
        "sample_probabilities": sample_outputs["probabilities"],
        "sample_goal_index": sample_batch.goal_index,
        "log_path": str(log_path),
        "run_dir": str(run_dir),
        "checkpoints": saved_checkpoints,
        "final_model_path": str(final_model_path),
        "sample_dag_path": str(sample_dag_path),
        "loss_curve_text_path": str(loss_curve_path),
        "loss_plot_path": str(loss_plot_path) if loss_plot_path is not None else None,
        "contribution_plot_path": (
            str(contribution_plot_path) if contribution_plot_path is not None else None
        ),
    }
