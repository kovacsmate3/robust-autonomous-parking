"""A seeded CPU behavioral-cloning baseline, with scenario-separated validation."""

import json
import pickle
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from autonomous_parking.data.demonstrations import (
    VISUAL_KEYS,
    flatten_observation,
    json_value,
    scenario_hash,
)
from autonomous_parking.evaluation.human_baseline import write_csv


def observation_contract(config: dict) -> dict:
    """Scene density, start pose and duration may vary; sensing/control must match."""
    ignored = VISUAL_KEYS | {"vehicles_count", "collection_start", "duration"}
    return json_value({key: value for key, value in config.items() if key not in ignored})


class BCPolicy(nn.Module):
    def __init__(self, layout: list[dict], mean: np.ndarray, scale: np.ndarray):
        super().__init__()
        self.layout = layout
        self.metadata = {}
        size = sum(item["size"] for item in layout)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.network = nn.Sequential(
            nn.Linear(size, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network((observation - self.mean) / self.scale)

    def predict(self, observation: dict) -> np.ndarray:
        vector = flatten_observation(observation, self.layout)
        with torch.inference_mode():
            action = self(torch.from_numpy(vector)).numpy().astype(np.float32)
        if not np.isfinite(action).all():
            raise ValueError("policy produced a nonfinite action")
        return action


def train_bc(
    episodes: list[dict],
    *,
    epochs: int = 100,
    seed: int = 42,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    validation_fraction: float = 0.2,
    allow_synthetic: bool = False,
) -> tuple[BCPolicy, list[dict]]:
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    selected = [
        e
        for e in episodes
        if e["complete"]
        and e["reason"] == "success"
        and e["steps"]
        and (e["header"]["controller"] == "keyboard" or allow_synthetic)
    ]
    if not selected:
        raise ValueError("no complete successful human demonstrations; synthetic data needs opt-in")
    layout = selected[0]["header"]["layout"]
    contract = observation_contract(selected[0]["header"]["config"])
    if any(
        e["header"]["layout"] != layout or observation_contract(e["header"]["config"]) != contract
        for e in selected
    ):
        raise ValueError("demonstrations use incompatible observation/control contracts")
    groups = sorted({scenario_hash(e["header"]["config"], e["header"]["seed"]) for e in selected})
    if len(groups) < 2:
        raise ValueError("at least two distinct successful scenarios are needed for validation")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    count = min(len(groups) - 1, max(1, int(np.ceil(len(groups) * validation_fraction))))
    validation_groups = set(groups[:count])
    observations, actions, validation_mask = [], [], []
    for episode in selected:
        validation = scenario_hash(episode["header"]["config"], episode["header"]["seed"])
        for step in episode["steps"]:
            observations.append(flatten_observation(step["observation"], layout))
            actions.append(step["action"])
            validation_mask.append(validation in validation_groups)
    observations = np.asarray(observations, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    validation_mask = np.asarray(validation_mask, dtype=bool)
    train_x, train_y = observations[~validation_mask], actions[~validation_mask]
    valid_x, valid_y = observations[validation_mask], actions[validation_mask]
    torch.manual_seed(seed)
    policy = BCPolicy(layout, train_x.mean(axis=0), np.maximum(train_x.std(axis=0), 1e-3))
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    train_x, train_y = torch.from_numpy(train_x), torch.from_numpy(train_y)
    valid_x, valid_y = torch.from_numpy(valid_x), torch.from_numpy(valid_y)
    history, best_loss, best_state = [], float("inf"), None
    for epoch in range(epochs + 1):
        if epoch:
            policy.train()
            for indices in np.array_split(
                rng.permutation(len(train_x)), int(np.ceil(len(train_x) / batch_size))
            ):
                prediction = policy(train_x[indices])
                loss = nn.functional.mse_loss(prediction, train_y[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        policy.eval()
        with torch.inference_mode():
            train_loss = float(nn.functional.mse_loss(policy(train_x), train_y))
            validation_loss = float(nn.functional.mse_loss(policy(valid_x), valid_y))
        if not np.isfinite([train_loss, validation_loss]).all():
            raise ValueError("training diverged to a nonfinite loss")
        history.append({"epoch": epoch, "train_mse": train_loss, "validation_mse": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_state = validation_loss, deepcopy(policy.state_dict())
    policy.load_state_dict(best_state)
    policy.metadata = {
        "format_version": 1,
        "method": "behavioral_cloning_mse",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "contract": contract,
        "train_scenarios": sorted(set(groups) - validation_groups),
        "validation_scenarios": sorted(validation_groups),
        "train_samples": len(train_x),
        "validation_samples": len(valid_x),
        "best_validation_mse": best_loss,
        "synthetic_data_allowed": allow_synthetic,
        "source_controllers": sorted({e["header"]["controller"] for e in selected}),
        "source_episodes": [e["path"] for e in selected],
    }
    return policy, history


def save_policy(policy: BCPolicy, output: Path, history: list[dict]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        torch.save(
            {
                "format_version": 1,
                "layout": policy.layout,
                "state_dict": policy.state_dict(),
                "metadata": policy.metadata,
            },
            file,
        )
    write_csv(output.with_suffix(".training.csv"), history)
    output.with_suffix(".training.json").write_text(
        json.dumps(policy.metadata, indent=2), encoding="utf-8"
    )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for key in ("train_mse", "validation_mse"):
        axis.plot([row["epoch"] for row in history], [row[key] for row in history], label=key)
    axis.set(xlabel="Epoch", ylabel="Action MSE", title="Behavioral cloning: held-out scenarios")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.savefig(output.with_suffix(".training.png"), dpi=160)


def load_policy(path: Path) -> BCPolicy:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError("invalid BC checkpoint file") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("unsupported BC checkpoint format")
    layout, state, metadata = (checkpoint.get(key) for key in ("layout", "state_dict", "metadata"))
    if (
        not isinstance(layout, list)
        or not layout
        or not isinstance(state, dict)
        or not isinstance(metadata, dict)
    ):
        raise ValueError("invalid checkpoint schema")
    keys = []
    for item in layout:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("key"), str)
            or not isinstance(item.get("size"), int)
            or not 1 <= item["size"] <= 1024
        ):
            raise ValueError("invalid checkpoint observation layout")
        keys.append(item["key"])
    if len(set(keys)) != len(keys) or sum(item["size"] for item in layout) > 4096:
        raise ValueError("invalid checkpoint input dimensions")
    if not {"contract", "train_scenarios", "validation_scenarios"} <= metadata.keys():
        raise ValueError("invalid checkpoint provenance")
    try:
        size = sum(item["size"] for item in layout)
        if state["mean"].shape != (size,) or state["scale"].shape != (size,):
            raise ValueError("checkpoint normalization dimensions do not match observations")
        policy = BCPolicy(layout, state["mean"].numpy(), state["scale"].numpy())
        policy.load_state_dict(state)
    except (KeyError, AttributeError, RuntimeError, TypeError) as error:
        raise ValueError("invalid checkpoint parameters") from error
    policy.metadata = metadata
    policy.eval()
    if (
        not all(torch.isfinite(value).all() for value in state.values())
        or (policy.scale <= 0).any()
    ):
        raise ValueError("invalid checkpoint parameters")
    return policy
