"""Scalar, diagonal and full Platt scaling with the study’s NLL objectives."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset


def fit_temperature_nll(
    calibration_logits: Tensor,
    calibration_labels: Tensor,
    device: torch.device,
    max_iterations: int = 50,
    learning_rate: float = 0.1,
) -> Tuple[Tensor, Dict[str, object]]:
    """Fit one positive scalar T by minimizing CE(logits / T, labels)."""
    logits = calibration_logits.to(device)
    labels = calibration_labels.to(device)
    log_temperature = torch.nn.Parameter(torch.tensor(0.0, device=device))
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=learning_rate,
        max_iter=max_iterations,
        line_search_fn="strong_wolfe",
    )
    initial_nll = float(F.cross_entropy(logits, labels).item())

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        temperature = log_temperature.exp().clamp_min(1e-6)
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = log_temperature.detach().exp().clamp_min(1e-6)
    final_nll = float(F.cross_entropy(logits / temperature, labels).item())
    return temperature.cpu(), {
        "parameterization": "scalar_temperature",
        "objective": "multiclass_nll",
        "regularization": 0.0,
        "initial_calibration_nll": initial_nll,
        "final_calibration_nll": final_nll,
        "temperature": float(temperature.item()),
    }


@torch.no_grad()
def _affine_objective(
    layer: torch.nn.Linear,
    loader: DataLoader,
    device: torch.device,
    identity_regularization: float,
) -> Dict[str, float]:
    total_loss = 0.0
    total_examples = 0
    layer.eval()
    for logits, labels in loader:
        logits = logits.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        total_loss += float(
            F.cross_entropy(layer(logits), labels, reduction="sum").item()
        )
        total_examples += labels.numel()
    if total_examples == 0:
        raise ValueError("cannot fit PS_full on an empty calibration set")
    nll = total_loss / total_examples
    identity = torch.eye(
        layer.in_features, device=layer.weight.device, dtype=layer.weight.dtype
    )
    penalty = float(
        ((layer.weight - identity).square().sum() + layer.bias.square().sum()).item()
    )
    regularization_term = identity_regularization * penalty
    return {
        "calibration_nll": nll,
        "identity_penalty": penalty,
        "regularization_term": regularization_term,
        "objective": nll + regularization_term,
    }


def fit_ps_full_nll(
    calibration_logits: Tensor,
    calibration_labels: Tensor,
    batch_size: int,
    seed: int,
    device: torch.device,
    epochs: int = 40,
    learning_rate: float = 1e-3,
    identity_regularization: float = 1e-3,
    patience: int = 8,
    minimum_delta: float = 1e-5,
    verbose: bool = True,
) -> Tuple[Tensor, Tensor, Dict[str, object]]:
    """Fit z' = z A + b using regularized calibration NLL.

    A is a full C-by-C matrix and b is a C-vector. The identity/zero
    initialization reproduces the uncalibrated logits before optimization.
    The objective is calibration NLL plus an identity-centered ridge penalty:
    lambda * (||A - I||_F^2 + ||b||_2^2). There is no CPAC loss.
    """
    if len(calibration_logits) != len(calibration_labels):
        raise ValueError("calibration logits/labels length mismatch")
    if len(calibration_logits) == 0:
        raise ValueError("cannot fit PS_full on an empty calibration set")
    if identity_regularization < 0.0:
        raise ValueError("PS_full regularization must be nonnegative")
    num_classes = calibration_logits.shape[1]
    dataset = TensorDataset(calibration_logits, calibration_labels)
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    evaluation_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    layer = torch.nn.Linear(num_classes, num_classes, bias=True, device=device)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(num_classes, device=device))
        layer.bias.zero_()
    optimizer = torch.optim.Adam(layer.parameters(), lr=learning_rate)
    identity = torch.eye(num_classes, device=device)
    initial = _affine_objective(
        layer, evaluation_loader, device, identity_regularization
    )
    best_objective = initial["objective"]
    best_state = deepcopy(layer.state_dict())
    epochs_without_improvement = 0
    history = []

    for epoch in range(epochs):
        layer.train()
        for logits, labels in train_loader:
            logits = logits.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            nll = F.cross_entropy(layer(logits), labels)
            penalty = (layer.weight - identity).square().sum() + layer.bias.square().sum()
            objective = nll + identity_regularization * penalty
            objective.backward()
            optimizer.step()

        # Evaluate one fixed end-of-epoch model, rather than averaging losses
        # observed at different parameter values during minibatch updates.
        epoch_metrics = _affine_objective(
            layer, evaluation_loader, device, identity_regularization
        )
        history.append({"epoch": epoch + 1, **epoch_metrics})
        if verbose:
            print(
                f"PS_full epoch {epoch + 1}/{epochs}: "
                f"nll={epoch_metrics['calibration_nll']:.6f}, "
                f"objective={epoch_metrics['objective']:.6f}",
                flush=True,
            )
        if epoch_metrics["objective"] < best_objective - minimum_delta:
            best_objective = epoch_metrics["objective"]
            best_state = deepcopy(layer.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    layer.load_state_dict(best_state)
    final = _affine_objective(
        layer, evaluation_loader, device, identity_regularization
    )
    # The common transform is z @ matrix + bias, whereas nn.Linear computes
    # z @ weight.T + bias.
    matrix = layer.weight.detach().T.contiguous()
    bias = layer.bias.detach()[None, :]
    return matrix, bias, {
        "parameterization": "full_affine",
        "matrix_shape": [num_classes, num_classes],
        "bias_shape": [num_classes],
        "objective_name": "multiclass_nll_plus_identity_l2",
        "identity_regularization": identity_regularization,
        "regularization_formula": "lambda * (||A-I||_F^2 + ||b||_2^2)",
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "initial_calibration_nll": initial["calibration_nll"],
        "initial_identity_penalty": initial["identity_penalty"],
        "initial_regularization_term": initial["regularization_term"],
        "initial_objective": initial["objective"],
        "final_calibration_nll": final["calibration_nll"],
        "final_identity_penalty": final["identity_penalty"],
        "final_regularization_term": final["regularization_term"],
        "final_objective": final["objective"],
        "epochs_completed": len(history),
        "history": history,
    }


@torch.no_grad()
def _diagonal_objective(
    scale: Tensor,
    bias: Tensor,
    loader: DataLoader,
    device: torch.device,
    identity_regularization: float,
) -> Dict[str, float]:
    total_loss = 0.0
    total_examples = 0
    for logits, labels in loader:
        logits = logits.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        output = logits * scale + bias
        total_loss += float(F.cross_entropy(output, labels, reduction="sum").item())
        total_examples += labels.numel()
    if total_examples == 0:
        raise ValueError("cannot fit PS_diagonal on an empty calibration set")
    nll = total_loss / total_examples
    penalty = float(((scale - 1.0).square().sum() + bias.square().sum()).item())
    regularization_term = identity_regularization * penalty
    return {
        "calibration_nll": nll,
        "identity_penalty": penalty,
        "regularization_term": regularization_term,
        "objective": nll + regularization_term,
    }


def fit_ps_diagonal_nll(
    calibration_logits: Tensor,
    calibration_labels: Tensor,
    batch_size: int,
    seed: int,
    device: torch.device,
    epochs: int = 40,
    learning_rate: float = 1e-3,
    identity_regularization: float = 0.1,
    patience: int = 8,
    minimum_delta: float = 1e-5,
    verbose: bool = True,
) -> Tuple[Tensor, Tensor, Dict[str, object]]:
    """Fit z' = z * d + b by regularized multiclass NLL.

    This is a genuinely diagonal affine Platt calibrator. Its objective is
    NLL(z * d + b) + lambda * (||d - 1||_2^2 + ||b||_2^2).
    """
    if len(calibration_logits) != len(calibration_labels):
        raise ValueError("calibration logits/labels length mismatch")
    if len(calibration_logits) == 0:
        raise ValueError("cannot fit PS_diagonal on an empty calibration set")
    if identity_regularization < 0.0:
        raise ValueError("PS_diagonal regularization must be nonnegative")
    num_classes = calibration_logits.shape[1]
    dataset = TensorDataset(calibration_logits, calibration_labels)
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    evaluation_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    scale = torch.nn.Parameter(torch.ones(num_classes, device=device))
    bias = torch.nn.Parameter(torch.zeros(1, num_classes, device=device))
    optimizer = torch.optim.Adam([scale, bias], lr=learning_rate)
    initial = _diagonal_objective(
        scale, bias, evaluation_loader, device, identity_regularization
    )
    best_objective = initial["objective"]
    best_scale = scale.detach().clone()
    best_bias = bias.detach().clone()
    epochs_without_improvement = 0
    history = []

    for epoch in range(epochs):
        for logits, labels in train_loader:
            logits = logits.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = logits * scale + bias
            nll = F.cross_entropy(output, labels)
            penalty = (scale - 1.0).square().sum() + bias.square().sum()
            objective = nll + identity_regularization * penalty
            objective.backward()
            optimizer.step()

        epoch_metrics = _diagonal_objective(
            scale, bias, evaluation_loader, device, identity_regularization
        )
        history.append({"epoch": epoch + 1, **epoch_metrics})
        if verbose:
            print(
                f"PS_diagonal epoch {epoch + 1}/{epochs}: "
                f"nll={epoch_metrics['calibration_nll']:.6f}, "
                f"objective={epoch_metrics['objective']:.6f}",
                flush=True,
            )
        if epoch_metrics["objective"] < best_objective - minimum_delta:
            best_objective = epoch_metrics["objective"]
            best_scale = scale.detach().clone()
            best_bias = bias.detach().clone()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    final = _diagonal_objective(
        best_scale, best_bias, evaluation_loader, device, identity_regularization
    )
    return best_scale, best_bias, {
        "parameterization": "diagonal_affine",
        "scale_shape": [num_classes],
        "bias_shape": [num_classes],
        "objective_name": "multiclass_nll_plus_identity_l2",
        "identity_regularization": identity_regularization,
        "regularization_formula": "lambda * (||d-1||_2^2 + ||b||_2^2)",
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "initial_calibration_nll": initial["calibration_nll"],
        "initial_identity_penalty": initial["identity_penalty"],
        "initial_regularization_term": initial["regularization_term"],
        "initial_objective": initial["objective"],
        "final_calibration_nll": final["calibration_nll"],
        "final_identity_penalty": final["identity_penalty"],
        "final_regularization_term": final["regularization_term"],
        "final_objective": final["objective"],
        "epochs_completed": len(history),
        "history": history,
    }
