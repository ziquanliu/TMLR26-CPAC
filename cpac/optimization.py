"""Alternate conformal threshold updates with gradient steps around a fitted PS anchor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .aps import (
    calibrate_qhat_aligned,
    CalibrationConfig,
    make_loader,
    prediction_mask_and_sizes,
    transform_logits,
)



Parameterization = Literal["scalar", "diagonal", "full"]


@dataclass(frozen=True)
class CPACConfig:
    optimize: bool = True
    lambda_k: float = 0.5
    learning_rate: float = 1e-3
    lambda_nll: float = 1.0
    sampling_power: float = 3.0
    rounds: int = 4
    inner_epochs: int = 10
    regularization: float = 1e-4
    target_family: str = "power"


def _validate_config(config: CPACConfig) -> None:
    if config.target_family != "power":
        raise ValueError("CPAC-allNLL requires the power target")
    if config.lambda_k <= 0 or config.sampling_power <= 0:
        raise ValueError("lambda_k and sampling_power must be positive")
    if config.lambda_nll < 0 or config.regularization < 0:
        raise ValueError("loss weights must be nonnegative")
    if config.optimize and (
        config.learning_rate <= 0 or config.rounds <= 0 or config.inner_epochs <= 0
    ):
        raise ValueError("optimized candidates require positive training settings")


def _validate_anchor(
    parameterization: Parameterization,
    anchor: dict[str, Tensor],
    classes: int,
    device: torch.device,
) -> dict[str, Tensor]:
    if parameterization == "scalar":
        temperature = anchor["temperature"].detach().to(device).reshape(())
        if not torch.isfinite(temperature) or float(temperature) <= 0:
            raise ValueError("scalar PS anchor must be finite and positive")
        return {"temperature": temperature}
    if parameterization == "diagonal":
        scale = anchor["scale"].detach().to(device).reshape(-1)
        bias = anchor["bias"].detach().to(device).reshape(1, -1)
        if scale.shape != (classes,) or bias.shape != (1, classes):
            raise ValueError("PS-diagonal anchor has incompatible shapes")
        if not torch.isfinite(scale).all() or not torch.isfinite(bias).all():
            raise ValueError("PS-diagonal anchor is non-finite")
        return {"scale": scale, "bias": bias}
    matrix = anchor["matrix"].detach().to(device)
    bias = anchor["bias"].detach().to(device).reshape(1, -1)
    if matrix.shape != (classes, classes) or bias.shape != (1, classes):
        raise ValueError("PS-Full anchor has incompatible shapes")
    if not torch.isfinite(matrix).all() or not torch.isfinite(bias).all():
        raise ValueError("PS-Full anchor is non-finite")
    return {"matrix": matrix, "bias": bias}


def _trainable_from_anchor(
    parameterization: Parameterization, anchor: dict[str, Tensor]
) -> dict[str, Tensor]:
    return {key: value.clone().requires_grad_(True) for key, value in anchor.items()}


def _transform(
    logits: Tensor, parameterization: Parameterization, parameters: dict[str, Tensor]
) -> Tensor:
    if parameterization == "scalar":
        return transform_logits(logits, parameters["temperature"], torch.tensor(0.0, device=logits.device))
    if parameterization == "diagonal":
        return transform_logits(logits, parameters["scale"], parameters["bias"])
    return transform_logits(logits, parameters["matrix"], parameters["bias"])


def _regularizer(
    parameters: dict[str, Tensor], anchor: dict[str, Tensor], weight: float
) -> Tensor:
    return weight * sum(
        (parameters[key] - anchor[key]).square().sum() for key in parameters
    )


def within_set_expected_sampled_probability(
    output: Tensor,
    set_mask: Tensor,
    sampling_power: float,
) -> Tensor:
    """Return the expected within-set probability of a draw from the powered sampler."""
    if output.ndim != 2 or set_mask.shape != output.shape:
        raise ValueError("output and set_mask must have the same two-dimensional shape")
    if set_mask.dtype != torch.bool:
        raise ValueError("set_mask must be boolean")
    if not bool(set_mask.any(dim=1).all()):
        raise ValueError("every conformal prediction set must be nonempty")
    if sampling_power <= 0:
        raise ValueError("sampling_power must be positive")

    within_set_probability = output.masked_fill(~set_mask, -torch.inf).softmax(dim=1)
    powered_probability = within_set_probability.pow(sampling_power)
    sampling_probability = powered_probability / powered_probability.sum(
        dim=1, keepdim=True
    ).clamp_min(torch.finfo(output.dtype).tiny)
    return (sampling_probability * within_set_probability).sum(dim=1)


def objective_terms(
    output: Tensor,
    labels: Tensor,
    set_mask: Tensor,
    sizes: Tensor,
    parameters: dict[str, Tensor],
    anchor: dict[str, Tensor],
    config: CPACConfig,
) -> dict[str, Tensor]:
    """Return an all-size gap plus NLL over every labeled fitting example."""
    expected_probability = within_set_expected_sampled_probability(
        output, set_mask, config.sampling_power
    )
    target = sizes.to(output.dtype).pow(-config.lambda_k)
    gap_loss = (target - expected_probability).square().mean()
    full_sample_nll = F.cross_entropy(output, labels)
    regularizer = _regularizer(parameters, anchor, config.regularization)
    return {
        "expected_probability": expected_probability,
        "target": target,
        "gap_loss": gap_loss,
        "full_sample_nll": full_sample_nll,
        "regularizer": regularizer,
    }


def fit_cpac(
    calibration_logits: Tensor,
    calibration_labels: Tensor,
    batch_size: int,
    seed: int,
    conformal: CalibrationConfig,
    config: CPACConfig,
    device: torch.device,
    parameterization: Parameterization,
    anchor_parameters: dict[str, Tensor],
    verbose: bool = True,
) -> Tuple[dict[str, Tensor], float, list]:
    """Fit a matched CPAC parameterization around its corresponding PS anchor."""
    _validate_config(config)
    if parameterization not in ("scalar", "diagonal", "full"):
        raise ValueError(f"unsupported CPAC parameterization: {parameterization}")
    if len(calibration_logits) != len(calibration_labels) or not len(calibration_labels):
        raise ValueError("CPAC-allNLL requires nonempty aligned logits and labels")
    classes = calibration_logits.shape[1]
    anchor = _validate_anchor(parameterization, anchor_parameters, classes, device)
    parameters = _trainable_from_anchor(parameterization, anchor)
    calibration_loader = make_loader(
        calibration_logits, calibration_labels, batch_size, False, seed
    )
    training_loader = make_loader(
        calibration_logits, calibration_labels, batch_size, True, seed + 1
    )

    if not config.optimize:
        qhat = calibrate_qhat_aligned(
            calibration_loader,
            parameters.get("temperature", parameters.get("scale", parameters.get("matrix"))),
            parameters.get("bias", torch.tensor(0.0, device=device)),
            conformal,
            device,
        )
        return (
            {key: value.detach() for key, value in parameters.items()},
            float(qhat),
            [{
                "round": 0,
                "candidate_kind": f"ps_{parameterization}_anchor_noop",
                "qhat": float(qhat),
                "squared_distance_from_anchor": 0.0,
            }],
        )

    history = []
    qhat = float("nan")
    for round_index in range(config.rounds):
        matrix = parameters.get("temperature", parameters.get("scale", parameters.get("matrix")))
        bias = parameters.get("bias", torch.tensor(0.0, device=device))
        qhat = calibrate_qhat_aligned(
            calibration_loader, matrix, bias, conformal, device
        )
        optimizer = torch.optim.SGD(list(parameters.values()), lr=config.learning_rate)
        values = None
        for _ in range(config.inner_epochs):
            for logits, labels in training_loader:
                logits = logits.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                output = _transform(logits, parameterization, parameters)
                with torch.no_grad():
                    probabilities = output.softmax(dim=1)
                    set_mask, sizes, _ = prediction_mask_and_sizes(
                        probabilities, qhat, conformal
                    )
                terms = objective_terms(
                    output, labels, set_mask, sizes, parameters, anchor, config
                )
                loss = (
                    terms["gap_loss"]
                    + config.lambda_nll * terms["full_sample_nll"]
                    + terms["regularizer"]
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite CPAC-allNLL objective")
                loss.backward()
                optimizer.step()
                if parameterization == "scalar":
                    with torch.no_grad():
                        parameters["temperature"].clamp_(min=1e-6)
                values = {
                    "loss": float(loss.detach()),
                    "gap_loss": float(terms["gap_loss"].detach()),
                    "full_sample_nll": float(terms["full_sample_nll"].detach()),
                    "regularizer": float(terms["regularizer"].detach()),
                    "mean_expected_sampled_probability": float(
                        terms["expected_probability"].detach().mean()
                    ),
                    "mean_set_size": float(sizes.to(torch.float32).mean()),
                }
        assert values is not None
        distance = sum(
            (parameters[key].detach() - anchor[key]).square().sum()
            for key in parameters
        )
        record = {
            "round": round_index + 1,
            "candidate_kind": f"cpac_{parameterization}_allnll_optimized",
            "qhat": float(qhat),
            **values,
            "squared_distance_from_anchor": float(distance),
        }
        if parameterization == "scalar":
            record["temperature"] = float(parameters["temperature"].detach())
        history.append(record)
        if verbose:
            print(
                f"CPAC-{parameterization}-allNLL round "
                f"{round_index + 1}/{config.rounds}: qhat={qhat:.8f}, "
                f"loss={record['loss']:.8f}, gap={record['gap_loss']:.8f}, "
                f"full_nll={record['full_sample_nll']:.8f}",
                flush=True,
            )
    return {key: value.detach() for key, value in parameters.items()}, float(qhat), history
