"""Randomized APS with a finite-sample threshold and nonempty prediction sets."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class CalibrationConfig:
    alpha: float = 0.1
    kreg: int = 0
    raps_lambda: float = 0.0
    randomized: bool = True
    allow_zero_sets: bool = False
    quantile: str = "finite_sample"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(
    logits: Tensor,
    labels: Tensor,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(logits, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def transform_logits(logits: Tensor, matrix: Tensor, bias: Tensor) -> Tensor:
    if matrix.ndim == 0:
        return logits / matrix.clamp_min(1e-6)
    if matrix.ndim == 1:
        # A vector represents a diagonal affine map without materializing a
        # dense num_classes-by-num_classes matrix.
        if matrix.shape[0] != logits.shape[1]:
            raise ValueError("diagonal logit scale has the wrong class dimension")
        return logits * matrix + bias
    return logits @ matrix + bias


def penalty_cumsum(num_classes: int, kreg: int, lam: float, device: torch.device) -> Tensor:
    ranks = torch.arange(1, num_classes + 1, device=device)
    return lam * torch.clamp(ranks - kreg, min=0)


def conformal_quantile(scores: Tensor, alpha: float, method: str) -> float:
    """Return an order-statistic quantile.

    ``legacy`` reproduces ``np.quantile(..., 1-alpha, method='higher')`` used by
    the supplied scripts. ``finite_sample`` uses ceil((n+1)(1-alpha)).
    """
    values = scores.detach().flatten().sort().values
    n = values.numel()
    if n == 0:
        raise ValueError("cannot calibrate on an empty set")
    if method == "legacy":
        index = math.ceil((n - 1) * (1.0 - alpha))
    elif method == "finite_sample":
        index = math.ceil((n + 1) * (1.0 - alpha)) - 1
    else:
        raise ValueError(f"unknown quantile method: {method}")
    return float(values[min(max(index, 0), n - 1)].item())


def prediction_mask_and_sizes(
    probabilities: Tensor,
    qhat: float,
    config: CalibrationConfig,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Construct randomized APS/RAPS sets and return mask, sizes, true ranks."""
    ordered, indices = probabilities.sort(dim=1, descending=True)
    cumulative = ordered.cumsum(dim=1)
    penalties = penalty_cumsum(
        probabilities.shape[1], config.kreg, config.raps_lambda, probabilities.device
    )
    base_sizes = ((cumulative + penalties[None, :]) <= qhat).sum(dim=1) + 1
    base_sizes.clamp_(max=probabilities.shape[1])

    if config.randomized:
        row = torch.arange(probabilities.shape[0], device=probabilities.device)
        position = base_sizes - 1
        boundary_probability = ordered[row, position].clamp_min(1e-12)
        before = cumulative[row, position] - boundary_probability
        inclusion_probability = (
            qhat - before - penalties[position]
        ) / boundary_probability
        sizes = base_sizes - (
            torch.rand_like(inclusion_probability) >= inclusion_probability
        ).to(torch.int64)
    else:
        sizes = base_sizes

    if qhat == 1.0:
        sizes.fill_(probabilities.shape[1])
    if not config.allow_zero_sets:
        sizes.clamp_(min=1)

    ranks = torch.empty_like(indices)
    rank_values = torch.arange(probabilities.shape[1], device=probabilities.device)
    ranks.scatter_(1, indices, rank_values[None, :].expand_as(indices))
    mask = ranks < sizes[:, None]
    return mask, sizes, ranks


def conformity_scores_aligned_with_sets(
    probabilities: Tensor,
    labels: Tensor,
    config: CalibrationConfig,
) -> Tensor:
    """APS/RAPS scores exactly aligned with the prediction-set rule.

    When empty sets are forbidden, the prediction rule always includes its
    highest-probability class.  Its conformity score must therefore be zero;
    randomizing it inside ``[0, p_max]`` would calibrate a different set rule.
    """
    ordered, indices = probabilities.sort(dim=1, descending=True)
    positions = (indices == labels[:, None]).to(torch.int64).argmax(dim=1)
    row = torch.arange(labels.numel(), device=probabilities.device)
    cumulative = ordered.cumsum(dim=1)
    true_probability = ordered[row, positions]
    before = cumulative[row, positions] - true_probability
    if config.randomized:
        scores = before + torch.rand_like(true_probability) * true_probability
    else:
        scores = before + true_probability
    scores = scores + config.raps_lambda * torch.clamp(
        positions + 1 - config.kreg, min=0
    )
    if not config.allow_zero_sets:
        scores = torch.where(positions == 0, torch.zeros_like(scores), scores)
    return scores


@torch.no_grad()
def calibrate_qhat_aligned(
    loader: DataLoader,
    matrix: Tensor,
    bias: Tensor,
    config: CalibrationConfig,
    device: torch.device,
) -> float:
    chunks = []
    for logits, labels in loader:
        logits = logits.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        probabilities = transform_logits(logits, matrix, bias).softmax(dim=1)
        chunks.append(
            conformity_scores_aligned_with_sets(probabilities, labels, config).cpu()
        )
    if not chunks:
        raise ValueError("cannot conformalize on an empty calibration loader")
    return conformal_quantile(
        torch.cat(chunks), config.alpha, config.quantile
    )
