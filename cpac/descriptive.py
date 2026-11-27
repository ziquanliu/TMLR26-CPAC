"""Recompute the historical sampling and entropy experiments directly from frozen logits."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.special import softmax, xlogy
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from .benchmarks import SEEDS


def temperature(loader, device):
    """The descriptive study used mini-batch SGD on a scalar temperature."""
    t = torch.nn.Parameter(torch.tensor([1.3], device=device))
    optimizer = torch.optim.SGD([t], lr=0.01)
    for _ in range(10):
        previous = t.item()
        for x, y in loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(x.to(device) / t, y.to(device))
            loss.backward()
            optimizer.step()
        if abs(previous - t.item()) < 0.01:
            break
    return t.item()


def rank_batch(x, t):
    p = softmax(x.numpy() / t, axis=1)
    rank_to_class = p.argsort(axis=1)[:, ::-1]
    ordered = np.take_along_axis(p, rank_to_class, axis=1)
    return p, rank_to_class, ordered, ordered.cumsum(axis=1)


def threshold(loader, t, rng):
    # Historical descriptive code randomized the true label even at rank one.
    # Tables 1 and 2 have their own finite-sample nonempty APS implementation.
    chunks = []
    for x, y in loader:
        _, indices, prob, cum = rank_batch(x, t)
        rank = (indices == y.numpy()[:, None]).argmax(axis=1)
        row = np.arange(len(rank))
        before = np.where(rank > 0, cum[row, rank - 1], 0.0)
        chunks.append(before + rng.random_sample(len(x)) * prob[row, rank])
    scores = np.concatenate(chunks)
    return np.sort(scores)[math.ceil(0.9 * (len(scores) - 1))]


def sample_run(logits, labels, seed, n_cal, sampler, device):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    dataset = TensorDataset(torch.from_numpy(logits), torch.from_numpy(labels).long())
    calibration, test = random_split(dataset, [n_cal, len(dataset) - n_cal])
    loader = DataLoader(calibration, batch_size=128, shuffle=False)
    t = temperature(loader, device)
    qhat = threshold(loader, t, rng)
    fields = {k: [] for k in ("size_list", "acc_sample_list", "top_1_acc",
                              "entropy_sample_list", "entropy_sample_ps_list")}
    for x, y in DataLoader(test, batch_size=128, shuffle=True):
        p, indices, ordered, cum = rank_batch(x, t)
        row = np.arange(len(x))
        boundary = np.minimum((cum <= qhat).sum(axis=1), p.shape[1] - 1)
        boundary_prob = ordered[row, boundary]
        before = cum[row, boundary] - boundary_prob
        # Float64 division and boundary randomization match the NumPy implementation.
        keep_prob = (float(qhat) - before.astype(float)) / boundary_prob.astype(float)
        sizes = np.maximum(1, boundary + 1 - (rng.random_sample(len(x)) >= keep_prob))
        if qhat == 1:
            sizes.fill(p.shape[1])
        fields["size_list"].extend(sizes)
        fields["top_1_acc"].extend(p.argmax(axis=1) == y.numpy())
        fields["entropy_sample_list"].extend(-xlogy(p, p).sum(axis=1) / np.log(2))
        for i, k in enumerate(sizes):
            in_set = p[i, indices[i, :k]]
            in_set = in_set / in_set.sum()
            weights = np.ones(k) / k if sampler == "uniform" else in_set
            counts = rng.multinomial(1000, weights, size=1)[0]
            hits = np.flatnonzero(indices[i, :k] == y[i].item())
            fields["acc_sample_list"].append(counts[hits[0]] / 1000 if hits.size else 0)
            fields["entropy_sample_ps_list"].append(-xlogy(in_set, in_set).sum() / np.log(2))
    return {key: np.asarray(values) for key, values in fields.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--n-cal", type=int, default=10000)
    parser.add_argument("--sampler", choices=("uniform", "multinomial"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logits, labels = (np.load(p, allow_pickle=False) for p in (args.logits, args.labels))
    if (logits.ndim != 2 or logits.dtype.kind != "f" or labels.shape != (len(logits),)
            or labels.dtype.kind not in "iu" or not 0 < args.n_cal < len(labels)
            or not np.isfinite(logits).all() or labels.min() < 0 or labels.max() >= logits.shape[1]):
        parser.error("Expected finite logits [N,C], integer labels [N] and 0 < n_cal < N")
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        found = sample_run(logits, labels, seed, args.n_cal, args.sampler, torch.device(args.device))
        path = args.out / f"{args.sampler}_seed_{seed}.npz"
        np.savez_compressed(path, **found)
        print(f"{path}: sampling accuracy {100 * found['acc_sample_list'].mean():.3f}%", flush=True)


if __name__ == "__main__":
    main()
