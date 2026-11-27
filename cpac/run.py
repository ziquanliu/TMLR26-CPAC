"""Fit PS and CPAC from saved logits. Each completed candidate is independently resumable."""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing

import numpy as np
import torch

from .aps import (CalibrationConfig, calibrate_qhat_aligned, make_loader, prediction_mask_and_sizes,
                  seed_everything, transform_logits)
from .benchmarks import ROOT, SEEDS, dense_arrays, fingerprint
from .io import read_csv
from .design import add_scope, candidates, run_path, scope
from .metrics import Bins, table_metrics
from .optimization import CPACConfig, fit_cpac
from .platt import fit_ps_diagonal_nll, fit_ps_full_nll, fit_temperature_nll

BATCH_SIZE = 1024
APS = CalibrationConfig()


def make_splits(logits, labels, seed):
    n = len(labels)
    per_role = 225 if n == 2247 else 5000
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
    parts = np.split(order, [per_role, 2 * per_role])
    return [(torch.from_numpy(np.array(logits[ix], dtype=np.float32)),
             torch.from_numpy(np.array(labels[ix], dtype=np.int64))) for ix in parts]


def fit_anchor(variant, fit, seed, device):
    seed_everything(seed)
    if variant == "scalar":
        temperature, _ = fit_temperature_nll(*fit, device)
        return {"temperature": temperature.to(device)}
    fit_function = fit_ps_diagonal_nll if variant == "diagonal" else fit_ps_full_nll
    scale, bias, _ = fit_function(*fit, BATCH_SIZE, seed + 301, device,
                                  epochs=40, learning_rate=1e-3, identity_regularization=0.1,
                                  patience=8, verbose=False)
    return {"scale" if variant == "diagonal" else "matrix": scale.to(device), "bias": bias.to(device)}


@torch.no_grad()
def evaluate(parameters, loaders, seed, device):
    is_scalar = "temperature" in parameters
    matrix = parameters.get("temperature", parameters.get("scale", parameters.get("matrix")))
    bias = parameters.get("bias", torch.tensor(0.0, device=device))
    qhat_loader, test_loader = loaders
    seed_everything(30000 + seed)
    qhat = calibrate_qhat_aligned(qhat_loader, matrix, bias, APS, device)
    seed_everything(40000 + seed)
    sizes, correct = [], []
    covered = 0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        prob = transform_logits(x, matrix, bias).softmax(dim=1)
        mask, size, _ = prediction_mask_and_sizes(prob, qhat, APS)
        # Positive scalar scaling preserves the original class order, including ties.
        prediction = (x if is_scalar else prob).argmax(dim=1)
        correct.append((prediction == y).cpu().numpy())
        sizes.append(size.cpu().numpy())
        covered += int(mask.gather(1, y[:, None]).sum().item())
    bins = Bins.from_examples(np.concatenate(sizes), np.concatenate(correct))
    metrics = table_metrics(bins, covered / int(bins.count.sum()))
    return dict(qhat=qhat, **{key: float(value) for key, value in metrics.items()})


def open_run(db, metadata):
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS scores (id INTEGER PRIMARY KEY, config TEXT, metrics TEXT NOT NULL)")
        serialized = json.dumps(metadata, sort_keys=True)
        db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (serialized,))
        saved = db.execute("SELECT value FROM metadata WHERE id=1").fetchone()[0]
    if saved != serialized:
        raise ValueError("Existing run used different inputs, device, software or settings. Choose a fresh --out.")


def fit_task(args, condition, variant, seed, arrays, checksum, device, grid):
    path = run_path(args, condition, variant, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(protocol=1, model=args.model, condition=condition, variant=variant, seed=seed,
                    profile=args.profile, grid=grid, batch_size=BATCH_SIZE, data_sha256=checksum,
                    torch=str(torch.__version__), numpy=np.__version__, device=str(device),
                    hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type)
    with closing(sqlite3.connect(path, timeout=120)) as db:
        open_run(db, metadata)
        done = {row[0] for row in db.execute("SELECT id FROM scores")}
        if len(done) == len(grid):
            print(f"{condition} / {variant} / seed {seed} already complete", flush=True)
            return
        fit, qhat, test = make_splits(*arrays, seed)
        anchor = fit_anchor(variant, fit, seed, device)
        loaders = (make_loader(*qhat, BATCH_SIZE, False, seed + 302),
                   make_loader(*test, BATCH_SIZE, False, seed + 303))
        for index, config in enumerate(grid):
            if index in done:
                continue
            parameters = anchor
            if config is not None:
                seed_everything(seed)
                parameters, _, _ = fit_cpac(*fit, BATCH_SIZE, seed, APS, CPACConfig(**config),
                                            device, variant, anchor, verbose=False)
            metrics = evaluate(parameters, loaders, seed, device)
            with db:
                db.execute("INSERT OR IGNORE INTO scores VALUES (?, ?, ?)",
                           (index, json.dumps(config, sort_keys=True), json.dumps(metrics, allow_nan=False)))
            if index == 0 or (index + 1) % 20 == 0 or index + 1 == len(grid):
                print(f"{condition} / {variant} / seed {seed}: {index + 1}/{len(grid)}", flush=True)


def check_input(model, condition, arrays):
    logits, labels = arrays
    cut = 450 if model == "gpt2" else 10000
    hits = logits.argmax(axis=1) == labels
    accuracy = []
    for seed in SEEDS:
        order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed)).numpy()
        accuracy.append(100 * hits[order[cut:]].mean())
    table = 2 if model == "gpt2" else 1
    ref = next(r for r in read_csv(ROOT / "reference" / f"table{table}.csv")
               if (r["model"], r["condition"], r["method"]) == (model, condition, "ps-scalar"))
    expected = float(ref["accuracy_mean"])
    actual = np.mean(accuracy)
    print(f"{model}/{condition} {logits.shape}: five-seed top-1 {actual:.2f}%, paper {expected:.2f}%")
    if abs(actual - expected) > 0.5:
        print("  Check the checkpoint, image order and corruption convention before launching the sweep.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scope(parser)
    parser.add_argument("--data-root", default="data/imagenet", help="Parent of ImageNet condition folders")
    parser.add_argument("--device", default="auto", help="auto uses CUDA when available, otherwise CPU")
    parser.add_argument("--check-inputs", action="store_true",
                        help="Check shapes and compare the five-seed top-1 accuracy with the paper")
    args = parser.parse_args()
    try:
        conditions, variants, seeds = scope(args)
        grid = candidates(args.profile)
        requested = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        device = torch.device(requested)
        if not args.check_inputs and device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable on this machine. Use --device cpu for a local run.")
        for condition in conditions:
            arrays = dense_arrays(args.model, condition, args.data_root)
            if args.check_inputs:
                check_input(args.model, condition, arrays)
                continue
            checksum = fingerprint(*arrays)
            for variant in variants:
                for seed in seeds:
                    fit_task(args, condition, variant, seed, arrays, checksum, device, grid)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
