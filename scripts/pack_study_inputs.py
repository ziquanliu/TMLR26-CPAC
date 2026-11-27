"""Rebuild the compact inputs from a trusted copy of the original research workspace."""
from __future__ import annotations

import argparse
import pickle
import zipfile
from pathlib import Path

import numpy as np

from cpac.benchmarks import ASSETS, PREFIX, SEEDS, TOPIC, VISION, imagenet_name
from cpac.io import write_csv
from cpac.metrics import Bins


def record(folder, stem, seed):
    # Only this optional import tool reads historical Python pickles.
    with (folder / f"{stem}_seed_{seed}.pkl").open("rb") as handle:
        return pickle.load(handle)


def bin_rows(model, condition, method, seed, data, values):
    bins = Bins.from_examples(data["size_list"], values)
    for size, count, correct in zip(bins.size, bins.count, bins.correct):
        yield dict(model=model, condition=condition, method=method, seed=seed,
                   size=int(size), count=int(count), correct=float(correct))


def descriptive_rows(root, uniform_dir):
    cifar = root / "cifar100_plot"
    for init in ("pretrain", "rand_init"):
        for ratio in (10, 20, 40, 100):
            key = f"{init}_{ratio}"
            stem = f"cifar100_{init}_subsample_{ratio}p"
            for seed in SEEDS:
                d = record(cifar / "result_cifar100_multinomial_sampling", stem, seed)
                yield from bin_rows("cifar100", key, "top-1", seed, d, d["top_1_acc"])
                if key == "rand_init_100":
                    yield from bin_rows("cifar100", key, "multinomial", seed, d, d["acc_sample_list"])
                    u = record(cifar / "result_cifar100_uniform_sampling", stem, seed)
                    yield from bin_rows("cifar100", key, "uniform", seed, u, u["acc_sample_list"])
    for seed in SEEDS:
        nlp = root / "topic_modeling"
        d = record(nlp / "result_nlp_multinomial_sampling", "gpt2_clean", seed)
        yield from bin_rows("gpt2", "clean", "top-1", seed, d, d["top_1_acc"])
        yield from bin_rows("gpt2", "clean", "multinomial", seed, d, d["acc_sample_list"])
        u = record(nlp / "result_nlp_uniform_sampling", "gpt2_clean", seed)
        yield from bin_rows("gpt2", "clean", "uniform", seed, u, u["acc_sample_list"])

        stem = "vit_large_imagenet1k_v2_sigma_0p0"
        # Despite its folder name, this archive stores probability-weighted draws.
        d = record(root / "imagenet_plot/result_baseline_uniform_sampling", stem, seed)
        yield from bin_rows("vit-large", "clean", "multinomial", seed, d, d["acc_sample_list"])
        yield from bin_rows("vit-large", "clean", "top-1", seed, d, d["top_1_acc"])
        if uniform_dir:
            path = uniform_dir / f"uniform_seed_{seed}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as u:
                    yield from bin_rows("vit-large", "clean", "uniform", seed, u, u["acc_sample_list"])
            else:
                u = record(uniform_dir, stem, seed)
                yield from bin_rows("vit-large", "clean", "uniform", seed, u, u["acc_sample_list"])
        else:
            from cpac.descriptive import sample_run
            import torch
            if seed == SEEDS[0]:
                prefix = PREFIX["vit-large"]
                with zipfile.ZipFile(root / "ICML2025_IN_data" / f"{prefix}.zip") as archive:
                    directory = f"{prefix}_sigma_0p0"
                    with archive.open(f"{directory}/logits.npy") as handle:
                        logits = np.load(handle, allow_pickle=False)
                    with archive.open(f"{directory}/labels.npy") as handle:
                        labels = np.load(handle, allow_pickle=False)
            u = sample_run(logits, labels, seed, 10000, "uniform", torch.device("cpu"))
            yield from bin_rows("vit-large", "clean", "uniform", seed, u, u["acc_sample_list"])


def pack_vision(root, output):
    archive = root / "tmlr_rebuttal/top1_baselines_cpac_v2_full578_nll0131_results"
    histograms, coverage = [], []
    for model in ("vit-large", "vit-base", "resnet101"):
        conditions = VISION if model != "resnet101" else VISION[:3]
        for condition in conditions:
            variants = ("scalar", "full") if model != "resnet101" else ("scalar",)
            for variant in variants:
                folder = "temperature" if variant == "scalar" else "ps_full"
                method = f"ps-{variant}"
                for seed in SEEDS:
                    d = record(archive / PREFIX[model] / folder, imagenet_name(model, condition), seed)
                    histograms.extend(bin_rows(model, condition, method, seed, d, d["top_1_acc"]))
                    n = len(d["size_list"])
                    coverage.append(dict(model=model, condition=condition, method=method, seed=seed,
                                         covered=round(n * d["coverage_mean"] / 100), n=n))
    write_csv(output / "vision_bins.csv.gz", histograms)
    write_csv(output / "vision_coverage.csv", coverage)


def pack_topic(root, output):
    source = root / "tmlr_rebuttal/gpt2"
    dest = output / "gpt2"
    dest.mkdir(parents=True, exist_ok=True)
    for condition in TOPIC:
        if condition == "clean":
            paths = [source / "clean" / f"test_{kind}_valurank_Topic_Classification_6075.npy"
                     for kind in ("logits", "labels")]
        elif condition.startswith("noise_"):
            level = str(float(condition.split("_")[1]))
            paths = [source / "original_noise" / kind /
                     f"test_{kind}_original_noise_valurank_Topic_Classification_{level}.npy"
                     for kind in ("logits", "labels")]
        else:
            directory = "typo_mix_" + condition.split("_")[1]
            paths = [source / directory / f"test_{kind}_{directory}_valurank_Topic_Classification.npy"
                     for kind in ("logits", "labels")]
        logits, labels = (np.load(path, allow_pickle=False) for path in paths)
        if logits.shape != (2247, 120) or labels.shape != (2247,):
            raise ValueError(f"Unexpected GPT-2 evaluation inputs for {condition}")
        # The original calibration program casts to float32 before every fit.
        np.savez_compressed(dest / f"{condition}.npz",
                            logits=logits.astype(np.float32), labels=labels.astype(np.int64))


def entropy_rows(root, records_dir):
    for scope in ("ps", "all"):
        if records_dir:
            key = "entropy_sample_ps_list" if scope == "ps" else "entropy_sample_list"
            for sigma in ("0.0", "0.8"):
                tag = sigma.replace(".", "p")
                d = record(records_dir, f"resnet101_imagenet1k_v2_sigma_{tag}", 0)
                sizes, entropy = np.asarray(d["size_list"]), np.asarray(d[key])
                for k in range(1, 11):
                    yield dict(scope=scope, sigma=sigma, size=k,
                               entropy_bits=float(entropy[sizes == k].mean()), source="per-example")
            continue

        # Invert the vector plot's affine transformation using its labeled grid lines.
        import pdfplumber
        path = root / "imagenet_plot/submission_figures" / f"resnet101_entropy_{scope}.pdf"
        with pdfplumber.open(path) as pdf:
            page = pdf.pages[0]
            grid = sorted(line["y0"] for line in page.lines
                          if line["x1"] - line["x0"] > 300 and line["y0"] == line["y1"])
            ticks = grid[1:-1]  # Exclude the axes frame, which encloses all labeled ticks.
            values = np.arange(8) / 4 if scope == "ps" else np.arange(1, 6) / 2
            if len(ticks) != len(values):
                raise ValueError(f"Unexpected entropy axis in {path}")
            scale, intercept = np.polyfit(ticks, values, 1)
            curves = [c for c in page.curves if len(c["pts"]) == 10
                      and np.all(np.diff([x for x, _ in c["pts"]]) > 0)]
            if len(curves) != 2:
                raise ValueError(f"Expected clean and noisy curves in {path}")
            for sigma, curve in zip(("0.0", "0.8"), curves):
                for k, (_, top) in enumerate(curve["pts"], 1):
                    bits = max(0.0, scale * (page.height - top) + intercept)
                    yield dict(scope=scope, sigma=sigma, size=k, entropy_bits=round(bits, 7),
                               source="archived-vector-plot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Original research workspace")
    parser.add_argument("--output", type=Path, default=ASSETS)
    parser.add_argument("--vit-uniform", type=Path, help="Directory with five uniform NPZ runs from cpac.descriptive, or the original pickles")
    parser.add_argument("--entropy-records", type=Path, help="Directory with per-example entropy pickles")
    args = parser.parse_args()
    pack_topic(args.workspace, args.output)
    write_csv(args.output / "sampling_bins.csv.gz", descriptive_rows(args.workspace, args.vit_uniform))
    pack_vision(args.workspace, args.output)
    write_csv(args.output / "figure5_entropy.csv", entropy_rows(args.workspace, args.entropy_records))
    print(f"Packed the study inputs in {args.output}")


if __name__ == "__main__":
    main()
