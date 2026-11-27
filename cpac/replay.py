"""Rebuild Figures 2–5, Table 3 and the archived Table 1 baselines on a CPU."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .benchmarks import ASSETS, ROOT, SEEDS, VISION
from .io import read_csv, write_csv
from .metrics import Bins, curve_fit, table_metrics, target
from .report import paired_tests, reference_deltas, summarize, write_markdown

EMPIRICAL = "#ad4634"
FITTED = "#285c8c"
SAMPLERS = ("uniform", "multinomial", "top-1")
LABELS = {"cifar100": "ResNet-50 · CIFAR-100", "gpt2": "GPT-2 · topics",
          "vit-base": "ViT-Base", "vit-large": "ViT-Large", "resnet101": "ResNet-101"}


def load_bins(path):
    grouped = defaultdict(list)
    for row in read_csv(path):
        key = (row["model"], row["condition"], row["method"], int(row["seed"]))
        grouped[key].append((int(row["size"]), int(row["count"]), float(row["correct"])))
    output = {}
    for key, rows in grouped.items():
        size, count, correct = zip(*sorted(rows))
        if len(set(size)) != len(size) or min(count) <= 0:
            raise ValueError(f"Invalid histogram for {key}")
        output[key] = Bins(np.array(size), np.array(count), np.array(correct))
    return output


def pool(bins):
    size = np.unique(np.concatenate([b.size for b in bins]))
    count = np.zeros(len(size), dtype=int)
    correct = np.zeros(len(size))
    for b in bins:
        index = np.searchsorted(size, b.size)
        count[index] += b.count
        correct[index] += b.correct
    return Bins(size, count, correct)


def overall(bins):
    return 100 * bins.correct.sum() / bins.count.sum()


def reliability(ax, bins, mass):
    fit = curve_fit(bins, mass=mass)
    shown = bins.retain(mass)
    ax.plot(shown.size, shown.accuracy, color=EMPIRICAL, lw=1.15, label="Observed")
    ax.plot(shown.size, target(shown.size, fit["std_tau"], "power"),
            color=FITTED, lw=1.7, label="Power target")
    ax.set_ylim(-0.025, 1.06)
    ax.set_title(f"Acc {overall(bins):.2f}%   τ {fit['std_tau']:.2f}\n"
                 f"Std CP-ECE {100 * fit['std_cp_ece']:.2f}%", fontsize=9, loc="left", pad=6)


def finish(fig, axes, output, name, legend=True):
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.grid(axis="y", color="#dee4e8", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Prediction set size")
    if legend:
        axes[0, -1].legend(frameon=False, fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", dpi=165, bbox_inches="tight")
    plt.close(fig)


def figure2(data, out):
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.8), sharey=True, constrained_layout=True)
    for i, init in enumerate(("pretrain", "rand_init")):
        for j, ratio in enumerate((10, 20, 40, 100)):
            ax = axes[i, j]
            reliability(ax, data["cifar100", f"{init}_{ratio}", "top-1", 4], 0.95)
            if i == 0:
                ax.set_title(f"{ratio}% training data\n" + ax.get_title(loc="left"), fontsize=10, loc="left")
        axes[i, 0].set_ylabel(("ImageNet initialization" if i == 0 else "Random initialization")
                              + "\nTop-1 accuracy")
    finish(fig, axes, out, "figure2_cifar100")


def figure3(data, out):
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 8.2), sharey=True, constrained_layout=True)
    for i, (model, condition) in enumerate((("cifar100", "rand_init_100"), ("vit-large", "clean"),
                                            ("gpt2", "clean"))):
        for j, sampler in enumerate(SAMPLERS):
            full = [data[model, condition, sampler, s] for s in SEEDS]
            trimmed = [b.retain(0.95) for b in full]
            # A band's mean and SD must refer to the same actual set size in every seed.
            common = sorted(set.intersection(*(set(b.size) for b in trimmed)))
            values = np.array([b.accuracy[np.searchsorted(b.size, common)] for b in trimmed])
            mean, sd = values.mean(axis=0), values.std(axis=0)
            ax = axes[i, j]
            ax.fill_between(common, np.maximum(mean - sd, 0), np.minimum(mean + sd, 1),
                            lw=0, color=FITTED, alpha=0.18)
            ax.plot(common, mean, color=EMPIRICAL, lw=1.25)
            acc = np.mean([overall(b) for b in full])
            heading = f"{sampler.capitalize()} sampling\n" if i == 0 else ""
            ax.set_title(f"{heading}Accuracy {acc:.2f}%", loc="left", fontsize=10)
            ax.set_ylim(-0.025, 1.055)
        axes[i, 0].set_ylabel(LABELS[model] + "\nSampling accuracy")
    finish(fig, axes, out, "figure3_sampling", legend=False)


def figure4(data, out):
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 8.4), sharey=True, constrained_layout=True)
    for i, model in enumerate(("vit-base", "vit-large", "resnet101")):
        for j, condition in enumerate(VISION[:3]):
            pooled = pool([data[model, condition, "ps-scalar", seed] for seed in SEEDS])
            ax = axes[i, j]
            reliability(ax, pooled, mass=0.99)
            if i == 0:
                title = condition.replace("_", " ").capitalize()
                ax.set_title(title + "\n" + ax.get_title(loc="left"), fontsize=10, loc="left")
        axes[i, 0].set_ylabel(LABELS[model] + "\nTop-1 accuracy")
    finish(fig, axes, out, "figure4_gaussian")


def figure5(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), constrained_layout=True)
    for ax, scope in zip(axes, ("ps", "all")):
        for sigma, colour in (("0.0", FITTED), ("0.8", EMPIRICAL)):
            part = [r for r in rows if r["scope"] == scope and r["sigma"] == sigma]
            ax.plot([int(r["size"]) for r in part], [float(r["entropy_bits"]) for r in part],
                    marker="o", ms=3, lw=1.4, color=colour, label=f"σ = {sigma}")
        ax.set_title("Within the prediction set" if scope == "ps" else "Across all classes", loc="left")
        ax.set_ylabel("Mean entropy (bits)")
    finish(fig, axes, out, "figure5_entropy")


def curve_table(data, out):
    refs = {(r["sampler"], r["family"]): r for r in read_csv(ROOT / "reference/table3.csv")}
    output = []
    lines = ["# Table 3", "", "Uniform CP-ECE (%) on clean ViT-Large. Each cell gives the mean "
             "(population SD) across five seeds. Lower is better.", "",
             "| Sampling rule | Power | Exponential | Logarithmic |",
             "| --- | ---: | ---: | ---: |"]
    for sampler in SAMPLERS:
        cells = [sampler.capitalize()]
        for family in ("power", "exponential", "logarithmic"):
            tau = None
            # The logarithmic coefficient is unrestricted above 1. Uniform sampling needs a larger value.
            if family == "logarithmic" and sampler == "uniform":
                tau = np.arange(1, 20001, dtype=float) / 1000
            errors = [100 * curve_fit(data["vit-large", "clean", sampler, seed],
                                      family, tau=tau)["uni_cp_ece"] for seed in SEEDS]
            mean, sd = np.mean(errors), np.std(errors)
            cells.append(f"{mean:.2f} ({sd:.2f})")
            ref = refs[sampler, family]
            output.append(dict(sampler=sampler, family=family, uni_cp_ece_mean=mean,
                               uni_cp_ece_sd=sd, paper_mean=ref["uni_cp_ece_mean"],
                               paper_sd=ref["uni_cp_ece_sd"], delta_mean_pp=mean - float(ref["uni_cp_ece_mean"])))
        lines.append("| " + " | ".join(cells) + " |")
    write_csv(out / "table3.csv", output)
    (out / "table3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def baseline_table(vision, out):
    cov = {(r["model"], r["condition"], r["method"], int(r["seed"])): r
           for r in read_csv(ASSETS / "vision_coverage.csv")}
    rows = []
    for model in ("vit-large", "vit-base"):
        for condition in VISION:
            for method in ("ps-scalar", "ps-full"):
                records = []
                for seed in SEEDS:
                    key = model, condition, method, seed
                    bins, coverage = vision[key], cov[key]
                    if int(coverage["n"]) != bins.count.sum():
                        raise ValueError(f"Count mismatch for {key}")
                    records.append(table_metrics(bins, int(coverage["covered"]) / int(coverage["n"])))
                rows.append(summarize(dict(model=model, condition=condition, method=method), records))
    write_csv(out / "table1_archived_ps.csv", rows)
    write_markdown(out / "table1_archived_ps.md", rows, 1)
    diffs = reference_deltas(rows, 1)
    write_csv(out / "table1_archived_ps_deltas.csv", diffs)
    return diffs


def use_fresh_sampling(sampling, root):
    """Replace complete five-seed groups with outputs from cpac.descriptive."""
    sources = [("gpt2", "clean"), ("vit-large", "clean")]
    sources += [("cifar100", f"{init}_{ratio}") for init in ("pretrain", "rand_init")
                for ratio in (10, 20, 40, 100)]
    used = 0
    for model, condition in sources:
        for sampler in ("multinomial", "uniform"):
            folder = root / model / condition
            if not any(folder.glob(f"{sampler}_seed_*.npz")):
                continue
            for seed in SEEDS:
                path = folder / f"{sampler}_seed_{seed}.npz"
                with np.load(path, allow_pickle=False) as data:
                    sampling[model, condition, sampler, seed] = Bins.from_examples(
                        data["size_list"], data["acc_sample_list"])
                    if sampler == "multinomial":
                        sampling[model, condition, "top-1", seed] = Bins.from_examples(
                            data["size_list"], data["top_1_acc"])
            used += 1
    if not used:
        raise ValueError(f"No five-seed sampling groups in {root}")


def fresh_entropy(root):
    rows = []
    for sigma, folder in (("0.0", "clean"), ("0.8", "gaussian_0.8")):
        with np.load(root / folder / "multinomial_seed_0.npz", allow_pickle=False) as data:
            sizes = data["size_list"]
            for scope, key in (("ps", "entropy_sample_ps_list"), ("all", "entropy_sample_list")):
                for k in range(1, 11):
                    selected = data[key][sizes == k]
                    if not selected.size:
                        raise ValueError(f"Missing examples with PSS {k} in {folder}")
                    rows.append(dict(scope=scope, sigma=sigma, size=k,
                                     entropy_bits=float(selected.mean()), source="per-example"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/replay"))
    parser.add_argument("--check", action="store_true", help="Check 418 means and SDs at printed precision")
    parser.add_argument("--descriptive-dir", type=Path, help="Use fresh sampling NPZs at MODEL/CONDITION/")
    parser.add_argument("--entropy-dir", type=Path, help="Use fresh entropy NPZs at clean/ and gaussian_0.8/")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sampling = load_bins(ASSETS / "sampling_bins.csv.gz")
    if args.descriptive_dir is not None:
        use_fresh_sampling(sampling, args.descriptive_dir)
    vision = load_bins(ASSETS / "vision_bins.csv.gz")
    figure2(sampling, args.out)
    figure3(sampling, args.out)
    figure4(vision, args.out)
    entropy = fresh_entropy(args.entropy_dir) if args.entropy_dir else read_csv(ASSETS / "figure5_entropy.csv")
    figure5(entropy, args.out)
    write_csv(args.out / "figure5_entropy.csv", entropy)
    curves = curve_table(sampling, args.out)
    diffs = baseline_table(vision, args.out)
    # These tests use rounded printed means. Reports from fits use full precision.
    refs1 = read_csv(ROOT / "reference/table1.csv")
    refs2 = read_csv(ROOT / "reference/table2.csv")
    tests = []
    for model in ("vit-large", "vit-base"):
        tests.extend(paired_tests([r for r in refs1 if r["model"] == model], model))
    tests.extend(paired_tests(refs1, "both ViTs"))
    tests.extend(paired_tests(refs2, "gpt2"))
    write_csv(args.out / "paired_tests_from_paper_means.csv", tests)
    matches = sum(r["matches_at_2dp"] for r in diffs)
    print(f"Figures 2–5, {len(curves)} Table 3 cells and 40 archived Table 1 rows → {args.out}")
    print(f"Table 1 checks at printed precision: {matches}/{len(diffs)}")
    curve_matches = sum(f"{r['uni_cp_ece_' + stat]:.2f}" == r['paper_' + stat]
                        for r in curves for stat in ("mean", "sd"))
    print(f"Table 3 checks at printed precision: {curve_matches}/18")
    for r in curves:
        print(f"{r['sampler']:13} {r['family']:12} {r['uni_cp_ece_mean']:.2f} ({r['uni_cp_ece_sd']:.2f})"
              f"   paper {r['paper_mean']} ({r['paper_sd']})")
    if args.check and (matches != 400 or curve_matches != 18):
        raise SystemExit("Paper check failed. Inspect the delta columns in the output CSVs.")


if __name__ == "__main__":
    main()
