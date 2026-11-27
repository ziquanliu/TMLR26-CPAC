# How much can you trust a prediction set of size *k*?

Reproduce the main experiments from *Is the Prediction Set Size Well-Calibrated? A Closer Look at Uncertainty in Conformal Prediction* (TMLR, 2026). The scripts measure how often the top prediction is correct at each set size and fit CPAC to bring those accuracies closer to a power curve. [Read the paper](https://openreview.net/forum?id=lv4gVtbve3)

On clean ImageNet, the paper's scalar CPAC cut ViT-Large's **uniform calibration error from 6.63% to 2.88%**. Top-1 accuracy was 81.97% for both methods. Average prediction set size fell from 5.71 labels to 2.48. [Table 1 values](reference/table1.csv)

## Reproduce 418 numbers on a laptop

Run these commands from the repository root with Python 3.11. The inputs come with the repository.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m cpac.replay --check
```

Open `results/replay/` for Figures 2–5 as PNG and PDF. Read `table3.md` for the curve comparison and `table1_archived_ps.md` for the ImageNet baselines. Both also come as CSV. A passing run matches **400/400** printed means and standard deviations across 40 Table 1 rows, plus **18/18** across all nine Table 3 cells. Figure 5 redraws the authors' archived vector curves.

<details>
<summary>Preview Figure 4 · How Gaussian noise changes accuracy at each set size</summary>

![Nine reliability curves for ViT-Base, ViT-Large and ResNet-101 under increasing Gaussian noise. Each panel compares observed top-1 accuracy with the fitted power curve.](docs/figure4.png)

</details>

## Try CPAC on real GPT-2 predictions

```bash
python -m pip install -r requirements-fit.txt
python -m cpac.run --profile quick --device cpu
python -m cpac.report --profile quick
```

This fits scalar, diagonal and full Platt scaling (PS) on one clean split, then tries one CPAC update configuration for each. Open the Markdown table under `results/quick/reports/gpt2/` to compare calibration error, accuracy, coverage and prediction set size (PSS). The full study uses five splits and 480 update configurations.

## Reproduce a specific result

| Paper result | What you need | Where to start |
| --- | --- | --- |
| Table 1 · 120 rows for ViT-Large and ViT-Base | ImageNet validation images or matching logits, plus PyTorch | [Prepare ImageNet and run Table 1](docs/experiments.md#table-1-on-imagenet) |
| Table 2 · 78 rows for GPT-2 under noise and typos | Included logits for all 13 conditions, plus PyTorch | [Run Table 2](docs/experiments.md#table-2-on-topic-classification) |
| Table 3 · three curve families × three sampling rules | Included ViT-Large set-size counts and sampling accuracies | `python -m cpac.replay --check` |
| Figures 2–5 · data size, sampling, noise and entropy | Included plot inputs | [Figure-by-figure guide](docs/experiments.md#where-the-figure-data-come-from) |

**How to read the comparison.** The final experiment code selects each CPAC configuration using the average calibration error on the same five test splits that it reports. This gives an optimistic estimate of performance on new examples. The full reproduction follows that selection rule and saves the winning settings. [Protocol and search grid](docs/experiments.md#how-the-tables-are-computed)

The [experiment guide](docs/experiments.md) also covers GPU runs, resuming interrupted searches and the results checked on CPU. Citation metadata are in [CITATION.cff](CITATION.cff).
