# Reproduce the experiments

Run all commands from the repository root in the Python 3.11 environment from the [quick start](../README.md#reproduce-418-numbers-on-a-laptop). The calibration experiments start from the outputs of frozen classifiers. Each fit writes checkpoints under `results/`.

## Table 1 on ImageNet

Use the 50,000-image ILSVRC2012 validation set. Point `--data` at a directory containing `val/<class-id>/<image>`, the class directories themselves, or the original `ILSVRC2012_img_val.tar` and `ILSVRC2012_devkit_t12.tar.gz` together. The archive option extracts the validation images on first use. [Torchvision ImageNet layout](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.ImageNet.html)

```bash
python -m pip install -r requirements-vision.txt
python -m cpac.imagenet --model vit-base  --data /path/to/imagenet --out data/imagenet
python -m cpac.imagenet --model vit-large --data /path/to/imagenet --out data/imagenet
```

The first run fetches the Google checkpoints. The exporter resizes RGB images, applies each corruption before normalization and writes about 4 GB across 20 model–condition folders. Gaussian noise uses standard deviations 0.1, 0.2 and 0.4. Blur uses kernels of 3, 5 and 7 pixels. Dropout zeros 10%, 30% or 50% of pixel locations in expectation, sharing the same mask across RGB. The tenth condition is clean. [ViT-Base checkpoint](https://huggingface.co/google/vit-base-patch16-224) · [ViT-Large checkpoint](https://huggingface.co/google/vit-large-patch16-224)

Use the default batch sizes of 64 for Base and 32 for Large to reproduce the inference configuration. Each folder contains float32 `logits.npy` of shape `(50000, 1000)`, integer `labels.npy` of shape `(50000,)` and inference metadata. For an existing cache, point `--data-root` at the parent of folders such as `google_vit_large_patch16_224_sigma_0p0/`. The exporter accepts `--revision` to pin a checkpoint commit. The original jobs used PyTorch 2.6.0 with CUDA 12.4.

Check the logits before the search. The command compares the mean top-1 accuracy across the five test splits with the published PS-scalar row. For example, ViT-Large should give **77.03%** at Gaussian 0.1 and **62.49%** at dropout 0.1. Some earlier archives use the same filenames with a different corruption convention.

```bash
python -m cpac.run --profile paper --model vit-large --data-root data/imagenet --check-inputs
python -m cpac.run --profile paper --model vit-base  --data-root data/imagenet --check-inputs
```

These commands fit and report the two Table 1 blocks separately.

```bash
python -m cpac.run --profile paper --model vit-large --data-root data/imagenet --device cuda
python -m cpac.report --profile paper --model vit-large
python -m cpac.run --profile paper --model vit-base  --data-root data/imagenet --device cuda
python -m cpac.report --profile paper --model vit-base
```

## Table 2 on Topic Classification

The repository includes the original GPT-2 logits and labels for all 2,247 examples and 120 topics per condition. The 13 conditions cover clean text, seven Gaussian embedding-noise levels (0.10–0.15 and 0.20), and typo mixes of 10%, 20%, 30%, 40% and 50%. [Topic Classification dataset](https://huggingface.co/datasets/valurank/Topic_Classification)

```bash
python -m pip install -r requirements-fit.txt
python -m cpac.run --profile paper --model gpt2 --check-inputs
python -m cpac.run --profile paper --model gpt2 --device cuda
python -m cpac.report --profile paper --model gpt2
```

For just the 39 PS baseline rows, pass `--profile ps` to both the runner and the reporter. For a full five-seed comparison on a single condition, pass `--profile paper --model gpt2 --condition clean --variant scalar` to both.

## Run and resume the full study

```bash
bash scripts/reproduce_tables.sh data/imagenet
```

This checks the inputs, runs all three models and writes `table1.md`, `table2.md` and their CSVs to `results/paper/tables/`. Alongside them, `per_seed.csv` gives each split's scores, `selection.csv` records the winning configurations, `paper_deltas.csv` compares each mean and SD against the manuscript, and `paired_tests.csv` gives two-sided paired t-tests across matched conditions.

Plan for **238,095 candidate evaluations** across 33 model–condition pairs, three parameterizations, five seeds and 481 candidates. Each completed candidate is saved to SQLite. Repeat the same command to resume. To distribute the work, assign distinct conditions, variants or seeds to jobs using the same output directory. This example runs seed 2 for one condition and parameterization.

```bash
python -m cpac.run --profile paper --model gpt2 --condition noise_0.12 --variant diagonal --seeds 2 --device cuda
```

Once every job finishes, assemble both tables with `python -m cpac.report --profile paper --all-models`. A report requires all candidates for its requested scope. Set `--out` on both commands to use another results directory. To run the shell wrapper on CPU, set `DEVICE=cpu`.

## How the tables are computed

| Per-seed split | Fit the logit mapping | Set the final APS threshold | Evaluate |
| --- | ---: | ---: | ---: |
| ImageNet | 5,000 | 5,000 | 40,000 |
| Topic Classification | 225 | 225 | 1,797 |

Seeds 0–4 generate matched splits for all six methods. Randomized adaptive prediction sets (APS) use 90% nominal coverage, the finite-sample order statistic and a minimum size of one. Each candidate recalibrates its threshold and shares both random-number seeds with its matched baseline, one for conformal calibration and one for evaluation.

**Fit.** PS minimizes negative log likelihood using a positive scalar temperature, a diagonal affine map or a full affine map. CPAC starts from the matching PS fit. Four rounds alternate threshold updates with ten epochs of SGD. The loss combines the squared gap to the target $k^{-\tau}$, cross-entropy on all fitting examples and a penalty on movement from the PS mapping. The sampling power is 3 and the batch size is 1,024.

**Select.** For each model, condition and parameterization, the runner evaluates the PS mapping and 480 CPAC updates. The reporter chooses the lowest five-seed mean of the average of standard and uniform **test** CP-ECE. Ties use closeness to 90% coverage, then smaller mean PSS. The reported test estimates therefore include the benefit of choosing a configuration on those examples. Section 5.1 describes a narrower search. The `paper` profile follows the final table-generation code. [Grid in code](../cpac/design.py)

| Grid parameter | Values in the final search |
| --- | --- |
| Training target exponent | 0.1, 0.3, 0.5, 0.7, 0.9 |
| Learning rate | 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1 |
| Cross-entropy weight | 0.01, 0.03, 0.3, 1 |
| Penalty toward the PS mapping | 0.00001, 0.0001, 0.001, 0.01 |

**Score.** Group examples by their prediction set size and compute the top-1 accuracy of each group. Retain sizes in ascending order through the first group that brings the cumulative count to at least 95% of the test set. Standard CP-ECE weights each absolute gap by its group count. Uniform CP-ECE weights each retained size equally. Each metric fits its own evaluation exponent over 0.001, 0.002, …, 1. Accuracy, coverage and average PSS use the full test split. Tables report means and population SDs across five seeds. [Metric implementation](../cpac/metrics.py)

## Where the figure data come from

| Result | How the replay builds it |
| --- | --- |
| Figure 2 | Eight CIFAR-100 ResNet-50 reliability curves from archived set sizes and top-1 correctness. The two rows compare ImageNet and random initialization at 10%, 20%, 40% and 100% of training data. Seed 4 reproduces the displayed split. |
| Figure 3 | Uniform draws, probability-weighted draws and top-1 predictions on CIFAR-100, clean ViT-Large and clean GPT-2. Curves show mean accuracy and one population SD across five seeds at shared set sizes. The sampling study uses 1,000 draws per example. Its GPT-2 split uses 1,000 calibration and 3,493 test examples. |
| Figure 4 | Pooled PS-scalar counts from five splits for ViT-Base, ViT-Large and ResNet-101 V1 on clean ImageNet and Gaussian noise at 0.1 and 0.2. The original plotting script retains 99% of examples in these panels. |
| Figure 5 | Forty points recovered from the authors' vector plots for ResNet-101 V2, seed 0. The panels compare entropy in bits within the set and over all classes for clean images and Gaussian noise at 0.8. |
| Table 3 | Five independent fits of each target family to the clean ViT-Large sampling data. The targets are $k^{-\tau}$, $e^{-\tau(k-1)}$ and $1/(1+\tau\log k)$. The logarithmic fit for uniform sampling searches through 20.000 in steps of 0.001. |

The input histograms store the count and sum of correctness for each size and seed. For a sampled prediction, correctness is the fraction of draws that hit the true class. The ViT-Large uniform inputs were regenerated from the original clean logits. Their mean sampled accuracy is **71.68%** in this replay and **71.69%** in Figure 3. All nine Table 3 means and SDs match at printed precision. The other Table 1 replay input is the count of covered examples on each split. Printed reference tables are used for comparisons and for the separately labeled paired tests from published means. [Bundled inputs](../assets) · [Reference tables](../reference)

### Recompute sampling or entropy from logits

With `requirements-fit.txt` installed, pass floating-point logits of shape `(N, C)` and integer labels of shape `(N,)`. This example replaces the uniform-sampling counts used in Figure 3 and Table 3.

```bash
python -m cpac.descriptive --logits /path/to/clean-vit-large/logits.npy --labels /path/to/clean-vit-large/labels.npy --n-cal 10000 --sampler uniform --out data/descriptive/vit-large/clean
python -m cpac.replay --descriptive-dir data/descriptive
```

For CIFAR-100 logits, use `--n-cal 2000` on the 10,000 test images. Save each five-seed run under `data/descriptive/cifar100/<initialization>_<percent>/`, for example `pretrain_20` or `rand_init_100`. The multinomial run also records top-1 correctness for Figure 2. For the historical GPT-2 logits, use `--n-cal 1000` and `data/descriptive/gpt2/clean/`.

For Figure 5, use the original ResNet-101 V2 logits if available. You can also regenerate them from ImageNet with the public V2 weights. The exporter uses a seeded Gaussian corruption for a fresh noise realization. [Torchvision ResNet-101 V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet101.html)

```bash
python -m cpac.imagenet --model resnet101-v2 --data /path/to/imagenet --out data/imagenet --fp32
clean=data/imagenet/resnet101_imagenet1k_v2_sigma_0p0
noisy=data/imagenet/resnet101_imagenet1k_v2_sigma_0p8
python -m cpac.descriptive --logits "$clean/logits.npy" --labels "$clean/labels.npy" --n-cal 10000 --sampler multinomial --seeds 0 --out data/entropy/clean
python -m cpac.descriptive --logits "$noisy/logits.npy" --labels "$noisy/labels.npy" --n-cal 10000 --sampler multinomial --seeds 0 --out data/entropy/gaussian_0.8
python -m cpac.replay --entropy-dir data/entropy
```

To rebuild the bundled inputs from the authors' original research workspace, install `requirements-fit.txt` and `pdfplumber`, then run `python -m scripts.pack_study_inputs --workspace /path/to/original/workspace --output data/repacked`. The importer also accepts `--entropy-records` for the original per-example files and `--vit-uniform` for five previously regenerated uniform runs. [Input packing script](../scripts/pack_study_inputs.py)

## Verification

The CPU replay matches 418 values at two decimal places. The bundled GPT-2 inputs match the five-seed top-1 accuracies in all 13 PS-scalar rows. Fresh CPU fitting with PyTorch 2.4.1 and NumPy 1.23.5 covered all 195 GPT-2 PS fits and all 2,405 candidate evaluations for the clean five-seed scalar comparison. On that comparison, CPAC gives 4.51% standard and 3.93% uniform CP-ECE locally, versus 4.63% and 4.13% in the paper. Both give 60.88% top-1 accuracy. Device-specific random draws in APS and floating-point differences can affect the scores and selected settings.

Full ImageNet inference and the complete 33-condition CUDA search still require a run on the study inputs and hardware. The GitHub Actions workflow exercises the CPU replay and a fresh six-method GPT-2 fit on every push and pull request. [Workflow](../.github/workflows/reproduce.yml)
