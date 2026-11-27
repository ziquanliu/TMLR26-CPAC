"""Generate ImageNet logits for the Table 1 ViTs or the Figure 5 ResNet-101."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Callable, Optional, Sequence
import zlib

import numpy as np
import torch

from .benchmarks import PREFIX, VISION, imagenet_name

ENTROPY_CONDITIONS = ("clean", "gaussian_0.8")


@dataclass
class ImageClassifier:
    forward: Callable
    transform: Callable
    mean: Sequence[float]
    std: Sequence[float]
    revision: Optional[str]


def dataset_for(path, transform):
    from torchvision.datasets import ImageFolder, ImageNet
    val = path / "val"
    if val.is_dir():
        dataset = ImageFolder(val, transform)
    elif (path / "ILSVRC2012_img_val.tar").is_file():
        dataset = ImageNet(str(path), split="val", transform=transform)
    else:
        dataset = ImageFolder(path, transform)
    if len(dataset.classes) != 1000 or len(dataset) != 50000:
        raise ValueError("Expected 50,000 validation images in 1,000 ImageNet class directories")
    return dataset


def image_transform(processor):
    from torchvision import transforms
    from torchvision.transforms.functional import pil_to_tensor
    size = processor.size
    if "height" in size and "width" in size:
        shape = (size["height"], size["width"])
    else:
        shape = (size["shortest_edge"],) * 2
    modes = {0: "NEAREST", 1: "LANCZOS", 2: "BILINEAR", 3: "BICUBIC", 4: "BOX", 5: "HAMMING"}
    interpolation = getattr(transforms.InterpolationMode, modes[int(processor.resample)])
    ops = [transforms.Resize(shape, interpolation=interpolation, antialias=True)]
    if getattr(processor, "do_center_crop", False):
        crop = processor.crop_size
        ops.append(transforms.CenterCrop((crop["height"], crop["width"])))
    ops.extend([pil_to_tensor, transforms.ConvertImageDtype(torch.float32)])
    return transforms.Compose(ops)


def load_classifier(name, revision, device):
    if name == "resnet101-v2":
        from torchvision import transforms
        from torchvision.models import ResNet101_Weights, resnet101
        weights = ResNet101_Weights.IMAGENET1K_V2
        prep = weights.transforms()
        transform = transforms.Compose([
            transforms.Resize(prep.resize_size, interpolation=prep.interpolation, antialias=prep.antialias),
            transforms.CenterCrop(prep.crop_size),
            transforms.ToTensor(),
        ])
        model = resnet101(weights=weights).eval().to(device)
        return ImageClassifier(model, transform, prep.mean, prep.std, weights.url)

    from transformers import AutoImageProcessor, AutoModelForImageClassification
    model_id = f"google/{name}-patch16-224"
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, use_fast=False)
    model = AutoModelForImageClassification.from_pretrained(model_id, revision=revision).eval().to(device)
    if int(model.config.num_labels) != 1000:
        raise ValueError("Expected a 1,000-class ImageNet checkpoint")

    def forward(pixels):
        return model(pixel_values=pixels).logits

    return ImageClassifier(forward, image_transform(processor), processor.image_mean, processor.image_std,
                           getattr(model.config, "_commit_hash", None) or revision)


def perturb(x, condition, generator):
    if condition == "clean":
        return x
    family, value = condition.split("_")
    if family == "gaussian":
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        return (x + float(value) * noise).clamp_(0, 1)
    if family == "dropout":
        u = torch.rand((len(x), 1, *x.shape[2:]), generator=generator, device=x.device, dtype=x.dtype)
        return x * (u >= float(value))
    from torchvision.transforms.functional import gaussian_blur
    return gaussian_blur(x, [int(value), int(value)])


def export_condition(classifier, loader, condition, args, device):
    dest = args.out / imagenet_name(args.model, condition)
    tag = dest.name[len(PREFIX[args.model]) + 1:]
    # The original generator assigned each corruption its own stream.
    seed = args.seed + zlib.crc32(tag.encode("utf-8"))
    gen = torch.Generator(device=device).manual_seed(seed)
    use_amp = device.type == "cuda" and not args.fp32
    mean = torch.tensor(classifier.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(classifier.std, device=device).view(1, 3, 1, 1)
    spec = dict(model=args.model, revision=classifier.revision,
                condition=condition, corruption_seed=seed, images=len(loader.dataset),
                batch_size=loader.batch_size, cuda_fp16=use_amp, device_type=device.type,
                torch=str(torch.__version__))
    if dest.exists():
        meta = dest / "inference.json"
        if (meta.is_file() and json.loads(meta.read_text()) == spec and
                all((dest / name).is_file() for name in ("logits.npy", "labels.npy"))):
            print(f"{condition} already complete")
            return
        raise FileExistsError(f"{dest} exists with different or incomplete inputs. Choose another --out.")
    with tempfile.TemporaryDirectory(dir=args.out, prefix=".inference-") as work:
        stage = Path(work) / "complete"
        stage.mkdir()
        logits = np.lib.format.open_memmap(stage / "logits.npy", mode="w+", dtype=np.float32,
                                           shape=(len(loader.dataset), 1000))
        labels = np.empty(len(loader.dataset), dtype=np.int64)
        offset, correct = 0, 0
        with torch.inference_mode():
            for batch, (images, y) in enumerate(loader):
                x = perturb(images.to(device), condition, gen)
                with torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext():
                    values = classifier.forward((x - mean) / std).float().cpu().numpy()
                end = offset + len(y)
                logits[offset:end], labels[offset:end] = values, y.numpy()
                correct += int((values.argmax(1) == labels[offset:end]).sum())
                offset = end
                if (batch + 1) % 100 == 0:
                    print(f"{condition}: {offset}/{len(loader.dataset)}", flush=True)
        if offset != len(labels):
            raise RuntimeError("Incomplete inference, retry the condition")
        logits.flush()
        del logits
        np.save(stage / "labels.npy", labels, allow_pickle=False)
        (stage / "inference.json").write_text(json.dumps(spec, indent=2) + "\n")
        stage.rename(dest)
    print(f"{condition}: {100 * correct/offset:.2f}% top-1 → {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("vit-base", "vit-large", "resnet101-v2"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="ImageNet val tree or root with the official archives")
    parser.add_argument("--out", type=Path, default=Path("data/imagenet"))
    parser.add_argument("--condition", nargs="+", choices=VISION + ("gaussian_0.8",))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, help="Paper defaults are 64 for ViT-B and 32 for ViT-L")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--revision", help="Optional Hugging Face commit for the checkpoint and processor")
    parser.add_argument("--fp32", action="store_true", help="Run CUDA inference in full precision")
    args = parser.parse_args()
    conditions = ENTROPY_CONDITIONS if args.model == "resnet101-v2" else VISION
    if args.condition and set(args.condition) - set(conditions):
        parser.error(f"Choose {args.model} conditions from {conditions}")
    if args.model == "resnet101-v2" and args.revision:
        parser.error("ResNet-101 uses the fixed torchvision IMAGENET1K_V2 checkpoint")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        parser.error("The inference generator supports CPU and CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    batch_size = args.batch_size if args.batch_size is not None else (32 if args.model == "vit-large" else 64)
    if batch_size < 1 or args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("Expected positive batch size, nonnegative worker count and a 32-bit seed")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    classifier = load_classifier(args.model, args.revision, device)
    dataset = dataset_for(args.data, classifier.transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         num_workers=args.workers, pin_memory=device.type == "cuda",
                                         persistent_workers=args.workers > 0)
    args.out.mkdir(parents=True, exist_ok=True)
    for condition in args.condition or conditions:
        export_condition(classifier, loader, condition, args, device)


if __name__ == "__main__":
    main()
