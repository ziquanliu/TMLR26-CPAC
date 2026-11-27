"""Search grids and conventions shared by the fitter and the table reporter."""
from __future__ import annotations

import itertools
from pathlib import Path

from .benchmarks import CONDITIONS, SEEDS, VARIANTS

PROFILES = ("quick", "ps", "paper")


def candidates(profile):
    """Candidate zero is the fitted PS mapping. Remaining entries update it with CPAC."""
    grid = [(0.5, 0.03, 0.03, 0.0001)]
    if profile == "ps":
        grid = []
    elif profile == "paper":
        grid = itertools.product((0.1, 0.3, 0.5, 0.7, 0.9),
                                 (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1),
                                 (0.01, 0.03, 0.3, 1.0), (1e-5, 1e-4, 1e-3, 1e-2))
    elif profile != "quick":
        raise ValueError(f"Unknown profile {profile}")
    return [None] + [dict(lambda_k=tau, learning_rate=lr, lambda_nll=nll, regularization=reg)
                     for tau, lr, nll, reg in grid]


def add_scope(parser):
    parser.add_argument("--model", choices=CONDITIONS, default="gpt2")
    parser.add_argument("--condition", nargs="+", help="Condition names within the selected model")
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--profile", choices=PROFILES, default="quick")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Run database root")


def scope(args):
    seeds = args.seeds if args.seeds is not None else ([0] if args.profile == "quick" else SEEDS)
    conditions = args.condition or (["clean"] if args.profile == "quick" else CONDITIONS[args.model])
    unknown = set(conditions) - set(CONDITIONS[args.model])
    if unknown:
        raise ValueError(f"Unknown {args.model} conditions {sorted(unknown)}. Choose from {CONDITIONS[args.model]}")
    if any(len(items) != len(set(items)) for items in (seeds, conditions, args.variant)):
        raise ValueError("Each seed, variant and condition must occur once")
    return tuple(conditions), tuple(args.variant), tuple(sorted(seeds))


def run_path(args, condition, variant, seed):
    return args.out / args.profile / "runs" / args.model / condition / variant / f"seed-{seed}.sqlite"
