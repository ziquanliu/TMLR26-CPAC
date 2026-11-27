"""Select CPAC across matched seeds and write tables, paper deltas and paired tests."""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing

import numpy as np

from .benchmarks import CONDITIONS, METRICS, ROOT, SEEDS, VARIANTS
from .design import add_scope, candidates, run_path, scope
from .io import read_csv, write_csv


def summarize(key, records):
    row = dict(key)
    row["n_seeds"] = len(records)
    for metric in METRICS:
        values = np.array([r[metric] for r in records], dtype=float)
        row[f"{metric}_mean"] = float(values.mean())
        row[f"{metric}_sd"] = float(values.std(ddof=0))
    return row


def reference_deltas(rows, table):
    keys = ("model", "condition", "method")
    lookup = {tuple(row[k] for k in keys): row for row in read_csv(ROOT / "reference" / f"table{table}.csv")}
    deltas = []
    for row in rows:
        ref = lookup[tuple(row[k] for k in keys)]
        for metric in METRICS:
            for stat in ("mean", "sd"):
                field = f"{metric}_{stat}"
                computed, printed = row[field], float(ref[field])
                deltas.append({**{k: row[k] for k in keys}, "metric": metric, "statistic": stat,
                               "computed": computed, "paper": printed, "delta": computed - printed,
                               "matches_at_2dp": f"{computed:.2f}" == ref[field]})
    return deltas


def paired_tests(rows, group):
    """One pair per condition (and model when pooled). Report differences in percentage points."""
    from scipy.stats import ttest_rel
    by_method = {}
    for row in rows:
        by_method.setdefault(row["method"], {})[(row["model"], row["condition"])] = row
    tests = []
    for ps, ps_rows in by_method.items():
        if not ps.startswith("ps-"):
            continue
        variant = ps[3:]
        other = by_method.get("cpac-" + variant, {})
        keys = sorted(set(ps_rows) & set(other))
        if len(keys) < 2:
            continue
        for metric in ("std_cp_ece", "uni_cp_ece"):
            field = metric + "_mean"
            base = np.array([float(ps_rows[k][field]) for k in keys])
            cpac = np.array([float(other[k][field]) for k in keys])
            diff = base - cpac
            if np.all(diff == diff[0]):
                p = 1.0 if diff[0] == 0 else 0.0
            else:
                p = float(ttest_rel(base, cpac).pvalue)
            tests.append(dict(group=group, variant=variant, metric=metric, pairs=len(keys),
                              ps_minus_cpac_pp=float(diff.mean()), p_two_sided=p))
    return tests


def read_task(args, condition, variant, seed, grid):
    path = run_path(args, condition, variant, seed)
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run python -m cpac.run with the same scope first.")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        meta = json.loads(db.execute("SELECT value FROM metadata WHERE id=1").fetchone()[0])
        saved = db.execute("SELECT id, config, metrics FROM scores ORDER BY id").fetchall()
    if (meta["model"], meta["condition"], meta["variant"], meta["seed"], meta["profile"]) != (
            args.model, condition, variant, seed, args.profile):
        raise ValueError(f"Run identity mismatch in {path}")
    if len(saved) != len(grid) or any(i != j or json.loads(cfg) != grid[j]
                                      for j, (i, cfg, _) in enumerate(saved)):
        raise ValueError(f"Incomplete or incompatible grid in {path}. Resume the fit before reporting.")
    return meta, [json.loads(row[2]) for row in saved]


def collect(args, conditions, variants, seeds):
    grid = candidates(args.profile)
    rows, per_seed, selections = [], [], []
    for condition in conditions:
        input_hash = None
        for variant in variants:
            scores = []
            for seed in seeds:
                meta, by_candidate = read_task(args, condition, variant, seed, grid)
                if input_hash is not None and input_hash != meta["data_sha256"]:
                    raise ValueError(f"Mixed input arrays for {condition}")
                input_hash = meta["data_sha256"]
                scores.append(by_candidate)
            outputs = [("ps-" + variant, 0)]
            if len(grid) > 1:
                def rank(i):
                    values = [s[i] for s in scores]
                    combined = np.mean([(r["std_cp_ece"] + r["uni_cp_ece"]) / 2 for r in values])
                    deviation = abs(np.mean([r["coverage"] for r in values]) - 90)
                    pss = np.mean([r["pss"] for r in values])
                    config = grid[i] or {}
                    return combined, deviation, pss, bool(config), repr(tuple(config.values()))

                winner = min(range(len(grid)), key=rank)
                outputs.append(("cpac-" + variant, winner))
                selections.append(dict(model=args.model, condition=condition, variant=variant,
                                       criterion="mean over seeds of (test Std + test Uni CP-ECE)/2",
                                       candidate=winner, candidates=len(grid), n_seeds=len(seeds),
                                       config=json.dumps(grid[winner], sort_keys=True)))
            for method, i in outputs:
                key = dict(model=args.model, condition=condition, method=method)
                records = [s[i] for s in scores]
                rows.append(summarize(key, records))
                per_seed.extend({**key, "seed": seed, "candidate": i, **r} for seed, r in zip(seeds, records))
    return rows, per_seed, selections


def write_markdown(path, rows, table):
    lines = [f"# Table {table}", "",
             "Cells give the mean (population SD) over the selected seeds. PSS is in labels per example. "
             "All other metrics are percentages.", "",
             "| Model | Condition | Method | Std CP-ECE | Uni CP-ECE | Accuracy | Coverage | PSS |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        cells = [row["model"], row["condition"], row["method"]]
        cells.extend(f"{row[m + '_mean']:.2f} ({row[m + '_sd']:.2f})" for m in METRICS)
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def joint_tables(args):
    """Assemble the manuscript tables and the 20-condition paired ViT comparison."""
    dest = args.out / "paper" / "tables"
    all_rows, all_seeds, all_selections, tests, deltas = [], [], [], [], []
    for model in CONDITIONS:
        opts = argparse.Namespace(**{**vars(args), "model": model})
        rows, per_seed, winners = collect(opts, CONDITIONS[model], VARIANTS, SEEDS)
        all_rows.extend(rows)
        all_seeds.extend(per_seed)
        all_selections.extend(winners)
        tests.extend(paired_tests(rows, model))
    for number in (1, 2):
        rows = [r for r in all_rows if (r["model"] == "gpt2") == (number == 2)]
        write_csv(dest / f"table{number}.csv", rows)
        write_markdown(dest / f"table{number}.md", rows, number)
        deltas.extend(reference_deltas(rows, number))
        if number == 1:
            tests.extend(paired_tests(rows, "both ViTs"))
    write_csv(dest / "paired_tests.csv", tests)
    write_csv(dest / "per_seed.csv", all_seeds)
    write_csv(dest / "selection.csv", all_selections)
    write_csv(dest / "paper_deltas.csv", deltas)
    print(f"Wrote both full tables and their paired comparisons to {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scope(parser)
    parser.add_argument("--all-models", action="store_true", help="Assemble both full, five-seed manuscript tables")
    args = parser.parse_args()
    args.out = args.out.resolve()
    try:
        if args.all_models:
            if (args.profile != "paper" or args.condition or set(args.variant) != set(VARIANTS)
                    or (args.seeds is not None and sorted(args.seeds) != list(SEEDS))):
                parser.error("--all-models requires --profile paper and the complete conditions, variants and seeds")
            joint_tables(args)
            return
        conditions, variants, seeds = scope(args)
        rows, per_seed, selections = collect(args, conditions, variants, seeds)
    except (ValueError, sqlite3.Error) as error:
        parser.exit(2, f"{error}\n")
    all_conditions = tuple(conditions) == CONDITIONS[args.model]
    condition_tag = "all" if all_conditions else "+".join(conditions)
    tag = f"{condition_tag}__{'+'.join(variants)}__seeds-{''.join(map(str, seeds))}"
    dest = args.out / args.profile / "reports" / args.model / tag
    table = 2 if args.model == "gpt2" else 1
    write_csv(dest / f"table{table}.csv", rows)
    write_markdown(dest / f"table{table}.md", rows, table)
    write_csv(dest / "per_seed.csv", per_seed)
    if selections:
        write_csv(dest / "selection.csv", selections)
    if len(conditions) >= 2 and selections:
        write_csv(dest / "paired_tests.csv", paired_tests(rows, args.model))
    if seeds == SEEDS and args.profile in ("ps", "paper"):
        write_csv(dest / "paper_deltas.csv", reference_deltas(rows, table))
    for row in rows:
        print(f"{row['condition']:14} {row['method']:14} "
              f"Std {row['std_cp_ece_mean']:6.2f}   Uni {row['uni_cp_ece_mean']:6.2f}   "
              f"Acc {row['accuracy_mean']:6.2f}   Cov {row['coverage_mean']:6.2f}   PSS {row['pss_mean']:6.2f}")
    print(f"Wrote {len(rows)} rows to {dest}")


if __name__ == "__main__":
    main()
