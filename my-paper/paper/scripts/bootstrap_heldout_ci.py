#!/usr/bin/env python
"""Dialogue-level bootstrap CIs for held-out conflict diagnostics.

This script reads existing JSONL prediction rows. It does not train models.
"""

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def infer_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "runs").exists() and (parent / "cast_data.py").exists():
            return parent
    return here.parents[3]


def infer_paper_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def key(row):
    return str(row["dialogue_id"]), int(row["utterance_id"])


def group_by_dialogue(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["dialogue_id"])].append(row)
    return grouped


def prob(row):
    values = row.get("prob_cal") or row.get("prob")
    if values is None:
        raise ValueError("Row has neither prob_cal nor prob")
    return [float(x) for x in values]


def weighted_f1(rows):
    if not rows:
        return None
    labels = [int(row["label"]) for row in rows]
    preds = [int(row["pred"]) for row in rows]
    classes = sorted(set(labels) | set(preds))
    total = len(labels)
    value = 0.0
    for cls in classes:
        support = sum(1 for y in labels if y == cls)
        if support == 0:
            continue
        tp = sum(1 for y, p in zip(labels, preds) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(labels, preds) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(labels, preds) if y == cls and p != cls)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        value += support * f1
    return 100.0 * value / total


def nll(rows):
    vals = []
    for row in rows:
        p = prob(row)
        label = int(row["label"])
        if 0 <= label < len(p):
            vals.append(-math.log(max(float(p[label]), 1e-12)))
    return sum(vals) / len(vals) if vals else None


def brier(rows):
    vals = []
    for row in rows:
        p = prob(row)
        label = int(row["label"])
        vals.append(sum((float(v) - (1.0 if idx == label else 0.0)) ** 2 for idx, v in enumerate(p)))
    return sum(vals) / len(vals) if vals else None


def adaptive_ece_percent(rows, bins=15):
    if not rows:
        return None
    items = []
    for row in rows:
        p = prob(row)
        conf = max(p)
        pred = int(row.get("pred", max(range(len(p)), key=lambda i: p[i])))
        items.append((conf, 1.0 if pred == int(row["label"]) else 0.0))
    items.sort(key=lambda x: x[0])
    n = len(items)
    total = 0.0
    for start in range(0, n, max(1, math.ceil(n / bins))):
        chunk = items[start : min(n, start + max(1, math.ceil(n / bins)))]
        if not chunk:
            continue
        conf_mean = sum(x[0] for x in chunk) / len(chunk)
        acc_mean = sum(x[1] for x in chunk) / len(chunk)
        total += len(chunk) / n * abs(acc_mean - conf_mean)
    return 100.0 * total


METRICS = {
    "w_f1": weighted_f1,
    "nll": nll,
    "brier": brier,
    "adaptive_ece_percent": adaptive_ece_percent,
}


def dialogue_stats(rows, n_classes=None):
    if n_classes is None:
        n_classes = max(max(int(row["label"]), int(row["pred"])) for row in rows) + 1
    grouped = {}
    for row in rows:
        did = str(row["dialogue_id"])
        item = grouped.setdefault(
            did,
            {
                "confusion": [[0 for _ in range(n_classes)] for _ in range(n_classes)],
                "nll_sum": 0.0,
                "brier_sum": 0.0,
                "count": 0,
                "ece_items": [],
            },
        )
        label = int(row["label"])
        pred = int(row["pred"])
        p = prob(row)
        if label >= n_classes or pred >= n_classes:
            continue
        item["confusion"][label][pred] += 1
        item["nll_sum"] += -math.log(max(float(p[label]), 1e-12))
        item["brier_sum"] += sum((float(v) - (1.0 if idx == label else 0.0)) ** 2 for idx, v in enumerate(p))
        item["count"] += 1
        item["ece_items"].append((float(max(p)), 1.0 if pred == label else 0.0))
    return grouped, n_classes


def add_confusion(a, b):
    for i in range(len(a)):
        row_a = a[i]
        row_b = b[i]
        for j in range(len(row_a)):
            row_a[j] += row_b[j]


def weighted_f1_from_confusion(confusion):
    n_classes = len(confusion)
    total = sum(sum(row) for row in confusion)
    if total <= 0:
        return None
    value = 0.0
    for cls in range(n_classes):
        support = sum(confusion[cls])
        if support == 0:
            continue
        tp = confusion[cls][cls]
        fp = sum(confusion[row][cls] for row in range(n_classes) if row != cls)
        fn = sum(confusion[cls][col] for col in range(n_classes) if col != cls)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        value += support * f1
    return 100.0 * value / total


def adaptive_ece_from_items(items, bins=15):
    if not items:
        return None
    items = sorted(items, key=lambda x: x[0])
    n = len(items)
    step = max(1, math.ceil(n / bins))
    total = 0.0
    for start in range(0, n, step):
        chunk = items[start : min(n, start + step)]
        conf_mean = sum(x[0] for x in chunk) / len(chunk)
        acc_mean = sum(x[1] for x in chunk) / len(chunk)
        total += len(chunk) / n * abs(acc_mean - conf_mean)
    return 100.0 * total


def aggregate_dialogue_sample(dialogue_ids, stats, n_classes):
    confusion = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    nll_sum = 0.0
    brier_sum = 0.0
    count = 0
    ece_items = []
    for did in dialogue_ids:
        item = stats[did]
        add_confusion(confusion, item["confusion"])
        nll_sum += item["nll_sum"]
        brier_sum += item["brier_sum"]
        count += item["count"]
        ece_items.extend(item["ece_items"])
    return {
        "w_f1": weighted_f1_from_confusion(confusion),
        "nll": nll_sum / count if count else None,
        "brier": brier_sum / count if count else None,
        "adaptive_ece_percent": adaptive_ece_from_items(ece_items),
    }


def percentile(values, pct):
    values = sorted(values)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * pct / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def ci(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not values:
        return {"mean": None, "low": None, "high": None, "n": 0}
    return {
        "mean": sum(values) / len(values),
        "low": percentile(values, 2.5),
        "high": percentile(values, 97.5),
        "n": len(values),
    }


def fmt(value, digits=3):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def model_configs(project_root: Path):
    return {
        "M3Net": {
            "seed": "67137/repro",
            "clean": project_root / "runs/eval_m3net_original_best/clean_rows.jsonl",
            "heldout": project_root / "runs/eval_m3net_original_best/unseen_conflict_rows.jsonl",
        },
        "CMERC-BestF1": {
            "seed": "67137",
            "clean": project_root / "runs/eval_cmerc_bestf1_seed67137_original/clean_rows.jsonl",
            "heldout": project_root / "runs/eval_cmerc_bestf1_seed67137_original/unseen_conflict_rows.jsonl",
        },
        "CAST-Baseline strict": {
            "seed": "2026",
            "clean": project_root / "runs/cast_m3net_robust_eta5_seed2026/test_clean.jsonl",
            "heldout": project_root / "runs/cast_m3net_robust_eta5_seed2026/test_unseen_conflict.jsonl",
        },
        "CAST-Baseline + CIR-damp": {
            "seed": "2026; gamma=0.3",
            "clean": project_root / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_clean.jsonl",
            "heldout": project_root / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_unseen_conflict.jsonl",
        },
    }


def bootstrap_pair(clean_rows, heldout_rows, repeats, seed):
    max_class = 0
    for row in clean_rows + heldout_rows:
        max_class = max(max_class, int(row["label"]), int(row["pred"]))
    n_classes = max_class + 1
    clean_stats, _ = dialogue_stats(clean_rows, n_classes=n_classes)
    held_stats, _ = dialogue_stats(heldout_rows, n_classes=n_classes)
    dialogue_ids = sorted(set(clean_stats) & set(held_stats))
    rng = random.Random(seed)
    samples = {name: {"clean": [], "heldout": [], "heldout_minus_clean": []} for name in METRICS}
    for _ in range(repeats):
        sampled_dialogues = [rng.choice(dialogue_ids) for _ in dialogue_ids]
        clean_metrics = aggregate_dialogue_sample(sampled_dialogues, clean_stats, n_classes)
        held_metrics = aggregate_dialogue_sample(sampled_dialogues, held_stats, n_classes)
        for metric_name in METRICS:
            c_val = clean_metrics[metric_name]
            h_val = held_metrics[metric_name]
            samples[metric_name]["clean"].append(c_val)
            samples[metric_name]["heldout"].append(h_val)
            if c_val is None or h_val is None:
                samples[metric_name]["heldout_minus_clean"].append(None)
            else:
                samples[metric_name]["heldout_minus_clean"].append(h_val - c_val)
    return {
        metric_name: {part: ci(values) for part, values in metric_values.items()}
        for metric_name, metric_values in samples.items()
    }


def render_markdown(payload):
    lines = [
        "# Held-Out Conflict Paired Bootstrap Confidence Intervals",
        "",
        "Rows are resampled by `dialogue_id` with a fixed bootstrap seed. Clean and held-out rows are sampled as paired dialogue groups. Intervals are uncertainty intervals over the fixed evaluation split, not multi-run training standard deviations.",
        "",
        f"Bootstrap repeats: {payload['repeats']}. Seed: {payload['seed']}.",
        "",
        "| Model | Run seed | Dialogue groups | Clean W-F1 | Held-out W-F1 | Delta W-F1 | Held-out NLL | Held-out Brier | Held-out adaptive ECE % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in payload["models"]:
        ci_w = item["ci"]["w_f1"]
        ci_nll = item["ci"]["nll"]["heldout"]
        ci_brier = item["ci"]["brier"]["heldout"]
        ci_ece = item["ci"]["adaptive_ece_percent"]["heldout"]
        lines.append(
            "| {model} | {seed} | {dialogues} | {clean} | {held} | {delta} | {nll} | {brier} | {ece} |".format(
                model=item["model"],
                seed=item["run_seed"],
                dialogues=item["dialogue_groups"],
                clean=f"{fmt(ci_w['clean']['mean'], 2)} [{fmt(ci_w['clean']['low'], 2)}, {fmt(ci_w['clean']['high'], 2)}]",
                held=f"{fmt(ci_w['heldout']['mean'], 2)} [{fmt(ci_w['heldout']['low'], 2)}, {fmt(ci_w['heldout']['high'], 2)}]",
                delta=f"{fmt(ci_w['heldout_minus_clean']['mean'], 2)} [{fmt(ci_w['heldout_minus_clean']['low'], 2)}, {fmt(ci_w['heldout_minus_clean']['high'], 2)}]",
                nll=f"{fmt(ci_nll['mean'], 4)} [{fmt(ci_nll['low'], 4)}, {fmt(ci_nll['high'], 4)}]",
                brier=f"{fmt(ci_brier['mean'], 4)} [{fmt(ci_brier['low'], 4)}, {fmt(ci_brier['high'], 4)}]",
                ece=f"{fmt(ci_ece['mean'], 2)} [{fmt(ci_ece['low'], 2)}, {fmt(ci_ece['high'], 2)}]",
            )
        )
    lines.extend(
        [
            "",
            "Protocol note: held-out conflict corresponds to existing `unseen_conflict` rows. These intervals support the reliability-audit boundary claim only; they do not make CAST-Baseline a robust model claim.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(infer_project_root()))
    parser.add_argument("--output-dir", default=str(infer_paper_root() / "paper_rewriting_output/experiments/p0_bootstrap_heldout"))
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    project_root = Path(args.project_root)
    output_dir = Path(args.output_dir)
    payload = {
        "project_root": str(project_root),
        "repeats": args.repeats,
        "seed": args.seed,
        "models": [],
    }
    csv_rows = []
    for model_name, cfg in model_configs(project_root).items():
        clean_rows = read_jsonl(cfg["clean"])
        heldout_rows = read_jsonl(cfg["heldout"])
        dialogue_groups = len(set(str(row["dialogue_id"]) for row in clean_rows) & set(str(row["dialogue_id"]) for row in heldout_rows))
        intervals = bootstrap_pair(clean_rows, heldout_rows, args.repeats, args.seed)
        point = {
            "clean": {name: fn(clean_rows) for name, fn in METRICS.items()},
            "heldout": {name: fn(heldout_rows) for name, fn in METRICS.items()},
        }
        item = {
            "model": model_name,
            "run_seed": cfg["seed"],
            "paths": {"clean": str(cfg["clean"]), "heldout": str(cfg["heldout"])},
            "n_clean": len(clean_rows),
            "n_heldout": len(heldout_rows),
            "dialogue_groups": dialogue_groups,
            "point": point,
            "ci": intervals,
        }
        payload["models"].append(item)
        for metric_name in METRICS:
            for part in ["clean", "heldout", "heldout_minus_clean"]:
                metric_ci = intervals[metric_name][part]
                csv_rows.append(
                    {
                        "model": model_name,
                        "run_seed": cfg["seed"],
                        "metric": metric_name,
                        "part": part,
                        "mean": metric_ci["mean"],
                        "low": metric_ci["low"],
                        "high": metric_ci["high"],
                        "bootstrap_n": metric_ci["n"],
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "heldout_bootstrap_ci.json", payload)
    (output_dir / "heldout_bootstrap_ci.md").write_text(render_markdown(payload), encoding="utf-8")
    with (output_dir / "heldout_bootstrap_ci.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "run_seed", "metric", "part", "mean", "low", "high", "bootstrap_n"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote held-out bootstrap CIs to {output_dir}")


if __name__ == "__main__":
    main()
