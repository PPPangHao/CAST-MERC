#!/usr/bin/env python
"""Confidence diagnostics over clean, seen, and held-out conflict rows."""

import argparse
import csv
import json
import math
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
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def row_key(row):
    return str(row["dialogue_id"]), int(row["utterance_id"])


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
            vals.append(-math.log(max(p[label], 1e-12)))
    return sum(vals) / len(vals) if vals else None


def brier(rows):
    vals = []
    for row in rows:
        p = prob(row)
        label = int(row["label"])
        vals.append(sum((v - (1.0 if idx == label else 0.0)) ** 2 for idx, v in enumerate(p)))
    return sum(vals) / len(vals) if vals else None


def adaptive_ece_percent(rows, bins=15):
    items = []
    for row in rows:
        p = prob(row)
        pred = int(row.get("pred", max(range(len(p)), key=lambda idx: p[idx])))
        items.append((max(p), 1.0 if pred == int(row["label"]) else 0.0))
    if not items:
        return None
    items.sort(key=lambda x: x[0])
    n = len(items)
    step = max(1, math.ceil(n / bins))
    total = 0.0
    for start in range(0, n, step):
        chunk = items[start : min(n, start + step)]
        conf = sum(x[0] for x in chunk) / len(chunk)
        acc = sum(x[1] for x in chunk) / len(chunk)
        total += len(chunk) / n * abs(acc - conf)
    return 100.0 * total


def percentile(values, pct):
    values = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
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


def summarize(values):
    values = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not values:
        return None
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "median": percentile(values, 50),
        "q05": percentile(values, 5),
        "q25": percentile(values, 25),
        "q75": percentile(values, 75),
        "q95": percentile(values, 95),
        "min": min(values),
        "max": max(values),
    }


def pair_deltas(clean_rows, conflict_rows):
    clean_by_key = {row_key(row): row for row in clean_rows}
    deltas = []
    by_type = {}
    for row in conflict_rows:
        clean = clean_by_key.get(row_key(row))
        if clean is None:
            continue
        delta = float(row.get("confidence_cal", max(prob(row)))) - float(clean.get("confidence_cal", max(prob(clean))))
        deltas.append(delta)
        ctype = row.get("conflict_type", "unknown")
        by_type.setdefault(ctype, []).append(delta)
    return deltas, by_type


def cir_at(deltas, tau):
    if not deltas:
        return None
    return sum(1 for delta in deltas if delta > tau) / len(deltas)


def model_configs(project_root: Path):
    return {
        "M3Net": {
            "seed": "67137/repro",
            "paths": {
                "clean": project_root / "runs/eval_m3net_original_best/clean_rows.jsonl",
                "seen": project_root / "runs/eval_m3net_original_best/seen_conflict_rows.jsonl",
                "heldout": project_root / "runs/eval_m3net_original_best/unseen_conflict_rows.jsonl",
            },
        },
        "CMERC-BestF1": {
            "seed": "67137",
            "paths": {
                "clean": project_root / "runs/eval_cmerc_bestf1_seed67137_original/clean_rows.jsonl",
                "seen": project_root / "runs/eval_cmerc_bestf1_seed67137_original/seen_conflict_rows.jsonl",
                "heldout": project_root / "runs/eval_cmerc_bestf1_seed67137_original/unseen_conflict_rows.jsonl",
            },
        },
        "CAST-Baseline strict": {
            "seed": "2026",
            "paths": {
                "clean": project_root / "runs/cast_m3net_robust_eta5_seed2026/test_clean.jsonl",
                "seen": project_root / "runs/cast_m3net_robust_eta5_seed2026/test_seen_conflict.jsonl",
                "heldout": project_root / "runs/cast_m3net_robust_eta5_seed2026/test_unseen_conflict.jsonl",
            },
        },
        "CAST-Baseline + CIR-damp": {
            "seed": "2026; gamma=0.3",
            "paths": {
                "clean": project_root / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_clean.jsonl",
                "seen": project_root / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_seen_conflict.jsonl",
                "heldout": project_root / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_unseen_conflict.jsonl",
            },
        },
    }


def fmt(value, digits=3):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def render_markdown(payload):
    lines = [
        "# Confidence Diagnostics",
        "",
        "Metrics are computed from existing prediction rows. CIR and delta statistics are paired against clean rows by `dialogue_id` and `utterance_id`; clean rows have no perturbation pair, so their CIR/delta fields are reported as N/A.",
        "",
        "| Model | Protocol | N | W-F1 | NLL | Brier | Adaptive ECE % | CIR@0 | CIR@0.01 | CIR@0.03 | CIR@0.05 | Mean delta | Median delta | Q05 delta | Q95 delta |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["rows"]:
        delta = row.get("delta_statistics") or {}
        cir = row.get("cir") or {}
        lines.append(
            f"| {row['model']} | {row['protocol']} | {row['n']} | {fmt(row['w_f1'], 2)} | {fmt(row['nll'], 4)} | {fmt(row['brier'], 4)} | {fmt(row['adaptive_ece_percent'], 2)} | "
            f"{fmt(cir.get('0.00'), 4)} | {fmt(cir.get('0.01'), 4)} | {fmt(cir.get('0.03'), 4)} | {fmt(cir.get('0.05'), 4)} | "
            f"{fmt(delta.get('mean'), 4)} | {fmt(delta.get('median'), 4)} | {fmt(delta.get('q05'), 4)} | {fmt(delta.get('q95'), 4)} |"
        )
    lines.extend(
        [
            "",
            "Interpretation guard: these diagnostics strengthen the protocol-level reliability audit. They should not be phrased as evidence that CAST-Baseline is broadly robust or interpretable.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(infer_project_root()))
    parser.add_argument("--output-dir", default=str(infer_paper_root() / "paper_rewriting_output/experiments/p0_confidence_diagnostics"))
    args = parser.parse_args()
    project_root = Path(args.project_root)
    output_dir = Path(args.output_dir)

    payload = {"project_root": str(project_root), "rows": [], "by_conflict_type": []}
    csv_rows = []
    for model, cfg in model_configs(project_root).items():
        loaded = {protocol: read_jsonl(path) for protocol, path in cfg["paths"].items()}
        clean_rows = loaded["clean"]
        for protocol in ["clean", "seen", "heldout"]:
            rows = loaded[protocol]
            item = {
                "model": model,
                "run_seed": cfg["seed"],
                "protocol": protocol,
                "path": str(cfg["paths"][protocol]),
                "n": len(rows),
                "w_f1": weighted_f1(rows),
                "nll": nll(rows),
                "brier": brier(rows),
                "adaptive_ece_percent": adaptive_ece_percent(rows),
                "cir": None,
                "delta_statistics": None,
            }
            if protocol != "clean":
                deltas, by_type = pair_deltas(clean_rows, rows)
                item["paired_n"] = len(deltas)
                item["cir"] = {f"{tau:.2f}": cir_at(deltas, tau) for tau in [0.0, 0.01, 0.03, 0.05]}
                item["delta_statistics"] = summarize(deltas)
                for ctype, ctype_deltas in sorted(by_type.items()):
                    payload["by_conflict_type"].append(
                        {
                            "model": model,
                            "protocol": protocol,
                            "conflict_type": ctype,
                            "n": len(ctype_deltas),
                            "cir": {f"{tau:.2f}": cir_at(ctype_deltas, tau) for tau in [0.0, 0.01, 0.03, 0.05]},
                            "delta_statistics": summarize(ctype_deltas),
                        }
                    )
            payload["rows"].append(item)
            flat = {
                "model": model,
                "run_seed": cfg["seed"],
                "protocol": protocol,
                "n": len(rows),
                "w_f1": item["w_f1"],
                "nll": item["nll"],
                "brier": item["brier"],
                "adaptive_ece_percent": item["adaptive_ece_percent"],
            }
            if item["cir"]:
                flat.update({f"cir_at_{k}": v for k, v in item["cir"].items()})
            if item["delta_statistics"]:
                flat.update({f"delta_{k}": v for k, v in item["delta_statistics"].items() if k != "n"})
            csv_rows.append(flat)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "confidence_diagnostics.json", payload)
    (output_dir / "confidence_diagnostics.md").write_text(render_markdown(payload), encoding="utf-8")
    fieldnames = sorted({key for row in csv_rows for key in row})
    with (output_dir / "confidence_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote confidence diagnostics to {output_dir}")


if __name__ == "__main__":
    main()

