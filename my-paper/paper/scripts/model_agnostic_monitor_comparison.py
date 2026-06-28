#!/usr/bin/env python
"""Model-agnostic uncertainty monitor comparison from existing logits/probabilities."""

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


def entropy_score(values):
    p = [max(float(x), 1e-12) for x in values]
    return -sum(x * math.log(x) for x in p) / math.log(len(p))


def margin_score(values):
    p = sorted(float(x) for x in values)
    if len(p) < 2:
        return 1.0
    return 1.0 - (p[-1] - p[-2])


def energy_score(row):
    logits = row.get("logits_cal")
    if logits is None:
        return None
    logits = [float(x) for x in logits]
    max_logit = max(logits)
    logsumexp = max_logit + math.log(sum(math.exp(x - max_logit) for x in logits))
    return -logsumexp


def risk_scores(row):
    p = prob(row)
    scores = {
        "msp": 1.0 - max(p),
        "entropy": entropy_score(p),
        "margin": margin_score(p),
    }
    if "risk" in row:
        scores["model_risk"] = float(row["risk"])
    energy = energy_score(row)
    if energy is not None:
        scores["energy"] = energy
    return scores


def percentile(values, pct):
    values = sorted(float(v) for v in values)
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


def roc_auc(binary_labels, scores):
    pairs = [(float(s), int(y)) for y, s in zip(binary_labels, scores)]
    positives = sum(y for _, y in pairs)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return None
    pairs.sort(key=lambda x: x[0])
    rank_sum = 0.0
    idx = 0
    while idx < len(pairs):
        end = idx + 1
        while end < len(pairs) and pairs[end][0] == pairs[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for j in range(idx, end):
            if pairs[j][1] == 1:
                rank_sum += avg_rank
        idx = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def selective_metrics(rows, risks):
    n = len(rows)
    labels = [int(row["label"]) for row in rows]
    preds = [int(row["pred"]) for row in rows]
    correct = [1 if int(row["pred"]) == int(row["label"]) else 0 for row in rows]
    wrong = [1 - x for x in correct]
    order = sorted(range(n), key=lambda idx: risks[idx])
    sorted_wrong = [wrong[idx] for idx in order]
    coverages = []
    selective_risk = []
    running_wrong = 0
    for rank, is_wrong in enumerate(sorted_wrong, start=1):
        running_wrong += is_wrong
        coverages.append(rank / n)
        selective_risk.append(running_wrong / rank)
    aurc = 0.0
    for idx in range(1, n):
        width = coverages[idx] - coverages[idx - 1]
        aurc += width * (selective_risk[idx] + selective_risk[idx - 1]) / 2.0
    keep = max(1, math.ceil(0.9 * n))
    selected = order[:keep]
    selected_rows = [{"label": labels[idx], "pred": preds[idx]} for idx in selected]
    return {
        "aurc": aurc,
        "risk_at_90": selective_risk[min(keep - 1, n - 1)],
        "selective_w_f1_at_90": weighted_f1(selected_rows),
        "wrong_auroc": roc_auc(wrong, risks),
    }


def protocol_file(directory: Path, protocol: str):
    if directory.name.startswith("cast_"):
        mapping = {
            "clean": "test_clean.jsonl",
            "seen": "test_seen_conflict.jsonl",
            "heldout": "test_unseen_conflict.jsonl",
        }
    else:
        mapping = {
            "clean": "clean_rows.jsonl",
            "seen": "seen_conflict_rows.jsonl",
            "heldout": "unseen_conflict_rows.jsonl",
        }
    return directory / mapping[protocol]


def single_configs(project_root: Path):
    return {
        "M3Net": project_root / "runs/eval_m3net_original_best",
        "CMERC-BestF1": project_root / "runs/eval_cmerc_bestf1_seed67137_original",
        "CAST-Baseline strict": project_root / "runs/cast_m3net_robust_eta5_seed2026",
        "CAST-Baseline + CIR-damp": project_root / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3",
    }


def ensemble_configs(project_root: Path):
    return {
        "M3Net ensemble": [
            project_root / "runs/eval_m3net_original_best",
            project_root / "runs/eval_m3net_seed1475",
            project_root / "runs/eval_m3net_seed2026",
        ],
        "CMERC ensemble": [
            project_root / "runs/eval_cmerc_bestf1_seed67137_original",
            project_root / "runs/eval_cmerc_bestf1_seed67137_rerun",
            project_root / "runs/eval_cmerc_bestf1_seed1475",
        ],
        "CAST ensemble": [
            project_root / "runs/cast_m3net_robust_eta5",
            project_root / "runs/cast_m3net_robust_eta5_seed1475",
            project_root / "runs/cast_m3net_robust_eta5_seed2026",
        ],
    }


def ensemble_rows(paths, protocol):
    runs = []
    for path in paths:
        run_rows = sorted(read_jsonl(protocol_file(path, protocol)), key=row_key)
        runs.append(run_rows)
    keys = [[row_key(row) for row in rows] for rows in runs]
    if any(item != keys[0] for item in keys[1:]):
        raise ValueError(f"Ensemble rows are not aligned for {protocol}: {paths}")
    out = []
    for idx, base in enumerate(runs[0]):
        member_probs = [[float(x) for x in prob(run[idx])] for run in runs]
        classes = len(member_probs[0])
        avg = [sum(member[c] for member in member_probs) / len(member_probs) for c in range(classes)]
        pred = max(range(classes), key=lambda c: avg[c])
        variance = sum(sum((member[c] - avg[c]) ** 2 for c in range(classes)) for member in member_probs) / len(member_probs)
        out.append(
            {
                "dialogue_id": base["dialogue_id"],
                "utterance_id": base["utterance_id"],
                "label": int(base["label"]),
                "pred": int(pred),
                "correct": 1 if pred == int(base["label"]) else 0,
                "prob_cal": avg,
                "ensemble_variance": variance,
            }
        )
    return out


def fmt(value, digits=3):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def render_markdown(payload):
    lines = [
        "# Model-Agnostic Monitor Comparison",
        "",
        "Risk scores are computed from existing probabilities/logits. MSP, entropy, and margin are model-agnostic probability monitors. Energy is reported only for rows that contain `logits_cal`. Ensemble rows use probability averaging over existing member outputs; no new ensemble training is run here.",
        "",
        "## Single-Run Monitors",
        "",
        "| Model | Protocol | Score | W-F1 | AURC | Risk@90 % | Sel. W-F1@90 | Wrong AUROC |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["single_run"]:
        lines.append(
            f"| {row['model']} | {row['protocol']} | {row['score']} | {fmt(row['w_f1'], 2)} | {fmt(row['aurc'], 4)} | {fmt(row['risk_at_90'] * 100.0 if row['risk_at_90'] is not None else None, 2)} | {fmt(row['selective_w_f1_at_90'], 2)} | {fmt(row['wrong_auroc'], 4)} |"
        )
    lines.extend(
        [
            "",
            "## Existing Ensemble Controls",
            "",
            "| Ensemble | Protocol | Score | W-F1 | AURC | Risk@90 % | Sel. W-F1@90 | Wrong AUROC |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["ensemble"]:
        lines.append(
            f"| {row['model']} | {row['protocol']} | {row['score']} | {fmt(row['w_f1'], 2)} | {fmt(row['aurc'], 4)} | {fmt(row['risk_at_90'] * 100.0 if row['risk_at_90'] is not None else None, 2)} | {fmt(row['selective_w_f1_at_90'], 2)} | {fmt(row['wrong_auroc'], 4)} |"
        )
    lines.extend(
        [
            "",
            "Protocol note: this table supports the claim that CAST-MERC can audit probability-producing MERC systems and simple external uncertainty monitors. It should not be written as a CAST-Baseline-only advantage.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(infer_project_root()))
    parser.add_argument("--output-dir", default=str(infer_paper_root() / "paper_rewriting_output/experiments/p1_model_agnostic_monitors"))
    args = parser.parse_args()
    project_root = Path(args.project_root)
    output_dir = Path(args.output_dir)
    payload = {"project_root": str(project_root), "single_run": [], "ensemble": [], "missing": []}

    for model, directory in single_configs(project_root).items():
        for protocol in ["clean", "seen", "heldout"]:
            path = protocol_file(directory, protocol)
            rows = read_jsonl(path)
            score_names = sorted({name for row in rows[:1] for name in risk_scores(row)})
            if "energy" not in score_names:
                payload["missing"].append({"model": model, "protocol": protocol, "missing": "energy", "reason": "rows do not contain logits_cal"})
            for score_name in score_names:
                risks = [risk_scores(row)[score_name] for row in rows]
                metrics = selective_metrics(rows, risks)
                payload["single_run"].append(
                    {
                        "model": model,
                        "protocol": protocol,
                        "path": str(path),
                        "score": score_name,
                        "n": len(rows),
                        "w_f1": weighted_f1(rows),
                        **metrics,
                    }
                )

    for model, paths in ensemble_configs(project_root).items():
        for protocol in ["clean", "seen", "heldout"]:
            rows = ensemble_rows(paths, protocol)
            score_map = {
                "ensemble_msp": [1.0 - max(prob(row)) for row in rows],
                "ensemble_entropy": [entropy_score(prob(row)) for row in rows],
                "ensemble_margin": [margin_score(prob(row)) for row in rows],
                "ensemble_variance": [float(row["ensemble_variance"]) for row in rows],
            }
            for score_name, risks in score_map.items():
                metrics = selective_metrics(rows, risks)
                payload["ensemble"].append(
                    {
                        "model": model,
                        "protocol": protocol,
                        "member_paths": [str(path) for path in paths],
                        "score": score_name,
                        "n": len(rows),
                        "w_f1": weighted_f1(rows),
                        **metrics,
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "model_agnostic_monitor_comparison.json", payload)
    (output_dir / "model_agnostic_monitor_comparison.md").write_text(render_markdown(payload), encoding="utf-8")
    csv_rows = payload["single_run"] + payload["ensemble"]
    fieldnames = sorted({key for row in csv_rows for key in row if not isinstance(row.get(key), list)})
    with (output_dir / "model_agnostic_monitor_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow({key: value for key, value in row.items() if key in fieldnames})
    print(f"Wrote model-agnostic monitor comparison to {output_dir}")


if __name__ == "__main__":
    main()

