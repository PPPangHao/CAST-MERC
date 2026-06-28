import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "iemocap_required"
SOURCE_LABELS = ["none", "text", "audio", "visual", "context", "multi"]


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def metric(report, protocol, key):
    return report.get("protocols", {}).get(protocol, {}).get(key)


def source_metrics_from_rows(run_dir, protocol="seen"):
    filename = {
        "clean": "test_clean.jsonl",
        "seen": "test_seen_conflict.jsonl",
        "unseen": "test_unseen_conflict.jsonl",
    }[protocol]
    path = run_dir / filename
    if not path.exists():
        return {"source_acc": None, "source_macro_f1": None}
    rows = [row for row in read_jsonl(path) if int(row.get("source_gold_id", 0)) > 0]
    if not rows:
        return {"source_acc": None, "source_macro_f1": None}
    y_true = np.asarray([int(row["source_gold_id"]) for row in rows], dtype=np.int64)
    y_pred = np.asarray([int(row["source_pred_id"]) for row in rows], dtype=np.int64)
    labels = list(range(len(SOURCE_LABELS)))
    _, _, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    active = [idx for idx in labels if idx != 0 and support[idx] > 0]
    return {
        "source_acc": float((y_true == y_pred).mean() * 100.0),
        "source_macro_f1": float(np.mean([f1[idx] for idx in active]) * 100.0) if active else None,
    }


def cast_report(run_dir):
    protocols = {}
    mapping = {
        "clean": "test_clean_report.json",
        "seen": "test_seen_conflict_report.json",
        "unseen": "test_unseen_conflict_report.json",
    }
    for name, filename in mapping.items():
        report = read_json(run_dir / filename)
        sensitivity = report.get("conflict_sensitivity", {})
        conflict = report.get("conflict", {})
        source_metrics = source_metrics_from_rows(run_dir, protocol=name)
        protocols[name] = {
            "w_f1_all": report.get("w_f1_all"),
            "accuracy": report.get("accuracy"),
            "ece": report.get("ece"),
            "ece_percent": report.get("ece_percent"),
            "nll": report.get("nll"),
            "brier": report.get("brier"),
            "cir": sensitivity.get("cir"),
            "source_acc": conflict.get("source_accuracy") or source_metrics["source_acc"],
            "source_macro_f1": conflict.get("source_macro_f1") or source_metrics["source_macro_f1"],
        }
    return {"protocols": protocols}


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def main_table(seed):
    reports = {
        "M3Net": read_json(ROOT / f"runs/iemocap_eval_m3net_seed{seed}/summary.json"),
        "CMERC-BestF1": read_json(ROOT / f"runs/iemocap_eval_cmerc_seed{seed}/summary.json"),
        "CAST strict": cast_report(ROOT / f"runs/iemocap_cast_seed{seed}"),
        "CAST + CIR-damp": cast_report(ROOT / f"runs/iemocap_cast_seed{seed}_gamma0.3"),
    }
    rows = []
    for method, report in reports.items():
        rows.append(
            {
                "method": method,
                "clean_w_f1": metric(report, "clean", "w_f1_all"),
                "clean_ece_percent": metric(report, "clean", "ece_percent"),
                "seen_w_f1": metric(report, "seen", "w_f1_all"),
                "seen_ece_percent": metric(report, "seen", "ece_percent"),
                "seen_cir": metric(report, "seen", "cir"),
                "unseen_w_f1": metric(report, "unseen", "w_f1_all"),
                "source_acc": metric(report, "seen", "source_acc"),
                "source_macro_f1": metric(report, "seen", "source_macro_f1"),
            }
        )

    lines = [
        "# IEMOCAP Required Comparison",
        "",
        "Single-seed IEMOCAP validation using pre-extracted M3Net-style features. Seen/unseen conflict protocols match the MELD validation protocol.",
        "",
        "| Method | Clean W-F1 | Clean ECE % | Seen W-F1 | Seen ECE % | Seen CIR | Unseen W-F1 | Source Acc | Source Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {fmt(row['clean_w_f1'])} | {fmt(row['clean_ece_percent'])} | "
            f"{fmt(row['seen_w_f1'])} | {fmt(row['seen_ece_percent'])} | {fmt(row['seen_cir'], 3)} | "
            f"{fmt(row['unseen_w_f1'])} | {fmt(row['source_acc'])} | {fmt(row['source_macro_f1'])} |"
        )
    lines.append("")
    write_json(OUT / "iemocap_required_comparison.json", {"rows": rows})
    write_text(OUT / "iemocap_required_comparison.md", "\n".join(lines))
    return rows


def source_confusion(seed):
    rows = read_jsonl(ROOT / f"runs/iemocap_cast_seed{seed}_gamma0.3/test_seen_conflict.jsonl")
    rows = [row for row in rows if int(row.get("source_gold_id", 0)) > 0]
    y_true = np.asarray([int(row["source_gold_id"]) for row in rows], dtype=np.int64)
    y_pred = np.asarray([int(row["source_pred_id"]) for row in rows], dtype=np.int64)
    labels = list(range(len(SOURCE_LABELS)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    active = [1, 2, 3, 4, 5]
    active_support = int(sum(support[idx] for idx in active))
    accuracy = float((y_true == y_pred).mean() * 100.0) if len(y_true) else None
    macro_f1 = float(np.mean([f1[idx] for idx in active if support[idx] > 0]) * 100.0) if active_support else None
    per_source = []
    for idx, name in enumerate(SOURCE_LABELS):
        per_source.append(
            {
                "source": name,
                "precision_percent": float(precision[idx] * 100.0),
                "recall_percent": float(recall[idx] * 100.0),
                "f1_percent": float(f1[idx] * 100.0),
                "support": int(support[idx]),
            }
        )

    lines = [
        "# IEMOCAP Source Confusion Matrix and Per-Source F1",
        "",
        "Rows are synthetic gold suspicious sources; columns are predicted suspicious sources. This table is for CAST + CIR-damp on IEMOCAP seen-conflict test.",
        "",
        "| Gold \\ Pred | " + " | ".join(SOURCE_LABELS) + " |",
        "|---" + "|---:" * len(SOURCE_LABELS) + "|",
    ]
    for ridx, name in enumerate(SOURCE_LABELS):
        lines.append("| " + name + " | " + " | ".join(str(int(cm[ridx, cidx])) for cidx in labels) + " |")
    lines.extend(
        [
            "",
            "| Source | Precision % | Recall % | F1 % | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for item in per_source:
        lines.append(
            f"| {item['source']} | {fmt(item['precision_percent'])} | {fmt(item['recall_percent'])} | "
            f"{fmt(item['f1_percent'])} | {item['support']} |"
        )
    lines.extend(["", f"Overall source accuracy: {fmt(accuracy)}%.", f"Macro-F1 over active sources: {fmt(macro_f1)}%.", ""])
    write_json(
        OUT / "iemocap_source_confusion_matrix.json",
        {
            "labels": SOURCE_LABELS,
            "matrix": cm.tolist(),
            "per_source": per_source,
            "source_accuracy": accuracy,
            "source_macro_f1": macro_f1,
        },
    )
    write_text(OUT / "iemocap_source_confusion_matrix.md", "\n".join(lines))


def selective_thresholds(seed):
    sources = [
        (
            "M3Net",
            {
                "clean": ROOT / f"runs/iemocap_eval_m3net_seed{seed}/clean_report.json",
                "seen": ROOT / f"runs/iemocap_eval_m3net_seed{seed}/seen_conflict_report.json",
                "unseen": ROOT / f"runs/iemocap_eval_m3net_seed{seed}/unseen_conflict_report.json",
            },
        ),
        (
            "CMERC-BestF1",
            {
                "clean": ROOT / f"runs/iemocap_eval_cmerc_seed{seed}/clean_report.json",
                "seen": ROOT / f"runs/iemocap_eval_cmerc_seed{seed}/seen_conflict_report.json",
                "unseen": ROOT / f"runs/iemocap_eval_cmerc_seed{seed}/unseen_conflict_report.json",
            },
        ),
        (
            "CAST strict",
            {
                "clean": ROOT / f"runs/iemocap_cast_seed{seed}/test_clean_report.json",
                "seen": ROOT / f"runs/iemocap_cast_seed{seed}/test_seen_conflict_report.json",
                "unseen": ROOT / f"runs/iemocap_cast_seed{seed}/test_unseen_conflict_report.json",
            },
        ),
        (
            "CAST + CIR-damp",
            {
                "clean": ROOT / f"runs/iemocap_cast_seed{seed}_gamma0.3/test_clean_report.json",
                "seen": ROOT / f"runs/iemocap_cast_seed{seed}_gamma0.3/test_seen_conflict_report.json",
                "unseen": ROOT / f"runs/iemocap_cast_seed{seed}_gamma0.3/test_unseen_conflict_report.json",
            },
        ),
    ]
    rows = []
    for method, protocol_paths in sources:
        for protocol, path in protocol_paths.items():
            report = read_json(path)
            selective = report.get("selective_prediction", {})
            kept = selective.get("selective_w_f1_at_90_coverage", {})
            rows.append(
                {
                    "method": method,
                    "protocol": protocol,
                    "coverage": kept.get("coverage"),
                    "kept_w_f1": kept.get("w_f1"),
                    "risk": selective.get("risk_at_90_coverage"),
                    "aurc": selective.get("aurc"),
                    "wrong_detection_auroc": selective.get("wrong_detection_auroc"),
                }
            )

    lines = [
        "# IEMOCAP Selective Prediction at 90% Coverage",
        "",
        "Thresholds are selected by confidence ranking to keep approximately 90% of test utterances.",
        "",
        "| Method | Protocol | Coverage | Risk | Kept W-F1 | Wrong AUROC | AURC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['protocol']} | {fmt(row['coverage'] * 100.0 if row['coverage'] is not None else None)} | "
            f"{fmt(row['risk'] * 100.0 if row['risk'] is not None else None)} | {fmt(row['kept_w_f1'])} | "
            f"{fmt(row['wrong_detection_auroc'], 3)} | {fmt(row['aurc'], 3)} |"
        )
    lines.append("")
    write_json(OUT / "iemocap_selective_thresholds.json", {"target_coverage": 0.9, "rows": rows})
    write_text(OUT / "iemocap_selective_thresholds.md", "\n".join(lines))


def gamma_sensitivity(seed):
    rows = []
    strict_dir = ROOT / f"runs/iemocap_cast_seed{seed}"
    if (strict_dir / "test_seen_conflict_report.json").exists():
        report = cast_report(strict_dir)
        rows.append(
            {
                "gamma": "0.0",
                "clean_w_f1": metric(report, "clean", "w_f1_all"),
                "clean_ece_percent": metric(report, "clean", "ece_percent"),
                "seen_w_f1": metric(report, "seen", "w_f1_all"),
                "seen_ece_percent": metric(report, "seen", "ece_percent"),
                "seen_cir": metric(report, "seen", "cir"),
                "unseen_w_f1": metric(report, "unseen", "w_f1_all"),
            }
        )
    for run_dir in sorted((ROOT / "runs").glob(f"iemocap_cast_seed{seed}_gamma*")):
        gamma = run_dir.name.split("_gamma", 1)[-1]
        if not (run_dir / "test_seen_conflict_report.json").exists():
            continue
        report = cast_report(run_dir)
        rows.append(
            {
                "gamma": gamma,
                "clean_w_f1": metric(report, "clean", "w_f1_all"),
                "clean_ece_percent": metric(report, "clean", "ece_percent"),
                "seen_w_f1": metric(report, "seen", "w_f1_all"),
                "seen_ece_percent": metric(report, "seen", "ece_percent"),
                "seen_cir": metric(report, "seen", "cir"),
                "unseen_w_f1": metric(report, "unseen", "w_f1_all"),
            }
        )
    if not rows:
        return
    lines = [
        "# IEMOCAP Gamma Sensitivity",
        "",
        "| Gamma | Clean W-F1 | Clean ECE % | Seen W-F1 | Seen ECE % | Seen CIR | Unseen W-F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['gamma']} | {fmt(row['clean_w_f1'])} | {fmt(row['clean_ece_percent'])} | "
            f"{fmt(row['seen_w_f1'])} | {fmt(row['seen_ece_percent'])} | {fmt(row['seen_cir'], 3)} | "
            f"{fmt(row['unseen_w_f1'])} |"
        )
    lines.append("")
    write_json(OUT / "iemocap_gamma_sensitivity.json", {"rows": rows})
    write_text(OUT / "iemocap_gamma_sensitivity.md", "\n".join(lines))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1475)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    main_table(args.seed)
    source_confusion(args.seed)
    selective_thresholds(args.seed)
    gamma_sensitivity(args.seed)
    print(f"Wrote IEMOCAP artifacts to {OUT}")
