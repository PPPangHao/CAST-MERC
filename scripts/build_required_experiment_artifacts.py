import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eval_conflict_protocol as base_eval
from cast_data import DEFAULT_SEEN_CONFLICTS, ID_TO_SOURCE, SOURCE_LABELS, build_loader, build_meld_datasets
from cast_metrics import selective_classification_at_coverage
from train_cast import evaluate as cast_evaluate
from train_cast import load_checkpoint as load_cast_checkpoint
from train_cast import make_stress_loader


REQUIRED_DIR = ROOT / "experiments" / "required"

TEST_ROWS = {
    "M3Net": {
        "clean": ROOT / "runs/eval_m3net_original_best/clean_rows.jsonl",
        "seen": ROOT / "runs/eval_m3net_original_best/seen_conflict_rows.jsonl",
    },
    "CMERC-BestF1": {
        "clean": ROOT / "runs/eval_cmerc_bestf1_seed67137_original/clean_rows.jsonl",
        "seen": ROOT / "runs/eval_cmerc_bestf1_seed67137_original/seen_conflict_rows.jsonl",
    },
    "CMERC + CIR-damp": {
        "clean": ROOT / "runs/eval_cmerc_bestf1_seed67137_original_gamma0.3/clean_rows.jsonl",
        "seen": ROOT / "runs/eval_cmerc_bestf1_seed67137_original_gamma0.3/seen_conflict_rows.jsonl",
    },
    "CAST strict": {
        "clean": ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_clean.jsonl",
        "seen": ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_seen_conflict.jsonl",
    },
    "CAST + CIR-damp": {
        "clean": ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_clean.jsonl",
        "seen": ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_seen_conflict.jsonl",
    },
}


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def wf1(rows):
    labels = [row["label"] for row in rows]
    preds = [row["pred"] for row in rows]
    return f1_score(labels, preds, average="weighted", zero_division=0) * 100.0 if rows else None


def source_confusion():
    rows = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_seen_conflict.jsonl")
    source_rows = [row for row in rows if int(row.get("source_gold_id", 0)) > 0]
    labels = list(range(len(SOURCE_LABELS)))
    gold = np.asarray([int(row["source_gold_id"]) for row in source_rows], dtype=np.int64)
    pred = np.asarray([int(row["source_pred_id"]) for row in source_rows], dtype=np.int64)
    matrix = confusion_matrix(gold, pred, labels=labels)
    p, r, f1, support = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    per_source = {
        SOURCE_LABELS[idx]: {
            "precision": float(p[idx] * 100.0),
            "recall": float(r[idx] * 100.0),
            "f1": float(f1[idx] * 100.0),
            "support": int(support[idx]),
        }
        for idx in labels
    }
    result = {
        "method": "CAST + CIR-damp",
        "protocol": "seen conflict",
        "labels": SOURCE_LABELS,
        "confusion_matrix": matrix.tolist(),
        "per_source": per_source,
        "macro_f1_text_audio_visual": float(
            f1_score(gold, pred, labels=[1, 2, 3], average="macro", zero_division=0) * 100.0
        ),
        "accuracy": float((gold == pred).mean() * 100.0),
        "support": int(len(source_rows)),
    }
    lines = [
        "# Source Confusion Matrix and Per-Source F1",
        "",
        "Rows are synthetic gold suspicious sources; columns are predicted suspicious sources. This table is for CAST + CIR-damp on seen-conflict test.",
        "",
        "| Gold \\ Pred | " + " | ".join(SOURCE_LABELS) + " |",
        "|---" + "|---:" * len(SOURCE_LABELS) + "|",
    ]
    for idx, label in enumerate(SOURCE_LABELS):
        lines.append("| {label} | {vals} |".format(label=label, vals=" | ".join(str(int(v)) for v in matrix[idx])))
    lines.extend(
        [
            "",
            "| Source | Precision % | Recall % | F1 % | Support |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label in SOURCE_LABELS:
        item = per_source[label]
        lines.append(
            f"| {label} | {fmt(item['precision'])} | {fmt(item['recall'])} | {fmt(item['f1'])} | {item['support']} |"
        )
    lines.extend(
        [
            "",
            f"Overall source accuracy: {fmt(result['accuracy'])}%.",
            f"Macro-F1 over text/audio/visual sources: {fmt(result['macro_f1_text_audio_visual'])}%.",
            "",
        ]
    )
    write_json(REQUIRED_DIR / "source_confusion_matrix.json", result)
    write_text(REQUIRED_DIR / "source_confusion_matrix.md", "\n".join(lines))
    return result


def baseline_eval_args(method, split, batch_size, no_cuda):
    if method == "M3Net":
        model_kind, code_root, checkpoint, temp, gamma = "m3net", ".", "runs/m3net_meld_seed67137_repro/best_m3net.pt", 1.0, 0.0
    elif method == "CMERC-BestF1":
        model_kind, code_root, checkpoint, temp, gamma = (
            "cmerc",
            "CMERC",
            "CMERC/runs/cmerc_meld_official_seed67137/best_cmerc.pt",
            1.0,
            0.0,
        )
    elif method == "CMERC + CIR-damp":
        model_kind, code_root, checkpoint, temp, gamma = (
            "cmerc",
            "CMERC",
            "CMERC/runs/cmerc_meld_official_seed67137/best_cmerc.pt",
            1.0,
            0.3,
        )
    else:
        raise ValueError(method)
    return SimpleNamespace(
        model_kind=model_kind,
        checkpoint=str(ROOT / checkpoint),
        code_root=str(ROOT / code_root),
        feature_pickle=str(ROOT / "MELD_features/MELD_features_raw1.pkl"),
        roberta_pickle=str(ROOT / "MELD_features/meld_features_roberta.pkl"),
        output_dir=str(REQUIRED_DIR / "_tmp"),
        protocols="clean",
        seen_conflicts=",".join(DEFAULT_SEEN_CONFLICTS),
        unseen_conflicts="emotion_opposite_swap,context,multi",
        stress_conflicts=None,
        conflict_prob=1.0 if split == "seen" else 0.0,
        conflict_severity=0.5,
        seed=67137,
        batch_size=batch_size,
        num_workers=0,
        max_eval_batches=0,
        temperature=temp,
        fit_temperature=False,
        temperature_split="dev",
        conflict_temp_gamma=gamma,
        no_cuda=no_cuda,
        strict_load=True,
        base_model=None,
        dropout=None,
        Dataset=None,
        modals=None,
        mm_fusion_mthd=None,
        graph_type=None,
        graph_construct=None,
        norm=None,
        windowp=None,
        windowf=None,
        num_L=None,
        num_K=None,
    )


def eval_dev_baseline(method, split, batch_size, no_cuda):
    args = baseline_eval_args(method, split, batch_size, no_cuda)
    device = torch.device("cuda" if torch.cuda.is_available() and not no_cuda else "cpu")
    model, _, _ = base_eval.load_model(args, device)
    conflict_types = DEFAULT_SEEN_CONFLICTS if split == "seen" else []
    loader = base_eval.make_loader(args, "dev", conflict_types=conflict_types, conflict_prob=args.conflict_prob)
    return base_eval.evaluate_loader(
        model,
        loader,
        device,
        temperature=args.temperature,
        conflict_temp_gamma=args.conflict_temp_gamma,
    )


def cast_eval_args(state_args, gamma, batch_size, no_cuda):
    defaults = {
        "dataset_root": r"D:\LNNU\idea2\Dataset\MELD.Raw",
        "feature_pickle": str(ROOT / "MELD_features/MELD_features_raw1.pkl"),
        "roberta_pickle": str(ROOT / "MELD_features/meld_features_roberta.pkl"),
        "feature_mode": "m3net",
        "require_m3net_features": True,
        "raw_text_dim": 1024,
        "raw_audio_dim": 300,
        "raw_visual_dim": 342,
        "n_classes": 7,
        "batch_size": batch_size,
        "num_workers": 0,
        "seed": 2026,
        "conflict_severity": 0.5,
        "seen_eval_conflicts": ",".join(DEFAULT_SEEN_CONFLICTS),
        "unseen_eval_conflicts": "emotion_opposite_swap,context,multi",
        "abstain_threshold": 0.55,
        "request_threshold": 0.65,
        "conflict_temp_gamma": gamma,
        "no_cuda": no_cuda,
        "max_train_batches": 0,
        "max_eval_batches": 0,
    }
    merged = dict(defaults)
    merged.update(state_args or {})
    merged["batch_size"] = batch_size
    merged["num_workers"] = 0
    merged["no_cuda"] = no_cuda
    merged["conflict_temp_gamma"] = gamma
    merged["feature_mode"] = "m3net"
    merged["require_m3net_features"] = True
    return SimpleNamespace(**merged)


def eval_dev_cast(method, split, batch_size, no_cuda):
    gamma = 0.3 if method == "CAST + CIR-damp" else 0.0
    device = torch.device("cuda" if torch.cuda.is_available() and not no_cuda else "cpu")
    model, state = load_cast_checkpoint(str(ROOT / "runs/cast_m3net_robust_eta5_seed2026/best_cast.pt"), device)
    args = cast_eval_args(state.get("args", {}), gamma, batch_size, no_cuda)
    if split == "clean":
        _, dev_ds, _, _, _ = build_meld_datasets(args, train_conflict=False)
        loader = build_loader(dev_ds, batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
        rows, _ = cast_evaluate(model, loader, device, args)
    else:
        loader = make_stress_loader(args, "dev", DEFAULT_SEEN_CONFLICTS)
        rows, _ = cast_evaluate(model, loader, device, args, view="conflict")
    return rows


def threshold_from_dev(rows, target_coverage):
    risk = np.sort(np.asarray([row["risk"] for row in rows], dtype=np.float64))
    keep = max(1, int(math.ceil(target_coverage * len(risk))))
    return float(risk[min(keep - 1, len(risk) - 1)])


def threshold_metrics(rows, threshold):
    selected = [row for row in rows if float(row["risk"]) <= threshold]
    labels = np.asarray([row["label"] for row in selected], dtype=np.int64)
    preds = np.asarray([row["pred"] for row in selected], dtype=np.int64)
    correct = np.asarray([row["correct"] for row in selected], dtype=np.int64)
    coverage = len(selected) / max(len(rows), 1)
    return {
        "coverage": float(coverage),
        "risk": float((1 - correct).mean()) if len(correct) else None,
        "w_f1": float(f1_score(labels, preds, average="weighted", zero_division=0) * 100.0) if len(labels) else None,
        "n_selected": int(len(selected)),
        "n_total": int(len(rows)),
    }


def selective_thresholds(batch_size, no_cuda, target_coverage=0.90):
    methods = ["M3Net", "CMERC-BestF1", "CMERC + CIR-damp", "CAST strict", "CAST + CIR-damp"]
    protocols = ["clean", "seen"]
    results = {}
    lines = [
        "# Dev-Selected Selective Thresholds",
        "",
        f"Thresholds are selected on the development split to target {target_coverage:.0%} coverage, then applied once to the test split.",
        "",
        "| Method | Protocol | Dev threshold | Test coverage % | Test selective risk % | Test W-F1 kept | Kept/Total |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        results[method] = {}
        for protocol in protocols:
            if method.startswith("CAST"):
                dev_rows = eval_dev_cast(method, protocol, batch_size, no_cuda)
            else:
                dev_rows = eval_dev_baseline(method, protocol, batch_size, no_cuda)
            threshold = threshold_from_dev(dev_rows, target_coverage)
            test_path = TEST_ROWS[method][protocol]
            test_rows = read_jsonl(test_path)
            metrics = threshold_metrics(test_rows, threshold)
            results[method][protocol] = {
                "target_coverage": target_coverage,
                "dev_threshold": threshold,
                "test": metrics,
            }
            lines.append(
                "| {method} | {protocol} | {thr} | {cov} | {risk} | {wf1} | {kept}/{total} |".format(
                    method=method,
                    protocol=protocol,
                    thr=fmt(threshold, 4),
                    cov=fmt(metrics["coverage"] * 100.0),
                    risk=fmt(metrics["risk"] * 100.0 if metrics["risk"] is not None else None),
                    wf1=fmt(metrics["w_f1"]),
                    kept=metrics["n_selected"],
                    total=metrics["n_total"],
                )
            )
    lines.append("")
    write_json(REQUIRED_DIR / "selective_thresholds.json", results)
    write_text(REQUIRED_DIR / "selective_thresholds.md", "\n".join(lines))
    return results


def report_metrics_from_dir(directory):
    def load_report(name):
        path = directory / name
        return read_json(path) if path.exists() else None

    clean = load_report("test_clean_report.json")
    seen = load_report("test_seen_conflict_report.json")
    unseen = load_report("test_unseen_conflict_report.json")
    if clean is None or seen is None or unseen is None:
        return None

    def extract(report):
        return {
            "w_f1": report.get("w_f1_all"),
            "ece": report.get("calibration", {}).get("ece_cal_percent", report.get("ece_percent")),
            "aurc": report.get("selective_prediction", {}).get("aurc"),
            "cir": report.get("conflict_sensitivity", {}).get("cir"),
            "source_acc": report.get("conflict", {}).get("source_accuracy"),
        }

    return {"clean": extract(clean), "seen": extract(seen), "unseen": extract(unseen)}


def gamma_eta_sensitivity():
    results = {"gamma": [], "eta": []}
    gamma_path = ROOT / "experiments/cir_gamma_selection/test_gamma_sensitivity.json"
    if gamma_path.exists():
        results["gamma"] = read_json(gamma_path).get("rows", [])
    eta_dirs = [
        ROOT / "runs/cast_m3net_eta2",
        ROOT / "runs/cast_m3net_robust_eta3",
        ROOT / "runs/cast_m3net_robust_eta5",
        ROOT / "runs/cast_m3net_robust_eta5_seed2026",
    ]
    for directory in eta_dirs:
        config_path = directory / "run_config.json"
        metrics = report_metrics_from_dir(directory)
        if not config_path.exists() or metrics is None:
            continue
        cfg = read_json(config_path)
        results["eta"].append(
            {
                "run": directory.name,
                "eta": cfg.get("router_eta"),
                "seed": cfg.get("seed"),
                "note": "eta2 is a legacy run with conflict_prob/beta different from the final strict setting"
                if directory.name == "cast_m3net_eta2"
                else "final strict recipe family",
                **metrics,
            }
        )
    lines = [
        "# Gamma / Eta Sensitivity",
        "",
        "Gamma is inference-time CIR-damp. Eta is the reliability-router penalty coefficient. The eta table uses available completed runs; eta=2 is a legacy run and should be interpreted cautiously.",
        "",
        "## Gamma",
        "",
        "| Gamma | Clean W-F1 | Clean ECE % | Seen W-F1 | Seen ECE % | Seen CIR | Unseen W-F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["gamma"]:
        lines.append(
            f"| {fmt(row.get('gamma'), 1)} | {fmt(row['clean']['w_f1_all'])} | {fmt(row['clean']['ece_percent'])} | {fmt(row['seen']['w_f1_all'])} | {fmt(row['seen']['ece_percent'])} | {fmt(row['seen']['cir'], 3)} | {fmt(row['unseen']['w_f1_all'])} |"
        )
    lines.extend(
        [
            "",
            "## Eta",
            "",
            "| Run | Eta | Seed | Clean W-F1 | Clean ECE % | Seen W-F1 | Seen CIR | Source Acc | Unseen W-F1 | Note |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in results["eta"]:
        lines.append(
            "| {run} | {eta} | {seed} | {clean_wf1} | {clean_ece} | {seen_wf1} | {seen_cir} | {src} | {unseen_wf1} | {note} |".format(
                run=row["run"],
                eta=fmt(row["eta"], 1),
                seed=row.get("seed"),
                clean_wf1=fmt(row["clean"]["w_f1"]),
                clean_ece=fmt(row["clean"]["ece"]),
                seen_wf1=fmt(row["seen"]["w_f1"]),
                seen_cir=fmt(row["seen"]["cir"], 3),
                src=fmt(row["seen"]["source_acc"]),
                unseen_wf1=fmt(row["unseen"]["w_f1"]),
                note=row["note"],
            )
        )
    lines.append("")
    write_json(REQUIRED_DIR / "gamma_eta_sensitivity.json", results)
    write_text(REQUIRED_DIR / "gamma_eta_sensitivity.md", "\n".join(lines))
    return results


def severity_sweep():
    root = ROOT / "runs/severity_sweep"
    rows = []
    entries = [
        ("M3Net", "m3net"),
        ("CMERC-BestF1", "cmerc"),
        ("CAST strict", "cast"),
        ("CAST + CIR-damp", "cast_gamma"),
    ]
    for method, key in entries:
        for severity in [0.25, 0.5, 0.75, 1.0]:
            if key == "cast":
                report_dir = root / f"cast_s{severity}"
                report = report_metrics_from_dir(report_dir)
                if report:
                    rows.append({"method": method, "severity": severity, **report})
            elif key == "cast_gamma":
                report_dir = root / f"cast_gamma0.3_s{severity}"
                report = report_metrics_from_dir(report_dir)
                if report:
                    rows.append({"method": method, "severity": severity, **report})
            else:
                summary_path = root / f"{key}_s{severity}" / "summary.json"
                if not summary_path.exists():
                    continue
                summary = read_json(summary_path).get("protocols", {})
                rows.append(
                    {
                        "method": method,
                        "severity": severity,
                        "clean": summary.get("clean", {}),
                        "seen": summary.get("seen", {}),
                        "unseen": summary.get("unseen", {}),
                    }
                )
    lines = [
        "# Conflict Severity Sweep",
        "",
        "Severity controls the strength of synthetic dropout/noise perturbations and is also recorded for swap-based conflicts for protocol consistency.",
        "",
        "| Method | Severity | Seen W-F1 | Seen ECE % | Seen CIR | Unseen W-F1 | Unseen CIR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        seen = row.get("seen", {})
        unseen = row.get("unseen", {})
        seen_ece = seen.get("ece_percent", seen.get("ece"))
        if seen_ece is not None and seen_ece <= 1.0:
            seen_ece *= 100.0
        lines.append(
            "| {method} | {severity} | {seen_wf1} | {seen_ece} | {seen_cir} | {unseen_wf1} | {unseen_cir} |".format(
                method=row["method"],
                severity=fmt(row["severity"], 2),
                seen_wf1=fmt(seen.get("w_f1_all", seen.get("w_f1"))),
                seen_ece=fmt(seen_ece),
                seen_cir=fmt(seen.get("cir")),
                unseen_wf1=fmt(unseen.get("w_f1_all", unseen.get("w_f1"))),
                unseen_cir=fmt(unseen.get("cir")),
            )
        )
    lines.append("")
    write_json(REQUIRED_DIR / "conflict_severity_sweep.json", {"rows": rows})
    write_text(REQUIRED_DIR / "conflict_severity_sweep.md", "\n".join(lines))
    return rows


def multiseed_summary():
    rows = []
    # CAST three completed seeds.
    cast_dirs = [
        ROOT / "runs/cast_m3net_robust_eta5",
        ROOT / "runs/cast_m3net_robust_eta5_seed1475",
        ROOT / "runs/cast_m3net_robust_eta5_seed2026",
    ]
    for directory in cast_dirs:
        cfg = read_json(directory / "run_config.json")
        metrics = report_metrics_from_dir(directory)
        if metrics:
            rows.append({"method": "CAST strict", "seed": cfg.get("seed"), "run": directory.name, **metrics})
            gamma_dir = ROOT / f"runs/{directory.name}_gamma0.3"
            if gamma_dir.exists():
                gamma_metrics = report_metrics_from_dir(gamma_dir)
            elif directory.name == "cast_m3net_robust_eta5_seed2026":
                gamma_metrics = report_metrics_from_dir(ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3")
            else:
                gamma_metrics = None
            if gamma_metrics:
                rows.append({"method": "CAST + CIR-damp", "seed": cfg.get("seed"), "run": gamma_dir.name, **gamma_metrics})
    # Existing and optional reproduced baseline runs.
    baseline_runs = [
        ("M3Net", "67137_repro", ROOT / "runs/eval_m3net_original_best/summary.json"),
        ("CMERC-BestF1", "67137_original", ROOT / "runs/eval_cmerc_bestf1_seed67137_original/summary.json"),
        ("CMERC-BestF1", "67137_rerun", ROOT / "runs/eval_cmerc_bestf1_seed67137_rerun/summary.json"),
    ]
    seen_baseline_runs = {(method, seed) for method, seed, _ in baseline_runs}
    for path in sorted((ROOT / "runs").glob("eval_m3net_seed*/summary.json")):
        match = re.search(r"eval_m3net_seed(.+)$", path.parent.name)
        seed = match.group(1) if match else path.parent.name
        key = ("M3Net", seed)
        if key not in seen_baseline_runs:
            baseline_runs.append(("M3Net", seed, path))
            seen_baseline_runs.add(key)
    for path in sorted((ROOT / "runs").glob("eval_cmerc_bestf1_seed*/summary.json")):
        if "_gamma" in path.parent.name:
            continue
        match = re.search(r"eval_cmerc_bestf1_seed(.+)$", path.parent.name)
        seed = match.group(1) if match else path.parent.name
        key = ("CMERC-BestF1", seed)
        if key not in seen_baseline_runs:
            baseline_runs.append(("CMERC-BestF1", seed, path))
            seen_baseline_runs.add(key)
    for method, seed, path in baseline_runs:
        if not path.exists():
            continue
        protocols = read_json(path).get("protocols", {})
        rows.append({"method": method, "seed": seed, "run": path.parent.name, **protocols})

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)
    summary = {}
    for method, items in grouped.items():
        summary[method] = {"n": len(items), "runs": items}
        for protocol in ["clean", "seen", "unseen"]:
            vals = [item.get(protocol, {}).get("w_f1_all", item.get(protocol, {}).get("w_f1")) for item in items]
            vals = [float(v) for v in vals if v is not None]
            if vals:
                summary[method][f"{protocol}_w_f1_mean"] = float(np.mean(vals))
                summary[method][f"{protocol}_w_f1_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None

    m3net_n = len(grouped.get("M3Net", []))
    cmerc_n = len(grouped.get("CMERC-BestF1", []))
    baseline_note = (
        f"CAST has three completed seeds. M3Net has {m3net_n} completed reproduced run(s) in this workspace, "
        f"and CMERC-BestF1 has {cmerc_n} completed training/evaluation run(s). "
        "Use `scripts/run_multiseed_required.ps1` to fill any remaining baseline seeds."
    )

    lines = [
        "# Multi-Seed / Multi-Run Summary",
        "",
        baseline_note,
        "",
        "| Method | Completed runs | Clean W-F1 mean +/- std | Seen W-F1 mean +/- std | Unseen W-F1 mean +/- std | Runs |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for method, item in summary.items():
        def mean_std(protocol):
            mean = item.get(f"{protocol}_w_f1_mean")
            std = item.get(f"{protocol}_w_f1_std")
            if mean is None:
                return "N/A"
            return f"{mean:.2f} +/- {0.0 if std is None else std:.2f}"

        lines.append(
            f"| {method} | {item['n']} | {mean_std('clean')} | {mean_std('seen')} | {mean_std('unseen')} | "
            + ", ".join(str(run["seed"]) for run in item["runs"])
            + " |"
        )
    lines.append("")
    write_json(REQUIRED_DIR / "multiseed_summary.json", summary)
    write_text(REQUIRED_DIR / "multiseed_summary.md", "\n".join(lines))
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--skip-dev-thresholds", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    REQUIRED_DIR.mkdir(parents=True, exist_ok=True)
    source_confusion()
    gamma_eta_sensitivity()
    severity_sweep()
    multiseed_summary()
    if not args.skip_dev_thresholds:
        selective_thresholds(args.batch_size, args.no_cuda)
    print(f"Wrote required experiment artifacts to {REQUIRED_DIR}")


if __name__ == "__main__":
    main()
