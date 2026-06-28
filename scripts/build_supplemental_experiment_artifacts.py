import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "supplemental"

SOURCE_LABELS = ["none", "text", "audio", "visual", "context", "multi"]
SEEN_CONFLICT_TYPES = ["text_swap", "audio_swap", "visual_swap", "dropout", "noise"]
CONFLICT_DISPLAY = {
    "text_swap": "Text swap",
    "audio_swap": "Audio swap",
    "visual_swap": "Visual swap",
    "dropout": "Modality dropout",
    "noise": "Acoustic noise",
}

SINGLE_RUN_ROWS = {
    "M3Net": {
        "clean": ROOT / "runs/eval_m3net_original_best/clean_rows.jsonl",
        "seen": ROOT / "runs/eval_m3net_original_best/seen_conflict_rows.jsonl",
        "unseen": ROOT / "runs/eval_m3net_original_best/unseen_conflict_rows.jsonl",
    },
    "CMERC-BestF1": {
        "clean": ROOT / "runs/eval_cmerc_bestf1_seed67137_original/clean_rows.jsonl",
        "seen": ROOT / "runs/eval_cmerc_bestf1_seed67137_original/seen_conflict_rows.jsonl",
        "unseen": ROOT / "runs/eval_cmerc_bestf1_seed67137_original/unseen_conflict_rows.jsonl",
    },
    "CAST strict": {
        "clean": ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_clean.jsonl",
        "seen": ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_seen_conflict.jsonl",
        "unseen": ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_unseen_conflict.jsonl",
    },
    "CAST + CIR-damp": {
        "clean": ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_clean.jsonl",
        "seen": ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_seen_conflict.jsonl",
        "unseen": ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_unseen_conflict.jsonl",
    },
}

ENSEMBLE_ROWS = {
    "M3Net ensemble": [
        ROOT / "runs/eval_m3net_original_best",
        ROOT / "runs/eval_m3net_seed1475",
        ROOT / "runs/eval_m3net_seed2026",
    ],
    "CMERC ensemble": [
        ROOT / "runs/eval_cmerc_bestf1_seed67137_original",
        ROOT / "runs/eval_cmerc_bestf1_seed67137_rerun",
        ROOT / "runs/eval_cmerc_bestf1_seed1475",
    ],
    "CAST ensemble": [
        ROOT / "runs/cast_m3net_robust_eta5",
        ROOT / "runs/cast_m3net_robust_eta5_seed1475",
        ROOT / "runs/cast_m3net_robust_eta5_seed2026",
    ],
}


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def row_key(row):
    return (str(row["dialogue_id"]), int(row["utterance_id"]))


def stable_rows(rows):
    return sorted(rows, key=row_key)


def entropy(prob):
    prob = np.asarray(prob, dtype=np.float64).clip(1e-12, 1.0)
    return float(-(prob * np.log(prob)).sum() / math.log(len(prob)))


def margin_risk(prob):
    prob = np.sort(np.asarray(prob, dtype=np.float64))
    if prob.size < 2:
        return 1.0
    return float(1.0 - (prob[-1] - prob[-2]))


def energy_risk(row):
    logits = row.get("logits_cal")
    if logits is None:
        return None
    logits = np.asarray(logits, dtype=np.float64)
    max_logit = float(np.max(logits))
    logsumexp = max_logit + math.log(float(np.exp(logits - max_logit).sum()))
    return float(-logsumexp)


def risk_scores(row):
    prob = np.asarray(row["prob_cal"], dtype=np.float64)
    scores = {
        "model_risk": float(row.get("risk", 1.0 - prob.max())),
        "msp": float(1.0 - prob.max()),
        "entropy": entropy(prob),
        "margin": margin_risk(prob),
    }
    energy = energy_risk(row)
    if energy is not None:
        scores["energy"] = energy
    return scores


def selective_metrics(rows, risk):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    preds = np.asarray([row["pred"] for row in rows], dtype=np.int64)
    correct = np.asarray([row["correct"] for row in rows], dtype=np.int64)
    risk = np.asarray(risk, dtype=np.float64)
    order = np.argsort(risk)
    wrong = 1 - correct
    sorted_wrong = wrong[order]
    counts = np.arange(1, len(rows) + 1)
    coverages = counts / max(len(rows), 1)
    selective_risk = np.cumsum(sorted_wrong) / counts
    idx90 = min(int(np.searchsorted(coverages, 0.90, side="left")), len(rows) - 1)
    keep = max(1, int(math.ceil(0.90 * len(rows))))
    selected = order[:keep]
    aurc = float(np.trapezoid(selective_risk, coverages)) if hasattr(np, "trapezoid") else float(np.trapz(selective_risk, coverages))
    try:
        auroc = float(roc_auc_score(wrong, risk)) if len(np.unique(wrong)) > 1 else None
    except ValueError:
        auroc = None
    return {
        "aurc": aurc,
        "risk_at_90": float(selective_risk[idx90]),
        "wrong_auroc": auroc,
        "selective_w_f1_at_90": float(f1_score(labels[selected], preds[selected], average="weighted", zero_division=0) * 100.0),
    }


def weighted_f1(rows):
    labels = [row["label"] for row in rows]
    preds = [row["pred"] for row in rows]
    return float(f1_score(labels, preds, average="weighted", zero_division=0) * 100.0)


def build_uncertainty_single():
    payload = {}
    for method, protocol_paths in SINGLE_RUN_ROWS.items():
        payload[method] = {}
        for protocol, path in protocol_paths.items():
            rows = read_jsonl(path)
            score_names = sorted({name for row in rows[:1] for name in risk_scores(row)})
            score_payload = {}
            for score_name in score_names:
                risks = [risk_scores(row)[score_name] for row in rows]
                score_payload[score_name] = selective_metrics(rows, risks)
            payload[method][protocol] = {
                "w_f1": weighted_f1(rows),
                "scores": score_payload,
            }
    return payload


def protocol_file(directory, protocol):
    if directory.name.startswith("cast_"):
        names = {
            "clean": "test_clean.jsonl",
            "seen": "test_seen_conflict.jsonl",
            "unseen": "test_unseen_conflict.jsonl",
        }
    else:
        names = {
            "clean": "clean_rows.jsonl",
            "seen": "seen_conflict_rows.jsonl",
            "unseen": "unseen_conflict_rows.jsonl",
        }
    return directory / names[protocol]


def ensemble_for_paths(paths, protocol):
    per_run = [stable_rows(read_jsonl(protocol_file(path, protocol))) for path in paths]
    keys = [[row_key(row) for row in rows] for rows in per_run]
    if any(item != keys[0] for item in keys[1:]):
        raise ValueError(f"Rows are not aligned for ensemble {paths} protocol={protocol}")
    rows = []
    probs = []
    for run_rows in per_run:
        probs.append(np.asarray([row["prob_cal"] for row in run_rows], dtype=np.float64))
    stacked = np.stack(probs, axis=0)
    avg = stacked.mean(axis=0)
    var = np.mean(np.sum((stacked - avg[None, :, :]) ** 2, axis=-1), axis=0)
    base = per_run[0]
    for idx, row in enumerate(base):
        pred = int(avg[idx].argmax())
        rows.append(
            {
                "dialogue_id": row["dialogue_id"],
                "utterance_id": row["utterance_id"],
                "label": int(row["label"]),
                "pred": pred,
                "correct": int(pred == int(row["label"])),
                "prob_cal": [float(x) for x in avg[idx].tolist()],
                "ensemble_variance": float(var[idx]),
            }
        )
    return rows


def build_uncertainty_ensemble():
    payload = {}
    for method, paths in ENSEMBLE_ROWS.items():
        payload[method] = {}
        for protocol in ["clean", "seen", "unseen"]:
            rows = ensemble_for_paths(paths, protocol)
            score_map = {
                "ensemble_msp": [1.0 - max(row["prob_cal"]) for row in rows],
                "ensemble_entropy": [entropy(row["prob_cal"]) for row in rows],
                "ensemble_margin": [margin_risk(row["prob_cal"]) for row in rows],
                "ensemble_variance": [row["ensemble_variance"] for row in rows],
            }
            payload[method][protocol] = {
                "w_f1": weighted_f1(rows),
                "scores": {name: selective_metrics(rows, risks) for name, risks in score_map.items()},
            }
    return payload


def source_topk_metrics(rows):
    source_rows = [row for row in rows if int(row.get("source_gold_id", 0)) > 0]
    if not source_rows:
        return {}
    gold = np.asarray([int(row["source_gold_id"]) for row in source_rows], dtype=np.int64)
    pred = np.asarray([int(row["source_pred_id"]) for row in source_rows], dtype=np.int64)
    result = {
        "top1_accuracy": float((gold == pred).mean() * 100.0),
        "support": int(len(source_rows)),
    }
    if "source_prob" in source_rows[0]:
        probs = np.asarray([row["source_prob"] for row in source_rows], dtype=np.float64)
        top2 = np.argsort(probs, axis=1)[:, -2:]
        result["top2_accuracy"] = float(np.mean([gold[idx] in top2[idx] for idx in range(len(gold))]) * 100.0)
        per_source_auroc = {}
        for source_id in [1, 2, 3, 4, 5]:
            mask = (gold == source_id).astype(int)
            if len(np.unique(mask)) < 2:
                per_source_auroc[SOURCE_LABELS[source_id]] = None
                continue
            per_source_auroc[SOURCE_LABELS[source_id]] = float(roc_auc_score(mask, probs[:, source_id]))
        result["per_source_auroc"] = per_source_auroc
    return result


def gated_source_metrics(clean_rows, conflict_rows, thresholds):
    records = []
    for threshold in thresholds:
        conflict_source_rows = [row for row in conflict_rows if int(row.get("source_gold_id", 0)) > 0]
        flagged_conflict = [row for row in conflict_source_rows if float(row.get("conflict_score", 0.0)) >= threshold]
        flagged_clean = [row for row in clean_rows if float(row.get("conflict_score", 0.0)) >= threshold]
        correct_flagged = [
            row for row in flagged_conflict if int(row.get("source_pred_id", 0)) == int(row.get("source_gold_id", -1))
        ]
        records.append(
            {
                "threshold": threshold,
                "conflict_gate_recall": len(flagged_conflict) / max(len(conflict_source_rows), 1),
                "clean_gate_false_alarm": len(flagged_clean) / max(len(clean_rows), 1),
                "source_acc_given_flag": len(correct_flagged) / max(len(flagged_conflict), 1) if flagged_conflict else None,
                "end_to_end_source_recall": len(correct_flagged) / max(len(conflict_source_rows), 1),
                "flagged_conflict": len(flagged_conflict),
                "clean_total": len(clean_rows),
                "conflict_total": len(conflict_source_rows),
            }
        )
    return records


def routing_consistency(rows):
    source_to_alpha = {1: "alpha_text", 2: "alpha_audio", 3: "alpha_visual"}
    usable = [row for row in rows if int(row.get("source_gold_id", 0)) in source_to_alpha]
    if not usable:
        return {}
    gold_alpha = []
    other_alpha = []
    suppression = []
    pred_suppression = []
    for row in usable:
        sid = int(row["source_gold_id"])
        key = source_to_alpha[sid]
        vals = {
            "alpha_text": float(row["alpha_text"]),
            "alpha_audio": float(row["alpha_audio"]),
            "alpha_visual": float(row["alpha_visual"]),
        }
        gold = vals[key]
        others = [value for name, value in vals.items() if name != key]
        gold_alpha.append(gold)
        other_alpha.append(float(np.mean(others)))
        suppression.append(gold < float(np.mean(others)))
        pred_id = int(row.get("source_pred_id", 0))
        if pred_id in source_to_alpha:
            pred_key = source_to_alpha[pred_id]
            pred_value = vals[pred_key]
            pred_others = [value for name, value in vals.items() if name != pred_key]
            pred_suppression.append(pred_value < float(np.mean(pred_others)))
    return {
        "gold_source_mean_alpha": float(np.mean(gold_alpha)),
        "non_gold_source_mean_alpha": float(np.mean(other_alpha)),
        "gold_source_suppression_rate": float(np.mean(suppression) * 100.0),
        "predicted_source_suppression_rate": float(np.mean(pred_suppression) * 100.0) if pred_suppression else None,
        "support": len(usable),
    }


def build_source_extended():
    clean = read_jsonl(SINGLE_RUN_ROWS["CAST + CIR-damp"]["clean"])
    seen = read_jsonl(SINGLE_RUN_ROWS["CAST + CIR-damp"]["seen"])
    unseen = read_jsonl(SINGLE_RUN_ROWS["CAST + CIR-damp"]["unseen"])
    thresholds = [0.50, 0.65, 0.75, 0.85]
    payload = {
        "note": "Source labels are synthetic protocol labels. Gated metrics report the behavior if source predictions are surfaced only after a conflict-score gate.",
        "clean_source_head_false_alarm_alone": float(
            np.mean([int(row.get("source_pred_id", 0)) > 0 for row in clean]) * 100.0
        ),
        "seen_topk": source_topk_metrics(seen),
        "unseen_topk": source_topk_metrics(unseen),
        "seen_gated": gated_source_metrics(clean, seen, thresholds),
        "routing_consistency_seen": routing_consistency(seen),
    }
    return payload


def report_metrics(path):
    report = read_json(path)
    conflict = report.get("conflict", {})
    sensitivity = report.get("conflict_sensitivity", {})
    return {
        "w_f1": float(report["w_f1_all"]),
        "accuracy": float(report["accuracy"]),
        "ece_percent": float(report.get("ece_percent", report.get("ece", 0.0) * 100.0)),
        "source_accuracy": conflict.get("source_accuracy"),
        "source_support": conflict.get("source_support"),
        "cir": sensitivity.get("cir"),
        "aci": sensitivity.get("aci"),
    }


def build_leave_one_cross_protocol():
    loo_rows = []
    for conflict_type in SEEN_CONFLICT_TYPES:
        cast_dir = ROOT / f"runs/supplemental_cast_loo_{conflict_type}"
        m3net_dir = ROOT / f"runs/supplemental_eval_m3net_loo_{conflict_type}"
        if not cast_dir.exists() or not m3net_dir.exists():
            continue
        loo_rows.append(
            {
                "held_out": conflict_type,
                "display": CONFLICT_DISPLAY.get(conflict_type, conflict_type),
                "cast": {
                    "clean": report_metrics(cast_dir / "test_clean_report.json"),
                    "held_out": report_metrics(cast_dir / "test_seen_conflict_report.json"),
                    "unseen": report_metrics(cast_dir / "test_unseen_conflict_report.json"),
                },
                "m3net_conflict_aug": {
                    "clean": report_metrics(m3net_dir / "clean_report.json"),
                    "held_out": report_metrics(m3net_dir / f"{conflict_type}_conflict_report.json"),
                    "seen": report_metrics(m3net_dir / "seen_conflict_report.json"),
                    "unseen": report_metrics(m3net_dir / "unseen_conflict_report.json"),
                },
            }
        )

    primary_dir = ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3"
    media_dir = ROOT / "runs/supplemental_cast_train_media_failures"
    cross_rows = []
    for name, directory, note in [
        ("CAST primary (+CIR-damp)", primary_dir, "Trained on the original seen-conflict protocol."),
        ("CAST trained on media-failure suite", media_dir, "Trained on the media-motivated feature-level failure protocol and evaluated on the original protocol."),
    ]:
        if not directory.exists():
            continue
        cross_rows.append(
            {
                "method": name,
                "note": note,
                "clean": report_metrics(directory / "test_clean_report.json"),
                "seen": report_metrics(directory / "test_seen_conflict_report.json"),
                "unseen": report_metrics(directory / "test_unseen_conflict_report.json"),
            }
        )

    return {
        "note": "Leave-one-conflict-type-out trains without the named seen conflict and evaluates that type as the held-out seen-family target. M3Net rows use conflict-augmented training with the same held-out exclusion.",
        "leave_one": loo_rows,
        "cross_protocol": cross_rows,
    }


def render_uncertainty_markdown(single, ensemble):
    lines = [
        "# Supplemental Uncertainty and Selective Baselines",
        "",
        "Risk scores are computed from existing test rows. MSP, entropy, and margin are post-hoc uncertainty baselines. Energy is reported only when calibrated logits are present in the row files; it is not available for reproduced M3Net/CMERC rows that expose log-probability outputs only.",
        "",
        "## Seen-Conflict Single-Run Risk Ranking",
        "",
        "| Method | Risk score | W-F1 | AURC down | Risk@90 down | Sel. W-F1@90 up | Wrong AUROC up |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for method in ["M3Net", "CMERC-BestF1", "CAST strict", "CAST + CIR-damp"]:
        item = single[method]["seen"]
        for score in ["model_risk", "msp", "entropy", "margin", "energy"]:
            if score not in item["scores"]:
                continue
            metrics = item["scores"][score]
            lines.append(
                f"| {method} | {score} | {fmt(item['w_f1'])} | {fmt(metrics['aurc'], 4)} | "
                f"{fmt(metrics['risk_at_90'] * 100.0)} | {fmt(metrics['selective_w_f1_at_90'])} | "
                f"{fmt(metrics['wrong_auroc'], 4)} |"
            )
    lines.extend(
        [
            "",
            "## Three-Run Deep-Ensemble Controls",
            "",
            "| Ensemble | Protocol | W-F1 | MSP AURC | Entropy AURC | Margin AURC | Variance AURC |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method in ["M3Net ensemble", "CMERC ensemble", "CAST ensemble"]:
        for protocol in ["clean", "seen", "unseen"]:
            item = ensemble[method][protocol]
            scores = item["scores"]
            lines.append(
                f"| {method} | {protocol} | {fmt(item['w_f1'])} | "
                f"{fmt(scores['ensemble_msp']['aurc'], 4)} | {fmt(scores['ensemble_entropy']['aurc'], 4)} | "
                f"{fmt(scores['ensemble_margin']['aurc'], 4)} | {fmt(scores['ensemble_variance']['aurc'], 4)} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_source_markdown(source):
    lines = [
        "# Supplemental Source-Diagnosis Diagnostics",
        "",
        "These diagnostics keep the interpretation conditional: source predictions are protocol-level labels and should be surfaced only after a conflict gate.",
        "",
        f"Clean source-head false alarm if used alone: {fmt(source['clean_source_head_false_alarm_alone'])}%.",
        "",
        "## Top-k Source Diagnosis",
        "",
        "| Protocol | Top-1 Acc % | Top-2 Acc % | Support |",
        "|---|---:|---:|---:|",
    ]
    for protocol, key in [("seen", "seen_topk"), ("unseen", "unseen_topk")]:
        item = source.get(key, {})
        lines.append(
            f"| {protocol} | {fmt(item.get('top1_accuracy'))} | {fmt(item.get('top2_accuracy'))} | {item.get('support', 0)} |"
        )
    if source.get("seen_topk", {}).get("per_source_auroc"):
        lines.extend(
            [
                "",
                "## Seen Per-Source AUROC",
                "",
                "| Source | AUROC |",
                "|---|---:|",
            ]
        )
        for name, value in source["seen_topk"]["per_source_auroc"].items():
            lines.append(f"| {name} | {fmt(value, 4)} |")
    lines.extend(
        [
            "",
            "## Conflict-Gated Source Diagnosis",
            "",
            "| Conflict-score threshold | Conflict gate recall % | Clean gate false alarm % | Source Acc given flag % | End-to-end source recall % |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in source["seen_gated"]:
        lines.append(
            f"| {fmt(row['threshold'], 2)} | {fmt(row['conflict_gate_recall'] * 100.0)} | "
            f"{fmt(row['clean_gate_false_alarm'] * 100.0)} | "
            f"{fmt(row['source_acc_given_flag'] * 100.0 if row['source_acc_given_flag'] is not None else None)} | "
            f"{fmt(row['end_to_end_source_recall'] * 100.0)} |"
        )
    rc = source["routing_consistency_seen"]
    lines.extend(
        [
            "",
            "## Routing-Weight Consistency on Seen Conflicts",
            "",
            "| Gold-source alpha | Non-gold alpha | Gold-source suppression rate % | Predicted-source suppression rate % | Support |",
            "|---:|---:|---:|---:|---:|",
            f"| {fmt(rc.get('gold_source_mean_alpha'), 4)} | {fmt(rc.get('non_gold_source_mean_alpha'), 4)} | "
            f"{fmt(rc.get('gold_source_suppression_rate'))} | {fmt(rc.get('predicted_source_suppression_rate'))} | {rc.get('support', 0)} |",
            "",
        ]
    )
    return "\n".join(lines)


def render_leave_one_cross_protocol_markdown(payload):
    lines = [
        "# Supplemental Leave-One and Cross-Protocol Generalization",
        "",
        payload["note"],
        "",
        "## Leave-One-Conflict-Type-Out",
        "",
        "| Held-out conflict | CAST LOO held-out W-F1 | M3Net conflict-aug held-out W-F1 | CAST unseen W-F1 | M3Net unseen W-F1 | CAST source Acc % | CAST CIR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["leave_one"]:
        cast_holdout = row["cast"]["held_out"]
        m3_holdout = row["m3net_conflict_aug"]["held_out"]
        lines.append(
            f"| {row['display']} | {fmt(cast_holdout['w_f1'])} | {fmt(m3_holdout['w_f1'])} | "
            f"{fmt(row['cast']['unseen']['w_f1'])} | {fmt(row['m3net_conflict_aug']['unseen']['w_f1'])} | "
            f"{fmt(cast_holdout['source_accuracy'])} | {fmt(cast_holdout['cir'], 4)} |"
        )

    lines.extend(
        [
            "",
            "## Cross-Protocol Training Generalization",
            "",
            "| Training protocol | Clean W-F1 | Seen W-F1 | Unseen W-F1 | Seen source Acc % | Seen CIR |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["cross_protocol"]:
        lines.append(
            f"| {row['method']} | {fmt(row['clean']['w_f1'])} | {fmt(row['seen']['w_f1'])} | "
            f"{fmt(row['unseen']['w_f1'])} | {fmt(row['seen']['source_accuracy'])} | {fmt(row['seen']['cir'], 4)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Build supplemental CAST-MERC experiment artifacts.")
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "supplemental"))
    args = parser.parse_args()
    OUT = Path(args.output_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    single = build_uncertainty_single()
    ensemble = build_uncertainty_ensemble()
    source = build_source_extended()
    leave_one = build_leave_one_cross_protocol()
    write_json(OUT / "uncertainty_selective_baselines.json", {"single_run": single, "ensemble": ensemble})
    write_text(OUT / "uncertainty_selective_baselines.md", render_uncertainty_markdown(single, ensemble))
    write_json(OUT / "source_diagnosis_extended.json", source)
    write_text(OUT / "source_diagnosis_extended.md", render_source_markdown(source))
    write_json(OUT / "leave_one_cross_protocol.json", leave_one)
    write_text(OUT / "leave_one_cross_protocol.md", render_leave_one_cross_protocol_markdown(leave_one))
    print(f"Wrote supplemental artifacts to {OUT}")


if __name__ == "__main__":
    main()
