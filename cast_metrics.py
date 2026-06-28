import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from cast_data import ID_TO_SOURCE, MELD_EMOTIONS, NEUTRAL_INDEX, SOURCE_LABELS


def _safe_float(value):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def classification_metrics(labels, preds, probs=None, n_classes=7, neutral_index=NEUTRAL_INDEX):
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    result = {
        "accuracy": _safe_float(accuracy_score(labels, preds) * 100.0) if labels.size else None,
        "w_f1_all": _safe_float(f1_score(labels, preds, average="weighted", zero_division=0) * 100.0)
        if labels.size
        else None,
        "macro_f1_all": _safe_float(f1_score(labels, preds, average="macro", zero_division=0) * 100.0)
        if labels.size
        else None,
    }

    non_neutral_labels = [idx for idx in range(n_classes) if idx != neutral_index]
    nn_mask = labels != neutral_index
    if nn_mask.any():
        result["w_f1_non_neutral"] = _safe_float(
            f1_score(
                labels[nn_mask],
                preds[nn_mask],
                labels=non_neutral_labels,
                average="weighted",
                zero_division=0,
            )
            * 100.0
        )
        result["macro_f1_non_neutral"] = _safe_float(
            f1_score(
                labels[nn_mask],
                preds[nn_mask],
                labels=non_neutral_labels,
                average="macro",
                zero_division=0,
            )
            * 100.0
        )
    else:
        result["w_f1_non_neutral"] = None
        result["macro_f1_non_neutral"] = None

    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        preds,
        labels=list(range(n_classes)),
        zero_division=0,
    )
    names = MELD_EMOTIONS[:n_classes]
    result["per_class"] = {
        names[idx] if idx < len(names) else str(idx): {
            "precision": _safe_float(precision[idx] * 100.0),
            "recall": _safe_float(recall[idx] * 100.0),
            "f1": _safe_float(f1[idx] * 100.0),
            "support": int(support[idx]),
        }
        for idx in range(n_classes)
    }
    result["confusion_matrix"] = confusion_matrix(labels, preds, labels=list(range(n_classes))).tolist()

    if probs is not None and len(probs):
        probs = np.asarray(probs, dtype=np.float64)
        result["nll"] = _safe_float(nll_score(labels, probs))
        result["brier"] = _safe_float(brier_score(labels, probs, n_classes))
        ece = _safe_float(ece_score(probs.max(axis=-1), preds == labels))
        result["ece"] = ece
        result["ece_percent"] = _safe_float(ece * 100.0) if ece is not None else None
    return result


def nll_score(labels, probs):
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    chosen = probs[np.arange(len(labels)), labels].clip(1e-12, 1.0)
    return -float(np.log(chosen).mean())


def brier_score(labels, probs, n_classes):
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    one_hot = np.zeros((len(labels), n_classes), dtype=np.float64)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))


def ece_score(confidence, correct, n_bins=15):
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if confidence.size == 0:
        return None
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            in_bin = (confidence >= lo) & (confidence <= hi)
        else:
            in_bin = (confidence >= lo) & (confidence < hi)
        if not in_bin.any():
            continue
        acc = correct[in_bin].mean()
        conf = confidence[in_bin].mean()
        ece += (in_bin.mean()) * abs(acc - conf)
    return float(ece)


def selective_prediction_metrics(risk, correct):
    risk = np.asarray(risk, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.int64)
    if risk.size == 0:
        return {}
    wrong = 1 - correct
    order = np.argsort(risk)
    sorted_wrong = wrong[order]
    cumulative_wrong = np.cumsum(sorted_wrong)
    counts = np.arange(1, len(sorted_wrong) + 1)
    coverages = counts / len(sorted_wrong)
    selective_risk = cumulative_wrong / counts
    idx90 = int(np.searchsorted(coverages, 0.90, side="left"))
    idx80 = int(np.searchsorted(coverages, 0.80, side="left"))

    try:
        auroc = roc_auc_score(wrong, risk) if len(np.unique(wrong)) > 1 else None
    except ValueError:
        auroc = None

    if hasattr(np, "trapezoid"):
        aurc = np.trapezoid(selective_risk, coverages)
    else:
        aurc = np.trapz(selective_risk, coverages)

    return {
        "wrong_detection_auroc": _safe_float(auroc),
        "aurc": _safe_float(aurc),
        "risk_at_90_coverage": _safe_float(selective_risk[min(idx90, len(selective_risk) - 1)]),
        "risk_at_80_coverage": _safe_float(selective_risk[min(idx80, len(selective_risk) - 1)]),
        "coverage_curve": [
            {"coverage": _safe_float(c), "risk": _safe_float(r)}
            for c, r in zip(coverages[:: max(1, len(coverages) // 50)], selective_risk[:: max(1, len(selective_risk) // 50)])
        ],
    }


def selective_classification_at_coverage(risk, labels, preds, coverage=0.90):
    risk = np.asarray(risk, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    if risk.size == 0:
        return None
    keep = max(1, int(math.ceil(float(coverage) * len(risk))))
    selected = np.argsort(risk)[:keep]
    return {
        "coverage": _safe_float(keep / len(risk)),
        "w_f1": _safe_float(f1_score(labels[selected], preds[selected], average="weighted", zero_division=0) * 100.0),
    }


def conflict_diagnostics(conflict_label, conflict_score, source_gold, source_pred, alpha=None):
    conflict_label = np.asarray(conflict_label, dtype=np.int64)
    conflict_score = np.asarray(conflict_score, dtype=np.float64)
    source_gold = np.asarray(source_gold, dtype=np.int64)
    source_pred = np.asarray(source_pred, dtype=np.int64)
    result = {}
    if conflict_label.size and len(np.unique(conflict_label)) > 1:
        result["conflict_auroc"] = _safe_float(roc_auc_score(conflict_label, conflict_score))
    else:
        result["conflict_auroc"] = None

    source_mask = source_gold > 0
    if source_mask.any():
        result["source_accuracy"] = _safe_float((source_gold[source_mask] == source_pred[source_mask]).mean() * 100.0)
        result["source_support"] = int(source_mask.sum())
    else:
        result["source_accuracy"] = None
        result["source_support"] = 0

    if alpha is not None and source_mask.any():
        alpha = np.asarray(alpha, dtype=np.float64)
        source_to_alpha = {1: 0, 2: 1, 3: 2}
        values = []
        for source_id, alpha_idx in source_to_alpha.items():
            mask = source_gold == source_id
            if mask.any():
                values.append(float(alpha[mask, alpha_idx].mean()))
                result[f"alpha_on_gold_{ID_TO_SOURCE[source_id]}"] = _safe_float(values[-1])
        if values:
            result["alpha_on_gold_source_mean"] = _safe_float(np.mean(values))
    return result


def paired_conflict_sensitivity(clean_confidence, conflict_confidence, clean_conflict_score, conflict_conflict_score):
    clean_confidence = np.asarray(clean_confidence, dtype=np.float64)
    conflict_confidence = np.asarray(conflict_confidence, dtype=np.float64)
    clean_conflict_score = np.asarray(clean_conflict_score, dtype=np.float64)
    conflict_conflict_score = np.asarray(conflict_conflict_score, dtype=np.float64)
    n = min(len(clean_confidence), len(conflict_confidence), len(clean_conflict_score), len(conflict_conflict_score))
    if n == 0:
        return {}
    diff_conf = conflict_confidence[:n] - clean_confidence[:n]
    diff_score = conflict_conflict_score[:n] - clean_conflict_score[:n]
    return {
        "cir": _safe_float((diff_conf > 0).mean()),
        "aci": _safe_float(np.maximum(diff_conf, 0.0).mean()),
        "css": _safe_float(diff_score.mean()),
    }


def summarize_rows(rows, n_classes=7):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    preds = np.asarray([row["pred"] for row in rows], dtype=np.int64)
    probs = np.asarray([row["prob_cal"] for row in rows], dtype=np.float64) if rows else None
    confidence = np.asarray([row["confidence_cal"] for row in rows], dtype=np.float64)
    correct = np.asarray([row["correct"] for row in rows], dtype=np.int64)
    risk = np.asarray([row["risk"] for row in rows], dtype=np.float64)
    conflict_label = np.asarray([row["conflict_label"] for row in rows], dtype=np.int64)
    conflict_score = np.asarray([row["conflict_score"] for row in rows], dtype=np.float64)
    source_gold = np.asarray([row["source_gold_id"] for row in rows], dtype=np.int64)
    source_pred = np.asarray([row["source_pred_id"] for row in rows], dtype=np.int64)
    alpha = np.asarray([[row["alpha_text"], row["alpha_audio"], row["alpha_visual"]] for row in rows], dtype=np.float64)

    result = classification_metrics(labels, preds, probs=probs, n_classes=n_classes)
    ece_cal = _safe_float(ece_score(confidence, correct))
    result["calibration"] = {
        "ece_cal": ece_cal,
        "ece_cal_percent": _safe_float(ece_cal * 100.0) if ece_cal is not None else None,
        "nll_cal": _safe_float(nll_score(labels, probs)) if rows else None,
    }
    selective = selective_prediction_metrics(risk, correct)
    selective["selective_w_f1_at_90_coverage"] = selective_classification_at_coverage(
        risk,
        labels,
        preds,
        coverage=0.90,
    )
    result["selective_prediction"] = selective
    result["conflict"] = conflict_diagnostics(conflict_label, conflict_score, source_gold, source_pred, alpha)
    return result


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
