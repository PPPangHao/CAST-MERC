import argparse
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_conflict_protocol as ecp


OUT = ROOT / "experiments" / "supplemental"
SEEN_CONFLICTS = "text_swap,audio_swap,visual_swap,dropout,noise"
UNSEEN_CONFLICTS = "emotion_opposite_swap,context,multi"

M3LIKE_METHODS = [
    {
        "name": "M3Net",
        "model_kind": "m3net",
        "code_root": ".",
        "checkpoint": "runs/m3net_meld_seed67137_repro/best_m3net.pt",
    },
    {
        "name": "CMERC-BestF1",
        "model_kind": "cmerc",
        "code_root": "CMERC",
        "checkpoint": "CMERC/runs/cmerc_meld_official_seed67137/best_cmerc.pt",
    },
    {
        "name": "M3Net + conflict aug",
        "model_kind": "m3net",
        "code_root": ".",
        "checkpoint": "runs/m3net_meld_conflict_aug_seed2026/best_m3net.pt",
    },
    {
        "name": "CMERC + conflict aug",
        "model_kind": "cmerc",
        "code_root": "CMERC",
        "checkpoint": "runs/supplemental_cmerc_conflict_aug_seed2026/best_cmerc.pt",
    },
]

TEST_ROW_PATHS = {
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
    "M3Net + conflict aug": {
        "clean": ROOT / "runs/eval_m3net_conflict_aug_seed2026/clean_rows.jsonl",
        "seen": ROOT / "runs/eval_m3net_conflict_aug_seed2026/seen_conflict_rows.jsonl",
        "unseen": ROOT / "runs/eval_m3net_conflict_aug_seed2026/unseen_conflict_rows.jsonl",
    },
    "CMERC + conflict aug": {
        "clean": ROOT / "runs/supplemental_eval_cmerc_conflict_aug_seed2026/clean_rows.jsonl",
        "seen": ROOT / "runs/supplemental_eval_cmerc_conflict_aug_seed2026/seen_conflict_rows.jsonl",
        "unseen": ROOT / "runs/supplemental_eval_cmerc_conflict_aug_seed2026/unseen_conflict_rows.jsonl",
    },
    "CAST strict": {
        "clean": ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_clean.jsonl",
        "seen": ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_seen_conflict.jsonl",
        "unseen": ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_unseen_conflict.jsonl",
    },
}


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def make_eval_args(spec, batch_size, seed, no_cuda):
    return SimpleNamespace(
        model_kind=spec["model_kind"],
        checkpoint=str(ROOT / spec["checkpoint"]),
        code_root=str(ROOT / spec["code_root"]),
        feature_pickle=str(ROOT / "MELD_features/MELD_features_raw1.pkl"),
        roberta_pickle=str(ROOT / "MELD_features/meld_features_roberta.pkl"),
        seen_conflicts=SEEN_CONFLICTS,
        unseen_conflicts=UNSEEN_CONFLICTS,
        stress_conflicts=None,
        multimedia_conflicts="",
        conflict_prob=1.0,
        conflict_severity=0.5,
        seed=seed,
        batch_size=batch_size,
        num_workers=0,
        max_eval_batches=0,
        temperature=1.0,
        fit_temperature=False,
        temperature_split="dev",
        conflict_temp_gamma=0.0,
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


def load_m3like(spec, batch_size, seed, no_cuda):
    args = make_eval_args(spec, batch_size=batch_size, seed=seed, no_cuda=no_cuda)
    device = torch.device("cuda" if torch.cuda.is_available() and not no_cuda else "cpu")
    model, _state, saved_args = ecp.load_model(args, device)
    args.Dataset = ecp.get_arg(saved_args, args, "Dataset", "MELD")
    n_classes = 6 if str(args.Dataset).upper() == "IEMOCAP" else 7
    return model, args, device, n_classes


def protocol_loader(args, protocol, split="test"):
    types = ecp.protocol_types(args, protocol)
    conflict_prob = 0.0 if protocol == "clean" else args.conflict_prob
    return ecp.make_loader(args, split, conflict_types=types, conflict_prob=conflict_prob)


def deterministic_rows(model, args, device, protocol, split="test", n_classes=7):
    loader = protocol_loader(args, protocol, split=split)
    rows = ecp.evaluate_loader(model, loader, device)
    report = ecp.summarize_prediction_rows(rows, n_classes=n_classes)
    return rows, report


def enable_mc_dropout(model):
    model.eval()
    count = 0
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
            count += 1
    return count


def entropy(prob):
    prob = np.asarray(prob, dtype=np.float64).clip(1e-12, 1.0)
    return float(-(prob * np.log(prob)).sum() / math.log(len(prob)))


@torch.no_grad()
def mc_rows(model, loader, device, passes):
    rows = []
    dropout_count = 0
    for batch in loader:
        batch = ecp.move_batch(batch, device)
        pass_probs = []
        lengths = None
        for _ in range(passes):
            dropout_count = max(dropout_count, enable_mc_dropout(model))
            log_probs, lengths = ecp.forward_log_probs(model, batch)
            pass_probs.append(torch.softmax(log_probs, dim=-1).detach().cpu().numpy())
        stacked = np.stack(pass_probs, axis=0)
        avg = stacked.mean(axis=0)
        variance = np.mean(np.sum((stacked - avg[None, :, :]) ** 2, axis=-1), axis=0)
        labels, vids, utterance_ids, conflict_labels, conflict_sources, conflict_types, severities = ecp.flatten_batch_metadata(
            batch, lengths
        )
        for idx, label in enumerate(labels):
            prob = avg[idx]
            pred = int(prob.argmax())
            conf = float(prob.max())
            ent = entropy(prob)
            rows.append(
                {
                    "dialogue_id": str(vids[idx]),
                    "utterance_id": int(utterance_ids[idx]),
                    "label": int(label),
                    "pred": pred,
                    "correct": int(pred == int(label)),
                    "prob": [float(x) for x in prob.tolist()],
                    "prob_cal": [float(x) for x in prob.tolist()],
                    "confidence": conf,
                    "confidence_cal": conf,
                    "risk": ent,
                    "mc_entropy": ent,
                    "mc_msp": float(1.0 - conf),
                    "mc_variance": float(variance[idx]),
                    "conflict_score": float(1.0 - conf),
                    "conflict_label": int(conflict_labels[idx]),
                    "source_gold_id": int(conflict_sources[idx]),
                    "source_gold": ecp.ID_TO_SOURCE.get(int(conflict_sources[idx]), str(conflict_sources[idx])),
                    "source_pred_id": 0,
                    "source_pred": "none",
                    "conflict_type": str(conflict_types[idx]),
                    "severity": float(severities[idx]),
                }
            )
    return rows, dropout_count


def selective_for_risk(rows, risks):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    preds = np.asarray([row["pred"] for row in rows], dtype=np.int64)
    correct = np.asarray([row["correct"] for row in rows], dtype=np.int64)
    risks = np.asarray(risks, dtype=np.float64)
    order = np.argsort(risks)
    wrong = 1 - correct
    sorted_wrong = wrong[order]
    counts = np.arange(1, len(rows) + 1)
    coverages = counts / max(len(rows), 1)
    selective_risk = np.cumsum(sorted_wrong) / counts
    keep = max(1, int(math.ceil(0.90 * len(rows))))
    selected = order[:keep]
    idx90 = min(int(np.searchsorted(coverages, 0.90, side="left")), len(rows) - 1)
    try:
        wrong_auroc = float(roc_auc_score(wrong, risks)) if len(np.unique(wrong)) > 1 else None
    except ValueError:
        wrong_auroc = None
    return {
        "aurc": float(np.trapezoid(selective_risk, coverages)) if hasattr(np, "trapezoid") else float(np.trapz(selective_risk, coverages)),
        "risk_at_90": float(selective_risk[idx90]),
        "selective_w_f1_at_90": float(f1_score(labels[selected], preds[selected], average="weighted", zero_division=0) * 100.0),
        "wrong_auroc": wrong_auroc,
    }


def mc_summary(rows, n_classes, clean_rows=None):
    report = ecp.summarize_prediction_rows(rows, n_classes=n_classes)
    if clean_rows is not None:
        ecp.add_paired_sensitivity(report, clean_rows, rows)
    risks = {
        "mc_msp": [row["mc_msp"] for row in rows],
        "mc_entropy": [row["mc_entropy"] for row in rows],
        "mc_variance": [row["mc_variance"] for row in rows],
    }
    return {
        "w_f1": float(report["w_f1_all"]),
        "ece_percent": float(report.get("ece_percent", 0.0)),
        "cir": report.get("conflict_sensitivity", {}).get("cir"),
        "scores": {name: selective_for_risk(rows, values) for name, values in risks.items()},
    }


def build_mc_dropout(passes, batch_size, seed, no_cuda):
    payload = {
        "note": "MC dropout is evaluated by enabling dropout modules at inference time and averaging stochastic predictive probabilities.",
        "passes": passes,
        "protocols": ["clean", "seen"],
        "methods": {},
    }
    row_dir = OUT / "mc_dropout_rows"
    for spec in M3LIKE_METHODS:
        if not (ROOT / spec["checkpoint"]).exists():
            continue
        model, args, device, n_classes = load_m3like(spec, batch_size=batch_size, seed=seed, no_cuda=no_cuda)
        clean_rows, dropout_count = mc_rows(model, protocol_loader(args, "clean"), device, passes)
        seen_rows, dropout_count = mc_rows(model, protocol_loader(args, "seen"), device, passes)
        method_slug = slug(spec["name"])
        write_jsonl(row_dir / f"{method_slug}_clean_rows.jsonl", clean_rows)
        write_jsonl(row_dir / f"{method_slug}_seen_rows.jsonl", seen_rows)
        payload["methods"][spec["name"]] = {
            "dropout_modules": dropout_count,
            "clean": mc_summary(clean_rows, n_classes=n_classes),
            "seen": mc_summary(seen_rows, n_classes=n_classes, clean_rows=clean_rows),
        }
    return payload


def conformal_quantile(calibration_rows, alpha):
    scores = []
    for row in calibration_rows:
        label = int(row["label"])
        prob = row.get("prob_cal") or row.get("prob")
        scores.append(1.0 - float(prob[label]))
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    if scores.size == 0:
        raise ValueError("Empty calibration rows.")
    k = int(math.ceil((scores.size + 1) * (1.0 - alpha))) - 1
    k = min(max(k, 0), scores.size - 1)
    return float(scores[k])


def conformal_eval(rows, qhat):
    threshold = 1.0 - float(qhat)
    covered = []
    singleton = []
    accepted_labels = []
    accepted_preds = []
    set_sizes = []
    for row in rows:
        probs = np.asarray(row.get("prob_cal") or row.get("prob"), dtype=np.float64)
        pred_set = np.where(probs >= threshold)[0].tolist()
        if not pred_set:
            pred_set = [int(np.argmax(probs))]
        label = int(row["label"])
        covered.append(label in pred_set)
        set_sizes.append(len(pred_set))
        is_single = len(pred_set) == 1
        singleton.append(is_single)
        if is_single:
            accepted_labels.append(label)
            accepted_preds.append(int(pred_set[0]))
    n = len(rows)
    accepted = int(np.sum(singleton))
    return {
        "coverage": float(np.mean(covered) * 100.0) if n else None,
        "abstain_rate": float((1.0 - accepted / max(n, 1)) * 100.0),
        "accepted": accepted,
        "total": n,
        "mean_set_size": float(np.mean(set_sizes)) if set_sizes else None,
        "accepted_w_f1": float(f1_score(accepted_labels, accepted_preds, average="weighted", zero_division=0) * 100.0)
        if accepted_labels
        else None,
        "accepted_accuracy": float(np.mean(np.asarray(accepted_labels) == np.asarray(accepted_preds)) * 100.0)
        if accepted_labels
        else None,
    }


def cast_dev_rows():
    ckpt = ROOT / "runs/cast_m3net_robust_eta5_seed2026/best_cast.pt"
    try:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(ckpt, map_location="cpu")
    epoch = int(state.get("epoch", 0))
    path = ROOT / f"runs/cast_m3net_robust_eta5_seed2026/dev_epoch_{epoch:03d}.jsonl"
    return read_jsonl(path)


def build_conformal(alpha, batch_size, seed, no_cuda):
    payload = {
        "note": "Split-conformal prediction sets use clean development rows and nonconformity score 1 - p_true. Abstention means the conformal prediction set is not singleton.",
        "alpha": alpha,
        "methods": {},
    }
    dev_rows = {"CAST strict": cast_dev_rows()}
    dev_dir = OUT / "conformal_dev_rows"
    for spec in M3LIKE_METHODS:
        if not (ROOT / spec["checkpoint"]).exists():
            continue
        model, args, device, n_classes = load_m3like(spec, batch_size=batch_size, seed=seed, no_cuda=no_cuda)
        rows, _report = deterministic_rows(model, args, device, "clean", split="dev", n_classes=n_classes)
        dev_rows[spec["name"]] = rows
        write_jsonl(dev_dir / f"{slug(spec['name'])}_dev_clean_rows.jsonl", rows)

    for method, rows_by_protocol in TEST_ROW_PATHS.items():
        if method not in dev_rows:
            continue
        if not all(path.exists() for path in rows_by_protocol.values()):
            continue
        qhat = conformal_quantile(dev_rows[method], alpha=alpha)
        payload["methods"][method] = {
            "qhat": qhat,
            "probability_threshold": 1.0 - qhat,
            "calibration_size": len(dev_rows[method]),
            "protocols": {
                protocol: conformal_eval(read_jsonl(path), qhat)
                for protocol, path in rows_by_protocol.items()
            },
        }
    return payload


def render_markdown(mc_payload, conformal_payload):
    lines = [
        "# Supplemental MC Dropout and Conformal Abstention",
        "",
        mc_payload["note"],
        "",
        "## MC Dropout on Seen Conflict",
        "",
        "| Method | Passes | Dropout modules | Seen W-F1 | MSP AURC | Entropy AURC | Variance AURC | Seen CIR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, item in mc_payload["methods"].items():
        seen = item["seen"]
        scores = seen["scores"]
        lines.append(
            f"| {method} | {mc_payload['passes']} | {item['dropout_modules']} | {fmt(seen['w_f1'])} | "
            f"{fmt(scores['mc_msp']['aurc'], 4)} | {fmt(scores['mc_entropy']['aurc'], 4)} | "
            f"{fmt(scores['mc_variance']['aurc'], 4)} | {fmt(seen['cir'], 4)} |"
        )
    lines.extend(
        [
            "",
            "## Clean-Dev Split-Conformal Abstention",
            "",
            conformal_payload["note"],
            "",
            "| Method | qhat | Protocol | Coverage % | Abstain % | Accepted W-F1 | Mean set size |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for method, item in conformal_payload["methods"].items():
        for protocol in ["clean", "seen", "unseen"]:
            metrics = item["protocols"].get(protocol, {})
            lines.append(
                f"| {method} | {fmt(item['qhat'], 4)} | {protocol} | {fmt(metrics.get('coverage'))} | "
                f"{fmt(metrics.get('abstain_rate'))} | {fmt(metrics.get('accepted_w_f1'))} | "
                f"{fmt(metrics.get('mean_set_size'), 2)} |"
            )
    lines.append("")
    return "\n".join(lines)


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Build MC dropout and conformal abstention artifacts.")
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--mc-passes", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=67137)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()
    OUT = Path(args.output_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    mc_payload = build_mc_dropout(args.mc_passes, args.batch_size, args.seed, args.no_cuda)
    conformal_payload = build_conformal(args.alpha, args.batch_size, args.seed, args.no_cuda)
    write_json(OUT / "mc_dropout_conformal.json", {"mc_dropout": mc_payload, "conformal": conformal_payload})
    write_text(OUT / "mc_dropout_conformal.md", render_markdown(mc_payload, conformal_payload))
    print(f"Wrote MC dropout and conformal artifacts to {OUT}")


if __name__ == "__main__":
    main()
