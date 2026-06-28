import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cast_metrics import paired_conflict_sensitivity, summarize_rows
import build_required_experiment_artifacts as required


OUT = ROOT / "experiments" / "posthoc_calibration"
CACHE = OUT / "dev_cache"
GAMMA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0]


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def logits_from_rows(rows):
    probs = np.asarray([row["prob_cal"] for row in rows], dtype=np.float64)
    return np.log(np.clip(probs, 1e-12, 1.0))


def labels_from_rows(rows):
    return np.asarray([row["label"] for row in rows], dtype=np.int64)


def softmax_np(logits):
    logits = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)


def fit_scalar_temperature(rows):
    logits = torch.as_tensor(logits_from_rows(rows), dtype=torch.float32)
    labels = torch.as_tensor(labels_from_rows(rows), dtype=torch.long)
    log_temperature = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.05, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad(set_to_none=True)
        temperature = torch.exp(log_temperature).clamp(0.05, 10.0)
        loss = torch.nn.functional.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temperature).detach().clamp(0.05, 10.0).item())


def fit_vector_scaling(rows):
    logits = torch.as_tensor(logits_from_rows(rows), dtype=torch.float32)
    labels = torch.as_tensor(labels_from_rows(rows), dtype=torch.long)
    n_classes = logits.shape[-1]
    log_scale = torch.nn.Parameter(torch.zeros(n_classes))
    bias = torch.nn.Parameter(torch.zeros(n_classes))
    optimizer = torch.optim.LBFGS([log_scale, bias], lr=0.05, max_iter=120, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad(set_to_none=True)
        scale = torch.exp(log_scale).clamp(0.05, 10.0)
        adjusted = logits * scale + bias
        loss = torch.nn.functional.cross_entropy(adjusted, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return {
        "scale": torch.exp(log_scale).detach().clamp(0.05, 10.0).cpu().numpy().astype(float).tolist(),
        "bias": bias.detach().cpu().numpy().astype(float).tolist(),
    }


def transformed_rows(rows, probs):
    new_rows = []
    preds = probs.argmax(axis=-1)
    confidence = probs.max(axis=-1)
    for idx, row in enumerate(rows):
        item = deepcopy(row)
        item["prob_cal"] = [float(x) for x in probs[idx].tolist()]
        item["pred"] = int(preds[idx])
        item["correct"] = int(preds[idx] == int(item["label"]))
        item["confidence_cal"] = float(confidence[idx])
        item["risk"] = float(1.0 - confidence[idx])
        decision = "accept"
        if item["risk"] >= 0.45:
            decision = "abstain"
        if item.get("conflict_score", 0.0) >= 0.65 and item.get("source_pred_id", 0) > 0:
            decision = "request_review"
        item["selective_decision"] = decision
        new_rows.append(item)
    return new_rows


def rows_with_metric_defaults(rows):
    normalized = []
    for row in rows:
        item = deepcopy(row)
        item.setdefault("alpha_text", 1.0 / 3.0)
        item.setdefault("alpha_audio", 1.0 / 3.0)
        item.setdefault("alpha_visual", 1.0 / 3.0)
        item.setdefault("source_pred_id", 0)
        item.setdefault("source_gold_id", 0)
        item.setdefault("conflict_label", 0)
        item.setdefault("conflict_score", float(1.0 - item.get("confidence_cal", item.get("confidence", 0.0))))
        item.setdefault("risk", float(1.0 - item.get("confidence_cal", item.get("confidence", 0.0))))
        normalized.append(item)
    return normalized


def apply_scalar_temperature(rows, temperature):
    logits = logits_from_rows(rows)
    probs = softmax_np(logits / float(temperature))
    return transformed_rows(rows, probs)


def score_confidence(rows):
    probs = np.asarray([row["prob_cal"] for row in rows], dtype=np.float64)
    return 1.0 - probs.max(axis=-1)


def score_entropy(rows):
    probs = np.asarray([row["prob_cal"] for row in rows], dtype=np.float64)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=-1)
    return entropy / math.log(probs.shape[-1])


def apply_damping(rows, gamma, score_fn):
    logits = logits_from_rows(rows)
    score = score_fn(rows).reshape(-1, 1)
    probs = softmax_np(logits / (1.0 + float(gamma) * score).clip(min=1.0))
    return transformed_rows(rows, probs)


def apply_vector_scaling(rows, params):
    logits = logits_from_rows(rows)
    scale = np.asarray(params["scale"], dtype=np.float64)
    bias = np.asarray(params["bias"], dtype=np.float64)
    probs = softmax_np(logits * scale + bias)
    return transformed_rows(rows, probs)


def report_for(clean_rows, seen_rows, unseen_rows=None):
    clean_rows = rows_with_metric_defaults(clean_rows)
    seen_rows = rows_with_metric_defaults(seen_rows)
    unseen_rows = rows_with_metric_defaults(unseen_rows) if unseen_rows is not None else None
    clean = summarize_rows(clean_rows, n_classes=7)
    seen = summarize_rows(seen_rows, n_classes=7)
    seen["conflict_sensitivity"] = paired_conflict_sensitivity(
        [row["confidence_cal"] for row in clean_rows],
        [row["confidence_cal"] for row in seen_rows],
        [row.get("conflict_score", 0.0) for row in clean_rows],
        [row.get("conflict_score", 0.0) for row in seen_rows],
    )
    item = {
        "clean": brief(clean),
        "seen": brief(seen),
    }
    if unseen_rows is not None:
        item["unseen"] = brief(summarize_rows(unseen_rows, n_classes=7))
    return item


def brief(report):
    return {
        "w_f1_all": report.get("w_f1_all"),
        "ece_percent": report.get("ece_percent", report.get("calibration", {}).get("ece_cal_percent")),
        "nll": report.get("nll", report.get("calibration", {}).get("nll_cal")),
        "brier": report.get("brier"),
        "aurc": report.get("selective_prediction", {}).get("aurc"),
        "cir": report.get("conflict_sensitivity", {}).get("cir"),
        "source_acc": report.get("conflict", {}).get("source_accuracy"),
    }


def cached_dev_rows(name, protocol):
    path = CACHE / f"{name}_{protocol}.jsonl"
    if path.exists():
        return read_jsonl(path)
    if name == "cast":
        rows = required.eval_dev_cast("CAST strict", protocol, batch_size=16, no_cuda=False)
    elif name == "cmerc":
        rows = required.eval_dev_baseline("CMERC-BestF1", protocol, batch_size=16, no_cuda=False)
    else:
        raise ValueError(name)
    write_jsonl(path, rows)
    return rows


def select_damping_gamma(clean_dev, seen_dev, score_fn):
    raw = report_for(clean_dev, seen_dev)
    clean_limit = raw["clean"]["ece_percent"] + 1.0
    candidates = []
    for gamma in GAMMA_GRID:
        c_rows = apply_damping(clean_dev, gamma, score_fn)
        s_rows = apply_damping(seen_dev, gamma, score_fn)
        rep = report_for(c_rows, s_rows)
        feasible = rep["clean"]["ece_percent"] <= clean_limit
        candidates.append({"gamma": gamma, "feasible": feasible, **rep})
    feasible = [row for row in candidates if row["feasible"]]
    selected = min(feasible or candidates, key=lambda row: (row["seen"]["cir"], row["seen"]["ece_percent"]))
    return selected["gamma"], candidates


def add_row(rows, name, fit, clean_rows, seen_rows, unseen_rows, details=None):
    rep = report_for(clean_rows, seen_rows, unseen_rows)
    rows.append({"method": name, "fit": fit, "details": details or {}, **rep})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cast_clean = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_clean.jsonl")
    cast_seen = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_seen_conflict.jsonl")
    cast_unseen = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_unseen_conflict.jsonl")
    cast_damp_clean = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_clean.jsonl")
    cast_damp_seen = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_seen_conflict.jsonl")
    cast_damp_unseen = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_unseen_conflict.jsonl")

    cmerc_clean = read_jsonl(ROOT / "runs/eval_cmerc_bestf1_seed67137_original/clean_rows.jsonl")
    cmerc_seen = read_jsonl(ROOT / "runs/eval_cmerc_bestf1_seed67137_original/seen_conflict_rows.jsonl")
    cmerc_unseen = read_jsonl(ROOT / "runs/eval_cmerc_bestf1_seed67137_original/unseen_conflict_rows.jsonl")

    cast_dev_clean = cached_dev_rows("cast", "clean")
    cast_dev_seen = cached_dev_rows("cast", "seen")
    cmerc_dev_clean = cached_dev_rows("cmerc", "clean")
    cmerc_dev_seen = cached_dev_rows("cmerc", "seen")

    rows = []
    add_row(rows, "CMERC-BestF1", "none", cmerc_clean, cmerc_seen, cmerc_unseen)
    cmerc_t_clean = fit_scalar_temperature(cmerc_dev_clean)
    add_row(
        rows,
        "CMERC + clean-dev TS",
        "scalar temperature on clean dev",
        apply_scalar_temperature(cmerc_clean, cmerc_t_clean),
        apply_scalar_temperature(cmerc_seen, cmerc_t_clean),
        apply_scalar_temperature(cmerc_unseen, cmerc_t_clean),
        {"temperature": cmerc_t_clean},
    )
    cmerc_t_seen = fit_scalar_temperature(cmerc_dev_seen)
    add_row(
        rows,
        "CMERC + seen-dev TS",
        "scalar temperature on seen-conflict dev",
        apply_scalar_temperature(cmerc_clean, cmerc_t_seen),
        apply_scalar_temperature(cmerc_seen, cmerc_t_seen),
        apply_scalar_temperature(cmerc_unseen, cmerc_t_seen),
        {"temperature": cmerc_t_seen},
    )

    add_row(rows, "CAST strict", "none", cast_clean, cast_seen, cast_unseen)
    cast_t_seen = fit_scalar_temperature(cast_dev_seen)
    add_row(
        rows,
        "CAST + seen-dev TS",
        "scalar temperature on seen-conflict dev",
        apply_scalar_temperature(cast_clean, cast_t_seen),
        apply_scalar_temperature(cast_seen, cast_t_seen),
        apply_scalar_temperature(cast_unseen, cast_t_seen),
        {"temperature": cast_t_seen},
    )

    conf_gamma, conf_candidates = select_damping_gamma(cast_dev_clean, cast_dev_seen, score_confidence)
    add_row(
        rows,
        "CAST + confidence damp",
        "gamma selected on dev with clean-ECE tolerance",
        apply_damping(cast_clean, conf_gamma, score_confidence),
        apply_damping(cast_seen, conf_gamma, score_confidence),
        apply_damping(cast_unseen, conf_gamma, score_confidence),
        {"gamma": conf_gamma, "score": "1 - max probability"},
    )

    entropy_gamma, entropy_candidates = select_damping_gamma(cast_dev_clean, cast_dev_seen, score_entropy)
    add_row(
        rows,
        "CAST + entropy damp",
        "gamma selected on dev with clean-ECE tolerance",
        apply_damping(cast_clean, entropy_gamma, score_entropy),
        apply_damping(cast_seen, entropy_gamma, score_entropy),
        apply_damping(cast_unseen, entropy_gamma, score_entropy),
        {"gamma": entropy_gamma, "score": "normalized entropy"},
    )

    vector_params = fit_vector_scaling(cast_dev_seen)
    add_row(
        rows,
        "CAST + vector scaling",
        "diagonal vector scaling on seen-conflict dev",
        apply_vector_scaling(cast_clean, vector_params),
        apply_vector_scaling(cast_seen, vector_params),
        apply_vector_scaling(cast_unseen, vector_params),
        {"scale": vector_params["scale"], "bias": vector_params["bias"]},
    )
    add_row(
        rows,
        "CAST + CIR-damp",
        "model conflict-score damping, gamma=0.3 selected on dev",
        cast_damp_clean,
        cast_damp_seen,
        cast_damp_unseen,
        {"gamma": 0.3, "score": "CAST conflict score"},
    )

    lines = [
        "# Post-Hoc Calibration Controls",
        "",
        "This table compares CIR-damp with lightweight post-hoc alternatives requested for reviewer-risk control. Temperature and vector-scaling parameters are fitted on development rows; confidence and entropy damping select gamma on development rows under a clean-ECE tolerance. Scalar temperature and damping do not change argmax predictions.",
        "",
        "| Method | Fit / score | Clean W-F1 | Clean ECE % | Seen W-F1 | Seen ECE % | Seen CIR | Seen AURC | Unseen W-F1 | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        note = ""
        if "temperature" in row["details"]:
            note = f"T={row['details']['temperature']:.3f}"
        elif "gamma" in row["details"]:
            note = f"gamma={row['details']['gamma']:.2f}"
        elif "scale" in row["details"]:
            note = "diagonal scale+bias"
        lines.append(
            "| {method} | {fit} | {clean_wf1} | {clean_ece} | {seen_wf1} | {seen_ece} | {cir} | {aurc} | {unseen} | {note} |".format(
                method=row["method"],
                fit=row["fit"],
                clean_wf1=fmt(row["clean"]["w_f1_all"]),
                clean_ece=fmt(row["clean"]["ece_percent"]),
                seen_wf1=fmt(row["seen"]["w_f1_all"]),
                seen_ece=fmt(row["seen"]["ece_percent"]),
                cir=fmt(row["seen"]["cir"], 3),
                aurc=fmt(row["seen"]["aurc"], 3),
                unseen=fmt(row["unseen"]["w_f1_all"]),
                note=note,
            )
        )
    lines.extend(
        [
            "",
            "Takeaways:",
            "",
            "- CMERC temperature scaling improves calibration behavior but cannot add source diagnosis or conflict-aware routing.",
            "- Entropy/confidence damping and scalar TS are useful post-hoc controls because they share CIR-damp's no-argmax-change constraint.",
            "- CIR-damp remains a confidence-reporting mechanism, not a recognition mechanism; the same-backbone ladder is the stronger evidence for model-side attribution.",
            "",
        ]
    )

    latex = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Post-hoc calibration controls. Parameters are fitted on development rows. Scalar TS, confidence damping, entropy damping, and CIR-damp do not change argmax predictions; vector scaling can change predictions.}",
        "\\label{tab:posthoc_controls}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Method & Fit / score & Clean ECE \\% & Seen-C W-F1 & Seen-C ECE \\% & Seen CIR & Seen AURC & Unseen-C W-F1 \\\\",
        "\\midrule",
    ]
    for row in rows:
        latex.append(
            "{method} & {fit} & {clean_ece} & {seen_wf1} & {seen_ece} & {cir} & {aurc} & {unseen} \\\\".format(
                method=row["method"].replace("CAST", "\\cast{}"),
                fit=row["fit"],
                clean_ece=fmt(row["clean"]["ece_percent"]),
                seen_wf1=fmt(row["seen"]["w_f1_all"]),
                seen_ece=fmt(row["seen"]["ece_percent"]),
                cir=fmt(row["seen"]["cir"], 3),
                aurc=fmt(row["seen"]["aurc"], 3),
                unseen=fmt(row["unseen"]["w_f1_all"]),
            )
        )
    latex.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])

    write_json(
        OUT / "posthoc_calibration_controls.json",
        {
            "rows": rows,
            "confidence_damping_candidates": conf_candidates,
            "entropy_damping_candidates": entropy_candidates,
        },
    )
    write_text(OUT / "posthoc_calibration_controls.md", "\n".join(lines))
    write_text(OUT / "posthoc_calibration_controls_table.tex", "\n".join(latex))
    print(f"Wrote post-hoc calibration artifacts to {OUT}")


if __name__ == "__main__":
    main()
