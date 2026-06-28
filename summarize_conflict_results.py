import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


EVAL_SUMMARIES = {
    "Original M3Net": ROOT / "runs/eval_m3net_original_best/summary.json",
    "M3Net + TS": ROOT / "runs/eval_m3net_original_best_ts/summary.json",
    "CMERC-BestF1": ROOT / "runs/eval_cmerc_bestf1_seed67137_original/summary.json",
    "CMERC-BestF1 rerun": ROOT / "runs/eval_cmerc_bestf1_seed67137_rerun/summary.json",
    "CMERC-Last": ROOT / "runs/eval_cmerc_last_seed67137_rerun/summary.json",
}


CAST_REPORTS = {
    "CAST-MERC strict": ROOT / "runs/cast_m3net_robust_eta5_seed2026",
    "CAST-MERC strict + CIR-damp": ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3",
    "CAST-MERC full-stress": ROOT / "runs/cast_m3net_fullstress_eta5",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_float(value):
    if value is None:
        return None
    return float(value)


def protocol_from_eval_summary(summary, name):
    item = summary["protocols"].get(name)
    if item is None:
        return {}
    return {key: clean_float(value) for key, value in item.items()}


def protocol_from_cast_report(path):
    report = load_json(path)
    selective = report.get("selective_prediction", {})
    selective_wf1 = selective.get("selective_w_f1_at_90_coverage") or {}
    sensitivity = report.get("conflict_sensitivity", {})
    calibration = report.get("calibration", {})
    conflict = report.get("conflict", {})
    return {
        "w_f1_all": clean_float(report.get("w_f1_all")),
        "accuracy": clean_float(report.get("accuracy")),
        "ece": clean_float(calibration.get("ece_cal", report.get("ece"))),
        "ece_percent": clean_float(calibration.get("ece_cal_percent", report.get("ece_percent"))),
        "nll": clean_float(calibration.get("nll_cal", report.get("nll"))),
        "brier": clean_float(report.get("brier")),
        "wrong_auroc": clean_float(selective.get("wrong_detection_auroc")),
        "aurc": clean_float(selective.get("aurc")),
        "selective_w_f1_at_90": clean_float(selective_wf1.get("w_f1")),
        "cir": clean_float(sensitivity.get("cir")),
        "aci": clean_float(sensitivity.get("aci")),
        "source_acc": clean_float(conflict.get("source_accuracy")),
    }


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def build_rows():
    rows = {}
    for method, path in EVAL_SUMMARIES.items():
        summary = load_json(path)
        rows[method] = {
            "clean": protocol_from_eval_summary(summary, "clean"),
            "seen": protocol_from_eval_summary(summary, "seen"),
            "unseen": protocol_from_eval_summary(summary, "unseen"),
            "stress": protocol_from_eval_summary(summary, "stress"),
        }
    for method, directory in CAST_REPORTS.items():
        rows[method] = {
            "clean": protocol_from_cast_report(directory / "test_clean_report.json"),
            "seen": protocol_from_cast_report(directory / "test_seen_conflict_report.json"),
            "unseen": protocol_from_cast_report(directory / "test_unseen_conflict_report.json"),
        }
    return rows


def build_markdown(rows):
    lines = [
        "| Method | Clean W-F1 | Clean ECE % down | Seen-C W-F1 | Unseen-C W-F1 | Seen CIR down | Clean AURC down | Seen AURC down | Clean wrong AUROC up | Sel. W-F1@90 up | Seen Source Acc up |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, protocols in rows.items():
        clean = protocols.get("clean", {})
        seen = protocols.get("seen", {})
        unseen = protocols.get("unseen", {})
        lines.append(
            "| {method} | {clean_wf1} | {clean_ece} | {seen_wf1} | {unseen_wf1} | {cir} | {clean_aurc} | {seen_aurc} | {auroc} | {sel_wf1} | {source_acc} |".format(
                method=method,
                clean_wf1=fmt(clean.get("w_f1_all")),
                clean_ece=fmt(clean.get("ece_percent")),
                seen_wf1=fmt(seen.get("w_f1_all")),
                unseen_wf1=fmt(unseen.get("w_f1_all")),
                cir=fmt(seen.get("cir"), 3),
                clean_aurc=fmt(clean.get("aurc"), 3),
                seen_aurc=fmt(seen.get("aurc"), 3),
                auroc=fmt(clean.get("wrong_auroc"), 3),
                sel_wf1=fmt(clean.get("selective_w_f1_at_90")),
                source_acc=fmt(seen.get("source_acc")),
            )
        )
    return "\n".join(lines) + "\n"


def maybe_cast_report(directory, filename):
    path = directory / filename
    if not path.exists():
        return None
    return protocol_from_cast_report(path)


def build_cir_gamma_sweep_markdown():
    selection_markdown = ROOT / "experiments/cir_gamma_selection/gamma_sensitivity.md"
    if selection_markdown.exists():
        return selection_markdown.read_text(encoding="utf-8")

    gamma_dirs = [
        ("0.0", ROOT / "runs/cast_m3net_robust_eta5_seed2026", "Original strict checkpoint"),
        ("0.2", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.2", "Light inference-time damping"),
        ("0.3", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3", "Best balance in current sweep"),
        ("0.4", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.4", "Lower CIR, moderate ECE cost"),
        ("0.5", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.5", "Lower CIR, ECE starts degrading"),
        ("1.0", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma1.0", "Too much clean ECE degradation"),
        ("2.0", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma2.0", "Too conservative"),
        ("3.0", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma3.0", "Too conservative"),
        ("5.0", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma5.0", "Too conservative"),
    ]
    lines = [
        "| Variant | Clean W-F1 | Clean ECE % | Clean NLL | Clean Brier | Clean AURC | Seen-C W-F1 | Seen ECE % | Seen NLL | Seen Brier | Seen AURC | Seen CIR | Unseen-C W-F1 | Unseen CIR | Note |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for gamma, directory, note in gamma_dirs:
        clean = maybe_cast_report(directory, "test_clean_report.json")
        seen = maybe_cast_report(directory, "test_seen_conflict_report.json")
        unseen = maybe_cast_report(directory, "test_unseen_conflict_report.json")
        if not clean or not seen or not unseen:
            continue
        lines.append(
            "| CAST strict gamma={gamma} | {clean_wf1} | {clean_ece} | {clean_nll} | {clean_brier} | {clean_aurc} | {seen_wf1} | {seen_ece} | {seen_nll} | {seen_brier} | {seen_aurc} | {seen_cir} | {unseen_wf1} | {unseen_cir} | {note} |".format(
                gamma=gamma,
                clean_wf1=fmt(clean.get("w_f1_all")),
                clean_ece=fmt(clean.get("ece_percent")),
                clean_nll=fmt(clean.get("nll"), 4),
                clean_brier=fmt(clean.get("brier"), 4),
                clean_aurc=fmt(clean.get("aurc"), 4),
                seen_wf1=fmt(seen.get("w_f1_all")),
                seen_ece=fmt(seen.get("ece_percent")),
                seen_nll=fmt(seen.get("nll"), 4),
                seen_brier=fmt(seen.get("brier"), 4),
                seen_aurc=fmt(seen.get("aurc"), 4),
                seen_cir=fmt(seen.get("cir"), 3),
                unseen_wf1=fmt(unseen.get("w_f1_all")),
                unseen_cir=fmt(unseen.get("cir"), 3),
                note=note,
            )
        )
    lines.extend(
        [
            "",
            "Inference-time damping uses `logits_cal = logits_cal / (1 + gamma * conflict_score)`.",
            "It does not change argmax predictions, so W-F1 and source accuracy remain unchanged.",
            "",
        ]
    )
    return "\n".join(lines)


def build_cir_training_variants_markdown():
    variants = [
        ("CAST strict baseline", ROOT / "runs/cast_m3net_robust_eta5_seed2026", "Original strict"),
        ("CIR loss lambda=0.5", ROOT / "runs/cast_m3net_cir_l05_seed2026", "CIR drops strongly, but calibration collapses"),
        (
            "CIR loss lambda=0.3 + cal=0.2 + robust-CIR selection",
            ROOT / "runs/cast_m3net_cir_l03_cal02_robust_seed2026",
            "Calibration ok, but CIR not improved",
        ),
        ("Inference CIR-damp gamma=0.3", ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3", "Best current balance"),
    ]
    lines = [
        "| Variant | Clean W-F1 | Clean ECE % | Seen-C W-F1 | Seen CIR | Unseen-C W-F1 | Source Acc | Note |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, directory, note in variants:
        clean = maybe_cast_report(directory, "test_clean_report.json")
        seen = maybe_cast_report(directory, "test_seen_conflict_report.json")
        unseen = maybe_cast_report(directory, "test_unseen_conflict_report.json")
        if not clean or not seen or not unseen:
            continue
        lines.append(
            "| {name} | {clean_wf1} | {clean_ece} | {seen_wf1} | {seen_cir} | {unseen_wf1} | {source_acc} | {note} |".format(
                name=name,
                clean_wf1=fmt(clean.get("w_f1_all")),
                clean_ece=fmt(clean.get("ece_percent")),
                seen_wf1=fmt(seen.get("w_f1_all")),
                seen_cir=fmt(seen.get("cir"), 3),
                unseen_wf1=fmt(unseen.get("w_f1_all")),
                source_acc=fmt(seen.get("source_acc")),
                note=note,
            )
        )
    lines.extend(
        [
            "",
            "Training-time CIR loss directly penalizes paired confidence increases, but it can fight the calibration objective.",
            "The current stable option is inference-time conflict-aware damping.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    rows = build_rows()
    out_dir = ROOT / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = {
        "note": "ECE uses 15 bins and 0-1 confidence scale; ece_percent is ece * 100. AURC, wrong AUROC, and selective W-F1@90 are computed from model confidence/risk on clean test unless otherwise nested by protocol.",
        "methods": rows,
    }
    with open(out_dir / "final_conflict_comparison.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    with open(out_dir / "final_conflict_comparison.md", "w", encoding="utf-8") as f:
        f.write(build_markdown(rows))
    with open(out_dir / "cir_gamma_sweep.md", "w", encoding="utf-8") as f:
        f.write(build_cir_gamma_sweep_markdown())
    with open(out_dir / "cir_training_variants.md", "w", encoding="utf-8") as f:
        f.write(build_cir_training_variants_markdown())
    print(build_markdown(rows))


if __name__ == "__main__":
    main()
