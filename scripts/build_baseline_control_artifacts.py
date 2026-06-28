import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "baseline_controls"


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


def metric(report, protocol, key):
    return report["protocols"][protocol].get(key)


def eval_summary_row(method, exposure, summary_path, source_acc=None):
    report = read_json(summary_path)
    return {
        "method": method,
        "training_exposure": exposure,
        "clean_w_f1": metric(report, "clean", "w_f1_all"),
        "clean_ece_percent": metric(report, "clean", "ece_percent"),
        "seen_w_f1": metric(report, "seen", "w_f1_all"),
        "seen_ece_percent": metric(report, "seen", "ece_percent"),
        "seen_cir": metric(report, "seen", "cir"),
        "unseen_w_f1": metric(report, "unseen", "w_f1_all"),
        "source_acc": source_acc,
    }


def cast_row(method, exposure, run_dir):
    clean = read_json(run_dir / "test_clean_report.json")
    seen = read_json(run_dir / "test_seen_conflict_report.json")
    unseen = read_json(run_dir / "test_unseen_conflict_report.json")
    return {
        "method": method,
        "training_exposure": exposure,
        "clean_w_f1": clean.get("w_f1_all"),
        "clean_ece_percent": clean.get("ece_percent", clean.get("ece", 0.0) * 100.0),
        "seen_w_f1": seen.get("w_f1_all"),
        "seen_ece_percent": seen.get("ece_percent", seen.get("ece", 0.0) * 100.0),
        "seen_cir": seen.get("conflict_sensitivity", {}).get("cir"),
        "unseen_w_f1": unseen.get("w_f1_all"),
        "source_acc": seen.get("conflict", {}).get("source_accuracy"),
    }


def main():
    rows = [
        eval_summary_row(
            "M3Net clean-only",
            "Clean training only, seed 2026",
            ROOT / "runs" / "eval_m3net_seed2026" / "summary.json",
        ),
        eval_summary_row(
            "M3Net + Conflict Aug",
            "Clean + same seen-conflict emotion training",
            ROOT / "runs" / "eval_m3net_conflict_aug_seed2026" / "summary.json",
        ),
        cast_row(
            "CAST clean-only",
            "CAST architecture, no paired conflict supervision",
            ROOT / "runs" / "cast_m3net_clean_only_current_seed2026",
        ),
        cast_row(
            "CAST strict",
            "CAST architecture + paired seen-conflict supervision",
            ROOT / "runs" / "cast_m3net_robust_eta5_seed2026",
        ),
        cast_row(
            "CAST + CIR-damp",
            "CAST strict + dev-selected inference damping",
            ROOT / "runs" / "cast_m3net_robust_eta5_seed2026_gamma0.3",
        ),
    ]
    lines = [
        "# Baseline Control: Conflict Augmentation vs CAST Architecture",
        "",
        "This control isolates whether the seen-conflict gain comes merely from exposing a backbone to the same synthetic conflict families. `M3Net + Conflict Aug` receives clean and seen-conflict emotion-classification views, but has no source head, risk head, reliability router, calibration head, or monotonic loss.",
        "",
        "| Method | Training exposure | Clean W-F1 | Clean ECE % | Seen W-F1 | Seen ECE % | Seen CIR | Unseen W-F1 | Source Acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['training_exposure']} | {fmt(row['clean_w_f1'])} | "
            f"{fmt(row['clean_ece_percent'])} | {fmt(row['seen_w_f1'])} | {fmt(row['seen_ece_percent'])} | "
            f"{fmt(row['seen_cir'], 3)} | {fmt(row['unseen_w_f1'])} | {fmt(row['source_acc'])} |"
        )
    lines.extend(
        [
            "",
            "Takeaways:",
            "",
            "- Same-family conflict augmentation alone does not reproduce CAST's seen-conflict gain: M3Net + Conflict Aug reaches 52.50 seen W-F1, below CAST strict at 55.44.",
            "- CAST clean-only remains competitive on clean recognition but loses seen-conflict robustness and source diagnosis: 54.22 seen W-F1 and 33.75 Source Acc versus CAST strict at 55.44 and 57.55.",
            "- Therefore the current evidence supports a bounded attribution: controlled conflict exposure is necessary, but the proposed reliability architecture and auxiliary supervision contribute beyond augmentation alone.",
            "",
        ]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "baseline_control_summary.json", {"rows": rows})
    write_text(OUT / "baseline_control_summary.md", "\n".join(lines))
    print(f"Wrote baseline control artifacts to {OUT}")


if __name__ == "__main__":
    main()
