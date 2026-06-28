import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "same_backbone"

VARIANTS = [
    {"step": 0, "variant": "Backbone only", "base": "backbone_only", "added": "clean emotion training"},
    {"step": 1, "variant": "+ conflict augmentation", "base": "conflict_aug", "added": "seen-conflict emotion views"},
    {"step": 2, "variant": "+ conflict evidence", "base": "conflict_evidence", "added": "conflict detector/evidence"},
    {"step": 3, "variant": "+ source head", "base": "source_head", "added": "suspicious-source supervision"},
    {"step": 4, "variant": "+ router", "base": "router", "added": "source-aware routing"},
    {"step": 5, "variant": "+ calibration", "base": "calibration", "added": "calibration head"},
    {"step": 6, "variant": "+ risk head", "base": "risk_head", "added": "risk head, no monotonic loss"},
    {"step": 7, "variant": "Full CAST-MERC", "base": "full", "added": "monotonic confidence constraint"},
    {"step": 8, "variant": "Full + CIR-damp", "base": "full_cir_damp", "added": "dev-selected CIR-damp"},
]

METRICS = [
    "clean_w_f1",
    "clean_ece_percent",
    "seen_w_f1",
    "seen_ece_percent",
    "seen_cir",
    "seen_source_acc",
    "unseen_w_f1",
    "unseen_ece_percent",
]


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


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


def fmt_pm(item, digits=2):
    if item is None or item.get("mean") is None:
        return "N/A"
    return f"{fmt(item['mean'], digits)} $\\pm$ {fmt(item['std'], digits)}"


def run_dir(base, seed):
    if base == "full":
        if seed == 67137:
            return ROOT / "runs/cast_m3net_robust_eta5"
        return ROOT / f"runs/cast_m3net_robust_eta5_seed{seed}"
    if base == "full_cir_damp":
        if seed == 67137:
            return ROOT / "runs/cast_m3net_robust_eta5_gamma0.3"
        return ROOT / f"runs/cast_m3net_robust_eta5_seed{seed}_gamma0.3"
    if seed == 2026:
        return ROOT / f"runs/cast_same_backbone_{base}"
    return ROOT / f"runs/cast_same_backbone_{base}_seed{seed}"


def report_metric(report, key):
    if key == "ece_percent":
        value = report.get("ece_percent")
        if value is None:
            value = report.get("calibration", {}).get("ece_cal_percent")
        if value is None and report.get("ece") is not None:
            value = report.get("ece") * 100.0
        if value is None:
            cal_ece = report.get("calibration", {}).get("ece_cal")
            value = None if cal_ece is None else cal_ece * 100.0
        return value
    if key == "cir":
        return report.get("conflict_sensitivity", {}).get("cir")
    if key == "source_acc":
        return report.get("conflict", {}).get("source_accuracy")
    return report.get(key)


def extract_seed_run(variant, seed):
    directory = run_dir(variant["base"], seed)
    clean_path = directory / "test_clean_report.json"
    seen_path = directory / "test_seen_conflict_report.json"
    unseen_path = directory / "test_unseen_conflict_report.json"
    if not (clean_path.exists() and seen_path.exists() and unseen_path.exists()):
        return {
            "seed": seed,
            "path": str(directory),
            "status": "missing",
        }
    clean = read_json(clean_path)
    seen = read_json(seen_path)
    unseen = read_json(unseen_path)
    return {
        "seed": seed,
        "path": str(directory),
        "status": "ok",
        "clean_w_f1": report_metric(clean, "w_f1_all"),
        "clean_ece_percent": report_metric(clean, "ece_percent"),
        "seen_w_f1": report_metric(seen, "w_f1_all"),
        "seen_ece_percent": report_metric(seen, "ece_percent"),
        "seen_cir": report_metric(seen, "cir"),
        "seen_source_acc": report_metric(seen, "source_acc"),
        "unseen_w_f1": report_metric(unseen, "w_f1_all"),
        "unseen_ece_percent": report_metric(unseen, "ece_percent"),
    }


def aggregate(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"n": 0, "mean": None, "std": None}
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def build_payload(seeds):
    rows = []
    for variant in VARIANTS:
        seed_rows = [extract_seed_run(variant, seed) for seed in seeds]
        ok = [row for row in seed_rows if row["status"] == "ok"]
        summary = {metric: aggregate([row.get(metric) for row in ok]) for metric in METRICS}
        rows.append(
            {
                **variant,
                "seed_rows": seed_rows,
                "summary": summary,
                "status": "ok" if len(ok) == len(seeds) else "partial" if ok else "missing",
            }
        )
    backbone = next((row for row in rows if row["base"] == "backbone_only"), None)
    if backbone and backbone["summary"]["seen_w_f1"]["mean"] is not None:
        base_seen = backbone["summary"]["seen_w_f1"]["mean"]
        for row in rows:
            mean = row["summary"]["seen_w_f1"]["mean"]
            row["summary"]["seen_w_f1_delta_from_backbone"] = None if mean is None else float(mean - base_seen)
    return {
        "note": "Three-seed same-backbone attribution. Seed 2026 reuses the completed original ladder; seeds 67137 and 1475 use suffixed same-backbone run directories. Full CAST-MERC rows reuse the completed main multi-seed runs.",
        "seeds": seeds,
        "rows": rows,
    }


def render_markdown(payload):
    lines = [
        "# Three-Seed Same-Backbone Attribution",
        "",
        payload["note"],
        "",
        "| Step | Variant | Clean W-F1 | Clean ECE % | Seen W-F1 | Delta vs backbone | Seen ECE % | Seen CIR | Source Acc | Unseen W-F1 | Unseen ECE % | Status |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        summary = row["summary"]
        lines.append(
            "| {step} | {variant} | {clean} | {clean_ece} | {seen} | {delta} | {ece} | {cir} | {src} | {unseen} | {unseen_ece} | {status} |".format(
                step=row["step"],
                variant=row["variant"],
                clean=fmt_pm(summary["clean_w_f1"]),
                clean_ece=fmt_pm(summary["clean_ece_percent"]),
                seen=fmt_pm(summary["seen_w_f1"]),
                delta=fmt(summary.get("seen_w_f1_delta_from_backbone")),
                ece=fmt_pm(summary["seen_ece_percent"]),
                cir=fmt_pm(summary["seen_cir"], 3),
                src=fmt_pm(summary["seen_source_acc"]),
                unseen=fmt_pm(summary["unseen_w_f1"]),
                unseen_ece=fmt_pm(summary["unseen_ece_percent"]),
                status=row["status"],
            )
        )
    lines.extend(["", "## Per-Seed Seen W-F1", "", "| Variant | " + " | ".join(str(seed) for seed in payload["seeds"]) + " |", "|---" + "|---:" * len(payload["seeds"]) + "|"])
    for row in payload["rows"]:
        values = []
        for seed in payload["seeds"]:
            seed_row = next((item for item in row["seed_rows"] if item["seed"] == seed), None)
            values.append(fmt(seed_row.get("seen_w_f1")) if seed_row and seed_row["status"] == "ok" else "missing")
        lines.append(f"| {row['variant']} | " + " | ".join(values) + " |")
    lines.append("")
    return "\n".join(lines)


def render_latex_table(payload):
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Three-seed same-backbone attribution. Values are mean $\\pm$ standard deviation over seeds 67137, 1475, and 2026. ECE columns are standard 15-bin ECE (\\%).}",
        "\\label{tab:same_backbone_multiseed}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Variant & Clean W-F1 & Clean ECE & Seen W-F1 & Seen ECE & Seen CIR & Source Acc & Unseen W-F1 & Unseen ECE \\\\",
        "\\midrule",
    ]
    for row in payload["rows"]:
        summary = row["summary"]
        lines.append(
            "{variant} & {clean} & {clean_ece} & {seen} & {seen_ece} & {cir} & {src} & {unseen} & {unseen_ece} \\\\".format(
                variant=row["variant"].replace("CAST-MERC", "\\method{}"),
                clean=fmt_pm(summary["clean_w_f1"]),
                clean_ece=fmt_pm(summary["clean_ece_percent"]),
                seen=fmt_pm(summary["seen_w_f1"]),
                seen_ece=fmt_pm(summary["seen_ece_percent"]),
                cir=fmt_pm(summary["seen_cir"], 3),
                src=fmt_pm(summary["seen_source_acc"]),
                unseen=fmt_pm(summary["unseen_w_f1"]),
                unseen_ece=fmt_pm(summary["unseen_ece_percent"]),
            )
        )
    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])
    return "\n".join(lines)


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Build three-seed same-backbone attribution artifacts.")
    parser.add_argument("--seeds", default="67137,1475,2026")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args()
    seeds = [int(item.strip()) for item in str(args.seeds).split(",") if item.strip()]
    OUT = Path(args.output_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    payload = build_payload(seeds)
    write_json(OUT / "same_backbone_multiseed.json", payload)
    write_text(OUT / "same_backbone_multiseed.md", render_markdown(payload))
    write_text(OUT / "same_backbone_multiseed_table.tex", render_latex_table(payload))
    print(f"Wrote three-seed same-backbone artifacts to {OUT}")


if __name__ == "__main__":
    main()
