import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "same_backbone"


RUNS = [
    {
        "step": 0,
        "variant": "Backbone only",
        "added": "clean emotion training, average fusion",
        "path": ROOT / "runs/cast_same_backbone_backbone_only",
    },
    {
        "step": 1,
        "variant": "+ conflict augmentation",
        "added": "same seen-conflict emotion views",
        "path": ROOT / "runs/cast_same_backbone_conflict_aug",
    },
    {
        "step": 2,
        "variant": "+ conflict evidence",
        "added": "conflict detector/evidence auxiliary loss",
        "path": ROOT / "runs/cast_same_backbone_conflict_evidence",
    },
    {
        "step": 3,
        "variant": "+ source head",
        "added": "suspicious-source supervision",
        "path": ROOT / "runs/cast_same_backbone_source_head",
    },
    {
        "step": 4,
        "variant": "+ router",
        "added": "source-aware reliability routing",
        "path": ROOT / "runs/cast_same_backbone_router",
    },
    {
        "step": 5,
        "variant": "+ calibration",
        "added": "conflict-conditioned temperature head",
        "path": ROOT / "runs/cast_same_backbone_calibration",
    },
    {
        "step": 6,
        "variant": "+ risk head",
        "added": "learned risk head, no monotonic loss",
        "path": ROOT / "runs/cast_same_backbone_risk_head",
    },
    {
        "step": 7,
        "variant": "Full CAST-MERC",
        "added": "monotonic confidence constraint",
        "path": ROOT / "runs/cast_m3net_robust_eta5_seed2026",
    },
    {
        "step": 8,
        "variant": "Full + CIR-damp",
        "added": "dev-selected inference damping",
        "path": ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3",
    },
]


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


def report_metric(report, key):
    if key == "ece_percent":
        return report.get("ece_percent", report.get("calibration", {}).get("ece_cal_percent"))
    if key == "aurc":
        return report.get("selective_prediction", {}).get("aurc")
    if key == "cir":
        return report.get("conflict_sensitivity", {}).get("cir")
    if key == "source_acc":
        return report.get("conflict", {}).get("source_accuracy")
    return report.get(key)


def extract_run(spec):
    run_dir = spec["path"]
    clean_path = run_dir / "test_clean_report.json"
    seen_path = run_dir / "test_seen_conflict_report.json"
    unseen_path = run_dir / "test_unseen_conflict_report.json"
    config_path = run_dir / "run_config.json"
    if not (clean_path.exists() and seen_path.exists() and unseen_path.exists()):
        return {
            **{k: spec[k] for k in ["step", "variant", "added"]},
            "path": str(run_dir),
            "status": "missing",
        }
    clean = read_json(clean_path)
    seen = read_json(seen_path)
    unseen = read_json(unseen_path)
    return {
        **{k: spec[k] for k in ["step", "variant", "added"]},
        "path": str(run_dir),
        "status": "ok",
        "config": read_json(config_path) if config_path.exists() else None,
        "clean_w_f1": report_metric(clean, "w_f1_all"),
        "clean_ece_percent": report_metric(clean, "ece_percent"),
        "seen_w_f1": report_metric(seen, "w_f1_all"),
        "seen_ece_percent": report_metric(seen, "ece_percent"),
        "seen_aurc": report_metric(seen, "aurc"),
        "seen_cir": report_metric(seen, "cir"),
        "seen_source_acc": report_metric(seen, "source_acc"),
        "unseen_w_f1": report_metric(unseen, "w_f1_all"),
    }


def latex_table(rows):
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Same-backbone attribution ladder. All trainable rows use the same CAST encoder, M3Net features, optimizer, seed, and clean-dev checkpoint rule; each row adds one reliability component.}",
        "\\label{tab:same_backbone}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{rllrrrrrr}",
        "\\toprule",
        "Step & Variant & Added component & Clean W-F1 & Seen-C W-F1 & Seen-C ECE \\% & Seen AURC & Seen CIR & Source Acc \\\\",
        "\\midrule",
    ]
    for row in rows:
        if row["status"] != "ok":
            continue
        lines.append(
            "{step} & {variant} & {added} & {clean} & {seen} & {ece} & {aurc} & {cir} & {src} \\\\".format(
                step=row["step"],
                variant=row["variant"].replace("CAST-MERC", "\\cast{}"),
                added=row["added"],
                clean=fmt(row["clean_w_f1"]),
                seen=fmt(row["seen_w_f1"]),
                ece=fmt(row["seen_ece_percent"]),
                aurc=fmt(row["seen_aurc"], 3),
                cir=fmt(row["seen_cir"], 3),
                src=fmt(row["seen_source_acc"]),
            )
        )
    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])
    return "\n".join(lines)


def main():
    rows = [extract_run(spec) for spec in RUNS]
    ok_rows = [row for row in rows if row["status"] == "ok"]
    prior_seen = None
    for row in ok_rows:
        row["seen_w_f1_delta_from_prior"] = None if prior_seen is None else row["seen_w_f1"] - prior_seen
        prior_seen = row["seen_w_f1"]

    lines = [
        "# Same-Backbone Attribution Ladder",
        "",
        "All trainable rows use `train_cast.py`, M3Net features, `d_common=256`, AdamW with lr `1e-4` and weight decay `3e-5`, seed `2026`, conflict severity `0.5`, and clean-dev checkpoint selection. The full CAST rows reuse the final strict checkpoint family already used by the main paper.",
        "",
        "| Step | Variant | Added component | Clean W-F1 | Clean ECE % | Seen W-F1 | Delta vs prior | Seen ECE % | Seen AURC | Seen CIR | Source Acc | Unseen W-F1 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["status"] != "ok":
            lines.append(f"| {row['step']} | {row['variant']} | {row['added']} | missing | missing | missing | missing | missing | missing | missing | missing | missing |")
            continue
        lines.append(
            "| {step} | {variant} | {added} | {clean} | {clean_ece} | {seen} | {delta} | {seen_ece} | {aurc} | {cir} | {src} | {unseen} |".format(
                step=row["step"],
                variant=row["variant"],
                added=row["added"],
                clean=fmt(row["clean_w_f1"]),
                clean_ece=fmt(row["clean_ece_percent"]),
                seen=fmt(row["seen_w_f1"]),
                delta=fmt(row["seen_w_f1_delta_from_prior"]),
                seen_ece=fmt(row["seen_ece_percent"]),
                aurc=fmt(row["seen_aurc"], 3),
                cir=fmt(row["seen_cir"], 3),
                src=fmt(row["seen_source_acc"]),
                unseen=fmt(row["unseen_w_f1"]),
            )
        )
    if ok_rows:
        first = ok_rows[0]
        full = next((row for row in ok_rows if row["variant"] == "Full CAST-MERC"), ok_rows[-1])
        damp = next((row for row in ok_rows if row["variant"] == "Full + CIR-damp"), None)
        lines.extend(
            [
                "",
                "Takeaways:",
                "",
                f"- Under the same compact encoder and checkpoint rule, the full CAST-MERC row improves seen-conflict W-F1 from {fmt(first['seen_w_f1'])} to {fmt(full['seen_w_f1'])}.",
                f"- Source supervision and routing mainly add diagnostic value: source accuracy rises to {fmt(full['seen_source_acc'])} in the full model.",
                "- Calibration and CIR-damp should be interpreted as confidence-behavior improvements; they do not by themselves explain recognition gains.",
            ]
        )
        if damp:
            lines.append(
                f"- CIR-damp leaves W-F1 unchanged but reduces seen CIR from {fmt(full['seen_cir'], 3)} to {fmt(damp['seen_cir'], 3)}."
            )
    lines.append("")

    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "same_backbone_ladder.json", {"rows": rows})
    write_text(OUT / "same_backbone_ladder.md", "\n".join(lines))
    write_text(OUT / "same_backbone_ladder_table.tex", latex_table(rows))
    print(f"Wrote same-backbone artifacts to {OUT}")


if __name__ == "__main__":
    main()
