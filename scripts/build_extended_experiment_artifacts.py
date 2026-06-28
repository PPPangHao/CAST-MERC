import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cast_metrics import ece_score, selective_prediction_metrics

OUT_DIR = ROOT / "experiments" / "extended"
PIC_DIR = ROOT / "Latex" / "pic"

SOURCE_TYPES = ["text_swap", "audio_swap", "visual_swap", "dropout", "noise"]
SOURCE_LABELS = [1, 2, 3]

METHOD_ROWS = {
    "M3Net": {
        "clean": ROOT / "runs/eval_m3net_original_best/clean_rows.jsonl",
        "seen": ROOT / "runs/eval_m3net_original_best/seen_conflict_rows.jsonl",
    },
    "CMERC-BestF1": {
        "clean": ROOT / "runs/eval_cmerc_bestf1_seed67137_original/clean_rows.jsonl",
        "seen": ROOT / "runs/eval_cmerc_bestf1_seed67137_original/seen_conflict_rows.jsonl",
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

RISK_METHODS = ["M3Net", "CMERC-BestF1", "CAST strict"]

ABLATION_DIRS = {
    "Full CAST strict": ROOT / "runs/cast_m3net_robust_eta5_seed2026",
    "w/o source head": ROOT / "runs/cast_ablation_no_source_head",
    "w/o risk head": ROOT / "runs/cast_ablation_no_risk_head",
    "w/o router": ROOT / "runs/cast_ablation_no_router",
    "w/o monotonic constraint": ROOT / "runs/cast_ablation_no_mono",
    "w/o calibration loss": ROOT / "runs/cast_ablation_no_cal",
    "w/o CIR-damp": ROOT / "runs/cast_m3net_robust_eta5_seed2026",
    "Full CAST + CIR-damp": ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3",
}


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


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def load_font(size=20, bold=False):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def metric_wf1(rows):
    labels = [row["label"] for row in rows]
    preds = [row["pred"] for row in rows]
    return f1_score(labels, preds, average="weighted", zero_division=0) * 100.0 if labels else None


def metric_ece_percent(rows):
    conf = np.asarray([row["confidence_cal"] for row in rows], dtype=np.float64)
    correct = np.asarray([row["correct"] for row in rows], dtype=np.int64)
    ece = ece_score(conf, correct)
    return None if ece is None else ece * 100.0


def metric_aurc(rows):
    risk = [row["risk"] for row in rows]
    correct = [row["correct"] for row in rows]
    return selective_prediction_metrics(risk, correct).get("aurc")


def source_breakdown(rows):
    result = {}
    for conflict_type in SOURCE_TYPES:
        subset = [
            row
            for row in rows
            if row.get("conflict_type") == conflict_type and int(row.get("source_gold_id", 0)) > 0
        ]
        gold = [int(row["source_gold_id"]) for row in subset]
        pred = [int(row["source_pred_id"]) for row in subset]
        if subset:
            acc = float(np.mean(np.asarray(gold) == np.asarray(pred)) * 100.0)
            macro_f1 = f1_score(gold, pred, labels=SOURCE_LABELS, average="macro", zero_division=0) * 100.0
        else:
            acc = None
            macro_f1 = None
        result[conflict_type] = {
            "support": len(subset),
            "source_accuracy": acc,
            "source_macro_f1": macro_f1,
        }
    all_rows = [
        row
        for row in rows
        if row.get("conflict_type") in SOURCE_TYPES and int(row.get("source_gold_id", 0)) > 0
    ]
    gold = [int(row["source_gold_id"]) for row in all_rows]
    pred = [int(row["source_pred_id"]) for row in all_rows]
    result["all_seen_types"] = {
        "support": len(all_rows),
        "source_accuracy": float(np.mean(np.asarray(gold) == np.asarray(pred)) * 100.0) if all_rows else None,
        "source_macro_f1": f1_score(gold, pred, labels=SOURCE_LABELS, average="macro", zero_division=0) * 100.0
        if all_rows
        else None,
    }
    return result


def build_source_localization():
    strict_rows = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026/test_seen_conflict.jsonl")
    damp_rows = read_jsonl(ROOT / "runs/cast_m3net_robust_eta5_seed2026_gamma0.3/test_seen_conflict.jsonl")
    full_rows = read_jsonl(ROOT / "runs/cast_m3net_fullstress_eta5/test_seen_conflict.jsonl")
    data = {
        "CAST strict": source_breakdown(strict_rows),
        "CAST + CIR-damp": source_breakdown(damp_rows),
        "CAST full-stress": source_breakdown(full_rows),
    }
    write_json(OUT_DIR / "source_localization_by_type.json", data)

    lines = [
        "# Source Localization by Conflict Type",
        "",
        "Source localization is evaluated only for CAST-style models because M3Net and CMERC do not output suspicious-source predictions. Labels are synthetic injected-conflict sources, not human annotations.",
        "",
        "| Method | Conflict Type | Support | Source Acc % | Source Macro-F1 % |",
        "|---|---|---:|---:|---:|",
    ]
    for method, by_type in data.items():
        for conflict_type in SOURCE_TYPES + ["all_seen_types"]:
            item = by_type[conflict_type]
            lines.append(
                f"| {method} | {conflict_type} | {item['support']} | {fmt(item['source_accuracy'])} | {fmt(item['source_macro_f1'])} |"
            )
    lines.append("")
    write_text(OUT_DIR / "source_localization_by_type.md", "\n".join(lines))
    return data


def risk_curve(rows):
    risk = np.asarray([row["risk"] for row in rows], dtype=np.float64)
    wrong = 1 - np.asarray([row["correct"] for row in rows], dtype=np.int64)
    order = np.argsort(risk)
    sorted_wrong = wrong[order]
    counts = np.arange(1, len(sorted_wrong) + 1)
    coverages = counts / len(sorted_wrong)
    selective_risk = np.cumsum(sorted_wrong) / counts
    return coverages, selective_risk


def save_curve_csv(path, curves):
    path.parent.mkdir(parents=True, exist_ok=True)
    max_len = max(len(c[0]) for c in curves.values())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = []
        for method in curves:
            header.extend([f"{method}_coverage", f"{method}_risk"])
        writer.writerow(header)
        for idx in range(max_len):
            row = []
            for coverage, risk in curves.values():
                if idx < len(coverage):
                    row.extend([float(coverage[idx]), float(risk[idx])])
                else:
                    row.extend(["", ""])
            writer.writerow(row)


def draw_line_plot(path, title, curves, y_label="Selective risk"):
    width, height = 1200, 760
    margin_l, margin_r, margin_t, margin_b = 100, 330, 80, 90
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = load_font(20)
    small = load_font(16)
    title_font = load_font(28, bold=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    max_y = max(float(np.max(risk)) for _, risk in curves.values())
    max_y = min(1.0, max(0.5, math.ceil(max_y * 10) / 10))

    x0, y0 = margin_l, height - margin_b
    x1, y1 = margin_l + plot_w, margin_t
    draw.rectangle([x0, y1, x1, y0], outline="#222222", width=2)
    draw.text((margin_l, 25), title, fill="#111111", font=title_font)
    draw.text((margin_l + plot_w // 2 - 80, height - 48), "Coverage", fill="#111111", font=font)
    draw.text((20, margin_t + plot_h // 2 - 20), y_label, fill="#111111", font=font)

    for tick in range(0, 6):
        x = x0 + int(plot_w * tick / 5)
        draw.line([x, y0, x, y0 + 6], fill="#222222", width=2)
        draw.text((x - 14, y0 + 14), f"{tick * 20}", fill="#111111", font=small)
    for tick in range(0, 6):
        y_value = max_y * tick / 5
        y = y0 - int(plot_h * y_value / max_y)
        draw.line([x0 - 6, y, x0, y], fill="#222222", width=2)
        draw.line([x0, y, x1, y], fill="#eeeeee", width=1)
        draw.text((x0 - 72, y - 10), f"{y_value:.2f}", fill="#111111", font=small)

    for idx, (method, (coverage, risk)) in enumerate(curves.items()):
        color = colors[idx % len(colors)]
        pts = []
        step = max(1, len(coverage) // 250)
        for c, r in zip(coverage[::step], risk[::step]):
            x = x0 + int(plot_w * float(c))
            y = y0 - int(plot_h * float(r) / max_y)
            pts.append((x, y))
        if len(pts) > 1:
            draw.line(pts, fill=color, width=4)
        legend_y = margin_t + 35 + idx * 36
        draw.line([x1 + 45, legend_y, x1 + 95, legend_y], fill=color, width=5)
        draw.text((x1 + 110, legend_y - 12), method, fill="#111111", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def build_risk_curves():
    data = {}
    markdown = [
        "# Risk-Coverage Curves",
        "",
        "Rows are sorted from low estimated risk to high estimated risk. Lower AURC means better wrong-prediction ranking.",
        "",
        "| Protocol | Method | AURC | Risk@90% | Wrong AUROC |",
        "|---|---|---:|---:|---:|",
    ]
    for protocol in ["clean", "seen"]:
        curves = {}
        data[protocol] = {}
        for method in RISK_METHODS:
            rows = read_jsonl(METHOD_ROWS[method][protocol])
            coverage, risk = risk_curve(rows)
            curves[method] = (coverage, risk)
            selective = selective_prediction_metrics([row["risk"] for row in rows], [row["correct"] for row in rows])
            data[protocol][method] = selective
            markdown.append(
                f"| {protocol} | {method} | {fmt(selective.get('aurc'), 4)} | {fmt(selective.get('risk_at_90_coverage'), 4)} | {fmt(selective.get('wrong_detection_auroc'), 4)} |"
            )
        csv_path = OUT_DIR / f"risk_coverage_{protocol}.csv"
        save_curve_csv(csv_path, curves)
        draw_line_plot(PIC_DIR / f"risk_coverage_{protocol}.png", f"Risk-Coverage ({protocol})", curves)
    markdown.append("")
    write_json(OUT_DIR / "risk_coverage_curves.json", data)
    write_text(OUT_DIR / "risk_coverage_curves.md", "\n".join(markdown))
    return data


def reliability_bins(rows, n_bins=15):
    conf = np.asarray([row["confidence_cal"] for row in rows], dtype=np.float64)
    correct = np.asarray([row["correct"] for row in rows], dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    items = []
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        mask = (conf >= lo) & (conf <= hi if idx == n_bins - 1 else conf < hi)
        if mask.any():
            items.append(
                {
                    "bin": idx,
                    "lo": float(lo),
                    "hi": float(hi),
                    "confidence": float(conf[mask].mean()),
                    "accuracy": float(correct[mask].mean()),
                    "count": int(mask.sum()),
                }
            )
        else:
            items.append({"bin": idx, "lo": float(lo), "hi": float(hi), "confidence": None, "accuracy": None, "count": 0})
    return items


def draw_reliability(path, protocol, data):
    width, height = 1280, 920
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = load_font(28, bold=True)
    font = load_font(18)
    small = load_font(14)
    draw.text((50, 25), f"Reliability Diagrams ({protocol})", fill="#111111", font=title_font)
    panel_w, panel_h = 570, 370
    origins = [(70, 105), (680, 105), (70, 520), (680, 520)]
    methods = list(data.keys())
    for panel_idx, method in enumerate(methods):
        x, y = origins[panel_idx]
        plot_l, plot_t = x + 55, y + 45
        plot_w, plot_h = 430, 260
        x0, y0 = plot_l, plot_t + plot_h
        x1, y1 = plot_l + plot_w, plot_t
        draw.text((x, y), method, fill="#111111", font=font)
        draw.rectangle([x0, y1, x1, y0], outline="#222222", width=2)
        draw.line([x0, y0, x1, y1], fill="#555555", width=2)
        for tick in range(0, 6):
            tx = x0 + int(plot_w * tick / 5)
            ty = y0 - int(plot_h * tick / 5)
            draw.line([tx, y0, tx, y0 + 5], fill="#222222", width=1)
            draw.line([x0 - 5, ty, x0, ty], fill="#222222", width=1)
            draw.text((tx - 10, y0 + 10), f"{tick/5:.1f}", fill="#111111", font=small)
            draw.text((x0 - 42, ty - 8), f"{tick/5:.1f}", fill="#111111", font=small)
        bins = data[method]["bins"]
        bar_w = plot_w / len(bins)
        for item in bins:
            if item["accuracy"] is None:
                continue
            bx0 = x0 + item["bin"] * bar_w + 2
            bx1 = x0 + (item["bin"] + 1) * bar_w - 2
            by = y0 - int(plot_h * item["accuracy"])
            draw.rectangle([bx0, by, bx1, y0], fill="#9ecae1", outline="#3182bd")
            cx = x0 + int(plot_w * item["confidence"])
            cy = y0 - int(plot_h * item["accuracy"])
            draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill="#d62728")
        draw.text((x0 + 120, y0 + 42), "Confidence", fill="#111111", font=small)
        draw.text((x0 - 48, y1 - 28), "Acc.", fill="#111111", font=small)
        draw.text((x0, y0 + 65), f"ECE={data[method]['ece_percent']:.2f}%  N={data[method]['n']}", fill="#111111", font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def build_reliability():
    data = {}
    markdown = [
        "# Reliability Diagrams",
        "",
        "Reliability uses 15 equal-width confidence bins and calibrated confidence from `prob_cal`.",
        "",
        "| Protocol | Method | ECE % | N |",
        "|---|---|---:|---:|",
    ]
    for protocol in ["clean", "seen"]:
        data[protocol] = {}
        for method in ["M3Net", "CMERC-BestF1", "CAST strict", "CAST + CIR-damp"]:
            rows = read_jsonl(METHOD_ROWS[method][protocol])
            bins = reliability_bins(rows)
            ece = metric_ece_percent(rows)
            data[protocol][method] = {"ece_percent": ece, "n": len(rows), "bins": bins}
            markdown.append(f"| {protocol} | {method} | {fmt(ece)} | {len(rows)} |")
        draw_reliability(PIC_DIR / f"reliability_{protocol}.png", protocol, data[protocol])
    markdown.append("")
    write_json(OUT_DIR / "reliability_diagrams.json", data)
    write_text(OUT_DIR / "reliability_diagrams.md", "\n".join(markdown))
    return data


def bootstrap_by_dialogue(rows, metric_fn, repeats=500, seed=2026):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["dialogue_id"])].append(row)
    keys = list(grouped)
    rng = random.Random(seed)
    values = []
    for _ in range(repeats):
        sample = []
        for _ in keys:
            sample.extend(grouped[rng.choice(keys)])
        value = metric_fn(sample)
        if value is not None and not math.isnan(value):
            values.append(float(value))
    if not values:
        return None
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "low": float(np.percentile(values, 2.5)),
        "high": float(np.percentile(values, 97.5)),
        "repeats": int(len(values)),
    }


def ci_text(point, ci, digits=2):
    if ci is None:
        return "N/A"
    return f"{point:.{digits}f} [{ci['low']:.{digits}f}, {ci['high']:.{digits}f}]"


def build_confidence_intervals():
    data = {}
    markdown = [
        "# Bootstrap Confidence Intervals",
        "",
        "Intervals are dialogue-level bootstrap 95% CIs with 500 resamples and seed 2026. These are uncertainty intervals over the fixed test split, not multi-run training standard deviations.",
        "",
        "| Method | Clean W-F1 | Clean ECE % | Seen-C W-F1 | Seen AURC |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ["M3Net", "CMERC-BestF1", "CAST strict", "CAST + CIR-damp"]:
        clean_rows = read_jsonl(METHOD_ROWS[method]["clean"])
        seen_rows = read_jsonl(METHOD_ROWS[method]["seen"])
        point = {
            "clean_wf1": metric_wf1(clean_rows),
            "clean_ece_percent": metric_ece_percent(clean_rows),
            "seen_wf1": metric_wf1(seen_rows),
            "seen_aurc": metric_aurc(seen_rows),
        }
        cis = {
            "clean_wf1": bootstrap_by_dialogue(clean_rows, metric_wf1),
            "clean_ece_percent": bootstrap_by_dialogue(clean_rows, metric_ece_percent),
            "seen_wf1": bootstrap_by_dialogue(seen_rows, metric_wf1),
            "seen_aurc": bootstrap_by_dialogue(seen_rows, metric_aurc),
        }
        data[method] = {"point": point, "ci": cis}
        markdown.append(
            "| {method} | {clean_wf1} | {clean_ece} | {seen_wf1} | {seen_aurc} |".format(
                method=method,
                clean_wf1=ci_text(point["clean_wf1"], cis["clean_wf1"]),
                clean_ece=ci_text(point["clean_ece_percent"], cis["clean_ece_percent"]),
                seen_wf1=ci_text(point["seen_wf1"], cis["seen_wf1"]),
                seen_aurc=ci_text(point["seen_aurc"], cis["seen_aurc"], digits=3),
            )
        )

    multiseed_path = ROOT / "experiments/final_results_summary.json"
    if multiseed_path.exists():
        summary = read_json(multiseed_path).get("eta5_multiseed", {})
        markdown.extend(
            [
                "",
                "Existing CAST eta5 multi-seed summary:",
                "",
                "| Protocol | W-F1 mean +/- std | ECE mean +/- std | Source Acc values | CIR values |",
                "|---|---:|---:|---|---|",
            ]
        )
        for protocol in ["clean", "seen_conflict", "unseen_conflict"]:
            item = summary.get(protocol, {})
            w = f"{fmt(item.get('w_f1_mean'))} +/- {fmt(item.get('w_f1_std'))}"
            e = f"{fmt((item.get('ece_mean') or 0) * 100.0)} +/- {fmt((item.get('ece_std') or 0) * 100.0)}"
            src = ", ".join("N/A" if x is None else fmt(x) for x in item.get("source_acc_values", []))
            cir = ", ".join("N/A" if x is None else fmt(x, 3) for x in item.get("cir_values", []))
            markdown.append(f"| {protocol} | {w} | {e} | {src} | {cir} |")
    markdown.append("")
    write_json(OUT_DIR / "bootstrap_confidence_intervals.json", data)
    write_text(OUT_DIR / "bootstrap_confidence_intervals.md", "\n".join(markdown))
    return data


def report_from_dir(directory, protocol):
    name = "test_clean_report.json" if protocol == "clean" else f"test_{protocol}_conflict_report.json"
    path = directory / name
    return read_json(path) if path.exists() else None


def extract_report_metrics(report):
    if report is None:
        return None
    selective = report.get("selective_prediction", {})
    sensitivity = report.get("conflict_sensitivity", {})
    conflict = report.get("conflict", {})
    calibration = report.get("calibration", {})
    return {
        "w_f1_all": report.get("w_f1_all"),
        "ece_percent": calibration.get("ece_cal_percent", report.get("ece_percent")),
        "aurc": selective.get("aurc"),
        "wrong_auroc": selective.get("wrong_detection_auroc"),
        "cir": sensitivity.get("cir"),
        "source_accuracy": conflict.get("source_accuracy"),
    }


def build_ablation_summary():
    data = {}
    lines = [
        "# CAST-MERC Ablation Study",
        "",
        "All training ablations use the same MELD/M3Net-feature protocol as CAST strict unless noted. `w/o CIR-damp` is the strict checkpoint without inference-time damping; `Full CAST + CIR-damp` uses the same checkpoint with gamma=0.3 selected on dev.",
        "",
        "| Variant | Clean W-F1 | Clean ECE % | Seen-C W-F1 | Seen AURC | Seen CIR | Seen Source Acc | Unseen-C W-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, directory in ABLATION_DIRS.items():
        clean = extract_report_metrics(report_from_dir(directory, "clean"))
        seen = extract_report_metrics(report_from_dir(directory, "seen"))
        unseen = extract_report_metrics(report_from_dir(directory, "unseen"))
        data[variant] = {"clean": clean, "seen": seen, "unseen": unseen, "path": str(directory)}
        if not clean or not seen or not unseen:
            lines.append(f"| {variant} | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        lines.append(
            "| {variant} | {clean_wf1} | {clean_ece} | {seen_wf1} | {seen_aurc} | {seen_cir} | {source_acc} | {unseen_wf1} |".format(
                variant=variant,
                clean_wf1=fmt(clean["w_f1_all"]),
                clean_ece=fmt(clean["ece_percent"]),
                seen_wf1=fmt(seen["w_f1_all"]),
                seen_aurc=fmt(seen["aurc"], 3),
                seen_cir=fmt(seen["cir"], 3),
                source_acc=fmt(seen["source_accuracy"]),
                unseen_wf1=fmt(unseen["w_f1_all"]),
            )
        )
    lines.append("")
    write_json(OUT_DIR / "ablation_summary.json", data)
    write_text(OUT_DIR / "ablation_summary.md", "\n".join(lines))
    return data


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PIC_DIR.mkdir(parents=True, exist_ok=True)
    build_source_localization()
    build_risk_curves()
    build_reliability()
    build_confidence_intervals()
    build_ablation_summary()
    print(f"Wrote extended experiment artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
