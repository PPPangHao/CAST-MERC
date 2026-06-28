#!/usr/bin/env python
"""Check revision run outputs against the current TOMM main-table numbers."""

import json
import math
from pathlib import Path

import bootstrap_heldout_ci as boot


ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "revision_runs"


RUNS = {
    "M3Net": ("eval_m3net_devselect_fixed_seen", "baseline"),
    "M3Net + conflict aug.": ("eval_m3net_conflict_aug_fixed_seen", "baseline"),
    "CMERC-BestF1": ("eval_cmerc_devselect_fixed_seen", "baseline"),
    "CMERC-BestF1 + conflict aug.": ("eval_cmerc_conflict_aug_fixed_seen", "baseline"),
    "CAST strict": ("eval_cast_strict_fixed_seen", "cast"),
    "CAST + CIR-damp": ("eval_cast_cirdamp_fixed_seen", "cast"),
}


MAIN_EXPECTED = {
    "M3Net": (65.44, 24.32, 55.39, 14.70, 0.447, 38.02),
    "M3Net + conflict aug.": (64.82, 27.90, 55.52, 19.52, 0.430, 38.37),
    "CMERC-BestF1": (65.85, 15.65, 55.22, 5.90, 0.446, 38.37),
    "CMERC-BestF1 + conflict aug.": (64.99, 28.08, 55.45, 19.38, 0.427, 38.34),
    "CAST strict": (66.60, 3.94, 56.68, 12.79, 0.459, 38.24),
    "CAST + CIR-damp": (66.60, 3.87, 56.68, 5.76, 0.459, 38.24),
}


PROB_EXPECTED = {
    ("M3Net", "clean"): (65.44, 1.1775, 0.5519, 24.32, None),
    ("M3Net", "seen"): (55.39, 1.3491, 0.6269, 14.70, 0.4467),
    ("M3Net", "unseen"): (38.02, 1.6469, 0.7580, 3.18, 0.4103),
    ("CMERC-BestF1", "clean"): (65.85, 1.0762, 0.4963, 15.65, None),
    ("CMERC-BestF1", "seen"): (55.22, 1.2892, 0.5939, 6.04, 0.4456),
    ("CMERC-BestF1", "unseen"): (38.37, 1.6840, 0.7755, 10.05, 0.4226),
    ("CAST strict", "clean"): (66.60, 0.9793, 0.4646, 4.33, None),
    ("CAST strict", "seen"): (56.68, 1.2496, 0.5992, 12.79, 0.4594),
    ("CAST strict", "unseen"): (38.24, 1.7883, 0.8591, 29.80, 0.4134),
    ("CAST + CIR-damp", "clean"): (66.60, 0.9839, 0.4635, 4.09, None),
    ("CAST + CIR-damp", "seen"): (56.68, 1.2131, 0.5808, 6.25, 0.4586),
    ("CAST + CIR-damp", "unseen"): (38.24, 1.6665, 0.8087, 22.78, 0.4088),
}


PRED_UNCHANGED_EXPECTED = {
    "CAST strict": ("eval_cast_strict_fixed_seen", 2126, 46.57),
    "CAST + CIR-damp": ("eval_cast_cirdamp_fixed_seen", 2126, 46.33),
}


BOOTSTRAP_EXPECTED = {
    "M3Net": ("eval_m3net_devselect_fixed_seen", "baseline", 65.40, 38.01, -27.39),
    "CMERC-BestF1": ("eval_cmerc_devselect_fixed_seen", "baseline", 65.81, 38.38, -27.43),
    "CAST strict": ("eval_cast_strict_fixed_seen", "cast", 66.56, 38.26, -28.30),
    "CAST + CIR-damp": ("eval_cast_cirdamp_fixed_seen", "cast", 66.56, 38.26, -28.30),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rows_path(run_dir, kind, protocol):
    if kind == "cast":
        name = "clean.jsonl" if protocol == "clean" else f"{protocol}_conflict.jsonl"
    else:
        name = "clean_rows.jsonl" if protocol == "clean" else f"{protocol}_conflict_rows.jsonl"
    return run_dir / name


def cast_rows_path(run_dir, protocol):
    return run_dir / ("clean.jsonl" if protocol == "clean" else f"{protocol}_conflict.jsonl")


def prob(row):
    values = row.get("prob_cal") or row.get("prob") or row.get("probs")
    if values is None:
        raise KeyError("row has no probability field")
    return [float(v) for v in values]


def adaptive_ece_percent(rows, bins=15):
    if not rows:
        return float("nan")
    items = []
    for row in rows:
        p = prob(row)
        pred = int(row.get("pred", max(range(len(p)), key=lambda i: p[i])))
        items.append((max(p), 1.0 if pred == int(row["label"]) else 0.0))
    items.sort(key=lambda item: item[0])
    n = len(items)
    total = 0.0
    for start in range(0, n, math.ceil(n / bins)):
        bucket = items[start : min(n, start + math.ceil(n / bins))]
        if not bucket:
            continue
        conf = sum(x for x, _ in bucket) / len(bucket)
        acc = sum(y for _, y in bucket) / len(bucket)
        total += len(bucket) / n * abs(acc - conf)
    return 100.0 * total


def close(actual, expected, places):
    return round(float(actual), places) == round(float(expected), places)


def check_value(label, actual, expected, places, failures):
    if expected is None:
        if actual is not None:
            failures.append(f"{label}: expected None, got {actual}")
        return
    if not close(actual, expected, places):
        failures.append(f"{label}: got {actual:.6g}, expected rounded {expected}")


def confidence(row):
    for key in ("confidence_cal", "confidence", "conf"):
        if key in row:
            return float(row[key])
    return max(prob(row))


def report_for(summary, protocol):
    return summary["protocols"][protocol]


def main():
    failures = []

    summaries = {}
    for model, (run_name, kind) in RUNS.items():
        run_dir = REV / run_name
        summaries[model] = (read_json(run_dir / "summary.json"), run_dir, kind)

    for model, expected in MAIN_EXPECTED.items():
        summary, _, _ = summaries[model]
        clean = report_for(summary, "clean")
        seen = report_for(summary, "seen")
        unseen = report_for(summary, "unseen")
        actual = (
            clean["w_f1_all"],
            clean["ece_percent"],
            seen["w_f1_all"],
            seen["ece_percent"],
            seen["cir"],
            unseen["w_f1_all"],
        )
        labels = ("clean W-F1", "clean ECE", "seen W-F1", "seen ECE", "seen CIR", "held W-F1")
        for label, got, exp in zip(labels, actual, expected):
            check_value(f"main {model} {label}", got, exp, 3 if "CIR" in label else 2, failures)

    for (model, protocol), expected in PROB_EXPECTED.items():
        summary, run_dir, kind = summaries[model]
        report = report_for(summary, protocol)
        rows = read_jsonl(rows_path(run_dir, kind, protocol))
        actual = (
            report["w_f1_all"],
            report.get("nll"),
            report.get("brier"),
            adaptive_ece_percent(rows),
            report.get("cir"),
        )
        labels = ("W-F1", "NLL", "Brier", "adaptive ECE", "CIR")
        places = (2, 4, 4, 2, 4)
        for label, got, exp, place in zip(labels, actual, expected, places):
            check_value(f"prob {model} {protocol} {label}", got, exp, place, failures)

    for model, (run_name, expected_n, expected_percent) in PRED_UNCHANGED_EXPECTED.items():
        run_dir = REV / run_name
        clean = {
            (str(row["dialogue_id"]), int(row["utterance_id"])): row
            for row in read_jsonl(cast_rows_path(run_dir, "clean"))
        }
        same = 0
        positive = 0
        for row in read_jsonl(cast_rows_path(run_dir, "seen")):
            key = (str(row["dialogue_id"]), int(row["utterance_id"]))
            clean_row = clean[key]
            if int(row["pred"]) == int(clean_row["pred"]):
                same += 1
                positive += confidence(row) - confidence(clean_row) > 0
        check_value(f"prediction-unchanged {model} n", same, expected_n, 0, failures)
        check_value(f"prediction-unchanged {model} positive percent", 100.0 * positive / same, expected_percent, 2, failures)

    for model, (run_name, kind, exp_clean, exp_held, exp_delta) in BOOTSTRAP_EXPECTED.items():
        run_dir = REV / run_name
        clean = boot.read_jsonl(rows_path(run_dir, kind, "clean"))
        held = boot.read_jsonl(rows_path(run_dir, kind, "unseen"))
        ci = boot.bootstrap_pair(clean, held, 1000, 2026)["w_f1"]
        actual = (
            ci["clean"]["mean"],
            ci["heldout"]["mean"],
            ci["heldout_minus_clean"]["mean"],
        )
        expected = (exp_clean, exp_held, exp_delta)
        labels = ("clean bootstrap mean", "held-out bootstrap mean", "delta bootstrap mean")
        for label, got, exp in zip(labels, actual, expected):
            check_value(f"bootstrap {model} {label}", got, exp, 2, failures)

    if failures:
        print("Revision result check FAILED:")
        for item in failures:
            print(f"- {item}")
        raise SystemExit(1)

    print("Revision result check passed: outputs match current paper tables by published rounding.")


if __name__ == "__main__":
    main()
