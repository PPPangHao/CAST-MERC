import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from cast_data import DEFAULT_SEEN_CONFLICTS, DEFAULT_UNSEEN_CONFLICTS, build_loader, build_meld_datasets, parse_conflict_types
from cast_metrics import paired_conflict_sensitivity, write_json
from train_cast import evaluate, load_checkpoint, make_stress_loader


def parse_gammas(value):
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def merged_args(state_args, cli_args):
    defaults = {
        "dataset_root": r"D:\LNNU\idea2\Dataset\MELD.Raw",
        "feature_pickle": "MELD_features/MELD_features_raw1.pkl",
        "roberta_pickle": "MELD_features/meld_features_roberta.pkl",
        "feature_mode": "auto",
        "require_m3net_features": False,
        "raw_text_dim": 1024,
        "raw_audio_dim": 300,
        "raw_visual_dim": 342,
        "n_classes": 7,
        "batch_size": 16,
        "num_workers": 0,
        "seed": 67137,
        "conflict_severity": 0.5,
        "seen_eval_conflicts": ",".join(DEFAULT_SEEN_CONFLICTS),
        "unseen_eval_conflicts": ",".join(DEFAULT_UNSEEN_CONFLICTS),
        "abstain_threshold": 0.55,
        "request_threshold": 0.65,
        "conflict_temp_gamma": 0.0,
        "max_train_batches": 0,
        "max_eval_batches": 0,
        "no_cuda": False,
    }
    merged = dict(defaults)
    merged.update(state_args or {})
    for key in [
        "dataset_root",
        "feature_pickle",
        "roberta_pickle",
        "feature_mode",
        "batch_size",
        "num_workers",
        "seen_eval_conflicts",
        "unseen_eval_conflicts",
        "max_eval_batches",
    ]:
        value = getattr(cli_args, key)
        if value is not None:
            merged[key] = value
    merged["require_m3net_features"] = cli_args.require_m3net_features or merged.get("require_m3net_features", False)
    merged["no_cuda"] = cli_args.no_cuda
    return SimpleNamespace(**merged)


def metric_value(report, path, default=None):
    value = report
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def compact_report(report):
    selective = report.get("selective_prediction", {})
    selective_wf1 = selective.get("selective_w_f1_at_90_coverage") or {}
    sensitivity = report.get("conflict_sensitivity", {})
    conflict = report.get("conflict", {})
    return {
        "w_f1_all": report.get("w_f1_all"),
        "accuracy": report.get("accuracy"),
        "ece": report.get("ece"),
        "ece_percent": report.get("ece_percent"),
        "nll": report.get("nll"),
        "brier": report.get("brier"),
        "aurc": selective.get("aurc"),
        "wrong_auroc": selective.get("wrong_detection_auroc"),
        "selective_w_f1_at_90": selective_wf1.get("w_f1"),
        "cir": sensitivity.get("cir"),
        "aci": sensitivity.get("aci"),
        "source_acc": conflict.get("source_accuracy"),
    }


def evaluate_protocols(model, args, split, device):
    _, dev_ds, test_ds, _, _ = build_meld_datasets(args, train_conflict=False)
    clean_ds = dev_ds if split == "dev" else test_ds
    clean_loader = build_loader(
        clean_ds,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    clean_rows, clean_report = evaluate(model, clean_loader, device, args)

    result = {"clean": clean_report}
    for name, conflicts in [
        ("seen", parse_conflict_types(args.seen_eval_conflicts)),
        ("unseen", parse_conflict_types(args.unseen_eval_conflicts)),
    ]:
        loader = make_stress_loader(args, split, conflicts)
        clean_pair_rows, _ = evaluate(model, loader, device, args, view="clean")
        conflict_rows, conflict_report = evaluate(model, loader, device, args, view="conflict")
        conflict_report["conflict_sensitivity"] = paired_conflict_sensitivity(
            [row["confidence_cal"] for row in clean_pair_rows],
            [row["confidence_cal"] for row in conflict_rows],
            [row["conflict_score"] for row in clean_pair_rows],
            [row["conflict_score"] for row in conflict_rows],
        )
        result[name] = conflict_report
    return result


def evaluate_gamma_grid(model, base_args, gammas, split, device):
    rows = []
    for gamma in gammas:
        args = SimpleNamespace(**vars(base_args))
        args.conflict_temp_gamma = float(gamma)
        reports = evaluate_protocols(model, args, split, device)
        rows.append(
            {
                "gamma": float(gamma),
                "split": split,
                "clean": compact_report(reports["clean"]),
                "seen": compact_report(reports["seen"]),
                "unseen": compact_report(reports["unseen"]),
            }
        )
        print(
            f"{split} gamma={gamma}: clean_ece={rows[-1]['clean']['ece_percent']} "
            f"seen_cir={rows[-1]['seen']['cir']} seen_aurc={rows[-1]['seen']['aurc']}"
        )
    return rows


def select_gamma(dev_rows, tolerance_percent):
    baseline = next((row for row in dev_rows if abs(row["gamma"]) < 1e-12), dev_rows[0])
    max_ece = (baseline["clean"]["ece_percent"] or 0.0) + float(tolerance_percent)
    feasible = [row for row in dev_rows if (row["clean"]["ece_percent"] or 1e9) <= max_ece]
    if not feasible:
        feasible = dev_rows
    selected = min(
        feasible,
        key=lambda row: (
            row["seen"]["cir"] if row["seen"]["cir"] is not None else 1e9,
            row["clean"]["ece_percent"] if row["clean"]["ece_percent"] is not None else 1e9,
            row["gamma"],
        ),
    )
    return {
        "selected_gamma": selected["gamma"],
        "selection_rule": "min dev seen CIR among gammas with dev clean ECE% <= gamma0 clean ECE% + tolerance",
        "clean_ece_tolerance_percent": float(tolerance_percent),
        "baseline_clean_ece_percent": baseline["clean"]["ece_percent"],
        "max_allowed_clean_ece_percent": max_ece,
        "selected_dev": selected,
    }


def fmt(value, digits=3):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def gamma_rows_to_markdown(rows, title):
    lines = [
        f"## {title}",
        "",
        "| Gamma | Clean W-F1 | Clean ECE % | Clean NLL | Clean Brier | Clean AURC | Seen-C W-F1 | Seen ECE % | Seen NLL | Seen Brier | Seen AURC | Seen CIR | Unseen-C W-F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        clean = row["clean"]
        seen = row["seen"]
        unseen = row["unseen"]
        lines.append(
            "| {gamma} | {clean_wf1} | {clean_ece} | {clean_nll} | {clean_brier} | {clean_aurc} | {seen_wf1} | {seen_ece} | {seen_nll} | {seen_brier} | {seen_aurc} | {seen_cir} | {unseen_wf1} |".format(
                gamma=fmt(row["gamma"], 1),
                clean_wf1=fmt(clean.get("w_f1_all"), 2),
                clean_ece=fmt(clean.get("ece_percent"), 2),
                clean_nll=fmt(clean.get("nll"), 4),
                clean_brier=fmt(clean.get("brier"), 4),
                clean_aurc=fmt(clean.get("aurc"), 4),
                seen_wf1=fmt(seen.get("w_f1_all"), 2),
                seen_ece=fmt(seen.get("ece_percent"), 2),
                seen_nll=fmt(seen.get("nll"), 4),
                seen_brier=fmt(seen.get("brier"), 4),
                seen_aurc=fmt(seen.get("aurc"), 4),
                seen_cir=fmt(seen.get("cir"), 3),
                unseen_wf1=fmt(unseen.get("w_f1_all"), 2),
            )
        )
    lines.append("")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="Select and evaluate CIR-damp gamma on dev/test.")
    parser.add_argument("--checkpoint", default="runs/cast_m3net_robust_eta5_seed2026/best_cast.pt")
    parser.add_argument("--output_dir", default="experiments/cir_gamma_selection")
    parser.add_argument("--gammas", default="0.0,0.1,0.2,0.3,0.4,0.5,0.8,1.0,2.0,3.0,5.0")
    parser.add_argument("--clean_ece_tolerance_percent", type=float, default=0.5)
    parser.add_argument("--dataset_root", default=None)
    parser.add_argument("--feature_pickle", default=None)
    parser.add_argument("--roberta_pickle", default=None)
    parser.add_argument("--feature_mode", default=None, choices=[None, "auto", "m3net", "raw_text"])
    parser.add_argument("--require_m3net_features", action="store_true")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seen_eval_conflicts", default=None)
    parser.add_argument("--unseen_eval_conflicts", default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--no_cuda", action="store_true")
    return parser.parse_args()


def main():
    cli_args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not cli_args.no_cuda else "cpu")
    model, state = load_checkpoint(cli_args.checkpoint, device)
    base_args = merged_args(state.get("args", {}), cli_args)
    gammas = parse_gammas(cli_args.gammas)
    output_dir = Path(cli_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dev_rows = evaluate_gamma_grid(model, base_args, gammas, "dev", device)
    selection = select_gamma(dev_rows, cli_args.clean_ece_tolerance_percent)
    selected_gamma = selection["selected_gamma"]
    print(f"Selected gamma on dev: {selected_gamma}")

    test_gammas = sorted(set(gammas + [selected_gamma]))
    test_rows = evaluate_gamma_grid(model, base_args, test_gammas, "test", device)
    selected_test = next(row for row in test_rows if abs(row["gamma"] - selected_gamma) < 1e-12)

    write_json(output_dir / "dev_gamma_sensitivity.json", {"rows": dev_rows, "selection": selection})
    write_json(output_dir / "test_gamma_sensitivity.json", {"rows": test_rows, "selected_gamma": selected_gamma})
    write_json(
        output_dir / "selected_gamma_report.json",
        {
            "selection": selection,
            "selected_test": selected_test,
        },
    )
    with open(output_dir / "gamma_sensitivity.md", "w", encoding="utf-8") as f:
        f.write(gamma_rows_to_markdown(dev_rows, "Dev Gamma Sensitivity"))
        f.write("\n")
        f.write(gamma_rows_to_markdown(test_rows, "Test Gamma Sensitivity"))
        f.write("\n")
        f.write(
            "Selected gamma on dev: `{}` using rule `{}` with clean ECE tolerance `{}` percentage points.\n".format(
                selected_gamma,
                selection["selection_rule"],
                selection["clean_ece_tolerance_percent"],
            )
        )


if __name__ == "__main__":
    main()
