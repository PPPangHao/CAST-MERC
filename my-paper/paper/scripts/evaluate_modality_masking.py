#!/usr/bin/env python
"""Evaluation-time modality masking for CAST-MERC.

This script is intentionally eval-only. It loads an existing checkpoint, masks
one modality immediately before model forward, and writes row-level prediction
JSONL plus a compact validation/report package for the P0-6 audit.
"""

import argparse
import csv
import json
import math
import sys
import time
from argparse import Namespace
from copy import deepcopy
from pathlib import Path


def infer_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent.parent.parent
        if (candidate / "train_cast.py").exists() and (candidate / "cast_data.py").exists():
            return candidate
    fallback = Path(r"D:\LNNU\CAST-MECR")
    if fallback.exists():
        return fallback
    raise RuntimeError("Could not infer project root containing train_cast.py")


def infer_paper_root() -> Path:
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = infer_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RUNTIME_IMPORT_ERROR = None
try:
    import torch  # noqa: E402

    from cast_data import build_loader, build_meld_datasets, move_batch_to_device, parse_conflict_types  # noqa: E402
    from cast_metrics import paired_conflict_sensitivity, summarize_rows  # noqa: E402
    from train_cast import (  # noqa: E402
        _rows_from_batch,
        apply_conflict_temperature,
        load_checkpoint,
        make_stress_loader,
        set_seed,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    torch = None
    RUNTIME_IMPORT_ERROR = exc


MASK_TO_INDEX = {"text": 0, "audio": 1, "visual": 2}
MASK_TO_FEATURE = {"text": "x_t", "audio": "x_a", "visual": "x_v"}
PROTOCOL_FILE = {
    "clean": "test_clean.jsonl",
    "seen": "test_seen_conflict.jsonl",
    "heldout": "test_unseen_conflict.jsonl",
}
PROTOCOL_LABEL = {"clean": "clean", "seen": "seen_conflict", "heldout": "heldout_conflict"}


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json_file(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl_file(path: Path, rows, retries=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    last_error = None
    for attempt in range(retries + 1):
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            tmp.replace(path)
            return
        except OSError as exc:
            last_error = exc
            time.sleep(0.2 * (attempt + 1))
    raise last_error


def default_args():
    args = Namespace(
        Dataset="MELD",
        dataset_root=r"D:\LNNU\idea2\Dataset\MELD.Raw",
        feature_pickle=str(PROJECT_ROOT / "MELD_features" / "MELD_features_raw1.pkl"),
        roberta_pickle=str(PROJECT_ROOT / "MELD_features" / "meld_features_roberta.pkl"),
        feature_mode="m3net",
        require_m3net_features=True,
        raw_text_dim=1024,
        raw_audio_dim=300,
        raw_visual_dim=342,
        n_classes=7,
        stage="cast",
        epochs=15,
        batch_size=16,
        lr=1e-4,
        weight_decay=3e-5,
        dropout=0.3,
        d_common=256,
        d_evidence=128,
        router_eta=0.5,
        no_router=False,
        no_ccts=False,
        no_source_head=False,
        no_risk_head=False,
        grad_clip=5.0,
        conflict_types="text_swap,audio_swap,visual_swap,dropout,noise",
        seen_eval_conflicts="text_swap,audio_swap,visual_swap,dropout,noise",
        unseen_eval_conflicts="emotion_opposite_swap,context,multi",
        conflict_prob=0.5,
        conflict_severity=0.5,
        beta=1.0,
        lambda_uni=0.3,
        lambda_conf=0.5,
        lambda_src=0.5,
        lambda_risk=0.3,
        lambda_mono=0.1,
        lambda_cir=0.0,
        lambda_cal=0.05,
        mono_margin=0.05,
        cir_margin=0.0,
        clean_conflict_weight=0.2,
        clean_source_weight=0.05,
        source_none_weight=0.2,
        source_context_weight=1.0,
        source_multi_weight=1.0,
        abstain_threshold=0.55,
        request_threshold=0.65,
        conflict_temp_gamma=0.0,
        selection_metric="clean",
        selection_conflict_weight=0.3,
        selection_source_weight=0.05,
        selection_ece_weight=0.2,
        selection_cir_weight=0.0,
        output_dir=str(infer_paper_root() / "paper_rewriting_output" / "experiments" / "p0_modality_ablation"),
        checkpoint=str(PROJECT_ROOT / "runs" / "cast_m3net_robust_eta5_seed2026" / "best_cast.pt"),
        eval_only=True,
        no_cuda=False,
        num_workers=0,
        max_train_batches=0,
        max_eval_batches=0,
        seed=2026,
        eval_mask_modalities="none",
    )
    args.Dataset = "MELD"
    args.dataset_root = r"D:\LNNU\idea2\Dataset\MELD.Raw"
    args.feature_pickle = str(PROJECT_ROOT / "MELD_features" / "MELD_features_raw1.pkl")
    args.roberta_pickle = str(PROJECT_ROOT / "MELD_features" / "meld_features_roberta.pkl")
    args.feature_mode = "m3net"
    args.require_m3net_features = True
    args.n_classes = 7
    args.batch_size = 16
    args.seed = 2026
    args.no_cuda = False
    args.num_workers = 0
    args.max_eval_batches = 0
    args.eval_only = True
    args.checkpoint = str(PROJECT_ROOT / "runs" / "cast_m3net_robust_eta5_seed2026" / "best_cast.pt")
    return args


def parse_args():
    base = default_args()
    parser = argparse.ArgumentParser(description="Eval-only modality masking for CAST-MERC.")
    parser.add_argument("--project_root", default=str(PROJECT_ROOT))
    parser.add_argument("--output_dir", default=base.output_dir)
    parser.add_argument("--checkpoint", default=base.checkpoint)
    parser.add_argument("--Dataset", default=base.Dataset, choices=["MELD", "IEMOCAP"])
    parser.add_argument("--dataset_root", default=base.dataset_root)
    parser.add_argument("--feature_pickle", default=base.feature_pickle)
    parser.add_argument("--roberta_pickle", default=base.roberta_pickle)
    parser.add_argument("--feature_mode", default=base.feature_mode, choices=["auto", "m3net", "raw_text"])
    parser.add_argument("--require_m3net_features", action="store_true", default=base.require_m3net_features)
    parser.add_argument("--n_classes", type=int, default=base.n_classes)
    parser.add_argument("--batch_size", type=int, default=base.batch_size)
    parser.add_argument("--seed", type=int, default=base.seed)
    parser.add_argument("--num_workers", type=int, default=base.num_workers)
    parser.add_argument("--no_cuda", action="store_true", default=base.no_cuda)
    parser.add_argument("--max_eval_batches", type=int, default=base.max_eval_batches)
    parser.add_argument("--seen_eval_conflicts", default=base.seen_eval_conflicts)
    parser.add_argument("--unseen_eval_conflicts", default=base.unseen_eval_conflicts)
    parser.add_argument("--eval_mask_modalities", default="none", choices=["none", "text", "audio", "visual"])
    parser.add_argument("--run_all_masks", action="store_true", help="Run none,text,audio,visual as the P0-6 matrix.")
    parser.add_argument(
        "--reproduction_prob_tolerance",
        type=float,
        default=5e-4,
        help="Maximum probability/confidence drift tolerated for none reproduction across runtime versions.",
    )
    parser.add_argument("--models", default="strict,cir_damp", help="Comma-separated subset: strict,cir_damp")
    return parser.parse_args()


def copy_train_args(cli_args, gamma: float):
    args = default_args()
    for key, value in vars(cli_args).items():
        if hasattr(args, key):
            setattr(args, key, value)
    args.conflict_temp_gamma = float(gamma)
    args.eval_only = True
    args.output_dir = str(cli_args.output_dir)
    return args


def apply_eval_modality_mask(batch, mask_name):
    """Mask after collate/move-to-device and immediately before model forward."""
    mask_name = str(mask_name or "none").lower()
    if mask_name == "none":
        return batch, {
            "mask_applied": False,
            "hook_location": "after collate and move-to-device, immediately before model forward",
            "changed_tensors": [],
            "modality_index": None,
        }
    if mask_name not in MASK_TO_INDEX:
        raise ValueError(f"Unsupported mask: {mask_name}")

    idx = MASK_TO_INDEX[mask_name]
    feature_key = MASK_TO_FEATURE[mask_name]
    before = {
        "target_feature_abs_sum": float(batch[feature_key].detach().abs().sum().cpu().item()),
        "target_modality_mask_sum": float(batch["modality_mask"][..., idx].detach().sum().cpu().item()),
        "target_quality_sum": float(batch["quality"][..., idx].detach().sum().cpu().item()),
    }
    batch[feature_key].zero_()
    batch["modality_mask"][..., idx] = 0.0
    if "quality" in batch:
        batch["quality"][..., idx] = 0.0
    after = {
        "target_feature_abs_sum": float(batch[feature_key].detach().abs().sum().cpu().item()),
        "target_modality_mask_sum": float(batch["modality_mask"][..., idx].detach().sum().cpu().item()),
        "target_quality_sum": float(batch["quality"][..., idx].detach().sum().cpu().item()),
    }
    return batch, {
        "mask_applied": True,
        "hook_location": "after collate and move-to-device, immediately before model forward",
        "changed_tensors": [feature_key, "modality_mask", "quality"],
        "modality_index": idx,
        "before": before,
        "after": after,
        "modality_mask_logic": f"Set modality_mask[..., {idx}] to 0.0 for {mask_name}; other columns unchanged.",
    }


def row_key(row):
    return str(row["dialogue_id"]), int(row["utterance_id"])


def row_identity(row):
    return str(row["dialogue_id"]), int(row["utterance_id"]), int(row["label"])


def prob(row):
    values = row.get("prob_cal") or row.get("prob")
    if values is None:
        raise ValueError("Row has neither prob_cal nor prob")
    return [float(x) for x in values]


def weighted_f1(rows):
    if not rows:
        return None
    labels = [int(row["label"]) for row in rows]
    preds = [int(row["pred"]) for row in rows]
    classes = sorted(set(labels) | set(preds))
    total = len(labels)
    value = 0.0
    for cls in classes:
        support = sum(1 for y in labels if y == cls)
        if support == 0:
            continue
        tp = sum(1 for y, p in zip(labels, preds) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(labels, preds) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(labels, preds) if y == cls and p != cls)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        value += support * f1
    return 100.0 * value / total


def nll(rows):
    values = []
    for row in rows:
        p = prob(row)
        label = int(row["label"])
        values.append(-math.log(max(p[label], 1e-12)))
    return sum(values) / len(values) if values else None


def brier(rows):
    values = []
    for row in rows:
        p = prob(row)
        label = int(row["label"])
        values.append(sum((v - (1.0 if idx == label else 0.0)) ** 2 for idx, v in enumerate(p)))
    return sum(values) / len(values) if values else None


def adaptive_ece_percent(rows, bins=15):
    items = []
    for row in rows:
        p = prob(row)
        pred = int(row.get("pred", max(range(len(p)), key=lambda idx: p[idx])))
        items.append((max(p), 1.0 if pred == int(row["label"]) else 0.0))
    if not items:
        return None
    items.sort(key=lambda item: item[0])
    n = len(items)
    step = max(1, math.ceil(n / bins))
    total = 0.0
    for start in range(0, n, step):
        chunk = items[start : min(n, start + step)]
        conf = sum(item[0] for item in chunk) / len(chunk)
        acc = sum(item[1] for item in chunk) / len(chunk)
        total += len(chunk) / n * abs(acc - conf)
    return 100.0 * total


def pair_deltas(clean_rows, rows):
    clean_by_key = {row_key(row): row for row in clean_rows}
    deltas = []
    for row in rows:
        clean = clean_by_key.get(row_key(row))
        if clean is None:
            continue
        deltas.append(float(row.get("confidence_cal", max(prob(row)))) - float(clean.get("confidence_cal", max(prob(clean)))))
    return deltas


def cir_at(deltas, tau):
    if not deltas:
        return None
    return sum(1 for delta in deltas if delta > tau) / len(deltas)


def summarize_metrics(rows, clean_reference_rows=None):
    deltas = pair_deltas(clean_reference_rows, rows) if clean_reference_rows is not None else []
    return {
        "n": len(rows),
        "w_f1": weighted_f1(rows),
        "nll": nll(rows),
        "brier": brier(rows),
        "adaptive_ece_percent": adaptive_ece_percent(rows),
        "cir": {f"{tau:.2f}": cir_at(deltas, tau) for tau in [0.0, 0.01, 0.03, 0.05]} if clean_reference_rows is not None else None,
        "paired_delta_n": len(deltas) if clean_reference_rows is not None else 0,
    }


def add_row_metadata(rows, *, model_id, run_id, seed, checkpoint_id, eval_mask_modalities, protocol_split):
    for row in rows:
        row["model_id"] = model_id
        row["run_id"] = run_id
        row["seed"] = int(seed)
        row["checkpoint_id"] = checkpoint_id
        row["eval_mask_modalities"] = eval_mask_modalities
        row["protocol_split"] = protocol_split
    return rows


def evaluate_masked(model, loader, device, args, mask_name, metadata, view="auto"):
    model.eval()
    rows = []
    steps = 0
    hook_checks = []
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict) and "clean" in batch and "conflict" in batch:
                selected = batch["conflict"] if view == "conflict" else batch["clean"]
            else:
                selected = batch
            selected = move_batch_to_device(selected, device)

            pre_identity = {
                "dialogue_id": list(selected["dialogue_id"]),
                "utterance_id": selected["utterance_id"].detach().cpu().clone(),
                "label": selected["label"].detach().cpu().clone(),
                "conflict_type": deepcopy(selected["conflict_type"]),
            }
            other_sums = {}
            for name, feature_key in MASK_TO_FEATURE.items():
                other_sums[name] = float(selected[feature_key].detach().abs().sum().cpu().item())
            if "modality_mask" in selected:
                other_sums["modality_mask"] = [float(x) for x in selected["modality_mask"].detach().sum(dim=(0, 1)).cpu().tolist()]
            if "quality" in selected:
                other_sums["quality"] = [float(x) for x in selected["quality"].detach().sum(dim=(0, 1)).cpu().tolist()]

            selected, hook_info = apply_eval_modality_mask(selected, mask_name)

            post_identity_same = (
                pre_identity["dialogue_id"] == list(selected["dialogue_id"])
                and torch.equal(pre_identity["utterance_id"], selected["utterance_id"].detach().cpu())
                and torch.equal(pre_identity["label"], selected["label"].detach().cpu())
                and pre_identity["conflict_type"] == selected["conflict_type"]
            )
            untouched_modalities_ok = True
            if mask_name != "none":
                for name, feature_key in MASK_TO_FEATURE.items():
                    if name == mask_name:
                        continue
                    after_sum = float(selected[feature_key].detach().abs().sum().cpu().item())
                    untouched_modalities_ok = untouched_modalities_ok and math.isclose(after_sum, other_sums[name], rel_tol=0.0, abs_tol=1e-8)
                mm_after = [float(x) for x in selected["modality_mask"].detach().sum(dim=(0, 1)).cpu().tolist()]
                q_after = [float(x) for x in selected["quality"].detach().sum(dim=(0, 1)).cpu().tolist()]
                target_idx = MASK_TO_INDEX[mask_name]
                for idx in range(3):
                    if idx == target_idx:
                        continue
                    untouched_modalities_ok = untouched_modalities_ok and math.isclose(mm_after[idx], other_sums["modality_mask"][idx], rel_tol=0.0, abs_tol=1e-8)
                    untouched_modalities_ok = untouched_modalities_ok and math.isclose(q_after[idx], other_sums["quality"][idx], rel_tol=0.0, abs_tol=1e-8)
            hook_checks.append(
                {
                    "batch_index": steps,
                    "mask": mask_name,
                    "post_identity_same": post_identity_same,
                    "untouched_modalities_ok": untouched_modalities_ok,
                    **hook_info,
                }
            )

            out = model(selected, mode=view)
            out = apply_conflict_temperature(out, args)
            batch_rows = _rows_from_batch(
                selected,
                out,
                abstain_threshold=args.abstain_threshold,
                request_threshold=args.request_threshold,
            )
            rows.extend(add_row_metadata(batch_rows, **metadata))
            steps += 1
            if args.max_eval_batches and steps >= args.max_eval_batches:
                break
    return rows, summarize_rows(rows, n_classes=args.n_classes), hook_checks


def build_loaders(args):
    _, _, test_ds, _, _ = build_meld_datasets(args, train_conflict=False)
    test_loader = build_loader(
        test_ds,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available() and not args.no_cuda,
    )
    stress_loaders = {
        "seen": make_stress_loader(args, "test", parse_conflict_types(args.seen_eval_conflicts)),
        "heldout": make_stress_loader(args, "test", parse_conflict_types(args.unseen_eval_conflicts)),
    }
    return test_loader, stress_loaders


def run_one_setting(model, device, args, output_dir, model_id, model_slug, mask_name, checkpoint_id):
    run_id = f"{model_slug}_mask-{mask_name}_seed{args.seed}_gamma{args.conflict_temp_gamma:g}"
    run_dir = output_dir / "raw_runs" / model_slug / f"mask_{mask_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    test_loader, stress_loaders = build_loaders(args)

    clean_meta = {
        "model_id": model_id,
        "run_id": run_id,
        "seed": args.seed,
        "checkpoint_id": checkpoint_id,
        "eval_mask_modalities": mask_name,
        "protocol_split": "clean",
    }
    clean_rows, clean_report, clean_hooks = evaluate_masked(model, test_loader, device, args, mask_name, clean_meta, view="auto")
    write_jsonl_file(run_dir / "test_clean.jsonl", clean_rows)
    write_json_file(run_dir / "test_clean_report.json", clean_report)

    all_rows = {"clean": clean_rows}
    reports = {"clean": clean_report}
    hooks = {"clean": clean_hooks}
    for protocol, loader in stress_loaders.items():
        meta = {
            "model_id": model_id,
            "run_id": run_id,
            "seed": args.seed,
            "checkpoint_id": checkpoint_id,
            "eval_mask_modalities": mask_name,
            "protocol_split": PROTOCOL_LABEL[protocol],
        }
        stress_clean_rows, _, clean_hooks_for_pair = evaluate_masked(model, loader, device, args, mask_name, meta, view="clean")
        conflict_rows, report, conflict_hooks = evaluate_masked(model, loader, device, args, mask_name, meta, view="conflict")
        report["conflict_sensitivity"] = paired_conflict_sensitivity(
            [row["confidence_cal"] for row in stress_clean_rows],
            [row["confidence_cal"] for row in conflict_rows],
            [row["conflict_score"] for row in stress_clean_rows],
            [row["conflict_score"] for row in conflict_rows],
        )
        filename = f"test_{'unseen' if protocol == 'heldout' else protocol}_conflict"
        write_jsonl_file(run_dir / f"{filename}.jsonl", conflict_rows)
        write_json_file(run_dir / f"{filename}_report.json", report)
        all_rows[protocol] = conflict_rows
        reports[protocol] = report
        hooks[protocol] = clean_hooks_for_pair + conflict_hooks
    write_json_file(run_dir / "masking_hook_checks.json", hooks)
    return {"rows": all_rows, "reports": reports, "hooks": hooks, "run_dir": run_dir, "run_id": run_id}


def compare_existing_rows(new_rows, existing_rows, model_id, protocol, tolerance=5e-4):
    result = {
        "model_id": model_id,
        "protocol": protocol,
        "new_n": len(new_rows),
        "existing_n": len(existing_rows),
        "count_match": len(new_rows) == len(existing_rows),
        "identity_match": False,
        "prediction_match": False,
        "probability_max_abs_diff": None,
        "confidence_max_abs_diff": None,
        "probability_tolerance": tolerance,
        "exact_probability_match": False,
        "within_probability_tolerance": False,
        "metric_diffs": None,
        "failed_examples": [],
    }
    if len(new_rows) != len(existing_rows):
        return result
    identity_match = True
    prediction_match = True
    prob_max = 0.0
    conf_max = 0.0
    for idx, (new, old) in enumerate(zip(new_rows, existing_rows)):
        if row_identity(new) != row_identity(old):
            identity_match = False
            if len(result["failed_examples"]) < 5:
                result["failed_examples"].append({"index": idx, "new_identity": row_identity(new), "old_identity": row_identity(old)})
        if int(new["pred"]) != int(old["pred"]):
            prediction_match = False
            if len(result["failed_examples"]) < 5:
                result["failed_examples"].append({"index": idx, "new_pred": int(new["pred"]), "old_pred": int(old["pred"])})
        new_prob = prob(new)
        old_prob = prob(old)
        for a, b in zip(new_prob, old_prob):
            prob_max = max(prob_max, abs(float(a) - float(b)))
        conf_max = max(conf_max, abs(float(new.get("confidence_cal", max(new_prob))) - float(old.get("confidence_cal", max(old_prob)))))
    result["identity_match"] = identity_match
    result["prediction_match"] = prediction_match
    result["probability_max_abs_diff"] = prob_max
    result["confidence_max_abs_diff"] = conf_max
    result["exact_probability_match"] = prob_max <= 1e-6 and conf_max <= 1e-6
    result["within_probability_tolerance"] = prob_max <= tolerance and conf_max <= tolerance
    new_metrics = summarize_metrics(new_rows)
    old_metrics = summarize_metrics(existing_rows)
    result["metric_diffs"] = {
        "w_f1": metric_delta(new_metrics["w_f1"], old_metrics["w_f1"]),
        "nll": metric_delta(new_metrics["nll"], old_metrics["nll"]),
        "brier": metric_delta(new_metrics["brier"], old_metrics["brier"]),
        "adaptive_ece_percent": metric_delta(new_metrics["adaptive_ece_percent"], old_metrics["adaptive_ece_percent"]),
    }
    result["reproduces_existing"] = (
        result["count_match"]
        and result["identity_match"]
        and result["prediction_match"]
        and result["within_probability_tolerance"]
    )
    return result


def conflict_distribution(rows):
    counts = {}
    source_counts = {}
    for row in rows:
        counts[row.get("conflict_type", "unknown")] = counts.get(row.get("conflict_type", "unknown"), 0) + 1
        source = row.get("source_gold", str(row.get("source_gold_id", "unknown")))
        source_counts[source] = source_counts.get(source, 0) + 1
    return {"conflict_type": counts, "source_gold": source_counts}


def validate_outputs(results, output_dir, existing_paths, model_configs, reproduction_prob_tolerance=5e-4):
    validation = {
        "status": "PASS",
        "hook_location": "after collate and move-to-device, immediately before model forward",
        "modality_mask_logic": "For text/audio/visual masks, the target feature tensor is zeroed, modality_mask target column is set to 0, and quality target column is set to 0; other modalities are unchanged.",
        "conflict_generator_changed": False,
        "reproduction_prob_tolerance": reproduction_prob_tolerance,
        "none_reproduction": [],
        "sample_invariants": [],
        "hook_checks": [],
        "checkpoint_setting_check": [],
    }

    for model_slug, cfg in model_configs.items():
        strict_pair = {
            "model_slug": model_slug,
            "model_id": cfg["model_id"],
            "checkpoint": cfg["checkpoint"],
            "checkpoint_id": Path(cfg["checkpoint"]).name,
            "conflict_temp_gamma": cfg["gamma"],
            "expected_same_checkpoint": str(model_configs["strict"]["checkpoint"]) if model_slug == "cir_damp" else str(cfg["checkpoint"]),
            "same_checkpoint_as_strict": str(cfg["checkpoint"]) == str(model_configs["strict"]["checkpoint"]),
        }
        validation["checkpoint_setting_check"].append(strict_pair)

        none_result = results[model_slug]["none"]["rows"]
        for protocol, filename in PROTOCOL_FILE.items():
            existing = read_jsonl(existing_paths[model_slug][protocol])
            comparison = compare_existing_rows(
                none_result[protocol],
                existing,
                cfg["model_id"],
                protocol,
                tolerance=reproduction_prob_tolerance,
            )
            validation["none_reproduction"].append(comparison)
            if not comparison.get("reproduces_existing"):
                validation["status"] = "FAIL_NONE_REPRODUCTION"

        baseline_by_protocol = {protocol: [row_identity(row) for row in none_result[protocol]] for protocol in PROTOCOL_FILE}
        baseline_dist = {protocol: conflict_distribution(none_result[protocol]) for protocol in PROTOCOL_FILE}
        for mask_name in ["none", "text", "audio", "visual"]:
            run_rows = results[model_slug][mask_name]["rows"]
            for protocol in PROTOCOL_FILE:
                identities = [row_identity(row) for row in run_rows[protocol]]
                invariant = {
                    "model_id": cfg["model_id"],
                    "mask": mask_name,
                    "protocol": protocol,
                    "sample_count": len(run_rows[protocol]),
                    "sample_count_matches_none": len(run_rows[protocol]) == len(none_result[protocol]),
                    "identity_matches_none": identities == baseline_by_protocol[protocol],
                    "conflict_distribution_matches_none": conflict_distribution(run_rows[protocol]) == baseline_dist[protocol],
                }
                validation["sample_invariants"].append(invariant)
                if not all([invariant["sample_count_matches_none"], invariant["identity_matches_none"], invariant["conflict_distribution_matches_none"]]):
                    validation["status"] = "FAIL_SAMPLE_INVARIANT"
            hook_ok = all(
                item.get("post_identity_same") and item.get("untouched_modalities_ok")
                for protocol_hooks in results[model_slug][mask_name]["hooks"].values()
                for item in protocol_hooks
            )
            validation["hook_checks"].append({"model_id": cfg["model_id"], "mask": mask_name, "target_only_mask_ok": hook_ok})
            if not hook_ok:
                validation["status"] = "FAIL_HOOK_TARGET_ONLY"

    write_json_file(output_dir / "modality_masking_validation.json", validation)
    write_text(output_dir / "modality_masking_validation_report.md", render_validation_report(validation))
    return validation


def metric_delta(value, base):
    if value is None or base is None:
        return None
    return value - base


def build_summary(results, model_configs):
    payload = {"rows": [], "notes": []}
    for model_slug, cfg in model_configs.items():
        none_metrics = {}
        for protocol in PROTOCOL_FILE:
            clean_reference = results[model_slug]["none"]["rows"]["clean"] if protocol != "clean" else None
            none_metrics[protocol] = summarize_metrics(results[model_slug]["none"]["rows"][protocol], clean_reference)

        for mask_name in ["none", "text", "audio", "visual"]:
            for protocol in PROTOCOL_FILE:
                clean_reference = results[model_slug][mask_name]["rows"]["clean"] if protocol != "clean" else None
                metrics = summarize_metrics(results[model_slug][mask_name]["rows"][protocol], clean_reference)
                base = none_metrics[protocol]
                row = {
                    "model_id": cfg["model_id"],
                    "model_slug": model_slug,
                    "run_id": results[model_slug][mask_name]["run_id"],
                    "checkpoint_id": Path(cfg["checkpoint"]).name,
                    "seed": cfg["seed"],
                    "conflict_temp_gamma": cfg["gamma"],
                    "eval_mask_modalities": mask_name,
                    "protocol_split": PROTOCOL_LABEL[protocol],
                    "n": metrics["n"],
                    "w_f1": metrics["w_f1"],
                    "nll": metrics["nll"],
                    "brier": metrics["brier"],
                    "adaptive_ece_percent": metrics["adaptive_ece_percent"],
                    "cir_at_0": (metrics["cir"] or {}).get("0.00"),
                    "cir_at_0_01": (metrics["cir"] or {}).get("0.01"),
                    "cir_at_0_03": (metrics["cir"] or {}).get("0.03"),
                    "cir_at_0_05": (metrics["cir"] or {}).get("0.05"),
                    "delta_w_f1_vs_none": metric_delta(metrics["w_f1"], base["w_f1"]),
                    "delta_nll_vs_none": metric_delta(metrics["nll"], base["nll"]),
                    "delta_brier_vs_none": metric_delta(metrics["brier"], base["brier"]),
                    "delta_adaptive_ece_percent_vs_none": metric_delta(metrics["adaptive_ece_percent"], base["adaptive_ece_percent"]),
                    "delta_cir_at_0_vs_none": metric_delta((metrics["cir"] or {}).get("0.00"), (base["cir"] or {}).get("0.00")),
                    "delta_cir_at_0_01_vs_none": metric_delta((metrics["cir"] or {}).get("0.01"), (base["cir"] or {}).get("0.01")),
                    "delta_cir_at_0_03_vs_none": metric_delta((metrics["cir"] or {}).get("0.03"), (base["cir"] or {}).get("0.03")),
                    "delta_cir_at_0_05_vs_none": metric_delta((metrics["cir"] or {}).get("0.05"), (base["cir"] or {}).get("0.05")),
                    "raw_run_dir": str(results[model_slug][mask_name]["run_dir"]),
                }
                payload["rows"].append(row)
    payload["notes"].append("Evaluation-time masking is not a trained unimodal/bimodal ablation.")
    payload["notes"].append("The same checkpoint is reused for strict and CIR-damp; CIR-damp differs only by conflict_temp_gamma=0.3 at evaluation.")
    return payload


def fmt(value, digits=3):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def render_results_markdown(payload):
    lines = [
        "# P0-6 Evaluation-Time Modality Masking Results",
        "",
        "Masking is applied after collate and device transfer, immediately before model forward. For a target modality, the feature tensor, the corresponding `modality_mask` column, and the corresponding `quality` column are set to zero. No checkpoint, training data, sample order, labels, or conflict generator settings are changed.",
        "",
        "| Model | Split | Mask | N | W-F1 | Delta W-F1 | NLL | Delta NLL | Brier | Delta Brier | Adaptive ECE % | Delta ECE % | CIR@0 | CIR@0.01 | CIR@0.03 | CIR@0.05 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['model_id']} | {row['protocol_split']} | {row['eval_mask_modalities']} | {row['n']} | "
            f"{fmt(row['w_f1'], 2)} | {fmt(row['delta_w_f1_vs_none'], 2)} | "
            f"{fmt(row['nll'], 4)} | {fmt(row['delta_nll_vs_none'], 4)} | "
            f"{fmt(row['brier'], 4)} | {fmt(row['delta_brier_vs_none'], 4)} | "
            f"{fmt(row['adaptive_ece_percent'], 2)} | {fmt(row['delta_adaptive_ece_percent_vs_none'], 2)} | "
            f"{fmt(row['cir_at_0'], 4)} | {fmt(row['cir_at_0_01'], 4)} | {fmt(row['cir_at_0_03'], 4)} | {fmt(row['cir_at_0_05'], 4)} |"
        )
    lines.extend(
        [
            "",
            "Interpretation guard: these rows measure evaluation-time sensitivity of the existing multimodal checkpoint. They are not full unimodal or bimodal retraining results and should not be used to claim raw-level robustness or to recast CAST-Baseline as a robust model.",
            "",
        ]
    )
    return "\n".join(lines)


def render_validation_report(validation):
    lines = [
        "# Modality Masking Validation Report",
        "",
        f"Status: **{validation['status']}**",
        "",
        f"Hook location: {validation['hook_location']}.",
        "",
        f"Masking logic: {validation['modality_mask_logic']}",
        "",
        f"Conflict generator changed: `{validation['conflict_generator_changed']}`.",
        "",
        "## None Reproduction",
        "",
        f"Probability/confidence tolerance for cross-runtime drift: `{validation.get('reproduction_prob_tolerance', 5e-4)}`.",
        "",
        "| Model | Split | N new | N existing | Identity | Prediction | Max prob diff | Max confidence diff | Within tolerance | Reproduces |",
        "|---|---|---:|---:|---|---|---:|---:|---|---|",
    ]
    for item in validation["none_reproduction"]:
        lines.append(
            f"| {item['model_id']} | {item['protocol']} | {item['new_n']} | {item['existing_n']} | "
            f"{item['identity_match']} | {item['prediction_match']} | {fmt(item['probability_max_abs_diff'], 8)} | "
            f"{fmt(item['confidence_max_abs_diff'], 8)} | {item.get('within_probability_tolerance', False)} | "
            f"{item.get('reproduces_existing', False)} |"
        )
    lines.extend(
        [
            "",
            "## Sample Invariants",
            "",
            "| Model | Split | Mask | N | Count matches none | ID/label order matches none | Conflict distribution matches none |",
            "|---|---|---|---:|---|---|---|",
        ]
    )
    for item in validation["sample_invariants"]:
        lines.append(
            f"| {item['model_id']} | {item['protocol']} | {item['mask']} | {item['sample_count']} | "
            f"{item['sample_count_matches_none']} | {item['identity_matches_none']} | {item['conflict_distribution_matches_none']} |"
        )
    lines.extend(
        [
            "",
            "## Hook Target Check",
            "",
            "| Model | Mask | Target-only mask check |",
            "|---|---|---|",
        ]
    )
    for item in validation["hook_checks"]:
        lines.append(f"| {item['model_id']} | {item['mask']} | {item['target_only_mask_ok']} |")
    lines.extend(
        [
            "",
            "## Checkpoint And Eval Setting",
            "",
            "| Model | Checkpoint ID | Gamma | Same checkpoint as strict |",
            "|---|---|---:|---|",
        ]
    )
    for item in validation["checkpoint_setting_check"]:
        lines.append(
            f"| {item['model_id']} | {item['checkpoint_id']} | {fmt(item['conflict_temp_gamma'], 2)} | {item['same_checkpoint_as_strict']} |"
        )
    if validation["status"] != "PASS":
        lines.extend(
            [
                "",
                "Because `none` reproduction or masking invariants failed, masked results should not be interpreted until the debug items above are resolved.",
            ]
        )
    return "\n".join(lines)


def render_runtime_blocked_validation(report):
    return "\n".join(
        [
            "# Modality Masking Validation Report",
            "",
            f"Status: **{report['status']}**",
            "",
            f"Reason: `{report['reason']}`.",
            "",
            "The evaluation matrix was not run because the active Python environment cannot import PyTorch. The script and CLI hook are present, but no masked logits, probabilities, metrics, or interpretation are produced in this environment.",
            "",
            "Required next action: run the script in an environment with the existing project dependencies, especially `torch`.",
            "",
            "Safe command:",
            "",
            "```powershell",
            report["safe_next_command"],
            "```",
            "",
            "No `none` reproduction check was completed, so masked results must not be interpreted yet.",
            "",
        ]
    )


def render_runtime_blocked_implications():
    return "\n".join(
        [
            "# Modality Masking Writing Implications",
            "",
            "The P0-6 evaluation-time masking run is blocked by a missing PyTorch runtime in the active environment. Therefore, no modality-specific result should be added to the manuscript yet.",
            "",
            "Downtone text for now: Evaluation-time modality masking is prepared as a protocol-source inspection check, but it has not yet been executed in the available runtime. Until the `none` reproduction and masked evaluations pass validation, modality-specific claims should remain limited and should not be used as evidence of visual, audio, text, or raw-level robustness.",
            "",
        ]
    )


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["status", "reason"])
            writer.writeheader()
            writer.writerow({"status": "BLOCKED_RUNTIME_MISSING", "reason": "No metric rows generated."})
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_writing_implications(payload, validation):
    if validation["status"] != "PASS":
        return "\n".join(
            [
                "# Modality Masking Writing Implications",
                "",
                "The validation status is not PASS, so masked results should not be interpreted.",
                "",
                "Downtone text: Evaluation-time modality masking remains unresolved; modality-specific claims are therefore limited to source-labeled protocol inspection and cannot be used as evidence of modality robustness or trained unimodal/bimodal contribution.",
                "",
            ]
        )

    rows = payload["rows"]

    def get(model, split, mask, field):
        for row in rows:
            if row["model_slug"] == model and row["protocol_split"] == split and row["eval_mask_modalities"] == mask:
                return row[field]
        return None

    strict_clean_text_drop = get("strict", "clean", "text", "delta_w_f1_vs_none")
    strict_clean_audio_drop = get("strict", "clean", "audio", "delta_w_f1_vs_none")
    strict_clean_visual_drop = get("strict", "clean", "visual", "delta_w_f1_vs_none")
    heldout_visual_drop = get("strict", "heldout_conflict", "visual", "delta_w_f1_vs_none")
    seen_visual_drop = get("strict", "seen_conflict", "visual", "delta_w_f1_vs_none")

    text_main = strict_clean_text_drop is not None and strict_clean_audio_drop is not None and strict_clean_visual_drop is not None and abs(strict_clean_text_drop) > max(abs(strict_clean_audio_drop), abs(strict_clean_visual_drop))
    visual_weak = strict_clean_visual_drop is not None and strict_clean_text_drop is not None and abs(strict_clean_visual_drop) < abs(strict_clean_text_drop)
    audio_independent = strict_clean_audio_drop is not None and strict_clean_audio_drop < -1.0
    visual_independent = strict_clean_visual_drop is not None and strict_clean_visual_drop < -1.0

    lines = [
        "# Modality Masking Writing Implications",
        "",
        "Scope guard: this is evaluation-time masking of an existing multimodal CAST checkpoint. It is not a full unimodal or bimodal retraining ablation.",
        "",
        "## Direct Judgments",
        "",
        f"- Visual contribution appears weaker than text under this hook: {'yes' if visual_weak else 'not clearly supported'} (strict clean delta W-F1 for visual mask: {fmt(strict_clean_visual_drop, 2)}; text mask: {fmt(strict_clean_text_drop, 2)}).",
        "- Visual-source conflict should be written as protocol-source inspection evidence, not as broad visual robustness evidence.",
        f"- Text appears to be the main dependency modality under the existing checkpoint: {'yes' if text_main else 'not clearly supported'} (strict clean delta W-F1 for text mask: {fmt(strict_clean_text_drop, 2)}).",
        f"- Audio has independent evaluation-time contribution: {'yes' if audio_independent else 'not clearly supported'} (strict clean delta W-F1: {fmt(strict_clean_audio_drop, 2)}).",
        f"- Visual has independent evaluation-time contribution: {'yes' if visual_independent else 'weak or not clearly supported'} (strict clean delta W-F1: {fmt(strict_clean_visual_drop, 2)}; seen conflict delta: {fmt(seen_visual_drop, 2)}; held-out delta: {fmt(heldout_visual_drop, 2)}).",
        "",
        "## Claims That Can Be Kept",
        "",
        "- CAST-MERC can audit the same checkpoint under source-labeled conflict and evaluation-time modality removal without changing data order or conflict generation.",
        "- Modality masking provides a sensitivity check for whether the protocol's source-labeled rows align with checkpoint behavior.",
        "- CIR-damp can be described as an evaluation setting for confidence calibration symptoms, not as a different trained model.",
        "",
        "## Claims That Must Be Downtoned",
        "",
        "- Do not claim a full trained modality ablation; say evaluation-time sensitivity only.",
        "- Do not claim raw-level visual or multimodal robustness from these feature-space masks.",
        "- Do not present synthetic source labels as human-grounded explanations.",
        "- Do not describe CAST-Baseline as a robust or interpretable model.",
        "",
        "## Further Experiment Value",
        "",
        "A full unimodal/bimodal retraining study is worth considering only if the manuscript needs strong modality-contribution claims. Under Option A, it is not required for the protocol-first contribution; the current masking run is enough to bound and downtone visual/source claims.",
        "",
        "## Safe Limitation Text",
        "",
        "Evaluation-time modality masking tests sensitivity of a fixed multimodal checkpoint by zeroing one modality before the forward pass. Because the model was not retrained under unimodal or bimodal settings, these results should be interpreted as protocol-source inspection rather than definitive evidence of modality-specific robustness or standalone contribution.",
        "",
    ]
    return "\n".join(lines)


def main():
    cli_args = parse_args()
    output_dir = Path(cli_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if RUNTIME_IMPORT_ERROR is not None:
        report = {
            "status": "BLOCKED_RUNTIME_MISSING",
            "reason": str(RUNTIME_IMPORT_ERROR),
            "required_dependency": "torch",
            "script": str(Path(__file__).resolve()),
            "requested_scope": "P0-6 evaluation-time modality masking only",
            "not_run": [
                "CAST-Baseline strict none/text/audio/visual eval matrix",
                "CAST-Baseline + CIR-damp none/text/audio/visual eval matrix",
            ],
            "no_results_fabricated": True,
            "safe_next_command": (
                "python scripts/evaluate_modality_masking.py --run_all_masks "
                "--output_dir paper_rewriting_output/experiments/p0_modality_ablation"
            ),
        }
        write_json_file(output_dir / "modality_masking_debug_report.json", report)
        write_json_file(
            output_dir / "modality_masking_results.json",
            {
                "status": "BLOCKED_RUNTIME_MISSING",
                "rows": [],
                "reason": str(RUNTIME_IMPORT_ERROR),
                "no_results_fabricated": True,
            },
        )
        write_csv(output_dir / "modality_masking_results.csv", [])
        write_text(
            output_dir / "modality_masking_results.md",
            "\n".join(
                [
                    "# P0-6 Evaluation-Time Modality Masking Results",
                    "",
                    "Status: **BLOCKED_RUNTIME_MISSING**",
                    "",
                    "No metric rows were generated because the active Python environment cannot import `torch`. The script is ready to run in a project environment with PyTorch, but the `none` reproduction check and masked evaluations have not been completed.",
                    "",
                ]
            ),
        )
        write_text(output_dir / "modality_masking_validation_report.md", render_runtime_blocked_validation(report))
        write_text(output_dir / "modality_masking_writing_implications.md", render_runtime_blocked_implications())
        print(f"Runtime missing: {RUNTIME_IMPORT_ERROR}. Blocked report written to {output_dir}")
        return

    set_seed(cli_args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not cli_args.no_cuda else "cpu")

    requested_models = [item.strip() for item in cli_args.models.split(",") if item.strip()]
    all_model_configs = {
        "strict": {
            "model_id": "CAST-Baseline strict",
            "seed": cli_args.seed,
            "gamma": 0.0,
            "checkpoint": cli_args.checkpoint,
            "existing_dir": PROJECT_ROOT / "runs" / "cast_m3net_robust_eta5_seed2026",
        },
        "cir_damp": {
            "model_id": "CAST-Baseline + CIR-damp",
            "seed": cli_args.seed,
            "gamma": 0.3,
            "checkpoint": cli_args.checkpoint,
            "existing_dir": PROJECT_ROOT / "runs" / "cast_m3net_robust_eta5_seed2026_gamma0.3",
        },
    }
    model_configs = {key: all_model_configs[key] for key in requested_models}
    masks = ["none", "text", "audio", "visual"] if cli_args.run_all_masks else [cli_args.eval_mask_modalities]

    existing_paths = {
        slug: {protocol: cfg["existing_dir"] / filename for protocol, filename in PROTOCOL_FILE.items()}
        for slug, cfg in model_configs.items()
    }

    results = {}
    for model_slug, cfg in model_configs.items():
        args = copy_train_args(cli_args, cfg["gamma"])
        model, state = load_checkpoint(cfg["checkpoint"], device)
        args_from_ckpt = state.get("args", {})
        for key in ["Dataset", "d_common", "d_evidence", "n_classes", "raw_text_dim", "raw_audio_dim", "raw_visual_dim"]:
            if key in args_from_ckpt:
                setattr(args, key, args_from_ckpt[key])
        checkpoint_id = Path(cfg["checkpoint"]).name
        results[model_slug] = {}
        for mask_name in masks:
            set_seed(cli_args.seed)
            results[model_slug][mask_name] = run_one_setting(
                model,
                device,
                args,
                output_dir,
                cfg["model_id"],
                model_slug,
                mask_name,
                checkpoint_id,
            )

    if masks != ["none", "text", "audio", "visual"]:
        write_json_file(output_dir / "modality_masking_partial_results.json", {"available_masks": masks})
        print(f"Wrote partial masking runs to {output_dir}")
        return

    validation = validate_outputs(
        results,
        output_dir,
        existing_paths,
        model_configs,
        reproduction_prob_tolerance=cli_args.reproduction_prob_tolerance,
    )
    if validation["status"] != "PASS":
        debug_payload = {
            "status": validation["status"],
            "message": "None reproduction or masking invariant failed; masked results are not interpreted.",
            "validation": validation,
        }
        write_json_file(output_dir / "modality_masking_debug_report.json", debug_payload)
        print(f"Validation failed: {validation['status']}. Debug report written to {output_dir}")
        return

    payload = build_summary(results, model_configs)
    write_json_file(
        output_dir / "modality_masking_debug_report.json",
        {
            "status": "PASS",
            "message": "None reproduction and masking invariants passed under the configured probability tolerance.",
            "validation_path": str(output_dir / "modality_masking_validation.json"),
        },
    )
    write_json_file(output_dir / "modality_masking_results.json", payload)
    write_csv(output_dir / "modality_masking_results.csv", payload["rows"])
    write_text(output_dir / "modality_masking_results.md", render_results_markdown(payload))
    write_text(output_dir / "modality_masking_writing_implications.md", render_writing_implications(payload, validation))
    print(f"Wrote modality masking results to {output_dir}")


if __name__ == "__main__":
    main()
