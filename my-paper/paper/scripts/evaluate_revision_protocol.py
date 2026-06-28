import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import eval_conflict_protocol as base_eval
from cast_data import DEFAULT_SEEN_CONFLICTS, DEFAULT_UNSEEN_CONFLICTS, build_loader, build_meld_datasets
from cast_metrics import paired_conflict_sensitivity
from train_cast import evaluate as cast_evaluate
from train_cast import load_checkpoint as load_cast_checkpoint
from train_cast import make_stress_loader


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def manifest_rows_from_predictions(rows):
    manifest = []
    for row in rows:
        if int(row.get("conflict_label", 0)) <= 0:
            continue
        trace = row.get("donor_trace", [])
        if isinstance(trace, str):
            try:
                trace = json.loads(trace) if trace else []
            except json.JSONDecodeError:
                trace = []
        manifest.append(
            {
                "dialogue_id": str(row.get("dialogue_id", "")),
                "utterance_id": int(row.get("utterance_id", -1)),
                "held_out_family": str(row.get("conflict_type", "")),
                "conflict_type": str(row.get("conflict_type", "")),
                "source_gold_id": int(row.get("source_gold_id", 0)),
                "source_gold": str(row.get("source_gold", "none")),
                "source_modality": str(row.get("source_modality", row.get("source_gold", "none"))),
                "severity": float(row.get("severity", 0.0)),
                "random_seed": int(row.get("random_seed", -1)),
                "target_emotion_label": int(row.get("target_emotion_label", row.get("label", -1))),
                "donor_dialogue_id": str(row.get("donor_dialogue_id", "")),
                "donor_utterance_id": int(row.get("donor_utterance_id", -1)),
                "donor_split": str(row.get("donor_split", "")),
                "donor_emotion_label": int(row.get("donor_emotion_label", -1)),
                "donor_trace": trace,
            }
        )
    return manifest


def emit_manifest(args):
    rows = read_jsonl(args.source_rows)
    manifest = manifest_rows_from_predictions(rows)
    write_jsonl(args.output_manifest, manifest)
    write_json(Path(args.output_manifest).with_suffix(".summary.json"), {"source_rows": args.source_rows, "output_manifest": args.output_manifest, "rows": len(manifest)})
    print(f"wrote {len(manifest)} manifest rows to {args.output_manifest}")


def manifest_rows_from_baseline_loader(loader):
    manifest = []
    for batch in loader:
        lengths = base_eval.batch_lengths(batch["umask"])
        (
            labels,
            vids,
            utterance_ids,
            conflict_labels,
            conflict_sources,
            conflict_types,
            severities,
            donor,
        ) = base_eval.flatten_batch_metadata(batch, lengths, include_donor=True)
        if donor is None:
            continue
        for idx, conflict_label in enumerate(conflict_labels):
            if int(conflict_label) <= 0:
                continue
            trace_text = donor["donor_trace"][idx]
            try:
                trace = json.loads(trace_text) if trace_text else []
            except json.JSONDecodeError:
                trace = []
            manifest.append(
                {
                    "dialogue_id": str(vids[idx]),
                    "utterance_id": int(utterance_ids[idx]),
                    "held_out_family": str(conflict_types[idx]),
                    "conflict_type": str(conflict_types[idx]),
                    "source_gold_id": int(conflict_sources[idx]),
                    "source_gold": base_eval.ID_TO_SOURCE.get(int(conflict_sources[idx]), str(conflict_sources[idx])),
                    "source_modality": str(donor["source_modality"][idx]),
                    "severity": float(severities[idx]),
                    "random_seed": int(donor["random_seed"][idx]),
                    "target_emotion_label": int(donor["target_emotion_label"][idx]),
                    "donor_dialogue_id": str(donor["donor_dialogue_id"][idx]),
                    "donor_utterance_id": int(donor["donor_utterance_id"][idx]),
                    "donor_split": str(donor["donor_split"][idx]),
                    "donor_emotion_label": int(donor["donor_emotion_label"][idx]),
                    "donor_trace": trace,
                }
            )
    return manifest


def emit_generated_manifest(args):
    if not hasattr(args, "output_dir"):
        args.output_dir = str(Path(args.output_manifest).resolve().parent / "_manifest_loader")
    if not hasattr(args, "conflict_temp_gamma"):
        args.conflict_temp_gamma = 0.0
    bargs = baseline_args(args)
    bargs.seed = args.seed
    bargs.conflict_severity = args.conflict_severity
    bargs.conflict_prob = 1.0
    conflict_types = [item.strip() for item in args.conflict_types.split(",") if item.strip()]
    loader = base_eval.make_loader(
        bargs,
        "test",
        conflict_types=conflict_types,
        conflict_prob=1.0,
        manifest_path=None,
    )
    manifest = manifest_rows_from_baseline_loader(loader)
    write_jsonl(args.output_manifest, manifest)
    write_json(
        Path(args.output_manifest).with_suffix(".summary.json"),
        {
            "output_manifest": args.output_manifest,
            "rows": len(manifest),
            "seed": args.seed,
            "conflict_types": conflict_types,
            "conflict_severity": args.conflict_severity,
        },
    )
    print(f"wrote {len(manifest)} generated manifest rows to {args.output_manifest}")


def add_paired(report, clean_rows, conflict_rows):
    report["conflict_sensitivity"] = paired_conflict_sensitivity(
        [row["confidence_cal"] for row in clean_rows],
        [row["confidence_cal"] for row in conflict_rows],
        [row.get("conflict_score", 0.0) for row in clean_rows],
        [row.get("conflict_score", 0.0) for row in conflict_rows],
    )
    return report


def baseline_args(args):
    return SimpleNamespace(
        model_kind=args.model_kind,
        checkpoint=str(Path(args.checkpoint).resolve()),
        code_root=str(Path(args.code_root).resolve()),
        feature_pickle=str(PROJECT_ROOT / "MELD_features" / "MELD_features_raw1.pkl"),
        roberta_pickle=str(PROJECT_ROOT / "MELD_features" / "meld_features_roberta.pkl"),
        output_dir=str(Path(args.output_dir).resolve()),
        protocols="clean",
        seen_conflicts=",".join(DEFAULT_SEEN_CONFLICTS),
        unseen_conflicts=",".join(DEFAULT_UNSEEN_CONFLICTS),
        stress_conflicts=None,
        multimedia_conflicts="",
        conflict_prob=1.0,
        conflict_severity=0.5,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=0,
        max_eval_batches=0,
        temperature=1.0,
        fit_temperature=False,
        temperature_split="dev",
        conflict_temp_gamma=args.conflict_temp_gamma,
        manifest=None,
        emit_manifest=None,
        no_cuda=args.no_cuda,
        strict_load=args.strict_load,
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


def report_brief(report):
    selective = report.get("selective_prediction", {})
    sensitivity = report.get("conflict_sensitivity", {})
    return {
        "w_f1_all": report.get("w_f1_all"),
        "accuracy": report.get("accuracy"),
        "ece_percent": report.get("ece_percent"),
        "nll": report.get("nll"),
        "brier": report.get("brier"),
        "aurc": selective.get("aurc"),
        "risk90": (selective.get("selective_w_f1_at_90_coverage") or {}).get("risk"),
        "wrong_auroc": selective.get("wrong_detection_auroc"),
        "cir": sensitivity.get("cir"),
        "source_acc": report.get("conflict", {}).get("source_accuracy"),
    }


def eval_baseline(args):
    bargs = baseline_args(args)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    model, state, saved_args = base_eval.load_model(bargs, device)
    n_classes = 7
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    clean_rows = None
    summary = {"model_kind": args.model_kind, "checkpoint": str(args.checkpoint), "protocols": {}}
    for protocol in [p.strip() for p in args.protocols.split(",") if p.strip()]:
        if protocol == "clean":
            loader = base_eval.make_loader(bargs, "test", conflict_types=[], conflict_prob=0.0)
        elif protocol == "seen":
            loader = base_eval.make_loader(
                bargs,
                "test",
                conflict_types=list(DEFAULT_SEEN_CONFLICTS),
                conflict_prob=1.0,
                manifest_path=args.seen_manifest or None,
            )
        elif protocol == "unseen":
            loader = base_eval.make_loader(
                bargs,
                "test",
                conflict_types=list(DEFAULT_UNSEEN_CONFLICTS),
                conflict_prob=1.0,
                manifest_path=args.unseen_manifest or None,
            )
        else:
            raise ValueError(protocol)
        rows = base_eval.evaluate_loader(model, loader, device, temperature=1.0, conflict_temp_gamma=args.conflict_temp_gamma)
        report = base_eval.summarize_prediction_rows(rows, n_classes=n_classes)
        if protocol == "clean":
            clean_rows = rows
        else:
            if clean_rows is None:
                raise RuntimeError("clean protocol must be evaluated before paired protocols")
            add_paired(report, clean_rows, rows)
        prefix = "clean" if protocol == "clean" else f"{protocol}_conflict"
        write_jsonl(output / f"{prefix}_rows.jsonl", rows)
        write_json(output / f"{prefix}_report.json", report)
        summary["protocols"][protocol] = report_brief(report)
        print(f"{protocol}: {summary['protocols'][protocol]}")
    write_json(output / "summary.json", summary)


def cast_args_from_state(state_args, args):
    merged = {
        "dataset_root": r"D:\LNNU\idea2\Dataset\MELD.Raw",
        "feature_pickle": str(PROJECT_ROOT / "MELD_features" / "MELD_features_raw1.pkl"),
        "roberta_pickle": str(PROJECT_ROOT / "MELD_features" / "meld_features_roberta.pkl"),
        "feature_mode": "m3net",
        "require_m3net_features": True,
        "raw_text_dim": 1024,
        "raw_audio_dim": 300,
        "raw_visual_dim": 342,
        "n_classes": 7,
        "batch_size": args.batch_size,
        "num_workers": 0,
        "seed": args.seed,
        "conflict_severity": 0.5,
        "seen_eval_conflicts": ",".join(DEFAULT_SEEN_CONFLICTS),
        "unseen_eval_conflicts": ",".join(DEFAULT_UNSEEN_CONFLICTS),
        "abstain_threshold": 0.55,
        "request_threshold": 0.65,
        "conflict_temp_gamma": args.conflict_temp_gamma,
        "no_cuda": args.no_cuda,
        "max_eval_batches": 0,
        "Dataset": "MELD",
    }
    merged.update(state_args or {})
    merged["batch_size"] = args.batch_size
    merged["num_workers"] = 0
    merged["seed"] = args.seed
    merged["conflict_temp_gamma"] = args.conflict_temp_gamma
    merged["no_cuda"] = args.no_cuda
    merged["feature_mode"] = "m3net"
    merged["require_m3net_features"] = True
    return SimpleNamespace(**merged)


def eval_cast(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    model, state = load_cast_checkpoint(args.checkpoint, device)
    cargs = cast_args_from_state(state.get("args", {}), args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    clean_rows = None
    summary = {"model_kind": "cast", "checkpoint": str(args.checkpoint), "protocols": {}}
    for protocol in [p.strip() for p in args.protocols.split(",") if p.strip()]:
        if protocol == "clean":
            _, _, test_ds, _, _ = build_meld_datasets(cargs, train_conflict=False)
            loader = build_loader(test_ds, cargs.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
            rows, report = cast_evaluate(model, loader, device, cargs, view="clean")
            clean_rows = rows
        elif protocol == "seen":
            loader = make_stress_loader(cargs, "test", list(DEFAULT_SEEN_CONFLICTS), manifest_path=args.seen_manifest or None)
            rows, report = cast_evaluate(model, loader, device, cargs, view="conflict")
            add_paired(report, clean_rows, rows)
        elif protocol == "unseen":
            loader = make_stress_loader(cargs, "test", list(DEFAULT_UNSEEN_CONFLICTS), manifest_path=args.unseen_manifest or None)
            rows, report = cast_evaluate(model, loader, device, cargs, view="conflict")
            add_paired(report, clean_rows, rows)
        else:
            raise ValueError(protocol)
        prefix = "clean" if protocol == "clean" else f"{protocol}_conflict"
        write_jsonl(output / f"{prefix}.jsonl", rows)
        write_json(output / f"{prefix}_report.json", report)
        summary["protocols"][protocol] = report_brief(report)
        print(f"{protocol}: {summary['protocols'][protocol]}")
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description="Evaluate revision checkpoints with fixed seen/held-out manifests.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    emit = sub.add_parser("emit-manifest")
    emit.add_argument("--source-rows", required=True)
    emit.add_argument("--output-manifest", required=True)
    gen_emit = sub.add_parser("emit-generated-manifest")
    gen_emit.add_argument("--output-manifest", required=True)
    gen_emit.add_argument("--model-kind", choices=["m3net", "cmerc"], default="m3net")
    gen_emit.add_argument("--checkpoint", default="unused.pt")
    gen_emit.add_argument("--code-root", default=str(PROJECT_ROOT))
    gen_emit.add_argument("--conflict-types", default=",".join(DEFAULT_SEEN_CONFLICTS))
    gen_emit.add_argument("--conflict-severity", type=float, default=0.5)
    gen_emit.add_argument("--seed", type=int, default=2026)
    gen_emit.add_argument("--batch-size", type=int, default=16)
    gen_emit.add_argument("--no-cuda", action="store_true")
    gen_emit.add_argument("--strict-load", action="store_true")
    ev = sub.add_parser("eval")
    ev.add_argument("--model-kind", choices=["m3net", "cmerc", "cast"], required=True)
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--code-root", default=str(PROJECT_ROOT))
    ev.add_argument("--output-dir", required=True)
    ev.add_argument("--protocols", default="clean,seen,unseen")
    ev.add_argument("--seen-manifest", default=None)
    ev.add_argument("--unseen-manifest", default=None)
    ev.add_argument("--conflict-temp-gamma", type=float, default=0.0)
    ev.add_argument("--seed", type=int, default=2026)
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--no-cuda", action="store_true")
    ev.add_argument("--strict-load", action="store_true")
    args = parser.parse_args()
    if args.cmd == "emit-manifest":
        emit_manifest(args)
    elif args.cmd == "emit-generated-manifest":
        emit_generated_manifest(args)
    elif args.model_kind == "cast":
        eval_cast(args)
    else:
        eval_baseline(args)


if __name__ == "__main__":
    main()
